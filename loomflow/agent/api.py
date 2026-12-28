"""The public ``Agent`` class.

Conventions:

* Pass a string of instructions for a working agent backed by sensible
  defaults: :class:`EchoModel`, :class:`InMemoryMemory`,
  :class:`InProcRuntime`, :class:`NoBudget`, :class:`AllowAll`,
  :class:`HookRegistry`, an empty :class:`InProcessToolHost`.
* Pass ``tools=[fn_or_Tool, ...]`` to register Python callables; the
  agent wraps them in an in-process :class:`ToolHost`.
* Override any subsystem by passing a concrete implementation of the
  matching protocol from :mod:`loomflow.core.protocols`.

Two execution surfaces share a single internal loop:

* :meth:`Agent.run` runs to completion and returns a :class:`RunResult`.
* :meth:`Agent.stream` returns an ``AsyncIterator[Event]`` of milestones
  as they happen — STARTED, MODEL_CHUNK, TOOL_CALL, TOOL_RESULT,
  BUDGET_WARNING/EXCEEDED, ERROR, COMPLETED.

Internally, :meth:`_loop` accepts an ``emit`` callback and threads it
through every milestone. ``run()`` passes a no-op emit; ``stream()``
pipes events through an :func:`anyio.create_memory_object_stream` so a
slow consumer applies backpressure to the loop instead of buffering
unboundedly.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import warnings
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import anyio
from pydantic import BaseModel, TypeAdapter, ValidationError

from ..architecture import (
    AgentSession,
    Architecture,
    Dependencies,
    resolve_architecture,
)
from ..architecture.base import partial_usage_sink_var
from ..architecture.helpers import (
    add_usage,
    bind_role_model_secrets,
    budget_gate,
    charge_budget,
    consume_usage,
    text_only_model_call,
)
from ..architecture.helpers import audit as _append_audit
from ..architecture.tool_host_wrappers import ExtendedToolHost
from ..core._guard import (
    GuardedToolHost,
    charge_guard,
    current_guard,
    guard_status,
    run_guard_var,
    stops_while_asking,
)
from ..core.context import RunContext, get_run_context, set_run_context
from ..core.errors import AgentPauseError, OutputValidationError, RunTimeout
from ..core.ids import new_id
from ..core.protocols import (
    Budget,
    HookHost,
    Memory,
    Model,
    Permissions,
    Runtime,
    Telemetry,
    ToolHost,
)
from ..core.streaming import stream_from
from ..core.types import (
    TRUNCATED_FINISH_REASONS,
    ApprovalRequest,
    Episode,
    Event,
    EventKind,
    Message,
    ModelChunk,
    PromptCacheConfig,
    Role,
    RunResult,
    ToolCall,
    ToolDef,
    Usage,
)
from ..governance.budget import NoBudget, run_clock
from ..governance.rate_limit import RateLimiter
from ..governance.retry import RetryPolicy
from ..guardrails.base import Guardrail, apply_guardrails
from ..guardrails.streaming import GuardedStream
from ..model.echo import EchoModel
from ..observability.tracing import NoTelemetry
from ..runtime.inproc import InProcRuntime
from ..runtime.journal import Checkpoint, CheckpointMeta, journal_scope
from ..runtime.journaled import (
    NothingToResumeError,
    agent_session,
    last_prompt,
    request_key,
    resuming_last_run,
)
from ..security.audit import AuditLog
from ..security.hooks import HookRegistry, PostToolHook, PreToolHook
from ..security.permissions import AllowAll
from ..studio import _hooks as _studio
from ..tools.registry import InProcessToolHost, Tool
from ._approvals import NO_ANSWER as _NO_ANSWER
from .stop_hooks import GoalStopHook, StopHook, StopHookResult

DEFAULT_MAX_TURNS = 50
DEFAULT_STREAM_BUFFER = 128

_LOG = logging.getLogger("loomflow.agent")

# Injected user prompt when ``Agent.resume`` is called without one —
# the restored transcript IS the task context; this nudge just tells
# the model to pick up where the checkpoint left off.
_RESUME_CONTINUATION_PROMPT = "Continue the interrupted task."

Emit = Callable[[Event], Awaitable[None]]

# Module-level singleton no-op async context manager. ``contextlib.nullcontext``
# implements both the sync and async protocols (since Python 3.10), so we can
# reuse a single instance everywhere a hot path wants to *maybe* enter a
# telemetry span: ``async with (NULL_CTX if fast else tel.trace(...)):``.
_NULL_CTX: contextlib.AbstractAsyncContextManager[None] = contextlib.nullcontext()


@dataclass(frozen=True)
class Tuning:
    """Rarely-touched performance / behaviour knobs for an :class:`Agent`.

    Every field has a production-safe default, so ``Tuning()`` alone is a
    complete, valid config. Pass it as ``Agent(..., tuning=Tuning(...))``
    to override a knob the 99% never touch::

        Agent("be helpful", model="gpt-6-luna")                  # common
        Agent("...", model="...", tuning=Tuning(retry_policy=p)) # rare

    Rule of thumb: if a knob adds a *capability* (a tool, a skill, an
    architecture, a budget) it stays a top-level ``Agent`` argument. Only
    knobs that *tune existing behaviour* belong here.
    """

    retry_policy: RetryPolicy | None = None
    tool_result_summary_threshold: int = 500
    auto_compact_summariser: Model | str | None = None
    auto_compact_keep_recent_turns: int = 4
    tool_transcript_max_bytes: int = 50_000
    max_stop_hook_iterations: int = 15
    stop_hooks: list[StopHook] | None = None
    secrets: Any | None = None
    auto_consolidate: bool = False
    response_tone: str | None = None
    tool_search: bool = False
    """G1 — Tool Search / deferred tool loading. When True and the
    estimated tool-def token weight exceeds
    ``tool_search_threshold_tokens``, the agent ships stubbed tool
    defs (name + one-liner + permissive schema) plus a local
    ``search_tools`` catalogue tool; full schemas hydrate per tool
    after first use. Default False — no behaviour change. See
    :mod:`loomflow.tools.search`."""
    tool_search_threshold_tokens: int = 10_000
    """Tool-def token estimate (chars/4) above which stubbing kicks
    in. Small tool sets stay full even with ``tool_search=True``."""
    keep_tools: Sequence[str] = ()
    """Tool names that ALWAYS ship full definitions under tool
    search — the agent's always-on core set (read / search / etc.)."""
    memory_token_budget: int | None = None
    """G7 — token budget (chars/4) for the seed-time memory block.
    ``None`` (default) keeps the historical item-count behaviour.
    When set, working blocks are pinned (counted, never dropped) and
    facts + episodes are ranked relevance x recency-decay and
    greedily packed into the remainder. See
    :mod:`loomflow.memory.injection`."""
    memory_decay_half_life_days: float | None = None
    """Half-life in days for the recency decay under
    ``memory_token_budget``. ``None`` (default) disables decay."""
    checkpoint: bool = False
    """G4 — durable checkpoint/resume. When True AND the configured
    runtime supports checkpoints (``put_checkpoint`` — implemented by
    ``InProcRuntime`` and ``JournaledRuntime`` + its Sqlite/Postgres
    subclasses), the agent loop persists a transcript snapshot
    (messages + turns + cumulative usage) after every architecture
    pass — the first pass and each stop-hook (Ralph) iteration. On a
    durable runtime it also does so before every model call of a ReAct
    loop: from the user's message on, and after each turn. (The newest
    ``max_checkpoints_per_session`` are kept, 20 by default.)
    ``Agent.resume(session_id=...)`` restores the latest (or a chosen)
    checkpoint and continues without re-billing prior turns. Default
    False — zero behaviour change. Note: ``InProcRuntime`` checkpoints
    are process-local (in-memory) — they enable resume within the
    process but are lost on exit; use ``SqliteRuntime`` /
    ``PostgresRuntime`` for crash durability. Checkpoint-write
    failures are logged as warnings and never kill the run."""
    tool_timeout: float | None = 120.0
    """Wall-clock cap, in seconds, on one tool call. A call that
    exceeds it comes back to the model as a tool error (the run goes
    on). ``None`` removes the cap. A single tool overrides it with
    ``@tool(timeout=...)``. Note a timed-out *synchronous* tool cannot
    be stopped — it keeps running in its thread, and the error tells
    the model so. Sub-agent delegation (a Supervisor's ``delegate``)
    is not subject to this cap; see ``Supervisor(delegate_timeout=)``."""
    parallel_tool_calls: bool = True
    """Whether the tool calls a model emits in ONE turn may run
    concurrently (the default). ``False`` runs them one at a time, in
    the order emitted — for tools that share state or must not race.
    Calls to tools marked ``destructive`` always run alone and in
    order, whatever this is set to."""
    idempotency_lease_s: float = 60.0
    """How long, in seconds, a run started with
    ``run(idempotency_key=...)`` holds its key without renewing it. The
    run renews it every third of this while it goes; if its process
    dies, another call with the key can take over once it runs out.
    Shorter means faster takeover after a crash; it must stay well
    above any pause the process could make (a long GC, a stalled
    event loop), or a live run is taken over and stopped."""


# The fields that moved from flat ``Agent(...)`` kwargs into ``Tuning``.
# Used by the deprecation shim to recognise legacy kwargs and forward them.
_TUNING_FIELDS: frozenset[str] = frozenset(f.name for f in fields(Tuning))


def _absorb_legacy_tuning(
    tuning: Tuning | None, legacy: dict[str, Any]
) -> Tuning:
    """Merge legacy flat kwargs into a :class:`Tuning`, warning on each.

    Pre-0.11 callers passed these knobs flat: ``Agent(retry_policy=...)``.
    They now live on ``Tuning``. For one or two minor versions we keep the
    flat form working: any recognised legacy kwarg is forwarded onto a
    ``Tuning`` (with a :class:`DeprecationWarning` naming the exact fix),
    while genuinely unknown kwargs still raise ``TypeError`` so typos are
    not silently swallowed. Explicit ``tuning=`` wins over a flat kwarg of
    the same name.
    """
    moved = {k: v for k, v in legacy.items() if k in _TUNING_FIELDS}
    unknown = {k for k in legacy if k not in _TUNING_FIELDS}
    if unknown:
        raise TypeError(
            "Agent() got unexpected keyword argument(s): "
            + ", ".join(sorted(unknown))
            + _did_you_mean_agent_kwarg(sorted(unknown))
        )
    if not moved:
        return tuning if tuning is not None else Tuning()
    warnings.warn(
        "Passing "
        + ", ".join(f"{k}=" for k in sorted(moved))
        + " directly to Agent() is deprecated; pass them via "
        + "tuning=Tuning(" + ", ".join(f"{k}=..." for k in sorted(moved))
        + "). The flat form will be removed in a future release.",
        DeprecationWarning,
        stacklevel=3,
    )
    base = tuning if tuning is not None else Tuning()
    # Explicit ``tuning=`` wins: only fill fields the caller left at default
    # AND supplied via a legacy kwarg.
    defaults = Tuning()
    overrides = {
        k: v for k, v in moved.items()
        if getattr(base, k) == getattr(defaults, k)
    }
    from dataclasses import replace
    return replace(base, **overrides)


def _did_you_mean_agent_kwarg(unknown: list[str]) -> str:
    """Suffix for the unknown-kwarg error: the closest real ``Agent()``
    argument for each typo (``tool`` -> ``tools``), or ``""``."""
    import difflib
    import inspect

    known = sorted(
        {
            name
            for name, param in inspect.signature(Agent.__init__).parameters.items()
            if param.kind is inspect.Parameter.KEYWORD_ONLY
        }
        | _TUNING_FIELDS
    )
    hints: list[tuple[str, str]] = []
    for key in unknown:
        close = difflib.get_close_matches(key, known, n=1)
        if close:
            hints.append((key, close[0]))
    if not hints:
        return ""
    if len(unknown) == 1:
        return f". Did you mean {hints[0][1]!r}?"
    return ". Did you mean " + ", ".join(f"{good!r} (for {bad!r})" for bad, good in hints) + "?"


class Agent:
    """A fully-async, MCP-native, model-agnostic agent harness."""

    def __init__(
        self,
        instructions: str,
        *,
        model: Model | str | dict[str, Any] | None = None,
        memory: Memory | str | Mapping[str, Any] | None = None,
        runtime: Runtime | str | Mapping[str, Any] | None = None,
        budget: Budget | None = None,
        rate_limiter: RateLimiter | None = None,
        guardrails: Sequence[Guardrail] | None = None,
        permissions: Permissions | None = None,
        hooks: HookRegistry | None = None,
        tools: list[Tool | Callable[..., object]]
        | ToolHost
        | Tool
        | Callable[..., object]
        | None = None,
        telemetry: Telemetry | str | Mapping[str, Any] | None = None,
        audit_log: AuditLog | str | Path | dict[str, Any] | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        timeout: float | None = None,
        architecture: Architecture | str | None = None,
        skills: list[Any] | None = None,
        auto_extract: bool | None = None,
        approval_handler: Any | None = None,
        output_schema: type[BaseModel] | Any | None = None,
        effort: str | None = None,
        strict_effort: bool = False,
        prompt_caching: bool | Mapping[str, Any] | None = None,
        workspace: Any | str | Mapping[str, Any] | None = None,
        living_plan: Any = None,
        run_until: str | Mapping[str, Any] | None = None,
        tool_result_summarizer: Model | str | None = None,
        snip_window: int = 0,
        auto_compact_at_tokens: int | Literal["auto"] | None = None,
        persist_tool_transcripts: bool = False,
        name: str | None = None,
        tuning: Tuning | None = None,
        **_legacy: Any,
    ) -> None:
        """Build an agent. Only ``instructions`` and ``model`` are required.

        **Core**

        :param instructions: The system prompt. Sections for skills, the
            workspace and the living plan are appended to it when those
            features are on.
        :param model: Which LLM to call. A name string resolved by prefix
            (``"gpt-6-luna"``, ``"claude-opus-4-7"``, ``"deepseek-flash"``,
            ``"mistral-large"``, ``"litellm/<any>"``, or ``"echo"`` for a
            zero-key fake), a ``Model`` instance, or a dict
            ``{"name": ..., "effort": ..., "strict_effort": ...}``.
            Required — ``None`` raises ``ConfigError``.
        :param tools: What the model may call: a list of ``@tool``
            functions / ``Tool`` objects / plain callables, a single one
            of those, or a ``ToolHost`` (MCP registry, sandbox, ...).
        :param name: Optional display name, used in telemetry, as the node
            name inside a ``Workflow``, and by Studio to group this
            agent's runs and versions.
        :param output_schema: Default Pydantic model (or union of models)
            every run must return on ``RunResult.parsed``. A per-call
            ``run(output_schema=)`` overrides it.

        **State**

        :param memory: Where episodes, facts and session history live. A
            ``Memory`` instance, a string (``"inmemory"``,
            ``"sqlite:./bot.db"``, ``"chroma:./vectors"``,
            ``"postgres://..."``, ``"redis://..."``) or a config dict.
            Default: in-process memory, lost on exit.
        :param auto_extract: Extract ``(subject, predicate, object)`` facts
            from each stored episode with the agent's model. ``None``
            (default) turns it on for the OpenAI / Anthropic / LiteLLM
            adapters and off for ``EchoModel`` / ``ScriptedModel`` and
            custom models.
        :param runtime: Journal for durable, resumable runs. A ``Runtime``
            instance, ``"inproc"`` (default), ``"sqlite"`` /
            ``"sqlite:./journal.db"``, or a config dict.
        :param workspace: Shared notebook for multi-agent work. A
            ``Workspace``, a ``WorkspaceMembership``
            (``ws.member("researcher", teammates=[...])``), a string or a
            config dict. Adds the note tools and a prompt section.
        :param persist_tool_transcripts: Also store each run's tool calls
            and results, so a resumed session sees them and not only the
            prompt and the answer. Default ``False``.

        **Loop**

        :param architecture: The iteration strategy. An ``Architecture``
            instance or a name such as ``"self-refine"``, ``"reflexion"``,
            ``"plan-and-execute"``, ``"rewoo"``, ``"tree-of-thoughts"``.
            Default: ReAct.
        :param max_turns: Upper bound on model turns per run.
        :param timeout: Wall-clock limit for a whole run, in seconds;
            raises ``RunTimeout``. ``None`` (default) means no limit.
        :param skills: Skill folders (paths, ``(path, label)`` tuples) or
            ``Skill`` objects. Their names and descriptions go in the
            system prompt and a ``load_skill`` tool is added.
        :param living_plan: ``True`` adds the ``plan_write`` /
            ``plan_read`` tools (and a stop hook that keeps the agent
            going while steps are in progress). Also accepts a
            ``LivingPlan`` to start from, or a config dict. Default: off.
        :param run_until: Keep re-prompting until a checker model agrees a
            condition holds. The condition as a string, or a dict with
            ``condition`` plus ``checker``, ``decider``,
            ``max_iterations``, ``max_no_progress``, ``max_cost_usd``,
            ``checker_prompt``.
        :param effort: Default reasoning effort for every run
            (validated here; a per-call ``run(effort=)`` overrides it).
        :param strict_effort: Raise when the model cannot honour
            ``effort`` instead of ignoring it.

        **Limits and safety**

        :param budget: Token / cost / wall-clock caps (``StandardBudget``).
            Default: unlimited.
        :param rate_limiter: Per-user request rate limit
            (``TokenBucketRateLimiter``). Default: none.
        :param guardrails: Input / output guards, run in the order given.
        :param permissions: Policy deciding which tool calls are allowed,
            denied, or need approval. Default: allow everything.
        :param approval_handler: Called when the permission policy answers
            "ask". Without one, "ask" is treated as deny.
        :param hooks: A ``HookRegistry`` of pre- / post-tool hooks (or use
            ``@agent.before_tool`` / ``@agent.after_tool`` afterwards).

        **Observability**

        :param telemetry: Spans and metrics. A ``Telemetry`` instance, a
            string (``"console"``, ``"file:./spans.jsonl"``, ``"otel"``)
            or a config dict. Default: none.
        :param audit_log: Record of runs and tool calls. An ``AuditLog``
            instance, a file path, or a dict
            ``{"name": path, "scope_full": bool, "secret": str}``.
            Default: none.

        **Context size**

        :param tool_result_summarizer: Model (instance or name) that
            summarises tool results longer than
            ``Tuning.tool_result_summary_threshold``. Default: results
            are passed through verbatim.
        :param snip_window: Keep only the last N user turns of history
            before each pass. ``0`` (default) keeps everything.
        :param auto_compact_at_tokens: Summarise older history once the
            conversation passes this many tokens. ``"auto"`` uses 80% of
            the model's context window when the model is recognised.
            ``None`` (default) disables it.
        :param prompt_caching: Provider prompt caching. ``True``, or a dict
            ``{"enabled": bool, "ttl": "5m" | "1h", "cache_key": str}``.

        **Rarely needed**

        :param tuning: A :class:`Tuning` with the remaining knobs:
            ``retry_policy``, ``secrets``, ``stop_hooks``,
            ``max_stop_hook_iterations``, ``response_tone``,
            ``auto_consolidate``, ``checkpoint``, tool search, memory
            token budget and the auto-compact / transcript sizes.
        :param _legacy: **Deprecated.** The ``Tuning`` fields passed flat
            (``Agent(retry_policy=...)``, ``Agent(secrets=...)``, ...).
            They still work but emit a ``DeprecationWarning``; pass
            ``tuning=Tuning(...)`` instead. Any other keyword raises
            ``TypeError``.

        Use :meth:`run` (async), :meth:`run_sync` (blocking) or
        :meth:`stream` to run the agent.
        """
        # ``tuning`` carries the rarely-touched knobs (see :class:`Tuning`).
        # Pre-0.11 callers passed these flat; ``_absorb_legacy_tuning`` keeps
        # that working (with a DeprecationWarning) and rejects real typos.
        # We unpack the resolved Tuning into the same local names the body
        # below already uses, so nothing downstream changes.
        tuning = _absorb_legacy_tuning(tuning, _legacy)
        retry_policy = tuning.retry_policy
        tool_result_summary_threshold = tuning.tool_result_summary_threshold
        auto_compact_summariser = tuning.auto_compact_summariser
        auto_compact_keep_recent_turns = tuning.auto_compact_keep_recent_turns
        tool_transcript_max_bytes = tuning.tool_transcript_max_bytes
        max_stop_hook_iterations = tuning.max_stop_hook_iterations
        stop_hooks = tuning.stop_hooks
        secrets = tuning.secrets
        auto_consolidate = tuning.auto_consolidate
        response_tone = tuning.response_tone
        # G1 (tool search) + G7 (memory budget) knobs — stored on
        # self and threaded into Dependencies per run in _loop.
        self._tool_search: bool = tuning.tool_search
        self._tool_search_threshold_tokens: int = (
            tuning.tool_search_threshold_tokens
        )
        self._tool_search_keep: tuple[str, ...] = tuple(tuning.keep_tools)
        self._memory_token_budget: int | None = tuning.memory_token_budget
        self._memory_decay_half_life: float | None = (
            tuning.memory_decay_half_life_days
        )
        # G4 — opt-in per-pass checkpoint writing (see Tuning.checkpoint).
        self._checkpoint_enabled: bool = tuning.checkpoint
        # Tool dispatch knobs (see Tuning.tool_timeout /
        # Tuning.parallel_tool_calls), threaded into Dependencies.
        if tuning.tool_timeout is not None and not tuning.tool_timeout > 0:
            raise ValueError(
                "Tuning.tool_timeout must be > 0 seconds or None, "
                f"not {tuning.tool_timeout!r}"
            )
        self._tool_timeout: float | None = tuning.tool_timeout
        self._parallel_tool_calls: bool = tuning.parallel_tool_calls
        lease = tuning.idempotency_lease_s
        if isinstance(lease, bool) or not isinstance(lease, int | float) or not lease > 0:
            raise ValueError(
                f"Tuning.idempotency_lease_s must be > 0 seconds, not {lease!r}"
            )
        self._idempotency_lease_s: float = float(lease)

        # Skills — packaged on-disk playbooks loaded on demand.
        # Build the registry first so frontmatter validation fires
        # at construction time (not later, when the model first
        # tries to load).
        from ..architecture.tool_host_wrappers import ExtendedToolHost
        from ..skills import SkillRegistry, make_load_skill_tool

        skill_registry = (
            SkillRegistry(skills) if skills else None
        )
        has_skills = skill_registry is not None and len(skill_registry) > 0

        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError(f"name must be a non-empty string or None, not {name!r}")
        # Optional display name: telemetry's ``gen_ai.agent.name``, a
        # Workflow node's name, and Studio's key for grouping this
        # agent's runs and versions.
        self._name: str | None = name
        # What was passed in, apart from the sections added below: the
        # part :meth:`variant` replaces.
        self._own_instructions = instructions
        self._instructions = instructions
        if has_skills:
            # Append the skill catalog to the system prompt — the
            # cheap "metadata" tier of progressive disclosure
            # (~50 tokens per skill, regardless of body size).
            assert skill_registry is not None
            self._instructions = (
                f"{instructions.rstrip()}\n\n"
                f"{skill_registry.catalog_section()}"
            )

        # ``_model`` is the inner, concrete adapter (OpenAIModel,
        # AnthropicModel, etc.) — kept as-is so introspection +
        # tests see the real type. ``_wrapped_model`` is the
        # retry-decorated version that gets handed to
        # :class:`Dependencies` and used by every architecture's
        # model call. We wrap when (a) a caller-supplied policy
        # says to retry, or (b) the default policy is appropriate
        # for this model class — ScriptedModel and EchoModel are
        # tests / dev fakes (no retry needed); real network-backed
        # models (OpenAI, Anthropic, LiteLLM) get the sensible
        # default unless the caller passed ``RetryPolicy.disabled()``.
        # Default to ``EnvSecrets`` so today's behaviour is
        # preserved (API keys come from ``os.environ``); callers
        # who want a vault / dict-backed lookup pass an explicit
        # ``secrets=`` instance.
        if secrets is None:
            from ..security.secrets import EnvSecrets
            secrets = EnvSecrets()
        self._secrets = secrets
        # Dict-form ``model={"name": ..., "effort": ..., "strict_effort":
        # ...}`` is sugar for passing the model spec + agent-level
        # reasoning-effort config in one place. Top-level kwargs win when
        # both are specified — explicit beats config.
        model, effort, strict_effort = _normalize_model_spec(
            model, effort=effort, strict_effort=strict_effort,
        )
        self._model: Model = _resolve_model(model, secrets=self._secrets)
        self._given_retry_policy: RetryPolicy | None = retry_policy
        self._retry_policy: RetryPolicy
        self._wrapped_model: Model
        self._wrap_model()
        # Telemetry is initialised *before* the memory wrapping so
        # the AutoExtractMemory wrapper (below) can take a reference
        # and emit duration / extraction-count metrics. The resolver
        # accepts string ("console", "file:./spans.jsonl", "otel"),
        # dict ({"backend": "file", "path": "..."}), or an already-
        # built Telemetry instance.
        from ..observability.resolver import resolve_telemetry
        self._telemetry: Telemetry = resolve_telemetry(telemetry)
        # Resolve ``memory=`` into a concrete :class:`Memory`.
        # The resolver handles None (default in-memory), strings
        # ("sqlite:./bot.db", "postgres://..."), config dicts
        # ({"backend": ..., ...}), and explicit Memory instances.
        from ..memory.resolver import resolve_memory
        # Track whether the caller explicitly supplied a memory.
        # When False, ``_loop`` checks the ambient workflow memory
        # contextvar (set by ``Workflow(memory=...)``) and uses
        # that as a fallback. Explicit-on-Agent ALWAYS wins so
        # opt-out by passing your own memory= still works.
        self._memory_was_explicit: bool = memory is not None
        self._memory: Memory = resolve_memory(memory)

        # Auto fact extraction. When enabled, the agent loop's
        # ``remember(episode)`` calls go through an
        # :class:`AutoExtractMemory` wrapper that runs a small
        # Consolidator pass after each write, pulling structured
        # (subject, predicate, object) claims out of the
        # conversation into the bi-temporal fact store.
        # ``_wrapped_memory`` is the loop-facing view; ``_memory``
        # stays as the user-supplied inner so introspection +
        # tests see the real backend type. Same dual-attribute
        # pattern as ``_model`` / ``_wrapped_model`` for retries.
        # Extraction is best-effort — failures (model errors,
        # malformed JSON) never break the run.
        #
        # Default is auto-picked: ON for real network adapters
        # (OpenAI / Anthropic / LiteLLM) where extraction is the
        # whole point of "your bot just remembers"; OFF for in-
        # process fakes (ScriptedModel / EchoModel) since those
        # produce canned output that confuses the Consolidator
        # and make tests non-deterministic. Pass ``auto_extract=
        # True/False`` to override.
        # Track whether auto_extract was explicitly chosen by the
        # caller or default-picked from the model class — the
        # AutoExtractMemory wrapper uses this to decide whether to
        # emit a one-time-per-process startup notice (ops visibility
        # for the default-on path).
        auto_extract_was_default = auto_extract is None
        if auto_extract is None:
            auto_extract = _default_auto_extract_for(self._model)
        if auto_extract:
            from ..memory.extraction.auto_extract import AutoExtractMemory
            from ..memory.extraction.consolidator import Consolidator
            consolidator = Consolidator(model=self._model)
            self._wrapped_memory: Memory = AutoExtractMemory(
                self._memory,
                consolidator,
                telemetry=self._telemetry,
                auto_picked=auto_extract_was_default,
            )
        else:
            self._wrapped_memory = self._memory
        # Resolve ``runtime=`` (string / dict / instance) the same way
        # model / memory / telemetry do. Sync resolution only —
        # PostgresRuntime needs an async connect, so users wire it up
        # themselves and pass the instance through.
        from ..runtime.resolver import resolve_runtime
        self._runtime: Runtime = resolve_runtime(runtime)
        self._budget: Budget = budget if budget is not None else NoBudget()
        # Per-tenant QPS limiter (G5). ``None`` (default) disables —
        # the ``fast_rate_limit`` flag on Dependencies keeps the
        # no-limiter hot path zero-overhead. See
        # :mod:`loomflow.governance.rate_limit`.
        self._rate_limiter: RateLimiter | None = rate_limiter
        # Guardrails (G13). ``None`` / empty (default) disables — the
        # ``fast_guardrails`` flag on Dependencies keeps the no-guard
        # hot path zero-overhead. Ordered: guards run in the sequence
        # given, each seeing the previous guard's transform. See
        # :mod:`loomflow.guardrails`.
        self._guardrails: tuple[Guardrail, ...] = tuple(guardrails or ())
        self._permissions: Permissions = (
            permissions if permissions is not None else AllowAll()
        )
        self._hooks = hooks if hooks is not None else HookRegistry()
        self._skills = skill_registry

        host = _coerce_tool_host(tools)
        if has_skills:
            assert skill_registry is not None
            # A skill's bundled tools are registered on the host the
            # user gave us when it can take them (InProcessToolHost,
            # or a sandbox, which adds them under itself), so they run
            # under the same sandbox as every other tool. ``load_skill``
            # changes the tool list, so it runs outside any sandbox,
            # on an extension layer for hosts that aren't in-process.
            skill_host: Any = host if hasattr(host, "register") else None
            if not isinstance(host, InProcessToolHost):
                host = ExtendedToolHost(host, [])
            load_tool = make_load_skill_tool(
                skill_registry, host=skill_host or host
            )
            host.register(load_tool)

        # ----- Shared workspace ----------------------------------------
        # When ``workspace=`` is wired, the framework auto-installs
        # five tools onto the agent (note / read_note / list_notes /
        # search_notes / update_note) and appends a prompt section
        # nudging the model to coordinate with teammates via the
        # shared notebook. Author identity is baked into the tool
        # closures so the agent never has to attribute itself.
        from ..workspace.resolver import resolve_workspace as _resolve_ws
        from ..workspace.tools import (
            make_workspace_tools as _make_ws_tools,
        )
        from ..workspace.tools import (
            workspace_prompt_section as _ws_prompt,
        )
        from ..workspace.types import WorkspaceMembership as _WSMember

        # The ``workspace=`` kwarg accepts three shapes:
        #   * raw :class:`Workspace` instance — share the notebook,
        #     no specific identity (notes attributed to "agent")
        #   * :class:`WorkspaceMembership` (typed) — chained from
        #     ``ws.member("researcher", teammates=[...])`` — name
        #     and teammates bundled in
        #   * ``Mapping`` with ``backend`` / ``author`` / ``teammates``
        #     — declarative dict form, resolved to a Membership
        # The resolver returns either a bare Workspace or a
        # Membership; we unpack identity here so the rest of
        # ``_loop`` sees ``self._workspace`` / ``self._workspace_name``
        # / ``self._workspace_teammates`` as before.
        _resolved = _resolve_ws(workspace)
        _ws_name: str | None = None
        _ws_teammates: list[str] | None = None
        if isinstance(_resolved, _WSMember):
            self._workspace: Any | None = _resolved.workspace
            _ws_name = _resolved.name
            _ws_teammates = (
                list(_resolved.teammates) if _resolved.teammates else None
            )
        else:
            self._workspace = _resolved
        self._workspace_was_explicit: bool = workspace is not None
        self._workspace_name: str | None = _ws_name
        # Names of teammates this agent collaborates with on the
        # shared workspace. The prompt section names them so the
        # model knows who else is contributing. Populated by the
        # ``WorkspaceMembership`` form OR mutated by a Team builder
        # at the moment the agent is wrapped into a team.
        self._workspace_teammates: list[str] | None = _ws_teammates
        if self._workspace is not None:
            author = self._workspace_name or "agent"
            ws_tools = _make_ws_tools(self._workspace, author=author)
            if not isinstance(host, (InProcessToolHost, ExtendedToolHost)):
                # The workspace tools are framework closures over the
                # notebook: they go on an in-process layer beside the
                # host's own tools, never inside a sandbox (a process
                # sandbox can't ship a closure to its child). Mirrors
                # ``load_skill`` above.
                host = ExtendedToolHost(host, [])
            for t in ws_tools:
                host.register(t)  # type: ignore[union-attr]
            # Append the workspace prompt section after instructions
            # (and after the skill catalog if present).
            self._instructions = (
                f"{self._instructions.rstrip()}\n\n"
                f"{_ws_prompt(author=author, teammates=self._workspace_teammates)}"
            )

        # ----- Living plan ----------------------------------------------
        # When ``living_plan=`` is enabled, the framework auto-installs
        # two TodoWrite-style tools (``plan_write`` / ``plan_read``)
        # onto the agent, plus optionally ``recall_past_plans`` when
        # the workspace mirror is on. The tools read per-run state
        # from the ambient :data:`_ambient_living_plan_var` contextvar
        # (set in :meth:`_loop`) so concurrent ``agent.run()`` calls
        # on the same Agent have isolated plans.
        #
        # Default for v0.10.0 is OPT-IN (``None`` → disabled). The
        # roadmap is to flip ``None`` to a smart-default in v0.11 (on
        # for tool-using agents, off otherwise) once the primitive
        # has been dogfooded.
        from ..tools.plan import (
            living_plan_prompt_section as _lp_prompt,
        )
        from ..tools.plan import (
            make_plan_tools as _make_plan_tools,
        )
        from ..tools.plan import (
            make_recall_past_plans_tool as _make_recall_past_plans,
        )
        from ..tools.plan_resolver import resolve_living_plan

        self._living_plan_spec = resolve_living_plan(
            living_plan,
            workspace_present=self._workspace is not None,
        )
        if self._living_plan_spec.enabled:
            plan_author = (
                self._living_plan_spec.author
                or self._workspace_name
                or "agent"
            )
            plan_workspace = (
                self._workspace
                if self._living_plan_spec.mirror_to_workspace
                else None
            )
            plan_tools = _make_plan_tools(
                workspace=plan_workspace,
                task_id=self._living_plan_spec.task_id,
                author=plan_author,
            )
            if self._living_plan_spec.include_recall and plan_workspace is not None:
                plan_tools = [
                    *plan_tools,
                    _make_recall_past_plans(plan_workspace, author=plan_author),
                ]
            if not isinstance(host, (InProcessToolHost, ExtendedToolHost)):
                # In-process layer, as for the workspace tools.
                host = ExtendedToolHost(host, [])
            for t in plan_tools:
                host.register(t)  # type: ignore[union-attr]
            self._instructions = (
                f"{self._instructions.rstrip()}\n\n"
                f"{_lp_prompt(has_workspace_mirror=self._living_plan_spec.mirror_to_workspace)}"
            )
        self._tool_host: ToolHost = host

        # ``self._telemetry`` already initialised above (before the
        # memory-wrap step so AutoExtractMemory can take a reference).
        from ..security.audit import resolve_audit_log
        self._audit_log: AuditLog | None = resolve_audit_log(audit_log)
        self._max_turns = max_turns
        # Wall-clock ceiling for a whole run (setup + every model /
        # tool call + teardown). ``None`` (default) preserves today's
        # unbounded behaviour; a hung tool or model call otherwise
        # hangs the run forever. Enforced via ``anyio.fail_after``
        # around ``_loop`` in both ``run()`` and ``stream()``;
        # expiry raises :class:`~loomflow.RunTimeout`.
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be > 0 seconds or None")
        self._timeout: float | None = timeout
        self._auto_consolidate = auto_consolidate
        # Approval handler resolves :class:`Decision.ask_` outcomes
        # from the permissions layer. Without one, ``ask`` falls
        # back to deny — see ``_resolve_ask_decision`` in
        # ``architecture/react.py``.
        self._approval_handler = approval_handler
        # Default ``output_schema`` for runs that don't supply one.
        # ``Agent(output_schema=Receipt)`` makes "this agent always
        # returns a Receipt" the contract; per-call ``run(...,
        # output_schema=)`` still wins for callers that want to
        # override on a per-prompt basis.
        self._default_output_schema: Any | None = output_schema
        # Agent-default response tone. Per-call ``run(response_tone=)``
        # wins; if neither is set, the workflow ambient (set by
        # ``Workflow(response_tone=)``) is the next fallback;
        # otherwise no tone directive is appended at all.
        self._default_response_tone: str | None = response_tone
        # Default ``effort`` for runs that don't supply one.
        # ``Agent(effort="high")`` makes "this agent always thinks
        # hard" the contract; per-call ``run(..., effort=)`` still
        # wins for callers that want to override per-prompt.
        from ..model._effort import validate_effort

        validate_effort(effort)  # a typo raises here, not silently later
        self._default_effort: str | None = effort
        # ``strict_effort`` is agent-level only — no per-call
        # override. If you want a run to fail when the model can't
        # honour the effort dial, that's a property of how the
        # whole agent is wired up.
        self._strict_effort: bool = strict_effort
        # Prompt caching is also agent-level: caching is a property
        # of how the agent is wired (which model, which TTL,
        # whether to route per-session). The Anthropic adapter
        # reads this to decide whether to inject ``cache_control``
        # markers on the system prompt + tool definitions; the
        # OpenAI adapter reads it for the optional
        # ``prompt_cache_key`` routing hint (OpenAI caching itself
        # is automatic regardless).
        self._prompt_caching: PromptCacheConfig = _resolve_prompt_caching(
            prompt_caching
        )
        self._architecture: Architecture = resolve_architecture(architecture)
        # Role models given as spec strings (``evaluator_model="..."``)
        # authenticate with this agent's secrets, like the main model.
        bind_role_model_secrets(self._architecture, self._secrets)

        # Stop hooks — framework-level Ralph loop. Auto-hooks
        # (today: living_plan in-progress checker) prepend; user-
        # supplied hooks append. First hook to return a non-None
        # StopHookResult in each iteration wins. Bounded by
        # ``max_stop_hook_iterations`` so a flaky hook can't burn
        # the user's budget unbounded.
        auto_hooks: list[StopHook] = []
        if (
            self._living_plan_spec.enabled
            and self._living_plan_spec.auto_stop_hook
        ):
            # Import here to avoid a circular cycle at module
            # load: plan.py imports types that resolve back into
            # the agent package.
            from ..tools.plan import make_plan_stop_hook
            auto_hooks.append(make_plan_stop_hook())
        # ``run_until=`` — the /goal run-until-done loop. Appended to
        # auto_hooks (so it runs AFTER the living_plan hook when both
        # are set: finish the plan first, then the goal check). The
        # checker model is resolved here and forwarded via deps; the
        # hook itself holds no model. Registering before
        # ``self._stop_hooks`` is assembled means ``fast_stop_hooks``
        # (computed later from len(self._stop_hooks)) flips correctly
        # with no new fast-mode flag.
        run_until_spec = _normalize_run_until_spec(run_until)
        self._goal_checker: Model | None = None
        self._goal_decider: Any | None = None
        if run_until_spec is not None:
            checker_spec = run_until_spec.pop("checker", None)
            self._goal_checker = (
                None
                if checker_spec is None
                else _resolve_model(checker_spec, secrets=self._secrets)
            )
            # System One goal check (G-JEV). Resolved here like the
            # checker; the hook reads it off deps. Local import —
            # loomflow.decisions is a Tier-2 package the hot import
            # path shouldn't pay for unless the feature is used.
            decider_spec = run_until_spec.pop("decider", None)
            if decider_spec is not None:
                from ..decisions.base import resolve_decision_model

                self._goal_decider = resolve_decision_model(
                    decider_spec, secrets=self._secrets
                )
            auto_hooks.append(GoalStopHook(**run_until_spec))
        self._stop_hooks: list[StopHook] = [
            *auto_hooks,
            *(stop_hooks or []),
        ]
        if max_stop_hook_iterations < 0:
            raise ValueError(
                "max_stop_hook_iterations must be >= 0 "
                "(0 disables the loop entirely)"
            )
        self._max_stop_hook_iterations: int = max_stop_hook_iterations

        # Tool-result summariser. ``None`` (the default) disables
        # summarisation — tool results ship verbatim, behaviour
        # identical to pre-0.10.14. When a model is wired, the
        # ReAct loop replaces oversized tool results with a model-
        # generated summary before they enter conversation history
        # (see :mod:`loomflow.tools.result_summarizer`). Accepts the
        # same shapes as the main ``model=`` kwarg: a model name
        # string, a dict config, or a :class:`Model` instance.
        self._tool_result_summarizer: Model | None = (
            None
            if tool_result_summarizer is None
            else _resolve_model(
                tool_result_summarizer, secrets=self._secrets
            )
        )
        if tool_result_summary_threshold < 0:
            raise ValueError(
                "tool_result_summary_threshold must be >= 0"
            )
        self._tool_result_summary_threshold: int = (
            tool_result_summary_threshold
        )

        # Snip — bounded conversation window. ``0`` (default)
        # disables; positive integer keeps the last N user-
        # anchored turn groups in ``session.messages`` before
        # each architecture invocation. See
        # :mod:`loomflow.agent.snip` for the slicing semantics.
        # Snipping is pure list-slicing — no API call, no model
        # required. Pairs with tool_result_summarizer (0.10.14)
        # and the future auto-compact (0.10.19) as the three
        # tiers of context-budget defence.
        if snip_window < 0:
            raise ValueError(
                "snip_window must be >= 0 (0 disables snipping)"
            )
        self._snip_window: int = snip_window

        # Tool-transcript persistence — closes the structural gap
        # where Memory stored only (input, output) per episode,
        # losing every tool call + result the worker fired. When
        # enabled, the architecture's session_messages() rehydration
        # splices the saved tool transcript between USER and
        # ASSISTANT so a worker resumed mid-conversation sees its
        # prior reads / edits / bash output, not just "I was asked
        # X, I replied Y". Default OFF for backward-compat:
        # existing users keep current storage cost + behavior;
        # opt-in unlocks the smarter persistence. Per-entry size
        # cap (``tool_transcript_max_bytes``) prevents an accidental
        # large-file read from blowing storage; default 50KB fits
        # typical source files and bash output.
        if tool_transcript_max_bytes < 0:
            raise ValueError(
                "tool_transcript_max_bytes must be >= 0"
            )
        self._persist_tool_transcripts: bool = persist_tool_transcripts
        self._tool_transcript_max_bytes: int = tool_transcript_max_bytes

        # Auto-compact (0.10.19) — third tier of context-budget
        # defence. None (default) → disabled. Pass an int (token
        # threshold) to enable, or the string ``"auto"`` to derive
        # "compact at 80% of the model's context window" from
        # ``context_window_for`` × ``DEFAULT_AUTO_COMPACT_PCT``;
        # the summariser defaults to the main model if not supplied
        # separately. Fires inside the Ralph loop between iterations
        # when ``session.messages`` accumulates past the threshold.
        # See :mod:`loomflow.agent.auto_compact` for the
        # compaction algorithm and trigger semantics.
        self._auto_compact_follows_model: bool = auto_compact_at_tokens == "auto"
        if isinstance(auto_compact_at_tokens, str):
            if auto_compact_at_tokens != "auto":
                raise ValueError(
                    "auto_compact_at_tokens must be an int token "
                    'threshold, the string "auto", or None '
                    f"(got {auto_compact_at_tokens!r})"
                )
            # Explicit ``auto_compact_at_tokens=<int>`` always wins
            # by construction (this branch never sees an int).
            auto_compact_at_tokens = _auto_compact_threshold(self._model)
        if (
            auto_compact_at_tokens is not None
            and auto_compact_at_tokens <= 0
        ):
            raise ValueError(
                "auto_compact_at_tokens must be > 0 or None "
                "(None disables auto-compact entirely)"
            )
        self._auto_compact_at_tokens: int | None = (
            auto_compact_at_tokens
        )
        # Summariser defaults to the main model when not given.
        # That keeps the opt-in API to a single kwarg
        # (``auto_compact_at_tokens=N``) for the common case;
        # users who want a cheaper model (Haiku for an Opus
        # main) pass ``auto_compact_summariser="haiku"``.
        self._given_compact_summariser: bool = auto_compact_summariser is not None
        if auto_compact_summariser is None:
            self._auto_compact_summariser: Model | None = (
                None if auto_compact_at_tokens is None
                else self._model
            )
        else:
            self._auto_compact_summariser = _resolve_model(
                auto_compact_summariser, secrets=self._secrets
            )
        # Compaction goes through a cache so an unchanged history isn't
        # summarised again on every run (``_auto_compact_summariser``
        # stays the model the caller configured).
        from .auto_compact import CachingSummariser

        self._compact_summariser: Model | None = (
            cast("Model", CachingSummariser(self._auto_compact_summariser))
            if self._auto_compact_summariser is not None
            else None
        )
        if auto_compact_keep_recent_turns < 1:
            raise ValueError(
                "auto_compact_keep_recent_turns must be >= 1"
            )
        self._auto_compact_keep_recent_turns: int = (
            auto_compact_keep_recent_turns
        )

        # Persistent-subagent registry. Populated by
        # ``Team.supervisor(persistent_subagents=True)`` (the
        # default in v0.10.10+) with one :class:`_WorkerHandle` per
        # worker the coordinator can delegate to. Plain dict for
        # v1 — concrete-first, extract :class:`WorkerRegistry`
        # Protocol when a second backend (durable-on-disk for
        # /resume, Redis for distributed CLI) materialises.
        #
        # Empty dict for every non-coordinator Agent (no kwarg,
        # no overhead — 64 bytes per Agent instance). Mutable
        # cross-run state by design; durability across
        # ``Agent.run`` calls IS the feature.
        from .worker_registry import _WorkerHandle  # noqa: I001 — local to avoid circ
        self._worker_registry: dict[str, _WorkerHandle] = {}

    def _wrap_model(self) -> None:
        """``_wrapped_model`` for the current ``_model``: with retries
        when the caller's policy, or the default for that kind of model,
        says so."""
        self._retry_policy = (
            self._given_retry_policy
            if self._given_retry_policy is not None
            else _default_retry_policy_for(self._model)
        )
        if self._retry_policy.is_enabled():
            from ..model.retrying import RetryingModel

            self._wrapped_model = RetryingModel(self._model, self._retry_policy)
        else:
            self._wrapped_model = self._model

    def variant(
        self,
        *,
        instructions: str | None = None,
        model: Model | str | dict[str, Any] | None = None,
    ) -> Agent:
        """A copy of this agent with other instructions, another model, or
        both, to compare with it. This agent stays as it is::

            shorter = agent.variant(instructions="Answer in one sentence.")
            cheaper = agent.variant(model="gpt-6-luna")
            before, after = await agent.run(q), await shorter.run(q)

        ``instructions`` replaces the text the agent was built with; the
        sections Loomflow adds to it (skills, workspace, living plan)
        stay. ``model`` takes what ``Agent(model=)`` takes, finds its API
        key where this agent does, and keeps this agent's ``effort``
        unless the dict form names another.

        Everything else is shared, not copied: the tools, memory, budget,
        hooks, permissions, runtime and sub-agents. So a tool or hook
        added to one is added to both, and both remember and spend
        together. Facts are still extracted for memory with this agent's
        model. The copy keeps the ``name``, so Studio records it as
        another version of this agent.

        Raises ``ValueError`` when given nothing to change, and
        :class:`~loomflow.core.errors.ConfigError` for a model that can't
        be used (an unknown name, a missing API key).
        """
        if instructions is None and model is None:
            raise ValueError("variant() needs something to change: instructions=, model= or both")
        if instructions is not None and not isinstance(instructions, str):
            raise TypeError(f"instructions must be a string, not {type(instructions).__name__}")
        import copy

        changed = copy.copy(self)
        if instructions is not None:
            sections = self._added_instructions()
            changed._own_instructions = instructions
            changed._instructions = f"{instructions.rstrip()}{sections}" if sections else instructions
        if model is not None:
            from ..model._effort import validate_effort

            spec, effort, strict_effort = _normalize_model_spec(model, effort=None, strict_effort=False)
            validate_effort(effort)
            changed._model = _resolve_model(spec, secrets=self._secrets)
            changed._wrap_model()
            if effort is not None:
                changed._default_effort = effort
                changed._strict_effort = strict_effort or self._strict_effort
            if self._auto_compact_follows_model:
                changed._auto_compact_at_tokens = _auto_compact_threshold(changed._model)
            if not self._given_compact_summariser:
                from .auto_compact import CachingSummariser

                compacts = changed._auto_compact_at_tokens is not None
                changed._auto_compact_summariser = changed._model if compacts else None
                changed._compact_summariser = (
                    cast("Model", CachingSummariser(changed._model)) if compacts else None
                )
        return changed

    def _added_instructions(self) -> str:
        """The sections Loomflow appended to the instructions, or ``""``."""
        own = self._own_instructions.rstrip()
        if self._instructions == self._own_instructions or not self._instructions.startswith(own):
            return ""
        return self._instructions[len(own):]

    # ---- hook decorators (user-facing sugar) ----------------------------

    def before_tool(self, fn: PreToolHook) -> PreToolHook:
        """Register a pre-tool hook. First denial wins; allow otherwise."""
        return self._hooks.register_pre_tool(fn)

    def after_tool(self, fn: PostToolHook) -> PostToolHook:
        """Register a best-effort post-tool callback."""
        return self._hooks.register_post_tool(fn)

    @property
    def hooks(self) -> HookHost:
        return self._hooks

    def __repr__(self) -> str:
        host_name = type(self._tool_host).__name__
        return (
            f"Agent(model={self._model.name!r}, "
            f"memory={type(self._memory).__name__}, "
            f"runtime={type(self._runtime).__name__}, "
            f"tools={host_name}, "
            f"max_turns={self._max_turns})"
        )

    # ---- public introspection ------------------------------------------

    @property
    def name(self) -> str | None:
        """The agent's ``name=``, or ``None`` when it wasn't given one."""
        return self._name

    @property
    def model(self) -> Model:
        """The configured :class:`Model` adapter."""
        return self._model

    @property
    def memory(self) -> Memory:
        """The configured :class:`Memory` backend."""
        return self._memory

    @property
    def runtime(self) -> Runtime:
        """The configured :class:`Runtime`."""
        return self._runtime

    @property
    def tool_host(self) -> ToolHost:
        """The configured :class:`ToolHost`."""
        return self._tool_host

    @property
    def skills(self) -> Any | None:
        """The :class:`SkillRegistry` of skills registered on this
        agent (or ``None`` if no skills were configured). Useful for
        inspecting / mutating the skill set after construction."""
        return self._skills

    @property
    def budget(self) -> Budget:
        """The configured :class:`Budget`."""
        return self._budget

    @property
    def permissions(self) -> Permissions:
        """The configured :class:`Permissions` policy."""
        return self._permissions

    @property
    def instructions(self) -> str:
        """The system prompt the agent runs with.

        Surfaced as a public property so multi-agent architectures
        (e.g. :class:`~loomflow.architecture.Supervisor`) can read
        each worker's intended role when composing instructions for
        the supervising model.
        """
        return self._instructions

    @property
    def architecture(self) -> Architecture:
        """The configured :class:`Architecture` strategy.

        Default is :class:`~loomflow.architecture.ReAct`. Pass
        ``architecture=`` to ``Agent(...)`` to override.
        """
        return self._architecture

    # ---- graph visualization -------------------------------------------

    async def generate_graph(
        self,
        path: str | Path | None = None,
        *,
        title: str | None = None,
    ) -> str:
        """Render this agent's structure as a Mermaid graph.

        Walks the agent + its architecture + all sub-agents +
        every agent's tools, producing a graph that captures the
        full team, tool attachments, and architecture-specific
        relationships (delegate / handoff / classify / etc.).

        Returns the Mermaid text. If ``path`` is provided, also
        writes to disk — extension determines the format:

        * ``.mmd`` — raw Mermaid source
        * ``.md``  — Markdown with the diagram in a ``mermaid``
          fence (renders on GitHub, IDE markdown previews,
          Jupyter)
        * ``.png`` / ``.svg`` — rendered via ``mermaid.ink``;
          falls back to ``.mmd`` next to the path on network
          failure

        Example::

            mermaid_text = await agent.generate_graph("graph.md")
            print(mermaid_text)

        Pass ``title=`` to override the diagram title (defaults to
        the file's stem, or ``"Agent"`` if no path is given).
        """
        from ..graph import build_graph, write_graph

        if path is None:
            graph = await build_graph(self, title=title or "Agent")
            return graph.to_mermaid()
        return await write_graph(self, path, title=title)

    # ---- public memory shortcuts ---------------------------------------

    async def recall(
        self,
        query: str,
        *,
        kind: str = "episodic",
        limit: int = 5,
        user_id: str | None = None,
    ) -> list[Any]:
        """Convenience wrapper around ``self.memory.recall(query, ...)``.

        Returns episodes matching ``query``, from ``user_id``'s runs
        only (``None``: the runs made without one). For semantic /
        fact-store recall, use ``self.memory.facts.recall_text(...)``
        directly.
        """
        if user_id is None:
            return await self._memory.recall(query, kind=kind, limit=limit)
        return await self._memory.recall(query, kind=kind, limit=limit, user_id=user_id)

    # ---- plugin API ----------------------------------------------------

    def add_tool(self, item: Tool | Callable[..., object]) -> Tool:
        """Register a tool after construction.

        Convenience for plugin-style code that adds tools after the
        ``Agent`` exists. Only works when the underlying tool host is
        an :class:`InProcessToolHost` (the default — and the only host
        that has a writable registry today).

        Returns the constructed :class:`Tool` so callers can introspect
        the auto-derived schema.
        """
        if not isinstance(self._tool_host, InProcessToolHost):
            from ..core.errors import ConfigError

            raise ConfigError(
                f"add_tool requires InProcessToolHost; got "
                f"{type(self._tool_host).__name__}. Pass the tool at "
                "construction time, or wrap it in a custom ToolHost."
            )
        return self._tool_host.register(item)

    def with_tool(
        self, fn: Callable[..., object]
    ) -> Callable[..., object]:
        """Decorator-style equivalent of :meth:`add_tool`.

        Usage::

            @agent.with_tool
            async def search(query: str) -> str:
                '''Search a knowledge base.'''
                return f"results for {query}"

        Returns the original function unchanged (so it can still be
        called normally), and registers it as a tool on the agent's
        underlying :class:`InProcessToolHost`. Same constraint as
        :meth:`add_tool`: the host must be writable.
        """
        self.add_tool(fn)
        return fn

    def remove_tool(self, name: str) -> bool:
        """Unregister a tool by name. Returns ``True`` if a tool was
        removed, ``False`` if no tool with that name was registered.

        Same constraint as :meth:`add_tool`: only works with
        :class:`InProcessToolHost`.
        """
        if not isinstance(self._tool_host, InProcessToolHost):
            from ..core.errors import ConfigError

            raise ConfigError(
                f"remove_tool requires InProcessToolHost; got "
                f"{type(self._tool_host).__name__}."
            )
        return self._tool_host.unregister(name)

    @property
    def tools(self) -> list[Tool]:
        """The :class:`Tool` objects registered in this process, in
        registration order. Synchronous; no ``await`` needed.

        Covers tools passed as ``tools=[...]`` / added with
        :meth:`add_tool`, plus the ones the framework adds (skills,
        workspace, living plan). Tools that live behind a remote or
        sandboxed :class:`ToolHost` (an MCP server, for example) have
        no local ``Tool`` object and are not included — use
        :meth:`tools_list` or ``tool_host.list_tools()`` for those.
        """
        layers: list[dict[str, Tool]] = []
        host: Any = self._tool_host
        while isinstance(host, ExtendedToolHost):
            layers.append(host._extras_by_name)
            host = host._base
        if isinstance(host, InProcessToolHost):
            layers.append(host._tools)
        found: dict[str, Tool] = {}
        # Innermost host first; an outer layer's tool replaces a
        # same-named inner one, as it does when the model calls it.
        for layer in reversed(layers):
            found.update(layer)
        return list(found.values())

    async def tools_list(self) -> list[str]:
        """Return the **names** of all currently-registered tools.

        Async because it asks the :class:`ToolHost`, which may be
        remote (MCP). Works for any host. For the :class:`Tool`
        objects themselves use the synchronous :attr:`tools` property;
        for the full :class:`ToolDef` records use
        ``await self.tool_host.list_tools()``.
        """
        defs = await self._tool_host.list_tools()
        return [d.name for d in defs]

    async def consolidate(self) -> int:
        """Manually trigger memory consolidation.

        Returns the number of new facts the consolidator extracted,
        or ``0`` when the memory backend doesn't expose a fact store.

        Useful when ``auto_consolidate=False`` (the default) and you
        want to batch consolidation at a controlled cadence — e.g.
        once a day, or before shutdown.
        """
        fact_store = getattr(self._memory, "facts", None)
        before = 0
        if fact_store is not None:
            before = len(await fact_store.all_facts())
        await self._memory.consolidate()
        if fact_store is None:
            return 0
        after = len(await fact_store.all_facts())
        return max(0, after - before)

    async def _audit(
        self,
        *,
        session_id: str,
        actor: str,
        action: str,
        payload: dict[str, Any],
        user_id: str | None = None,
    ) -> None:
        if self._audit_log is None:
            return
        # Forward user_id as a top-level field. Older AuditLog impls
        # without the kwarg are told apart by signature (the shared
        # helper), never by catching ``TypeError`` — that appended the
        # entry twice when the error came from inside ``append``.
        await _append_audit(
            self._audit_log,
            session_id,
            actor,
            action,
            payload,
            user_id=user_id,
        )

    def _resolve_run_memory(self) -> Memory:
        """Pick the :class:`Memory` to use for the current run.

        Resolution order:

        1. **Explicit-on-Agent wins.** If the caller passed
           ``memory=`` to :class:`Agent`, that instance is used —
           wrapped with :class:`AutoExtractMemory` when
           ``auto_extract=True``. Workflow-level memory is ignored.
        2. **Ambient workflow memory** (set by
           ``Workflow(memory=...)``) is used as a fallback when the
           Agent had no explicit memory. This makes
           ``wf = Workflow.chain([agent_a, agent_b], memory=mem)``
           propagate ``mem`` to both agents without per-agent wiring.
           Auto-extract wrapping is *not* re-applied here — the
           workflow's memory is taken as-is so the user's choice of
           backend is respected exactly.
        3. **Agent default** (in-memory store) when neither was
           supplied — preserves the standalone-Agent behaviour.

        Called once per ``_loop`` invocation; the resolved memory
        is then used uniformly for the architecture's reads and
        the post-run episode write.
        """
        if self._memory_was_explicit:
            return self._wrapped_memory
        from ..core.context import _ambient_memory_var
        ambient = _ambient_memory_var.get()
        if ambient is not None:
            # Workflow memory wins over the agent's default. We use
            # the raw ambient instance (no auto-extract wrap) so
            # the workflow's choice of backend is taken at face
            # value — consistent with "explicit always wins".
            return cast(Memory, ambient)
        return self._wrapped_memory

    def _build_tool_transcript(
        self, messages: list[Message]
    ) -> list[Message]:
        """Extract the tool-call + tool-result transcript from a
        completed session's message log.

        Filters ``messages`` down to the intermediate work the
        worker did:

        * **DROP** ``Role.SYSTEM`` — instructions, memory recall,
          and the prompt-cache markers are reconstructed at next-
          run rehydration; persisting them duplicates context.
        * **DROP** the first ``Role.USER`` — already captured as
          ``episode.input``.
        * **DROP** the final ``Role.ASSISTANT`` text-only message
          — already captured as ``episode.output``.
        * **KEEP** every ``Role.TOOL`` message (tool results) and
          every ``Role.ASSISTANT`` message carrying ``tool_calls``
          (the tool-call requests). These are the actual work
          the worker performed.

        Per-message ``content`` is capped at
        ``self._tool_transcript_max_bytes`` (UTF-8 bytes) with a
        ``"…[truncated: <N> bytes]"`` marker; tool_calls metadata
        (name, args) is preserved unchanged because it's tiny
        and load-bearing for rehydration. The cap is per-entry,
        not per-transcript — a session with 50 tool calls keeps
        all 50 (each capped), so the worker still sees the full
        sequence of actions on resume.

        Returns ``[]`` when there's nothing worth keeping (a
        no-tool conversation); the caller stores ``None`` instead
        in that case so the sidecar write is skipped.
        """
        # ALLOWLIST, not blocklist: keep exactly what the docstring
        # promises — tool results + tool-call requests. The previous
        # implementation excluded {system, first USER, last ASSISTANT
        # text} and kept the REST, which corrupted episodes on resumed
        # sessions: with rehydrated history in the log, the "first
        # USER" is a PRIOR turn's prompt (not this run's input), so a
        # prior assistant answer + this run's own input leaked into
        # the transcript. session_messages() then spliced that prose
        # between input/output and every downstream consumer saw
        # misaligned turns.
        if not messages:
            return []
        kept: list[Message] = []
        for msg in messages:
            if msg.role is Role.TOOL:
                kept.append(self._cap_message(msg))
            elif msg.role is Role.ASSISTANT and msg.tool_calls:
                kept.append(self._cap_message(msg))
        return kept

    def _cap_message(self, msg: Message) -> Message:
        """Return a copy of ``msg`` with ``content`` truncated to
        ``self._tool_transcript_max_bytes`` (UTF-8 bytes). Below the
        cap or for messages with empty content, returns ``msg``
        unchanged."""
        if not msg.content:
            return msg
        cap = self._tool_transcript_max_bytes
        if cap == 0:
            # 0 = unbounded
            return msg
        encoded = msg.content.encode("utf-8", errors="replace")
        if len(encoded) <= cap:
            return msg
        # Truncate on a UTF-8 boundary by decoding with errors='ignore'.
        truncated_text = encoded[:cap].decode(
            "utf-8", errors="ignore"
        )
        marker = f"\n…[truncated: {len(encoded) - cap} bytes]"
        return msg.model_copy(
            update={"content": truncated_text + marker}
        )

    async def _validate_output_with_retry(
        self,
        *,
        session: AgentSession,
        schema: Any,
        retries: int,
        deps: Dependencies,
        emit: Emit | None = None,
        guard_output: Callable[[], Awaitable[bool]] | None = None,
    ) -> BaseModel | None:
        """Validate ``session.output`` against ``schema``; on failure,
        give the model up to ``retries`` follow-up turns to fix it.

        ``schema`` may be a single ``BaseModel`` subclass or a tagged
        union (``A | B`` / ``Union[A, B]``). For unions the output
        validates as the member it fills best (most fields set), not
        the first that accepts it — letting an agent return one of
        several shapes per call (e.g. a ``Receipt`` on success or a
        structured ``Error`` on failure).

        Retry turns are single-shot model calls (no tools, no full
        ReAct loop) because the architecture has already terminated
        — the model just needs to re-emit the JSON. Each retry
        appends the validation error as a USER message so the model
        sees what went wrong, regenerates, and we update
        ``session.output`` + ``cumulative_usage`` accordingly.

        A retry is a model call like any other: it passes the same
        gate (rate limiter + budget) first, its usage is charged to
        the budget, and it carries the run's ``output_schema`` /
        prompt-caching config. A blocked budget ends the retries, and
        a run that already stopped at a limit (``max_turns``, budget)
        gets none.

        ``guard_output`` runs the output guardrails on
        ``session.output`` (returning True when one blocked it): every
        retry's text passes them before anything else sees it. Returns
        ``None`` when a guard blocked a retry.

        Raises :class:`OutputValidationError` when the retry budget
        is exhausted (or the budget ran out before the output
        validated).
        """
        if emit is None:
            emit = _noop_emit
        types = _extract_schema_types(schema)
        if not types:
            raise OutputValidationError(
                "output_schema must be a Pydantic BaseModel subclass or a "
                "Union of BaseModel subclasses.",
                raw=session.output,
                schema=schema,
                cause=None,
            )

        last_error: ValidationError | None = None
        retries_made = 0
        budget_stop: str | None = None
        limit_stop: str | None = None
        if session.interrupted and (session.interruption_reason or "").startswith(
            ("max_turns", "budget")
        ):
            limit_stop = session.interruption_reason
        for attempt in range(retries + 1):
            text = _strip_json_fences(session.output)
            parsed, last_error = _try_validate_union(text, types)
            if parsed is not None:
                # Stash the cleaned text so the persisted episode
                # has parseable JSON, not the fenced version.
                session.output = text
                return parsed
            if attempt >= retries or limit_stop is not None:
                break

            # Re-prompt: tell the model what was wrong and ask
            # for a clean JSON re-emission.
            assert last_error is not None
            error_summary = _summarise_validation_error(last_error)
            schema_json = json.dumps(
                _union_json_schema(types), separators=(",", ":")
            )
            retry_prompt = (
                "Your previous response failed schema validation:\n"
                f"{error_summary}\n\n"
                "Return a corrected response — ONLY a single valid "
                "JSON object that matches this schema, with no "
                "prose, no markdown fences, no explanation:\n"
                f"{schema_json}"
            )
            # Same gate as every other model call: rate limiter, then
            # budget. A budget that is already spent ends the retries
            # here — without it a run capped at N tokens could spend
            # N x (retries + 1).
            blocked, gate_events = await budget_gate(deps, session)
            for gate_event in gate_events:
                await emit(gate_event)
            if blocked:
                budget_stop = session.interruption_reason or "budget"
                break

            session.messages.append(
                Message(role=Role.USER, content=retry_prompt)
            )

            # Single-shot model call through the shared helper: uses
            # ``complete`` when available (falls back to ``stream``),
            # journals the step on a durable runtime, and forwards
            # ``output_schema`` + prompt caching like the main loop.
            model = _FinishReasonTap(deps.model)
            new_text, usage = await text_only_model_call(
                deps,
                f"output_validation_retry_{session.turns + 1}",
                session.messages,
                model,
                output_schema=deps.output_schema,
            )
            session.output = new_text
            session.finish_reason = model.finish_reason
            # Budget + cumulative usage + turn count, in one place.
            await consume_usage(deps, session, usage)
            retries_made += 1
            blocked = guard_output is not None and await guard_output()
            session.messages.append(
                Message(role=Role.ASSISTANT, content=session.output)
            )
            if blocked:
                return None

        assert last_error is not None  # we only break above on a failure
        type_names = " | ".join(t.__name__ for t in types)
        if limit_stop is not None:
            raise OutputValidationError(
                f"Model output did not validate against {type_names}: the "
                f"run stopped early ({limit_stop}), so it wasn't retried.",
                raw=session.output,
                schema=schema,
                cause=last_error,
            ) from last_error
        if budget_stop is not None:
            raise OutputValidationError(
                f"Model output did not validate against {type_names}, "
                f"and the budget ran out ({budget_stop}) after "
                f"{retries_made} of {retries} retry attempt(s).",
                raw=session.output,
                schema=schema,
                cause=last_error,
            ) from last_error
        raise OutputValidationError(
            f"Model output did not validate against {type_names} "
            f"after {retries} retry attempt(s).",
            raw=session.output,
            schema=schema,
            cause=last_error,
        ) from last_error

    # ---- factory: from dict / TOML config ------------------------------

    @classmethod
    def from_dict(
        cls,
        cfg: dict[str, Any],
        *,
        model: Model | str | dict[str, Any] | None = None,
        memory: Memory | str | Mapping[str, Any] | None = None,
        runtime: Runtime | str | Mapping[str, Any] | None = None,
        telemetry: Telemetry | str | Mapping[str, Any] | None = None,
        audit_log: AuditLog | str | Path | dict[str, Any] | None = None,
        permissions: Permissions | str | Mapping[str, Any] | None = None,
        tools: list[Tool | Callable[..., object]] | ToolHost | None = None,
        secrets: Any | None = None,
        hooks: HookRegistry | None = None,
        retry_policy: RetryPolicy | None = None,
        approval_handler: Any | None = None,
    ) -> Agent:
        """Construct an ``Agent`` from a parsed config dict.

        Same shape as :meth:`from_config` but skips the file read.
        Useful when the config comes from somewhere other than a TOML
        file — environment variables, a Pydantic settings model, a
        ``yaml.safe_load`` result, an HTTP API, etc.

        Each backend kwarg overrides the corresponding ``cfg`` entry
        when both are supplied. Callables (tools, hooks, approval
        handlers, secrets stores) and pre-built instances are passed
        through kwargs because TOML / JSON / YAML can't express them.

        Recognised keys (all optional except ``instructions`` and
        ``model``):

        * ``instructions: str`` — required
        * ``model: str | dict`` — required (or pass ``model=`` kwarg).
          Dict form: ``{"name": "...", "effort": "...",
          "strict_effort": bool}``.
        * ``memory: str | dict`` — string spec ("sqlite:./bot.db",
          "postgres://...") or a ``{"backend": ..., ...}`` dict.
        * ``runtime: str | dict`` — "inproc" / "sqlite:./j.db" or
          ``{"backend": "sqlite", "path": "..."}``.
        * ``telemetry: str | dict`` — "none" / "console" / "memory" /
          "file:./spans.jsonl" / "otel" or matching dict form.
        * ``audit_log: str | dict`` — file path or
          ``{"name": "file", "path": "...", "scope_full": bool,
          "secret": "..."}``.
        * ``permissions: str | dict`` — "allow_all" / "strict" /
          "accept_edits" / "bypass" or
          ``{"backend": "standard", "mode": ..., "allowed_tools":
          [...], "denied_tools": [...]}``.
        * ``architecture: str`` — "react" / "reflexion" / etc.
        * ``effort: str``, ``strict_effort: bool``,
          ``response_tone: str``.
        * ``max_turns: int``, ``auto_consolidate: bool``,
          ``auto_extract: bool``.
        * ``budget: dict`` with any of ``max_tokens``,
          ``max_input_tokens``, ``max_output_tokens``, ``max_cost_usd``,
          ``max_wall_clock_minutes``, ``soft_warning_at``.
        * ``skills: list`` — strings (directory paths) or dicts
          ({"path": "...", "label": "..."}).
        * ``mcp: list[dict]`` — each entry has ``name`` + ``transport``
          ("stdio" with ``command`` / ``args`` / ``env`` OR "http"
          with ``url`` / ``headers``). Wrapped in an
          :class:`~loomflow.mcp.MCPRegistry` and threaded into
          ``tools=`` (unless a tool host is also supplied via the
          kwarg, in which case ``mcp`` is rejected).
        """
        from datetime import timedelta

        from ..core.errors import ConfigError
        from ..governance.budget import BudgetConfig, StandardBudget
        from ..mcp import MCPRegistry, MCPServerSpec
        from ..skills import SkillSource

        _reject_unknown_keys(cfg, _CONFIG_KEYS, "Agent.from_dict")
        instructions = cfg.get("instructions")
        if not isinstance(instructions, str):
            raise ConfigError(
                "Agent.from_dict: missing or non-string 'instructions' field"
            )

        # ----- model (kwarg overrides cfg) ----------------------------
        model_spec = model if model is not None else cfg.get("model")
        if model_spec is None:
            raise ConfigError(
                "Agent.from_dict: missing 'model' field. Add e.g. "
                "model = 'claude-opus-4-7' (or pass model= explicitly)."
            )

        # ----- scalar agent-level toggles -----------------------------
        max_turns = cfg.get("max_turns", DEFAULT_MAX_TURNS)
        timeout = cfg.get("timeout")
        auto_consolidate = bool(cfg.get("auto_consolidate", False))
        architecture = cfg.get("architecture")
        effort = cfg.get("effort")
        strict_effort = bool(cfg.get("strict_effort", False))
        response_tone = cfg.get("response_tone")
        auto_extract = cfg.get("auto_extract")

        # ----- backend kwargs (kwarg wins, otherwise cfg) -------------
        memory_arg = memory if memory is not None else cfg.get("memory")
        runtime_arg = runtime if runtime is not None else cfg.get("runtime")
        telemetry_arg = (
            telemetry if telemetry is not None else cfg.get("telemetry")
        )
        audit_log_arg = (
            audit_log if audit_log is not None else cfg.get("audit_log")
        )
        permissions_arg = (
            permissions if permissions is not None else cfg.get("permissions")
        )
        # Run the permissions string/dict through the resolver here so
        # the Agent constructor (which expects ``Permissions | None``)
        # gets a concrete instance.
        from ..security.permissions_resolver import resolve_permissions
        permissions_obj = (
            resolve_permissions(permissions_arg)
            if permissions_arg is not None
            else None
        )

        # ----- budget (scalar dict) -----------------------------------
        budget: Budget | None = None
        if "budget" in cfg:
            b = cfg["budget"]
            if not isinstance(b, Mapping):
                raise ConfigError("Agent.from_dict: 'budget' must be a table / dict.")
            _reject_unknown_keys(b, _BUDGET_CONFIG_KEYS, "Agent.from_dict: budget")
            wall_clock = None
            if "max_wall_clock_minutes" in b:
                wall_clock = timedelta(minutes=float(b["max_wall_clock_minutes"]))
            budget = StandardBudget(
                BudgetConfig(
                    max_tokens=b.get("max_tokens"),
                    max_input_tokens=b.get("max_input_tokens"),
                    max_output_tokens=b.get("max_output_tokens"),
                    max_cost_usd=b.get("max_cost_usd"),
                    max_wall_clock=wall_clock,
                    soft_warning_at=float(b.get("soft_warning_at", 0.8)),
                )
            )

        # ----- skills (list of paths / dicts) -------------------------
        skill_specs: list[Any] = []
        for raw in cfg.get("skills", []) or []:
            if isinstance(raw, str):
                skill_specs.append(raw)
            elif isinstance(raw, Mapping):
                path = raw.get("path")
                if not isinstance(path, str):
                    raise ConfigError(
                        "Agent.from_dict: skills[*] dicts must include a "
                        "string 'path'."
                    )
                label = raw.get("label")
                # Path strings → SkillSource via coerce so the Path
                # gets ``expanduser``'d and validated against the
                # filesystem the same way the bare-string form is.
                if label is None:
                    skill_specs.append(SkillSource.coerce(path))
                else:
                    skill_specs.append(SkillSource.coerce((path, label)))
            else:
                raise ConfigError(
                    "Agent.from_dict: skills entries must be strings or "
                    f"dicts; got {type(raw).__name__}."
                )

        # ----- mcp (list of server dicts → MCPRegistry) ---------------
        mcp_entries = cfg.get("mcp") or []
        if mcp_entries:
            if tools is not None:
                raise ConfigError(
                    "Agent.from_dict: cannot mix 'mcp' config with a "
                    "tools= kwarg. Either drop one or build a combined "
                    "ToolHost yourself (e.g. ExtendedToolHost over both)."
                )
            specs: list[MCPServerSpec] = []
            for entry in mcp_entries:
                if not isinstance(entry, Mapping):
                    raise ConfigError(
                        "Agent.from_dict: mcp[*] entries must be dicts."
                    )
                specs.append(_mcp_spec_from_dict(entry))
            tools = MCPRegistry(list(specs))  # type: ignore[assignment]

        # ``living_plan`` accepts the same bool / str / dict / instance
        # forms as the constructor kwarg. The resolver inside
        # ``Agent.__init__`` does the validation.
        living_plan_arg: Any = cfg.get("living_plan")
        # ``run_until`` — str condition or dict; validated in __init__.
        run_until_arg: Any = cfg.get("run_until")

        return cls(
            instructions,
            model=model_spec,
            memory=memory_arg,
            runtime=runtime_arg,
            telemetry=telemetry_arg,
            audit_log=audit_log_arg,
            permissions=permissions_obj,
            tools=tools,
            budget=budget,
            architecture=architecture,
            effort=effort,
            strict_effort=strict_effort,
            max_turns=int(max_turns),
            timeout=float(timeout) if timeout is not None else None,
            auto_extract=auto_extract,
            skills=skill_specs or None,
            hooks=hooks,
            approval_handler=approval_handler,
            living_plan=living_plan_arg,
            run_until=run_until_arg,
            prompt_caching=cfg.get("prompt_caching"),
            snip_window=int(cfg.get("snip_window", 0)),
            name=cfg.get("name"),
            # Rarely-touched knobs go through Tuning (see loomflow.Tuning).
            tuning=Tuning(
                response_tone=response_tone,
                auto_consolidate=auto_consolidate,
                secrets=secrets,
                retry_policy=retry_policy,
            ),
        )

    @classmethod
    def from_config(
        cls,
        path: str | Path,
        *,
        model: Model | str | dict[str, Any] | None = None,
        memory: Memory | str | Mapping[str, Any] | None = None,
        runtime: Runtime | str | Mapping[str, Any] | None = None,
        telemetry: Telemetry | str | Mapping[str, Any] | None = None,
        audit_log: AuditLog | str | Path | dict[str, Any] | None = None,
        permissions: Permissions | str | Mapping[str, Any] | None = None,
        tools: list[Tool | Callable[..., object]] | ToolHost | None = None,
        secrets: Any | None = None,
        hooks: HookRegistry | None = None,
        retry_policy: RetryPolicy | None = None,
        approval_handler: Any | None = None,
    ) -> Agent:
        """Construct an ``Agent`` from a TOML config file.

        Designed for ops/devops users who want declarative agent
        config separate from code. The TOML covers every backend the
        framework can build sync — model, memory, runtime, telemetry,
        audit log, permissions, budget, architecture, effort, skills,
        and MCP servers. Things TOML can't naturally express (real
        callables, custom hook objects, secret stores, retry policies)
        come in through kwargs that override matching cfg entries.

        Example ``agent.toml`` covering most options::

            instructions = "You are a research assistant."
            model = "claude-opus-4-7"
            max_turns = 100
            architecture = "react"
            auto_consolidate = true
            effort = "medium"

            [memory]
            backend = "sqlite"
            path = "./memory.db"

            [runtime]
            backend = "sqlite"
            path = "./journal.db"

            [telemetry]
            backend = "file"
            path = "./spans.jsonl"

            [audit_log]
            name = "file"
            path = "./audit.jsonl"
            scope_full = true

            [permissions]
            backend = "standard"
            mode = "default"
            denied_tools = ["bash"]

            [budget]
            max_tokens = 200_000
            max_cost_usd = 5.0
            max_wall_clock_minutes = 10

            [[skills]]
            path = "./skills/research"

            [[mcp]]
            name = "git"
            transport = "stdio"
            command = "uvx"
            args = ["mcp-server-git", "--repo", "."]

        Then::

            agent = Agent.from_config("agent.toml")
        """
        from ..core.errors import ConfigError

        try:
            import tomllib  # py3.11+
        except ImportError as exc:  # pragma: no cover — should never hit on 3.11+
            raise ConfigError(
                "tomllib is required (Python 3.11+)."
            ) from exc

        with Path(path).open("rb") as fh:
            cfg = tomllib.load(fh)

        try:
            return cls.from_dict(
                cfg,
                model=model,
                memory=memory,
                runtime=runtime,
                telemetry=telemetry,
                audit_log=audit_log,
                permissions=permissions,
                tools=tools,
                secrets=secrets,
                hooks=hooks,
                retry_policy=retry_policy,
                approval_handler=approval_handler,
            )
        except ConfigError as exc:
            # Re-raise with the file path in the message so users know
            # which TOML produced the error.
            raise ConfigError(f"{path}: {exc}") from None

    # ---- public API ------------------------------------------------------

    async def run(
        self,
        prompt: str,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        context: RunContext | None = None,
        extra_tools: list[Tool] | None = None,
        emit: Emit | None = None,
        output_schema: type[BaseModel] | Any | None = None,
        output_validation_retries: int = 1,
        response_tone: str | None = None,
        effort: str | None = None,
        idempotency_key: str | None = None,
    ) -> RunResult:
        """Run the agent to completion and return its :class:`RunResult`.

        ``user_id`` is the namespace partition for memory recall and
        persistence — episodes and facts stored with one ``user_id``
        are never visible to a query scoped to a different ``user_id``.
        ``None`` is the "anonymous / single-tenant" bucket. See
        :class:`~loomflow.RunContext` for the partitioning
        contract.

        Pass ``session_id`` to resume a journaled run — when paired with
        a durable runtime (e.g. :class:`SqliteRuntime`), already-completed
        steps replay from the journal instead of re-executing. Without a
        durable runtime, ``session_id`` just labels the run.

        ``metadata`` is a free-form bag for application context the
        framework does not interpret (locale, request id, feature
        flags). Tools and hooks read it via
        ``get_run_context().metadata``.

        ``context`` accepts a fully-formed :class:`RunContext` instead
        of the individual kwargs — useful when passing context through
        multi-agent boundaries that received their parent's context as
        a single object. When both ``context`` and the individual
        kwargs are provided, the kwargs override the corresponding
        fields on ``context``.

        ``extra_tools`` injects additional :class:`Tool`\\ s for this
        run only — the agent's configured ``ToolHost`` is wrapped so
        the model sees the extras alongside whatever tools were
        registered at construction. Used by multi-agent architectures
        that need to inject coordination tools (e.g. Swarm's
        ``handoff(target, message)``) into a peer agent's loop without
        permanently mutating that agent's static configuration.

        ``emit`` is an awaitable callback invoked once per
        :class:`Event` produced during the run (model chunks, tool
        calls, tool results, architecture progress, errors, ...).
        Default ``None`` drops events on the floor (regular ``run``
        semantics — return only the final ``RunResult``). Multi-agent
        architectures pass an emit that forwards a sub-Agent's events
        into the parent's stream, so calls like ``await
        worker.run(prompt, emit=parent_send)`` surface the worker's
        token-by-token streaming to the outermost ``agent.stream(...)``
        consumer.

        ``output_schema`` requests a structured, validated final
        answer. Pass any Pydantic ``BaseModel`` subclass and the
        framework will (1) append a JSON-schema directive to the
        system prompt instructing the model to emit a final answer
        that matches, (2) parse the final assistant text against the
        schema, and (3) populate :attr:`RunResult.parsed` with the
        validated instance. ``RunResult.output`` keeps the raw text
        so you can log or display it. Up to
        ``output_validation_retries`` extra turns are spent
        recovering from a parse failure (the model is given the
        validation error as feedback and asked to try again); if it
        still fails after the retry budget, the run raises
        :class:`~loomflow.OutputValidationError`. Set retries to
        0 to fail fast.

        ``idempotency_key`` makes the call safe to repeat: one run per
        key (per ``user_id``). A later call with the same key returns
        the first run's result (``result.replayed`` is True) without
        running again; a call while that run is still going raises
        :class:`~loomflow.RunInProgress`; the same key with another
        prompt or ``session_id`` raises
        :class:`~loomflow.IdempotencyKeyMismatch`. If the run fails,
        or its process dies, the next call with the key continues it
        under the same session, so on ``SqliteRuntime`` /
        ``PostgresRuntime`` the steps that finished are not repeated.
        Use a key that names the job, e.g.
        ``f"invoice-reminders-{date.today()}"``. Keys are shared
        between processes only through a durable runtime: the default
        ``InProcRuntime`` keeps them in this process's memory.
        """
        schema = output_schema if output_schema is not None else self._default_output_schema
        run_user_id = user_id if user_id is not None else (
            context.user_id if context is not None else None
        )
        # The session the run actually used (resolved as ``_loop``
        # would), for a pause to save.
        used_session: list[str] = []

        async def _run(run_session_id: str | None) -> RunResult:
            resolved = run_session_id if run_session_id is not None else (
                context.session_id if context is not None else None
            )
            if resolved is None:
                resolved = new_id("sess")
            used_session.append(resolved)
            return await self._loop_guarded(
                prompt,
                emit=emit if emit is not None else _noop_emit,
                user_id=user_id,
                session_id=resolved,
                metadata=metadata,
                context=context,
                extra_tools=extra_tools,
                # Per-call schema wins; fall back to the agent's default
                # so ``Agent(output_schema=Receipt)`` doesn't need to be
                # repeated on every ``run()``.
                output_schema=schema,
                output_validation_retries=output_validation_retries,
                response_tone=response_tone,
                effort=effort if effort is not None else self._default_effort,
            )

        async def _go() -> RunResult:
            if idempotency_key is None:
                return await _run(session_id)

            from ._idempotency import check_key, run_once

            check_key(idempotency_key)
            if not isinstance(prompt, str):
                raise TypeError(f"prompt must be a string, not {type(prompt).__name__}")
            return await run_once(
                runtime=self._runtime,
                key=idempotency_key,
                prompt=prompt,
                user_id=run_user_id,
                session_id=session_id if session_id is not None else (
                    context.session_id if context is not None else None
                ),
                output_schema=schema,
                lease_s=self._idempotency_lease_s,
                run=_run_keyed,
            )

        async def _run_keyed(run_session_id: str) -> RunResult:
            with request_key(idempotency_key):
                return await _run(run_session_id)

        return await self._run_or_pause(
            _go,
            prompt=prompt,
            user_id=run_user_id,
            used_session=used_session,
            explicit_session_id=session_id,
            idempotency_key=idempotency_key,
        )

    async def _run_or_pause(
        self,
        go: Callable[[], Awaitable[RunResult]],
        *,
        prompt: str,
        user_id: str | None,
        used_session: list[str],
        explicit_session_id: str | None,
        idempotency_key: str | None = None,
        restore: Checkpoint | None = None,
    ) -> RunResult:
        """``go()``, or the paused result when one of its tool calls
        waits for a person. ``used_session`` ends with the session the
        run used, once it has one."""
        from ._approvals import AnswerBook, as_pause, book_var, resume_answers_var

        if book_var.get() is not None:
            # A run inside another agent's run (a sub-agent, an agent
            # used as a tool): a pause travels up to the outer run.
            return await go()
        book = AnswerBook(answers=list(resume_answers_var.get() or []))
        book_token = book_var.set(book)
        started = datetime.now(UTC)
        try:
            return await go()
        except BaseException as exc:
            pause = as_pause(exc)
            if pause is None or not used_session:
                raise
            # A tool call is waiting for a person. The run raised its
            # way out, so its journal stays open for the resume to
            # replay (an idempotency key was released the same way).
            return await self._paused_result(
                pause.requests,
                book=book,
                prompt=prompt,
                user_id=user_id,
                session_id=used_session[-1],
                explicit_session_id=explicit_session_id,
                idempotency_key=idempotency_key,
                started=started,
                restore=restore,
            )
        finally:
            book_var.reset(book_token)

    async def _paused_result(
        self,
        requests: list[ApprovalRequest],
        *,
        book: Any,
        prompt: str,
        user_id: str | None,
        session_id: str,
        explicit_session_id: str | None,
        idempotency_key: str | None,
        started: datetime,
        restore: Checkpoint | None = None,
    ) -> RunResult:
        """Save a paused run for :meth:`resume` and report it."""
        from ._approvals import save_pause

        with anyio.CancelScope(shield=True):
            await save_pause(
                self._runtime,
                user_id=user_id,
                session_id=session_id,
                prompt=prompt,
                explicit_session_id=explicit_session_id,
                idempotency_key=idempotency_key,
                requests=requests,
                answers=book.answers,
                restore=restore,
            )
        return RunResult(
            session_id=session_id,
            output="",
            turns=0,
            started_at=started,
            finished_at=datetime.now(UTC),
            paused=True,
            requests=requests,
        )

    async def _resume_paused(
        self,
        prompt: str | None,
        *,
        session_id: str,
        user_id: str | None,
        answer: Any,
        kwargs: dict[str, Any],
    ) -> RunResult | None:
        """:meth:`resume` for a paused run; ``None`` when the session
        has none (and no ``answer`` was given)."""
        from ._approvals import (
            answers_of,
            clear_pause,
            load_pause,
            match_answers,
            requests_of,
            restore_of,
            resume_answers_var,
        )

        record = await load_pause(self._runtime, user_id=user_id, session_id=session_id)
        if record is None:
            if answer is not _NO_ANSWER:
                raise AgentPauseError(
                    f"session {session_id!r} has no paused run waiting for an answer "
                    "(it finished, or a later run on the session replaced it)"
                )
            return None
        requests = requests_of(record)
        if answer is _NO_ANSWER:
            now = datetime.now(UTC)
            return RunResult(
                session_id=session_id, output="", turns=0, started_at=now,
                finished_at=now, paused=True, requests=requests,
            )
        if prompt is not None:
            raise AgentPauseError(
                "a paused run continues with its own prompt: resume it with "
                "answer= only, or start a new run with Agent.run"
            )
        given = match_answers(answer, requests)
        answers = answers_of(record) + [
            ({"kind": "tool_approval", "tool": r.tool, "args": dict(r.args)}, given[r.id])
            for r in requests
            if r.id in given
        ]
        key = record.get("idempotency_key")
        restore = restore_of(record)
        token = resume_answers_var.set(answers)
        try:
            if restore is not None:
                result = await self._run_restored(
                    record["prompt"], restore, user_id=user_id, session_id=session_id, **kwargs
                )
            else:
                with resuming_last_run("paused"):
                    result = await self.run(
                        record["prompt"],
                        user_id=user_id,
                        # With a key, the same session argument as the
                        # first call: the key's claim knows the session
                        # it ran under.
                        session_id=record.get("explicit_session_id") if key else session_id,
                        idempotency_key=key,
                        **kwargs,
                    )
        finally:
            resume_answers_var.reset(token)
        if not result.paused:
            await clear_pause(self._runtime, user_id=user_id, session_id=session_id)
        return result

    async def _run_restored(
        self,
        prompt: str,
        restore: Checkpoint,
        *,
        user_id: str | None,
        session_id: str,
        emit: Emit | None = None,
        output_schema: type[BaseModel] | Any | None = None,
        effort: str | None = None,
        **kwargs: Any,
    ) -> RunResult:
        """A run that continues from the checkpoint ``restore``."""

        async def _go() -> RunResult:
            # Steps the interrupted run finished after the checkpoint
            # replay; a finished run's never do.
            with resuming_last_run("unfinished"):
                return await self._loop_guarded(
                    prompt,
                    emit=emit if emit is not None else _noop_emit,
                    user_id=user_id,
                    session_id=session_id,
                    output_schema=(
                        output_schema
                        if output_schema is not None
                        else self._default_output_schema
                    ),
                    effort=effort if effort is not None else self._default_effort,
                    restore=restore,
                    **kwargs,
                )

        return await self._run_or_pause(
            _go,
            prompt=prompt,
            user_id=user_id,
            used_session=[session_id],
            explicit_session_id=session_id,
            restore=restore,
        )

    def run_sync(
        self,
        prompt: str,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        context: RunContext | None = None,
        extra_tools: list[Tool] | None = None,
        emit: Emit | None = None,
        output_schema: type[BaseModel] | Any | None = None,
        output_validation_retries: int = 1,
        response_tone: str | None = None,
        effort: str | None = None,
        idempotency_key: str | None = None,
    ) -> RunResult:
        """Blocking version of :meth:`run` for scripts and REPLs: no
        ``async`` / ``await`` / ``asyncio.run`` needed. Same arguments,
        same :class:`RunResult`::

            result = agent.run_sync("What's the weather in Tokyo?")
            print(result.output)

        Each call starts its own event loop and closes it when the run
        finishes, after waiting (up to 30 seconds) for the fact
        extraction it started (``auto_extract``), which would otherwise
        be lost with the loop. Inside code that is already async (an ``async def``,
        a Jupyter cell, a web handler) it raises ``RuntimeError`` —
        use ``await agent.run(...)`` there. Prefer :meth:`run` as well
        when the agent holds a connection-pooled backend (Postgres,
        Redis, MCP), which belongs to one event loop.
        """
        import asyncio

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "Agent.run_sync() cannot be called from inside a running "
                "event loop (an async function, a Jupyter notebook, an "
                "async web handler). Use `await agent.run(...)` there instead."
            )

        async def _run() -> RunResult:
            try:
                result = await self.run(
                    prompt,
                    user_id=user_id,
                    session_id=session_id,
                    metadata=metadata,
                    context=context,
                    extra_tools=extra_tools,
                    emit=emit,
                    output_schema=output_schema,
                    output_validation_retries=output_validation_retries,
                    response_tone=response_tone,
                    effort=effort,
                    idempotency_key=idempotency_key,
                )
            except Exception:  # not a cancellation (Ctrl-C): that stops now
                await _finish_extractions()
                raise
            await _finish_extractions()
            return result

        return anyio.run(_run)

    async def resume(
        self,
        prompt: str | None = None,
        *,
        session_id: str,
        from_checkpoint: str = "latest",
        user_id: str | None = None,
        answer: Any = _NO_ANSWER,
        **kwargs: Any,
    ) -> RunResult:
        """Resume an interrupted run from a durable checkpoint (G4), or
        a paused run with the person's ``answer``.

        **A paused run** (``result.paused``, see
        :func:`~loomflow.workflow.pause_for_approval`) continues with
        ``answer``: ``True`` / ``False``, an action name (``"allow"``,
        ``"deny"``, ``"remember_allow"``, ``"remember_deny"``), a dict
        ``{"action": "edit", "edited_args": {...}, "reason": "..."}``,
        or, with several open requests, ``{request.id: answer, ...}``
        (all of them or some; the rest stay open). The run starts
        again from its top with its own prompt, so don't pass one; on a
        durable runtime its journal replays the steps done before the
        pause. It may pause again, for another call. Without an
        ``answer`` a paused run is just reported again, and nothing
        runs. An ``answer`` for a session with nothing waiting raises
        :class:`~loomflow.AgentPauseError`.

        When the configured runtime supports checkpoints (the built-in
        ``InProcRuntime`` / ``JournaledRuntime`` + Sqlite/Postgres
        subclasses all do) AND a checkpoint exists for ``session_id``,
        the run continues from the snapshot: ``session.messages``,
        ``turns`` and ``cumulative_usage`` are restored verbatim, the
        memory-rehydration seeding is skipped (the restored messages
        ARE the state — per the architecture re-invocation contract,
        seeding only happens when ``session.messages`` is empty), and
        ``prompt`` is appended as a fresh USER turn. Prior turns are
        never re-billed — the budget only sees model calls made after
        the restore point.

        ``prompt=None`` injects an internal continuation nudge
        (``"Continue the interrupted task."``) so the model picks up
        where the checkpoint left off without new user input.

        ``from_checkpoint`` selects the snapshot: ``"latest"`` (the
        default) continues the session in place; an explicit
        checkpoint id that is NOT the latest **forks** — a new
        session_id is derived (``new_id("sess")``), the checkpoint's
        messages are copied in, and the run proceeds under the fork id
        (the returned :class:`RunResult`'s ``session_id`` reflects the
        fork; the original session's checkpoints are untouched).
        Passing the id of the latest checkpoint continues in place,
        same as ``"latest"``.

        **Without a checkpoint** (no ``Tuning(checkpoint=True)``, or a
        runtime that can't keep them) a durable runtime runs the
        session's last prompt again, and the steps it finished replay
        instead of running again. A ``prompt`` that differs from the
        last one also continues the last run if that was interrupted;
        after a finished run it is a new request on the session. With
        neither a checkpoint nor a recorded run (nothing ran, another
        ``user_id``, a journal written by loomflow 0.27.0 or earlier)
        a call without a ``prompt`` raises
        :class:`~loomflow.runtime.NothingToResumeError`: there is no
        task to continue.

        ``**kwargs`` passes through to :meth:`run` / the internal loop
        with full parity — ``metadata``, ``context``, ``extra_tools``,
        ``emit``, ``output_schema``, ``output_validation_retries``,
        ``response_tone``, ``effort``.

        Note: checkpoints must have been written by an agent
        constructed with ``tuning=Tuning(checkpoint=True)``; with
        ``InProcRuntime`` they are process-local (lost on exit).
        """
        context: RunContext | None = kwargs.get("context")
        if user_id is None and context is not None:
            user_id = context.user_id
        paused = await self._resume_paused(
            prompt, session_id=session_id, user_id=user_id, answer=answer, kwargs=kwargs
        )
        if paused is not None:
            return paused

        cp: Checkpoint | None = None
        run_session_id = session_id
        # Checkpoints are stored per (session, user): one user can't
        # resume from another's transcript by reusing a session id.
        scope = journal_scope(session_id, user_id)
        get_latest = getattr(self._runtime, "get_latest_checkpoint", None)
        get_by_id = getattr(self._runtime, "get_checkpoint", None)
        if get_latest is not None and get_by_id is not None:
            try:
                if from_checkpoint == "latest":
                    cp = await get_latest(scope)
                else:
                    cp = await get_by_id(scope, from_checkpoint)
                    if cp is not None:
                        latest = await get_latest(scope)
                        if (
                            latest is None
                            or latest.checkpoint_id != cp.checkpoint_id
                        ):
                            # Time-travel resume from an older
                            # checkpoint: fork under a fresh id so the
                            # original session's history stays intact.
                            run_session_id = new_id("sess")
            except Exception as exc:  # noqa: BLE001 — lookup failures
                # degrade to the legacy path rather than killing the
                # resume outright.
                _LOG.warning(
                    "checkpoint lookup failed for session %s "
                    "(falling back to legacy resume): %s",
                    session_id,
                    exc,
                )
                cp = None
                run_session_id = session_id

        if cp is None:
            # Journal replay + memory rehydration.
            last = await last_prompt(self._runtime, scope)
            if prompt is None and last is None:
                raise NothingToResumeError(
                    f"nothing to resume for session {session_id!r}"
                    + (f" and user {user_id!r}" if user_id is not None else "")
                    + ": no checkpoint and no recorded run. Check session_id and "
                    "user_id, or pass a prompt to start a run. To resume later runs, "
                    "use SqliteRuntime or PostgresRuntime (and Tuning(checkpoint=True) "
                    "to continue from the last turn)."
                )
            same = prompt is None or prompt == last
            with resuming_last_run("last" if same else "unfinished"):
                return await self.run(
                    prompt if prompt is not None else str(last),
                    user_id=user_id,
                    session_id=session_id,
                    **kwargs,
                )

        if prompt is None:
            # A resume that was interrupted itself left its nudge in
            # the checkpoint; one is enough.
            messages = list(cp.messages)
            while (
                messages
                and messages[-1].role == Role.USER
                and messages[-1].content == _RESUME_CONTINUATION_PROMPT
            ):
                messages.pop()
            cp = cp.model_copy(update={"messages": messages})
        return await self._run_restored(
            prompt if prompt is not None else _RESUME_CONTINUATION_PROMPT,
            cp,
            user_id=user_id,
            session_id=run_session_id,
            **kwargs,
        )

    async def aclose(self, *, timeout: float = 30.0) -> int:  # noqa: ASYNC109
        """Wait for background work the agent started to finish: fact
        extraction from earlier runs (``auto_extract``), which runs
        after ``run()`` returns, and Studio's queued writes when
        recording. ``timeout`` is how long to wait, in seconds.
        Returns how many extraction tasks were still running then
        (``0`` = all done).

        Call it before reading facts a run just produced, and at
        shutdown so pending extractions aren't lost. It doesn't close
        the memory backend you passed in, and the agent stays usable.
        """
        from ..memory.extraction.auto_extract import AutoExtractMemory
        from ..studio import _state as studio_state

        remaining = 0
        if isinstance(self._wrapped_memory, AutoExtractMemory):
            remaining = await self._wrapped_memory.aclose(timeout=timeout)
        # Studio writes in the background too: wait for what's queued.
        for recorder in studio_state.all_recorders():
            await anyio.to_thread.run_sync(recorder.flush, timeout)
        return remaining

    async def list_checkpoints(
        self, session_id: str, limit: int = 50, *, user_id: str | None = None
    ) -> list[CheckpointMeta]:
        """Newest-first checkpoint metadata for a session (G4).

        Convenience delegate to the runtime's duck-typed
        ``list_checkpoints`` extension. Returns ``[]`` when the
        runtime has no checkpoint support. Pass the ``user_id`` the
        run used: checkpoints are stored per (session, user).
        """
        lister = getattr(self._runtime, "list_checkpoints", None)
        if lister is None:
            return []
        result: list[CheckpointMeta] = await lister(
            journal_scope(session_id, user_id), limit=limit
        )
        return result

    async def signal(
        self, session_id: str, name: str, payload: Any = None
    ) -> None:
        """Deliver a named signal to a (possibly parked) run (G8).

        Convenience delegate to ``runtime.signal(...)`` so callers
        don't reach into runtime internals — the counterpart of an
        approval handler (or architecture) parked on
        ``runtime.wait_for_signal(session_id, name)`` /
        :func:`loomflow.architecture.helpers.wait_for_user_signal`.
        No-op with a warning when the runtime doesn't implement the
        signal channel.
        """
        sender = getattr(self._runtime, "signal", None)
        if sender is None:
            _LOG.warning(
                "runtime %r does not support signals; "
                "signal(%s, %r) dropped",
                getattr(
                    self._runtime, "name", type(self._runtime).__name__
                ),
                session_id,
                name,
            )
            return
        await sender(session_id, name, payload)

    async def stream(
        self,
        prompt: str,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        context: RunContext | None = None,
        extra_tools: list[Tool] | None = None,
        output_schema: type[BaseModel] | Any | None = None,
        output_validation_retries: int = 1,
        response_tone: str | None = None,
        effort: str | None = None,
    ) -> AsyncIterator[Event]:
        """Stream :class:`Event`\\ s as the loop produces them.

        The loop runs as a background task; events are pushed through a
        bounded memory stream so a slow consumer applies backpressure.
        Breaking out of the iteration cancels the producer cleanly.
        ``session_id`` works the same as :meth:`run`'s — pass an
        existing one to resume against a durable runtime's journal.
        ``extra_tools`` works the same as :meth:`run`'s.
        """
        # Same fallback as ``run``: per-call schema wins; agent's
        # default is used otherwise.
        effective_schema = (
            output_schema
            if output_schema is not None
            else self._default_output_schema
        )
        effective_effort = (
            effort if effort is not None else self._default_effort
        )

        # Resolve the session id HERE (same precedence as ``_loop``:
        # explicit kwarg > context.session_id > fresh id) so a setup
        # failure inside ``_produce`` can emit an ERROR event that is
        # attributable to this run instead of carrying an empty
        # session_id. ``_loop`` reuses the id we pass, so events from
        # the happy path and the error path agree.
        resolved_session_id = (
            session_id
            if session_id is not None
            else (context.session_id if context is not None else None)
        )
        if resolved_session_id is None:
            resolved_session_id = new_id("sess")

        async def _produce(send: Callable[[Event], Awaitable[None]]) -> None:
            from ._approvals import AnswerBook, as_pause, book_var

            # As in ``run``: the outermost run owns a pause.
            book = AnswerBook() if book_var.get() is None else None
            book_token = book_var.set(book) if book is not None else None
            started = datetime.now(UTC)
            try:
                await self._loop_guarded(
                    prompt,
                    emit=send,
                    user_id=user_id,
                    session_id=resolved_session_id,
                    metadata=metadata,
                    context=context,
                    extra_tools=extra_tools,
                    output_schema=effective_schema,
                    output_validation_retries=output_validation_retries,
                    response_tone=response_tone,
                    effort=effective_effort,
                )
            except Exception as exc:  # noqa: BLE001 — surface as ERROR + re-raise
                with anyio.CancelScope(shield=True):
                    await send(Event.error(resolved_session_id, exc))
                raise
            except BaseException as exc:
                pause = as_pause(exc) if book is not None else None
                if pause is None:
                    raise
                result = await self._paused_result(
                    pause.requests,
                    book=book,
                    prompt=prompt,
                    user_id=user_id if user_id is not None else (
                        context.user_id if context is not None else None
                    ),
                    session_id=resolved_session_id,
                    explicit_session_id=resolved_session_id,
                    idempotency_key=None,
                    started=started,
                )
                await send(Event(
                    kind=EventKind.PAUSED,
                    session_id=resolved_session_id,
                    payload={"requests": [r.model_dump() for r in result.requests]},
                ))
            finally:
                if book_token is not None:
                    book_var.reset(book_token)

        # No task group is held open across ``yield`` (see
        # core/streaming.py), so a consumer may simply ``break``.
        events = stream_from(_produce, buffer_size=DEFAULT_STREAM_BUFFER)
        try:
            async for event in events:
                yield event
        finally:
            await events.aclose()

    async def _maybe_compact(self, session: AgentSession, emit: Emit) -> None:
        """Auto-compact ``session.messages`` between architecture passes
        (see :meth:`_compact`); emits the resulting event."""
        event = await self._compact(session)
        if event is not None:
            await emit(event)

    async def _compact(self, session: AgentSession) -> Event | None:
        """Compact ``session.messages`` when past the token threshold
        and return the ``auto_compacted`` (or ``auto_compact.failed``)
        event; ``None`` when nothing happened.

        ReAct calls this before every model call
        (``Dependencies.compact_context``). Pure no-op when not opted
        in (``auto_compact_at_tokens=None``). Tokens are only counted
        once the transcript's character count could exceed the
        threshold (a token is at least one character), so short
        conversations make no counting call. Failures are graceful —
        the compactor NEVER kills a turn — but are surfaced as an
        ``auto_compact.failed`` event so a silently-disabled
        compaction is observable.

        The summariser's own tokens / cost are counted: added to
        ``session.cumulative_usage`` (so ``RunResult`` shows them) and
        charged to the agent's budget.
        """
        if (
            self._auto_compact_at_tokens is None
            or self._auto_compact_summariser is None
        ):
            return None
        chars = sum(len(m.content or "") + 16 for m in session.messages)
        chars += sum(
            len(str(c.args)) + len(c.tool) for m in session.messages for c in (m.tool_calls or ())
        )
        if chars <= self._auto_compact_at_tokens:
            return None
        from ..model.count_tokens import count_tokens
        from .auto_compact import maybe_auto_compact
        try:
            current = await count_tokens(self._model, session.messages)
        except Exception as exc:  # noqa: BLE001 — never kill a turn
            return Event.architecture_event(
                session.id,
                "auto_compact.failed",
                stage="count_tokens",
                error=f"{type(exc).__name__}: {exc}",
            )
        if current <= self._auto_compact_at_tokens:
            return None
        summariser_usage: list[Usage] = []
        new_msgs, summary = await maybe_auto_compact(
            session.messages,
            summariser=self._compact_summariser or self._auto_compact_summariser,
            at_tokens=self._auto_compact_at_tokens,
            current_token_count=current,
            keep_recent_turns=self._auto_compact_keep_recent_turns,
            on_usage=summariser_usage.append,
        )
        for spent in summariser_usage:
            charge_guard(spent)
            session.cumulative_usage = add_usage(
                session.cumulative_usage, spent
            )
            if not isinstance(self._budget, NoBudget):
                await charge_budget(
                    self._budget, spent, user_id=get_run_context().user_id
                )
        if new_msgs is None:
            return None
        dropped = len(session.messages) - len(new_msgs)
        messages_before = len(session.messages)
        session.messages = new_msgs
        return Event.architecture_event(
            session.id,
            "auto_compacted",
            tokens_before=current,
            messages_before=messages_before,
            messages_after=len(session.messages),
            messages_dropped=dropped,
            summary_chars=len(summary),
        )

    async def _maybe_checkpoint(self, session: AgentSession) -> None:
        """Persist a transcript snapshot after an architecture pass (G4).

        No-op unless opted in via ``Tuning(checkpoint=True)`` AND the
        runtime implements the duck-typed ``put_checkpoint`` extension.
        A failed write is logged as a warning and never kills the run —
        checkpointing is a durability optimisation, not a correctness
        requirement.
        """
        if not self._checkpoint_enabled:
            return
        put = getattr(self._runtime, "put_checkpoint", None)
        if put is None:
            return
        try:
            await put(
                Checkpoint(
                    # Stored per (session, user); see ``resume``.
                    session_id=journal_scope(
                        session.id, get_run_context().user_id
                    ),
                    turn=session.turns,
                    messages=list(session.messages),
                    cumulative_usage=session.cumulative_usage,
                    cursor=None,
                )
            )
        except Exception as exc:  # noqa: BLE001 — never kill the run
            _LOG.warning(
                "checkpoint write failed for session %s at turn %d "
                "(run continues): %s",
                session.id,
                session.turns,
                exc,
            )

    # ---- the loop --------------------------------------------------------

    async def _loop_guarded(self, prompt: str, **kwargs: Any) -> RunResult:
        """Apply the agent-level wall-clock ``timeout`` around :meth:`_loop`.

        ``timeout=None`` (the default) is a zero-overhead passthrough.
        On expiry the whole run — pending model calls, parallel tool
        dispatch, sub-agents — is cancelled via the deadline's cancel
        scope and :class:`~loomflow.RunTimeout` is raised.
        """
        from ..model._effort import validate_effort

        validate_effort(kwargs.get("effort"))
        retries = kwargs.get("output_validation_retries", 1)
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ValueError(
                f"output_validation_retries must be a non-negative int, not {retries!r}"
            )
        user_id = kwargs.get("user_id")
        if user_id is not None and not isinstance(user_id, str):
            # It partitions memory, journals and workers: a dict here
            # could reach a backend filter as an operator.
            raise TypeError(f"user_id must be a string or None, not {type(user_id).__name__}")
        if not isinstance(prompt, str):
            raise TypeError(
                f"prompt must be a string, not {type(prompt).__name__}: {prompt!r:.80}. "
                "Pass the user's message as text, e.g. agent.run('hello')."
            )
        _check_output_schema(kwargs.get("output_schema"))
        # Studio: the first run in a call chain starts a trace when
        # recording is on (a no-op otherwise); nested runs join it.
        async with _studio.agent_run():
            if self._timeout is None:
                return await self._loop(prompt, **kwargs)
            # ``move_on_after`` + ``cancelled_caught`` rather than
            # ``fail_after`` + ``except TimeoutError``: only THIS
            # deadline expiring is a RunTimeout. A ``TimeoutError``
            # raised inside the run (a socket read, a model adapter)
            # propagates as itself instead of being relabelled.
            with anyio.move_on_after(self._timeout) as deadline, stops_while_asking(deadline):
                return await self._loop(prompt, **kwargs)
            if deadline.cancelled_caught:
                raise RunTimeout(self._timeout)
            raise AssertionError("unreachable: _loop returns or raises")

    async def _loop(
        self,
        prompt: str,
        *,
        emit: Emit,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        context: RunContext | None = None,
        extra_tools: list[Tool] | None = None,
        output_schema: type[BaseModel] | Any | None = None,
        output_validation_retries: int = 1,
        response_tone: str | None = None,
        effort: str | None = None,
        restore: Checkpoint | None = None,
    ) -> RunResult:
        """Setup → delegate iteration to the architecture → teardown.

        The architecture (default :class:`ReAct`) drives the iteration
        and yields events as it goes. Setup wraps the run in a runtime
        session + telemetry trace so every ``runtime.step`` recorded
        from inside the architecture lands on the same journal entry,
        and installs a :class:`~loomflow.RunContext` in a
        contextvar so tools / hooks / sub-agents see ``user_id``,
        ``session_id``, ``run_id``, and ``metadata`` without having
        to thread them through every signature. Teardown persists
        the episode (tagged with ``user_id`` for namespace
        partitioning), builds the :class:`RunResult`, emits final
        metrics, and triggers ``auto_consolidate``.
        """
        started_at = datetime.now(UTC)
        run_id = new_id("run")
        loop_started = anyio.current_time()

        # Resolve scope from kwargs + optional ``context``: kwargs
        # win when explicitly supplied; otherwise fall back to
        # ``context``'s value; otherwise the framework default
        # (auto-generated session_id; None for everything else).
        # ``run_id`` is always framework-assigned — caller-supplied
        # values on ``context.run_id`` are overridden because each
        # ``Agent.run`` invocation is its own run.
        ctx_user_id = (
            user_id if user_id is not None
            else (context.user_id if context is not None else None)
        )
        ctx_session_id = (
            session_id if session_id is not None
            else (context.session_id if context is not None else None)
        )
        if ctx_session_id is None:
            ctx_session_id = new_id("sess")
        # ``session_id`` is the public-facing id used for
        # journal/audit/telemetry; mirror it back so the rest of
        # ``_loop`` (which references it directly) stays consistent.
        session_id = ctx_session_id
        ctx_metadata: Mapping[str, Any] = (
            metadata if metadata is not None
            else (context.metadata if context is not None else {})
        )
        run_ctx = RunContext(
            user_id=ctx_user_id,
            session_id=ctx_session_id,
            run_id=run_id,
            metadata=ctx_metadata,
        )

        # Fast-mode flags — auto-detect "no-op default" implementations
        # so hot-path call sites can skip the integration layer
        # entirely. The moment a user wires up a real audit log /
        # telemetry exporter / permission policy / etc., the
        # corresponding flag flips False and the integration becomes
        # active. See ``Dependencies`` for the field-level docstrings
        # and the README "Fast path by default" section for the user-
        # facing story.
        fast_audit = self._audit_log is None
        # The agent's telemetry, with Studio's sink added when this
        # run is being recorded.
        telemetry = _studio.compose(self._telemetry)
        fast_telemetry = isinstance(telemetry, NoTelemetry)
        fast_permissions = isinstance(self._permissions, AllowAll)
        fast_hooks = (
            len(self._hooks.pre_tool_hooks) == 0
            and len(self._hooks.post_tool_hooks) == 0
        )
        fast_runtime = isinstance(self._runtime, InProcRuntime)
        fast_budget = isinstance(self._budget, NoBudget)
        # No rate limiter wired (the default) → budget_gate skips the
        # ``acquire`` call site entirely; wiring
        # ``Agent(rate_limiter=...)`` flips this False and every
        # model step pays the per-tenant QPS gate.
        fast_rate_limit = self._rate_limiter is None
        # No registered stop hooks → skip the Ralph-loop wrapper
        # entirely so the no-op default keeps the LangChain-class
        # latency promise. Hooks are mostly used for living_plan
        # auto-registration and bespoke consumer-side checks.
        fast_stop_hooks = len(self._stop_hooks) == 0
        # ``fast_tool_summary`` mirrors the same pattern: True when
        # no summariser model is wired (the default), so the ReAct
        # tool-dispatch loop can short-circuit the summarisation
        # call site and ship tool results verbatim with no extra
        # allocation. Flips False only when the user passed
        # ``tool_result_summarizer=`` at Agent construction.
        fast_tool_summary = self._tool_result_summarizer is None
        # ``fast_snip`` mirrors the same pattern. Snip is the
        # cheap context-budget defence; when disabled (window=0,
        # the default) the architecture skips the snip pass
        # entirely.
        fast_snip = self._snip_window <= 0
        # G13 — no guardrails wired (the default) → every guard call
        # site (input / output here, tool_result in
        # ``run_single_tool``) is skipped entirely.
        fast_guardrails = len(self._guardrails) == 0
        # Whether anyone reads the events as they happen, decided before
        # ``emit`` is wrapped below (a wrapper is never "nobody").
        caller_streams = emit is not _noop_emit
        # Studio records the events the caller receives: tapped inside
        # the output-guard wrapper below, so redactions are recorded.
        emit = _studio.tap(emit)
        # Streamed text reaches the caller before the output stage
        # runs: with output-stage guards wired, it goes through them
        # first (see :class:`~loomflow.guardrails.streaming.GuardedStream`).
        if not fast_guardrails and any(
            "output" in g.stages for g in self._guardrails
        ):
            emit = GuardedStream(self._guardrails, emit, context=run_ctx)

        run_trace: contextlib.AbstractAsyncContextManager[Any] = (
            _NULL_CTX
            if fast_telemetry
            else telemetry.trace(
                "loom.run",
                session_id=session_id,
                max_turns=self._max_turns,
                model=self._model.name,
                architecture=self._architecture.name,
                **{
                    "gen_ai.operation.name": "invoke_agent",
                    "gen_ai.conversation.id": session_id,
                    "gen_ai.request.model": self._model.name,
                    "gen_ai.agent.name": self._name,
                },
            )
        )

        # When this Agent owns a workspace, also install it as the
        # ambient for the duration of the run. Nested Agents (sub-
        # agents spawned by a Supervisor / Swarm / Blackboard / Team
        # builder) that didn't get their own ``workspace=`` at
        # construction will pick it up via ``_ambient_workspace_var``
        # in their own ``_loop``, so one Team workspace cascades
        # automatically through every worker. We reset the token in
        # a ``finally`` below so the contextvar doesn't leak past
        # this run.
        from ..core.context import (
            _ambient_citations_var,
            _ambient_living_plan_var,
            _ambient_workspace_var,
        )

        ws_token: Any = (
            _ambient_workspace_var.set(self._workspace)
            if self._workspace is not None
            else None
        )

        # Install a fresh per-run citation set when a workspace is
        # wired. ``Workspace.read_note`` / ``read_version`` log
        # slugs into this set; ``Workspace.attribute_outcome`` (called
        # by user code after the run) drains it to update per-note
        # relevance metadata. Without an active set (no workspace),
        # the helpers no-op.
        citation_token: Any = (
            _ambient_citations_var.set(set())
            if self._workspace is not None
            else None
        )

        # Install a fresh per-run living-plan state for the duration
        # of this run when enabled. The tools registered at __init__
        # read this state via the contextvar at call time, so
        # concurrent runs of the same Agent see isolated plans.
        # Pre-seed from the construction-time spec when supplied
        # (``Agent(living_plan=LivingPlan(...))``).
        plan_token: Any = None
        if self._living_plan_spec.enabled:
            from ..tools.plan import LivingPlan, _LivingPlanState
            seed = self._living_plan_spec.seed_plan
            plan_state = _LivingPlanState(
                plan=seed if seed is not None else LivingPlan(),
            )
            plan_token = _ambient_living_plan_var.set(plan_state)

        # Reset the ambient contextvars set above on EVERY exit path —
        # success, exception (OutputValidationError, BudgetExceeded,
        # ...), or cancellation (RunTimeout via ``fail_after``). A
        # success-path-only reset would leak this agent's workspace /
        # citation / plan state into the caller's task whenever the
        # run fails. Entered FIRST in the ``async with`` tuple below
        # so its teardown runs even when a later context manager
        # fails to enter.
        # When this run is a sub-agent (a parent installed a sink —
        # see ``partial_usage_sink_var``) and it does NOT finish
        # normally, hand the parent what it spent: without a
        # ``completed`` event that spend would otherwise vanish from
        # the parent's usage / cost. Our own sub-agents get their own
        # sinks, so clear the var for the duration of this run.
        report_partial_usage = partial_usage_sink_var.get()
        sink_token = partial_usage_sink_var.set(None)
        run_state: dict[str, Any] = {"finished": False}

        @contextlib.asynccontextmanager
        async def _ambient_reset_guard() -> AsyncIterator[None]:
            try:
                yield
            finally:
                partial_usage_sink_var.reset(sink_token)
                live_session: AgentSession | None = run_state.get("session")
                if (
                    report_partial_usage is not None
                    and not run_state["finished"]
                    and live_session is not None
                ):
                    # Synchronous: we may be unwinding a cancellation.
                    report_partial_usage(
                        _usage_since(
                            live_session.cumulative_usage,
                            run_state.get("usage_base", Usage()),
                        )
                    )
                # Reverse of the set order above.
                if plan_token is not None:
                    _ambient_living_plan_var.reset(plan_token)
                if citation_token is not None:
                    _ambient_citations_var.reset(citation_token)
                if ws_token is not None:
                    _ambient_workspace_var.reset(ws_token)

        async with (
            _ambient_reset_guard(),
            # The run context first: the runtime scopes the session's
            # journal by the run's user.
            set_run_context(run_ctx),
            agent_session(self._runtime, session_id, prompt),
            run_trace,
            _NULL_CTX if fast_budget else run_clock(self._budget, user_id=run_ctx.user_id),
        ):
            if not fast_audit:
                # ``FullTranscriptAuditLog`` opts into verbatim
                # prompt capture; default audit truncates to 500
                # chars to avoid logging customer PII by accident.
                from ..security.audit import wants_full_transcripts
                full_audit = wants_full_transcripts(self._audit_log)
                await self._audit(
                    session_id=session_id,
                    user_id=run_ctx.user_id,
                    actor="user",
                    action="run_started",
                    payload={
                        "prompt": prompt if full_audit else prompt[:500],
                        "model": self._model.name,
                        "max_turns": self._max_turns,
                        "architecture": self._architecture.name,
                    },
                )
            # Studio: who is running, in which version (no-op unless
            # this run is recorded).
            await _studio.agent_started(self, run_ctx, prompt)
            await emit(Event.started(session_id, prompt))

            # G13 — input-stage guardrails: run BEFORE the prompt
            # seeds the run. A block returns an interrupted
            # RunResult with a refusal text WITHOUT calling the
            # model (no episode is persisted either — a refused
            # prompt is not a conversation turn); an annotate
            # replaces the prompt with the guard's transform.
            if not fast_guardrails:
                inbound = await apply_guardrails(
                    self._guardrails,
                    prompt,
                    stage="input",
                    context=run_ctx,
                )
                await _emit_guardrail_triggers(
                    emit, session_id, inbound.triggered
                )
                if inbound.blocked:
                    refusal = (
                        f"Blocked by {inbound.guard}: "
                        f"{inbound.reason or 'no reason given'}"
                    )
                    blocked_result = RunResult(
                        session_id=session_id,
                        output=refusal,
                        turns=0,
                        started_at=started_at,
                        finished_at=datetime.now(UTC),
                        interrupted=True,
                        interruption_reason=(
                            f"guardrail:{inbound.guard}"
                        ),
                        run_id=run_id,
                    )
                    if not fast_audit:
                        await self._audit(
                            session_id=session_id,
                            user_id=run_ctx.user_id,
                            actor="system",
                            action="guardrail_blocked",
                            payload={
                                "stage": "input",
                                "guard": inbound.guard,
                                "reason": inbound.reason,
                            },
                        )
                    await emit(
                        Event.completed(
                            session_id,
                            blocked_result.model_dump(mode="json"),
                        )
                    )
                    return blocked_result
                prompt = inbound.text

            # Append the JSON-schema directive when a structured
            # output is requested AND the model adapter doesn't have
            # a provider-native structured-output API. Adapters
            # flagged ``supports_native_structured_output = True``
            # (OpenAI, Anthropic, LiteLLM-passthrough) translate the
            # schema into a decode-time constraint, so duplicating
            # the schema as text in the system prompt is just dead
            # tokens. Saves ~2k input tokens per structured-output
            # call. Validation-retry still injects the schema into
            # the retry message if the model ever produces invalid
            # JSON, so reliability is preserved.
            #
            # We check ``self._model`` (the raw adapter) rather than
            # ``_wrapped_model`` (which adds retry decoration) — the
            # flag is an adapter-level capability, not a wrapper one.
            # Native structured output constrains one object schema;
            # a union (``A | B``) has no native form, so the model is
            # told the shapes in the prompt instead.
            native_structured = (
                output_schema is not None
                and len(_extract_schema_types(output_schema)) == 1
                and getattr(
                    self._model,
                    "supports_native_structured_output",
                    False,
                )
            )
            effective_instructions = (
                _augment_instructions_for_schema(
                    self._instructions, output_schema
                )
                if output_schema is not None and not native_structured
                else self._instructions
            )

            # Resolve the effective response tone for THIS run:
            # per-call wins, then agent default, then workflow
            # ambient (set by ``Workflow(response_tone=...)``), then
            # None. When None, ``append_tone_directive`` is a no-op.
            from ..core.context import _ambient_response_tone_var
            from ..core.tone import append_tone_directive

            effective_tone = (
                response_tone
                if response_tone is not None
                else (
                    self._default_response_tone
                    if self._default_response_tone is not None
                    else _ambient_response_tone_var.get()
                )
            )
            effective_instructions = append_tone_directive(
                effective_instructions, effective_tone
            )

            session = AgentSession(
                id=session_id,
                instructions=effective_instructions,
            )
            if restore is not None:
                # G4 — resume from a checkpoint: the snapshot IS the
                # state. Restoring a non-empty ``messages`` list makes
                # the architecture skip its seed pass (system prompt +
                # memory rehydration are already in the transcript) and
                # append the new prompt as a fresh USER turn, per the
                # re-invocation contract in ``Architecture.run``.
                # ``turns`` and ``cumulative_usage`` carry forward so
                # RunResult totals span the whole logical session while
                # the budget only sees post-restore model calls.
                session.messages = list(restore.messages)
                session.turns = restore.turn
                session.cumulative_usage = restore.cumulative_usage
                # ``max_turns`` is an allowance per call: the restored
                # turns don't count against this resume. (A run that
                # stopped on ``max_turns_exceeded`` would otherwise
                # resume straight into the same stop.)
                session.turns_at_start = restore.turn
                run_state["usage_base"] = restore.cumulative_usage
                _studio.agent_restored(restore.cumulative_usage)
            run_state["session"] = session
            # Per-run tool injection: if extra_tools provided, wrap
            # the agent's host so the model sees them alongside the
            # statically-configured tools. The wrap is local to this
            # run; the agent's _tool_host is unchanged.
            per_run_extras: list[Tool] = list(extra_tools or [])

            # Ambient workspace inheritance: when this Agent didn't
            # get its own ``workspace=`` at construction but a parent
            # ``Workflow(workspace=...)`` is active, materialise the
            # five notebook tools for THIS run only. The agent's
            # ``_tool_host`` stays unchanged; the workspace prompt
            # nudges happen via ``_default_instructions_with_ambient``
            # below.
            ambient_ws_tools: list[Tool] = []
            ambient_ws_section: str = ""
            if not self._workspace_was_explicit:
                from ..core.context import _ambient_workspace_var
                from ..workspace.tools import make_workspace_tools as _make_ws_tools
                from ..workspace.tools import workspace_prompt_section as _ws_prompt

                amb_ws = _ambient_workspace_var.get()
                if amb_ws is not None:
                    author = self._workspace_name or "agent"
                    ambient_ws_tools = _make_ws_tools(amb_ws, author=author)
                    ambient_ws_section = _ws_prompt(
                        author=author,
                        teammates=self._workspace_teammates,
                    )
                    per_run_extras.extend(ambient_ws_tools)
            if ambient_ws_section:
                # Same pattern as the skills catalog + the agent-level
                # workspace section: append the nudges after the user
                # instructions so the agent sees them at every turn.
                effective_instructions = (
                    f"{effective_instructions.rstrip()}\n\n{ambient_ws_section}"
                )
                # The session was built above; it carries the prompt.
                session.instructions = effective_instructions

            effective_tools = (
                ExtendedToolHost(self._tool_host, per_run_extras)
                if per_run_extras
                else self._tool_host
            )
            # G1 — when tool search is enabled, install the local
            # ``search_tools`` tool on a per-run wrapper host (same
            # pattern as the skills / workspace extras). The provider
            # closure lists the PRE-wrap host so search_tools never
            # returns itself as a match, and re-lists on every call
            # so dynamic hosts (MCP listChanged) stay searchable.
            if self._tool_search:
                from ..tools.search import make_search_tools_tool

                _search_base = effective_tools

                async def _current_defs(
                    _host: ToolHost = _search_base,
                ) -> list[ToolDef]:
                    return await _host.list_tools()

                effective_tools = ExtendedToolHost(
                    effective_tools,
                    [make_search_tools_tool(_current_defs)],
                )
            if (guard := current_guard()) is not None:
                effective_tools = GuardedToolHost(effective_tools, guard)
            # Resolve the memory for THIS run: explicit-on-Agent
            # always wins; otherwise check the ambient workflow
            # memory contextvar so ``Workflow(memory=...)`` flows
            # through to nested agents that left ``memory=`` blank.
            # See :func:`_resolve_run_memory` below for full rules.
            effective_memory = self._resolve_run_memory()
            if (own_guard := run_guard_var.get()) is not None:
                own_guard.memories[id(effective_memory)] = effective_memory
            # Runs before every model call of a ReAct loop.
            before_model_call: Callable[[AgentSession], Awaitable[Event | None]] | None = (
                self._compact
                if self._auto_compact_at_tokens is not None
                and self._auto_compact_summariser is not None
                else None
            )
            if self._checkpoint_enabled and not fast_runtime:
                # On a runtime that outlives the process, a checkpoint
                # goes in before each model call too: the first holds
                # the user's message, the next ones each finished turn.
                run_session = session

                async def _compact_and_checkpoint(
                    current: AgentSession,
                ) -> Event | None:
                    compacted = await self._compact(current)
                    if current is run_session and current.turns != run_state.get("saved_turn"):
                        run_state["saved_turn"] = current.turns
                        await self._maybe_checkpoint(current)
                    return compacted

                before_model_call = _compact_and_checkpoint

            deps = Dependencies(
                # ``_wrapped_model`` is the retry-decorated view —
                # falls through to ``_model`` when the policy is
                # disabled, so the architecture loop never sees a
                # raw SDK exception when retries could have helped.
                model=self._wrapped_model,
                # See ``_resolve_run_memory``: this is either
                # ``_wrapped_memory`` (the per-Agent default with
                # auto-extract wrapping) or, when the user left
                # ``memory=`` unset on this Agent and a parent
                # ``Workflow(memory=...)`` is active, the workflow's
                # shared memory.
                memory=effective_memory,
                runtime=self._runtime,
                tools=effective_tools,
                budget=self._budget,
                permissions=self._permissions,
                hooks=self._hooks,
                telemetry=telemetry,
                audit_log=self._audit_log,
                max_turns=self._max_turns,
                approval_handler=self._approval_handler,
                # G8 — per-run remember-decision cache for the approval
                # gate: (user_id, tool) -> bool, populated by handlers
                # returning remember_allow / remember_deny. Fresh dict
                # per run; session-scoped, never persisted.
                approval_memory={},
                # Forward the per-call output_schema so architectures
                # can hand it to model.complete()/.stream(); adapters
                # with native structured-output APIs use it to
                # constrain the model and skip the validation retry.
                output_schema=output_schema,
                # Reasoning-effort dial; architectures forward to
                # model.complete()/.stream(), where each adapter
                # translates into its provider's native shape.
                # strict_effort is agent-level; effort is per-call.
                effort=effort,
                strict_effort=self._strict_effort,
                # Prompt cache config — Anthropic adapters use it to
                # inject ``cache_control`` markers; OpenAI uses the
                # optional ``cache_key`` as a routing hint. Carries
                # ``enabled=False`` when caching is off, so adapters
                # check ``deps.prompt_caching.enabled`` and skip.
                prompt_caching=self._prompt_caching,
                # Architectures consult this to pick fast (buffered)
                # vs streaming (channel) paths for parallel work.
                streaming=caller_streams or isinstance(emit, GuardedStream),
                fast_audit=fast_audit,
                fast_telemetry=fast_telemetry,
                fast_permissions=fast_permissions,
                fast_hooks=fast_hooks,
                fast_runtime=fast_runtime,
                fast_budget=fast_budget,
                fast_rate_limit=fast_rate_limit,
                rate_limiter=self._rate_limiter,
                # G13 — guardrails: the tool_result stage runs inside
                # ``run_single_tool``; ``guardrail_emit`` is its only
                # event channel (the helper returns a ToolResult, it
                # can't yield). None when disabled so the field stays
                # inert on the fast path.
                guardrails=self._guardrails,
                fast_guardrails=fast_guardrails,
                guardrail_emit=(
                    None if fast_guardrails else emit
                ),
                fast_stop_hooks=fast_stop_hooks,
                fast_tool_summary=fast_tool_summary,
                tool_result_summarizer=self._tool_result_summarizer,
                goal_checker=self._goal_checker,
                compact_context=before_model_call,
                tool_timeout_s=self._tool_timeout,
                parallel_tool_calls=self._parallel_tool_calls,
                goal_decider=self._goal_decider,
                tool_result_summary_threshold=(
                    self._tool_result_summary_threshold
                ),
                fast_snip=fast_snip,
                snip_window=self._snip_window,
                # G1 — tool search knobs (default OFF; see Tuning).
                tool_search=self._tool_search,
                tool_search_threshold_tokens=(
                    self._tool_search_threshold_tokens
                ),
                tool_search_keep=self._tool_search_keep,
                # G7 — memory injection budget + decay (default OFF).
                memory_token_budget=self._memory_token_budget,
                memory_decay_half_life=self._memory_decay_half_life,
                context=run_ctx,
            )

            # First architecture pass — same as before.
            async for event in self._architecture.run(session, deps, prompt):
                await emit(event)

            # Auto-compact after the pass when the result is kept:
            # a checkpoint is about to snapshot it, or a stop-hook
            # pass may follow. (Within a pass, ReAct compacts before
            # each model call via ``deps.compact_context``.)
            if self._checkpoint_enabled or not fast_stop_hooks:
                await self._maybe_compact(session, emit)

            # G4 — persist a transcript snapshot after the pass (after
            # compaction, so the checkpoint captures the compacted
            # state). No-op unless ``Tuning(checkpoint=True)`` and the
            # runtime supports checkpoints; failures warn, never kill.
            await self._maybe_checkpoint(session)
            run_state["saved_turn"] = session.turns

            # Framework Ralph loop — when stop hooks are registered,
            # run them after the architecture exits. Any hook
            # returning a StopHookResult triggers a re-invocation
            # of architecture.run() with the inject_message as a
            # fresh user prompt. Bounded by
            # ``self._max_stop_hook_iterations`` so a flaky hook
            # can't burn budget unbounded. A cap of 0 disables the
            # loop entirely (documented behaviour) — the run is NOT
            # marked interrupted in that case; the guard below keeps
            # the ``while ... else`` exhaustion stamp from firing on
            # a loop that was never meant to run.
            #
            # First-non-None wins per iteration; remaining hooks
            # for that iteration are skipped. Re-uses the same
            # session (messages carry forward as conversation
            # history) and the same deps (already includes
            # ``context``, ``fast_*`` flags, the wrapped model +
            # memory).
            # A turn ended by an ``ends_turn`` tool (a Swarm handoff)
            # handed control to someone else on purpose: don't re-prompt.
            ended_by_tool = session.metadata.get("ended_by_tool")
            if (
                not fast_stop_hooks
                and self._max_stop_hook_iterations > 0
                and not ended_by_tool
            ):
                iter_count = 0
                while iter_count < self._max_stop_hook_iterations:
                    if (spent_out := guard_status()) is not None:
                        # The hooks' own calls would cost more, and
                        # another pass would stop before it began.
                        session.interrupted = True
                        session.interruption_reason = f"budget:{spent_out.reason}"
                        break
                    hook_result: StopHookResult | None = None
                    fired_hook_name: str = ""
                    for hook in self._stop_hooks:
                        hook_result = await hook(
                            session, deps, iteration=iter_count
                        )
                        if hook_result is not None:
                            fired_hook_name = getattr(
                                hook, "name", type(hook).__name__
                            )
                            break
                    if hook_result is None:
                        # All hooks voted "stop" — natural exit.
                        break
                    iter_count += 1
                    await emit(
                        Event.architecture_event(
                            session_id,
                            "stop_hook.fired",
                            hook=fired_hook_name,
                            iteration=iter_count,
                            reason=hook_result.reason,
                        )
                    )

                    async for event in self._architecture.run(
                        session, deps, hook_result.inject_message
                    ):
                        await emit(event)

                    # Auto-compact between Ralph iterations (and
                    # after the final one) — same call as after the
                    # first pass above.
                    await self._maybe_compact(session, emit)

                    # G4 — checkpoint after each Ralph iteration too.
                    await self._maybe_checkpoint(session)
                    run_state["saved_turn"] = session.turns
                else:
                    # Loop exhausted via the cap — record the
                    # interruption on the session so RunResult
                    # surfaces it back to the caller.
                    session.interrupted = True
                    session.interruption_reason = (
                        "stop_hook_iterations_exhausted"
                    )
                    await emit(
                        Event.architecture_event(
                            session_id,
                            "stop_hook.exhausted",
                            iterations=iter_count,
                            limit=self._max_stop_hook_iterations,
                        )
                    )

            # G13 — output-stage guardrails: run AFTER the
            # architecture (and any stop-hook iterations) finalised
            # ``session.output``, BEFORE output-schema validation.
            # A block replaces the output with a refusal text and
            # marks the run interrupted (schema validation is then
            # skipped — a refusal can't and shouldn't validate); an
            # annotate replaces the output with the transform.
            async def guard_output() -> bool:
                """Run the output guardrails on ``session.output``."""
                if fast_guardrails:
                    return False
                outbound = await apply_guardrails(
                    self._guardrails,
                    session.output,
                    stage="output",
                    context=run_ctx,
                )
                await _emit_guardrail_triggers(
                    emit, session_id, outbound.triggered
                )
                if not outbound.blocked:
                    session.output = outbound.text
                    return False
                session.output = (
                    f"Blocked by {outbound.guard}: "
                    f"{outbound.reason or 'no reason given'}"
                )
                session.interrupted = True
                session.interruption_reason = f"guardrail:{outbound.guard}"
                if not fast_audit:
                    await self._audit(
                        session_id=session_id,
                        user_id=run_ctx.user_id,
                        actor="system",
                        action="guardrail_blocked",
                        payload={
                            "stage": "output",
                            "guard": outbound.guard,
                            "reason": outbound.reason,
                        },
                    )
                return True

            output_blocked_by_guardrail = await guard_output()

            # Structured output validation + retry. Only kicks in
            # when the caller requested a schema; happens AFTER the
            # architecture loop has finalised ``session.output`` and
            # BEFORE we persist the episode (so the persisted text
            # is the validated one). Up to
            # ``output_validation_retries`` extra single-turn model
            # calls are spent fixing the output; on the last
            # failure :class:`OutputValidationError` is raised.
            parsed: Any | None = None
            if (
                output_schema is not None
                and not output_blocked_by_guardrail
                and not session.metadata.get("ended_by_tool")
            ):
                parsed = await self._validate_output_with_retry(
                    session=session,
                    schema=output_schema,
                    retries=output_validation_retries,
                    deps=deps,
                    emit=emit,
                    guard_output=guard_output,
                )

            # Tool-transcript: when opted in, capture the
            # intermediate tool_call / tool_result messages so a
            # resumed worker sees its prior tool work via
            # session_messages() rehydration. None when disabled —
            # backends skip the sidecar write entirely.
            transcript = (
                self._build_tool_transcript(
                    _this_run_messages(session.messages, prompt)
                )
                if self._persist_tool_transcripts
                else None
            )
            episode = Episode(
                session_id=session_id,
                user_id=run_ctx.user_id,
                input=prompt,
                output=session.output,
                tool_transcript=transcript,
            )
            # A run cut short with nothing to show (``max_turns`` hit
            # mid tool loop, a blocked budget) is not persisted: an
            # episode with an empty output rehydrates as a user turn
            # with no reply, which poisons the next run's history.
            if session.interrupted and not session.output.strip() and not transcript:
                pass
            elif fast_runtime:
                await effective_memory.remember(episode)
            else:
                await self._runtime.step(
                    f"persist_episode_{session.turns}",
                    effective_memory.remember,
                    episode,
                )

            # Snapshot the per-run citation set BEFORE the
            # contextvar is reset below. Without this, calling
            # ``Workspace.attribute_outcome`` after ``run()``
            # returns would find an empty set (the contextvar is
            # already reset) — the self-improvement loop would be
            # a silent no-op. Carrying the slugs on the RunResult
            # lets the caller drive ``attribute_outcome`` with an
            # explicit ``slugs=`` after the run.
            _cited = _ambient_citations_var.get()
            cited_slugs = (
                sorted(_cited) if isinstance(_cited, set) else []
            )

            result = RunResult(
                session_id=session_id,
                output=session.output,
                parsed=parsed,
                turns=session.turns,
                tokens_in=session.cumulative_usage.input_tokens,
                cached_tokens_in=session.cumulative_usage.cached_input_tokens,
                cache_write_tokens=session.cumulative_usage.cache_write_tokens,
                tokens_out=session.cumulative_usage.output_tokens,
                cost_usd=session.cumulative_usage.cost_usd,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                interrupted=session.interrupted,
                interruption_reason=session.interruption_reason,
                finish_reason=session.finish_reason,
                run_id=run_id,
                cited_slugs=cited_slugs,
            )
            if result.truncated or result.content_filtered:
                # Not silently a complete answer: the caller has
                # ``result.truncated`` / ``result.content_filtered``,
                # the operator gets a log line.
                _LOG.warning(
                    "run %s (session %s): the model's last reply was %s "
                    "(finish_reason=%s); RunResult.output is incomplete",
                    run_id,
                    session_id,
                    "cut off"
                    if session.finish_reason in TRUNCATED_FINISH_REASONS
                    else "stopped by the provider's content filter",
                    session.finish_reason,
                )

            elapsed_ms = (anyio.current_time() - loop_started) * 1000
            if not fast_telemetry:
                # No session id / turn count: unbounded cardinality.
                await telemetry.emit_metric(
                    "loom.session.duration_ms",
                    elapsed_ms,
                    interrupted=session.interrupted,
                )

            # Auto-consolidate runs after the response is finalized but
            # before the COMPLETED event so observers see it as part of
            # the same run. Failures surface as ERROR events but never
            # break the run — consolidation is best-effort.
            if self._auto_consolidate:
                try:
                    await self._memory.consolidate()
                except Exception as exc:  # noqa: BLE001
                    await emit(Event.error(session_id, exc))

            if not fast_audit:
                from ..security.audit import wants_full_transcripts
                completion_payload: dict[str, Any] = {
                    "turns": session.turns,
                    "interrupted": session.interrupted,
                    "interruption_reason": session.interruption_reason,
                    "tokens_in": session.cumulative_usage.input_tokens,
                    "tokens_out": session.cumulative_usage.output_tokens,
                    "cost_usd": session.cumulative_usage.cost_usd,
                    "elapsed_ms": elapsed_ms,
                }
                # When ``FullTranscriptAuditLog`` wraps the log,
                # include the final model output so the entry is
                # self-contained for replay / investigation. The
                # ``parsed`` field is serialised via ``model_dump``
                # when it's a Pydantic instance; raw types pass
                # through as-is.
                if wants_full_transcripts(self._audit_log):
                    completion_payload["output"] = session.output
                    if parsed is not None:
                        completion_payload["parsed"] = (
                            parsed.model_dump(mode="json")
                            if isinstance(parsed, BaseModel)
                            else parsed
                        )
                await self._audit(
                    session_id=session_id,
                    user_id=run_ctx.user_id,
                    actor="system",
                    action="run_completed",
                    payload=completion_payload,
                )
            # From here the parent (if any) learns our usage from the
            # ``completed`` event, not the partial-usage sink.
            run_state["finished"] = True
            await emit(Event.completed(session_id, result.model_dump(mode="json")))
            return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _usage_since(total: Usage, base: Usage) -> Usage:
    """``total`` minus ``base`` — what a resumed run spent itself,
    without the usage it restored from its checkpoint."""
    return Usage(
        input_tokens=max(0, total.input_tokens - base.input_tokens),
        cached_input_tokens=max(
            0, total.cached_input_tokens - base.cached_input_tokens
        ),
        cache_write_tokens=max(
            0, total.cache_write_tokens - base.cache_write_tokens
        ),
        output_tokens=max(0, total.output_tokens - base.output_tokens),
        cost_usd=max(0.0, total.cost_usd - base.cost_usd),
    )


def _this_run_messages(messages: list[Message], prompt: str) -> list[Message]:
    """The messages this run added: everything after its own prompt
    (the last USER message carrying it). Rehydrated history — which
    holds earlier runs' persisted tool transcripts — comes before it,
    so a run's transcript doesn't re-persist theirs."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.role is Role.USER and m.content == prompt:
            return messages[i + 1 :]
    return messages


async def _noop_emit(_event: Event) -> None:
    return None


async def _emit_guardrail_triggers(
    emit: Emit, session_id: str, triggered: Sequence[Any]
) -> None:
    """Emit one ``guardrail.triggered`` architecture event per
    :class:`~loomflow.guardrails.GuardrailTrigger` (blocks and
    annotate-with-detection only — plain mechanical transforms don't
    trigger; see :func:`loomflow.guardrails.apply_guardrails`)."""
    for trig in triggered:
        await emit(
            Event.architecture_event(
                session_id,
                "guardrail.triggered",
                guard=trig.guard,
                stage=trig.stage,
                action=trig.action,
                reason=trig.reason,
            )
        )


async def _finish_extractions(timeout: float = 30.0) -> None:  # noqa: ASYNC109
    """Wait for the fact extractions running on this event loop, this
    agent's and any sub-agent's, before the loop closes and cancels
    them. ``Agent.aclose`` isn't used: an agent shared with another
    loop has extractions there that this one can't wait for."""
    import asyncio

    from ..memory.extraction._tracking import _WRAPPERS

    loop = asyncio.get_running_loop()
    pending = [
        task
        for wrapper in list(_WRAPPERS)
        for task in list(getattr(wrapper, "_pending", ()))
        if task.get_loop() is loop
    ]
    if pending:
        await asyncio.wait(pending, timeout=timeout)


class _FinishReasonTap:
    """``deps.model`` for one ``text_only_model_call``, which returns
    only text and usage: remembers why the model stopped."""

    def __init__(self, model: Model) -> None:
        self._model = model
        self.name = model.name
        self.finish_reason: str | None = None
        if hasattr(model, "complete"):
            self.complete = self._complete

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._model, attr)

    async def _complete(
        self, messages: list[Message], **kwargs: Any
    ) -> tuple[str, list[ToolCall], Usage, str]:
        result: tuple[str, list[ToolCall], Usage, str] = await cast(
            Any, self._model
        ).complete(messages, **kwargs)
        self.finish_reason = result[3]
        return result

    async def stream(
        self, messages: list[Message], **kwargs: Any
    ) -> AsyncIterator[ModelChunk]:
        async for chunk in self._model.stream(messages, **kwargs):
            if chunk.kind == "finish":
                self.finish_reason = chunk.finish_reason
            yield chunk


_NETWORK_MODEL_CLASS_NAMES = frozenset(
    {"OpenAIModel", "AnthropicModel", "LiteLLMModel"}
)


def _is_network_model(model: Model) -> bool:
    """One of the in-tree network adapters, or a subclass of one. By
    name, so the adapters (and their SDKs) needn't be imported."""
    return any(
        cls.__name__ in _NETWORK_MODEL_CLASS_NAMES for cls in type(model).__mro__
    )


def _default_auto_extract_for(model: Model) -> bool:
    """Auto-pick the default for ``auto_extract`` based on the model.

    On for in-tree network adapters (OpenAI / Anthropic / LiteLLM):
    extraction is what makes "your bot just remembers" work. Off
    for in-process fakes (ScriptedModel / EchoModel) and unrecognised
    custom Models: their canned responses confuse the Consolidator
    and would make tests non-deterministic. Custom-model users opt
    in by passing ``auto_extract=True`` explicitly.
    """
    return _is_network_model(model)


def _auto_compact_threshold(model: Model) -> int | None:
    """``auto_compact_at_tokens="auto"`` for ``model``. Only models with
    a KNOWN context window resolve to a threshold: for the others
    auto-compact stays off (``None``) rather than using a too-small
    threshold from ``context_window_for``'s conservative 8k fallback."""
    from .auto_compact import _KNOWN_CONTEXT_WINDOWS, DEFAULT_AUTO_COMPACT_PCT, context_window_for

    name = model.name.lower()
    if any(known in name for known in _KNOWN_CONTEXT_WINDOWS):
        return int(context_window_for(model.name) * DEFAULT_AUTO_COMPACT_PCT)
    return None


def _default_retry_policy_for(model: Model) -> RetryPolicy:
    """Pick a sensible default retry policy based on the model type.

    The framework wraps **only** the in-tree network adapters
    (``OpenAIModel`` / ``AnthropicModel`` / ``LiteLLMModel``) by
    default — those are the ones whose call sites can hit transient
    failures (5xx, rate limit, network blip). Everything else
    (in-process fakes, custom user-supplied :class:`Model`
    implementations, test mocks) is left unwrapped: the framework
    cannot assume a custom Model's exception classes match our
    classifier, and silently retrying its calls could mask real
    bugs. Callers who DO want retries on a custom model pass
    ``retry_policy=RetryPolicy()`` (or any enabled policy)
    explicitly to opt in.
    """
    if _is_network_model(model):
        return RetryPolicy()
    return RetryPolicy.disabled()


# ---------------------------------------------------------------------------
# Structured-output helpers
# ---------------------------------------------------------------------------


_SCHEMA_DIRECTIVE_TEMPLATE = """

---
**STRUCTURED OUTPUT REQUIRED.**
Your final answer must be a single valid JSON object that conforms
exactly to this JSON Schema:

```json
{schema_json}
```

Return ONLY the JSON object — no surrounding prose, no markdown
fences, no explanation. The receiver will validate your response
with Pydantic and reject any extra text.
""".rstrip()


def _augment_instructions_for_schema(
    base_instructions: str, schema: Any
) -> str:
    """Build the run-scoped system prompt when ``output_schema`` is
    requested. Appends a clear, schema-specific directive to the
    agent's static instructions so the model knows it must emit JSON
    matching the schema. Tagged unions (``A | B``) become a single
    ``anyOf`` schema so the model sees all valid shapes at once."""
    types = _extract_schema_types(schema)
    schema_json = json.dumps(
        _union_json_schema(types), indent=2, sort_keys=True
    )
    return base_instructions.rstrip() + _SCHEMA_DIRECTIVE_TEMPLATE.format(
        schema_json=schema_json
    )


def _union_json_schema(types: list[type[BaseModel]]) -> dict[str, Any]:
    """Build a single JSON Schema spanning one or more Pydantic models.

    * Single type: returns that model's ``model_json_schema()``.
    * Multiple types: returns an ``anyOf`` whose branches are the
      member schemas, with their ``$defs`` merged into a single
      top-level ``$defs`` so ``$ref`` resolution stays valid.
    """
    if len(types) == 1:
        return types[0].model_json_schema()
    # One generation pass over the union: Pydantic gives two different
    # models that share a class name (two ``Item``s) distinct ``$defs``
    # keys, where merging per-model ``$defs`` let one overwrite the other.
    import functools
    import operator

    union = functools.reduce(operator.or_, types)
    schema: dict[str, Any] = TypeAdapter(union).json_schema()
    return schema


def _try_validate_union(
    text: str, types: list[type[BaseModel]]
) -> tuple[BaseModel | None, ValidationError | None]:
    """Validate against every member and keep the best match: the one
    that sets the most fields from the output (Pydantic's smart-mode
    rule), ties going to the order the user wrote (``A | B`` → A
    first). A full ``Detailed`` payload is a ``Detailed``, not a
    ``Summary`` that happens to accept it by ignoring extra keys. When
    all fail, return ``(None, last_error)`` for the retry path."""
    last_error: ValidationError | None = None
    best: BaseModel | None = None
    for t in types:
        try:
            candidate = t.model_validate_json(text)
        except ValidationError as exc:
            last_error = exc
            continue
        if best is None or len(candidate.model_fields_set) > len(best.model_fields_set):
            best = candidate
    if best is not None:
        return best, None
    return None, last_error


_FENCE_RE_PREFIX = "```"


def _extract_schema_types(schema: Any) -> list[type[BaseModel]]:
    """Normalise an ``output_schema`` argument into a list of
    Pydantic model types.

    Accepts:
      * A single ``BaseModel`` subclass — returns ``[schema]``.
      * A ``Union[A, B]`` or ``A | B`` (PEP 604) of ``BaseModel``
        subclasses — returns ``[A, B]`` (with non-Pydantic members
        like ``None`` filtered out).
      * Anything else — returns ``[]``.

    Tagged-union outputs let an agent return one of multiple
    types: ``output_schema=Invoice | Error`` lets the model pick
    "valid invoice" vs "structured error" per call. The framework
    builds an ``anyOf`` JSON schema, asks the model for one,
    and tries each member type during validation.
    """
    import types as _typing_types
    from typing import Union, get_args, get_origin

    if schema is None:
        return []
    # Single Pydantic model.
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return [schema]
    # Union or PEP 604 union (X | Y).
    origin = get_origin(schema)
    if origin is Union or isinstance(schema, _typing_types.UnionType):
        members: list[type[BaseModel]] = []
        for arg in get_args(schema):
            if isinstance(arg, type) and issubclass(arg, BaseModel):
                members.append(arg)
        return members
    return []


def _check_output_schema(schema: Any) -> None:
    """Reject an ``output_schema`` the run could not use, before any
    model call is made."""
    if schema is None or _extract_schema_types(schema):
        return
    from ..core.errors import ConfigError

    raise ConfigError(
        "output_schema must be a Pydantic BaseModel subclass or a union of "
        f"them (e.g. Invoice | Error); got {schema!r}. For free-form JSON, "
        "define a BaseModel with the fields you expect and read "
        "result.parsed.model_dump()."
    )


def _strip_json_fences(text: str) -> str:
    """Strip markdown code fences a model might wrap its JSON in.

    Tolerates ```json``` and bare ``` fences, with or without
    trailing newlines. Idempotent for already-clean JSON.
    """
    stripped = text.strip()
    if not stripped.startswith(_FENCE_RE_PREFIX):
        return stripped
    # Drop opening fence (and optional language tag).
    after_open = stripped[len(_FENCE_RE_PREFIX):]
    newline_idx = after_open.find("\n")
    if newline_idx == -1:
        return stripped
    body = after_open[newline_idx + 1:]
    if body.endswith(_FENCE_RE_PREFIX):
        body = body[: -len(_FENCE_RE_PREFIX)]
    return body.strip()


def _summarise_validation_error(exc: ValidationError) -> str:
    """Compact, retry-friendly description of a Pydantic
    :class:`ValidationError` — one bullet per error, capped to keep
    the retry prompt small enough not to blow the context window
    on pathological cases."""
    lines: list[str] = []
    for err in exc.errors()[:10]:
        loc = ".".join(str(p) for p in err.get("loc", ()))
        msg = err.get("msg", "invalid")
        kind = err.get("type", "")
        lines.append(f"- {loc}: {msg} (type={kind})")
    if len(exc.errors()) > 10:
        lines.append(f"- ... ({len(exc.errors()) - 10} more error(s))")
    return "\n".join(lines)


_LITELLM_PREFIXES: tuple[str, ...] = (
    "mistral-",
    "command-",       # Cohere
    "bedrock/",       # AWS Bedrock
    "vertex_ai/",     # Google Vertex
    "together_ai/",   # Together AI
    "ollama/",        # Local Ollama
    "gemini/",        # Google Gemini
    "groq/",          # Groq
    "replicate/",     # Replicate
    "azure/",         # Azure OpenAI
    "litellm/",       # explicit opt-in: ``litellm/<any>`` strips the prefix
)


_MODEL_DICT_KEYS = frozenset({"name", "model", "effort", "strict_effort"})


def _normalize_model_spec(
    spec: Model | str | dict[str, Any] | None,
    *,
    effort: str | None,
    strict_effort: bool,
) -> tuple[Model | str | None, str | None, bool]:
    """Unpack ``model={"name": ..., "effort": ..., "strict_effort": ...}``
    into a plain spec + the corresponding agent kwargs.

    Mirrors the ``audit_log={...}`` dict pattern: one parameter
    carries both the resource identifier and any related defaults.
    Explicit top-level kwargs win over dict-embedded values so
    callers who pass *both* can override per-Agent without
    rewriting the dict.

    Returns ``(spec, effort, strict_effort)`` ready for the existing
    resolution path. Non-dict inputs pass through unchanged.
    """
    if not isinstance(spec, dict):
        return spec, effort, strict_effort

    from ..core.errors import ConfigError

    d = dict(spec)  # shallow copy so we don't mutate the caller's dict
    extras = set(d) - _MODEL_DICT_KEYS
    if extras:
        raise ConfigError(
            f"model= dict has unknown key(s): {sorted(extras)}. "
            f"Recognised keys: {sorted(_MODEL_DICT_KEYS)}."
        )
    # ``name`` is the preferred key; ``model`` is the same thing
    # under a different name so users who think of "model name"
    # don't get tripped up.
    name = d.pop("name", None)
    alt = d.pop("model", None)
    if name is None and alt is None:
        raise ConfigError(
            "model= dict requires a 'name' key (or 'model' alias)."
        )
    if name is not None and alt is not None:
        raise ConfigError(
            "model= dict has both 'name' and 'model' — pick one."
        )
    resolved_spec: Model | str = name if name is not None else alt

    dict_effort = d.pop("effort", None)
    dict_strict = d.pop("strict_effort", None)

    # Explicit top-level kwarg wins; otherwise inherit from the dict.
    if effort is None and dict_effort is not None:
        effort = dict_effort
    if not strict_effort and dict_strict is not None:
        strict_effort = bool(dict_strict)

    return resolved_spec, effort, strict_effort


#: Keys ``Agent.from_dict`` / ``from_config`` read; anything else is a typo.
_CONFIG_KEYS = frozenset({
    "instructions", "model", "max_turns", "timeout", "auto_consolidate",
    "architecture", "effort", "strict_effort", "response_tone", "auto_extract",
    "memory", "runtime", "telemetry", "audit_log", "permissions", "budget",
    "skills", "mcp", "living_plan", "run_until", "prompt_caching", "snip_window",
    "name",
})
_BUDGET_CONFIG_KEYS = frozenset({
    "max_tokens", "max_input_tokens", "max_output_tokens", "max_cost_usd",
    "max_wall_clock_minutes", "soft_warning_at",
})


def _reject_unknown_keys(cfg: Mapping[str, Any], known: frozenset[str], where: str) -> None:
    """Raise :class:`ConfigError` naming keys not in ``known`` — with
    the closest known key for a likely typo (``max_turn`` →
    ``max_turns``)."""
    import difflib

    from ..core.errors import ConfigError

    unknown = sorted(str(k) for k in cfg if k not in known)
    if not unknown:
        return
    hints = []
    for key in unknown:
        close = difflib.get_close_matches(key, sorted(known), n=1)
        hints.append(f"{key!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
    raise ConfigError(
        f"{where}: unknown key(s) {', '.join(hints)}. Known keys: {', '.join(sorted(known))}."
    )


def _resolve_prompt_caching(
    spec: bool | Mapping[str, Any] | None,
) -> PromptCacheConfig:
    """Normalise the ``prompt_caching=`` kwarg into a typed config.

    Accepted shapes:

    * ``None`` / ``False`` → disabled config
    * ``True`` → enabled with default TTL (``"5m"``)
    * ``Mapping`` → ``{"enabled": bool, "ttl": "5m"|"1h",
      "cache_key": "..."}``. Missing keys take their defaults.

    Anything else raises :class:`ConfigError` with the recognised
    forms enumerated.
    """
    from ..core.errors import ConfigError

    if spec is None or spec is False:
        return PromptCacheConfig(enabled=False)
    if spec is True:
        return PromptCacheConfig(enabled=True)
    if isinstance(spec, Mapping):
        _reject_unknown_keys(spec, frozenset({"enabled", "ttl", "cache_key"}), "prompt_caching=")
        enabled = bool(spec.get("enabled", True))
        ttl = spec.get("ttl", "5m")
        if ttl not in ("5m", "1h"):
            raise ConfigError(
                f"prompt_caching= 'ttl' must be '5m' or '1h'; got {ttl!r}."
            )
        cache_key = spec.get("cache_key")
        if cache_key is not None and not isinstance(cache_key, str):
            raise ConfigError(
                "prompt_caching= 'cache_key' must be a string or None."
            )
        return PromptCacheConfig(
            enabled=enabled, ttl=ttl, cache_key=cache_key,
        )
    raise ConfigError(
        f"prompt_caching= unrecognised value {spec!r}. Use True / False / "
        "None, or a dict like {'enabled': True, 'ttl': '5m'|'1h', "
        "'cache_key': '<session-id>'}."
    )


_RUN_UNTIL_KEYS = frozenset(
    {
        "condition",
        "checker",
        "decider",
        "max_iterations",
        "max_no_progress",
        "max_cost_usd",
        "checker_prompt",
    }
)


def _normalize_run_until_spec(
    run_until: str | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Normalise the ``run_until=`` kwarg to GoalStopHook kwargs.

    Accepts:

    * ``None`` -> ``None`` (no hook registered).
    * ``str`` -> ``{"condition": <str>}`` (all guardrails defaulted).
    * ``Mapping`` -> validated dict. Recognised keys: ``condition``
      (required, non-empty), ``checker`` (``Model | str | dict``),
      ``decider`` (``DecisionModel | Model | str`` — a System One
      goal check; the LLM ``checker`` remains the fallback for its
      uncertain middle band), ``max_iterations``, ``max_no_progress``,
      ``max_cost_usd``, ``checker_prompt``.

    Returns a dict whose ``checker`` / ``decider`` (if present) the
    caller pops and resolves; the remaining keys are GoalStopHook
    constructor kwargs. Raises :class:`~loomflow.core.errors.ConfigError`
    on an empty condition or an unrecognised key.
    """
    if run_until is None:
        return None
    from ..core.errors import ConfigError

    if isinstance(run_until, str):
        condition = run_until.strip()
        if not condition:
            raise ConfigError(
                "run_until='' is empty — pass a measurable stop "
                "condition, e.g. run_until='all tests pass'."
            )
        return {"condition": condition}

    if isinstance(run_until, Mapping):
        unknown = set(run_until) - _RUN_UNTIL_KEYS
        if unknown:
            raise ConfigError(
                f"run_until got unrecognised key(s) {sorted(unknown)}; "
                f"recognised keys are {sorted(_RUN_UNTIL_KEYS)}."
            )
        condition = str(run_until.get("condition", "")).strip()
        if not condition:
            raise ConfigError(
                "run_until requires a non-empty 'condition' — a "
                "measurable stop condition, e.g. 'all tests pass'."
            )
        spec: dict[str, Any] = {"condition": condition}
        for key in (
            "checker",
            "decider",
            "max_iterations",
            "max_no_progress",
            "max_cost_usd",
            "checker_prompt",
        ):
            if key in run_until:
                spec[key] = run_until[key]
        return spec

    raise ConfigError(
        "run_until must be a str (the condition) or a dict; got "
        f"{type(run_until).__name__}."
    )


def _require_api_key(
    spec: str, env_var: str, adapter: str, secrets: Any | None
) -> None:
    """Raise :class:`ConfigError` when the API key a model-name string
    needs is missing — at construction, naming the variable — instead
    of the provider SDK's own error (raised later, for Anthropic)."""
    from ..core.errors import ConfigError

    key: str | None = None
    if secrets is not None:
        key = secrets.lookup_sync(env_var)
    if key is None:
        key = os.environ.get(env_var)
    if key is not None:
        return
    raise ConfigError(
        f"model={spec!r} needs an API key, but {env_var} is not set. "
        f"Set the {env_var} environment variable (or supply it through "
        "Tuning(secrets=...)), or build the adapter yourself: "
        f"model={adapter}({spec!r}, api_key=...). For a run that needs no "
        "key, use model='echo'."
    )


def _resolve_model(
    spec: Model | str | None, *, secrets: Any | None = None
) -> Model:
    """Resolve a string spec or instance to a concrete :class:`Model`.

    Strings dispatch by prefix:

    * ``claude-*`` -> :class:`AnthropicModel` (direct, no LiteLLM hop)
    * ``gpt-*`` / ``o1`` / ``o3`` / ``o1-*`` / ``o3-*`` / ``o4-*`` ->
      :class:`OpenAIModel` (direct)
    * ``deepseek-*`` -> :class:`OpenAIModel` pointed at DeepSeek's
      OpenAI-compatible endpoint (needs ``DEEPSEEK_API_KEY``). For a
      reseller / gateway, construct ``OpenAIModel(...,
      base_url=<gateway>)`` directly instead.
    * ``echo`` -> :class:`EchoModel` (zero-key dev / tests)
    * ``mistral-``, ``command-``, ``bedrock/``, ``vertex_ai/``,
      ``together_ai/``, ``ollama/``, ``gemini/``, ``groq/``,
      ``replicate/``, ``azure/``, ``litellm/`` -> :class:`LiteLLMModel`
      which fans out to ~100 providers via the LiteLLM SDK
    * ``litellm/<spec>`` strips the prefix before forwarding (handy
      when you want LiteLLM to handle a spec the direct paths would
      otherwise grab)

    ``None`` raises :class:`~loomflow.core.errors.ConfigError` with a
    helpful suggestion list. Unknown specs raise
    :class:`~loomflow.core.errors.ConfigError` too (was ``ValueError``
    in 0.1.x — harmonised in 0.2.0).
    """
    from ..core.errors import ConfigError

    if spec is None:
        raise ConfigError(
            "Agent() requires a `model` argument. Pass one of:\n"
            "  model='claude-opus-4-7'   "
            "(Anthropic, needs ANTHROPIC_API_KEY)\n"
            "  model='gpt-6-luna'        "
            "(OpenAI, needs OPENAI_API_KEY)\n"
            "  model='echo'              "
            "(zero-key fake — text echoes the prompt; for dev/tests)\n"
            "  model='mistral-large'     "
            "(LiteLLM, also: command-, bedrock/, vertex_ai/, ollama/, ...)\n"
            "  model=AnthropicModel(...) "
            "or any Model-protocol instance for full control."
        )
    if not isinstance(spec, str):
        if not (hasattr(spec, "stream") or hasattr(spec, "complete")):
            raise ConfigError(
                "model= must be a model name string (e.g. 'gpt-6-luna', "
                "'claude-opus-4-7', 'echo') or a Model instance (an object "
                f"with a `stream` method); got {type(spec).__name__}: {spec!r}."
            )
        return spec
    if spec.startswith("claude-"):
        from ..model.anthropic import AnthropicModel

        # ANTHROPIC_AUTH_TOKEN is the SDK's own bearer-token alternative.
        if "ANTHROPIC_AUTH_TOKEN" not in os.environ:
            _require_api_key(spec, "ANTHROPIC_API_KEY", "AnthropicModel", secrets)
        return AnthropicModel(spec, secrets=secrets)
    if spec.startswith(("gpt-", "o1-", "o3-", "o4-")) or spec in ("o1", "o3"):
        from ..model.openai import OpenAIModel

        _require_api_key(spec, "OPENAI_API_KEY", "OpenAIModel", secrets)
        return OpenAIModel(spec, secrets=secrets)
    if spec.startswith("deepseek-"):
        from ..model.openai import OpenAIModel

        # DeepSeek speaks the OpenAI wire format at its own endpoint.
        # Resolve the key HERE (secrets backend, then env) instead of
        # letting OpenAIModel fall back to OPENAI_API_KEY — sending
        # the OpenAI secret to api.deepseek.com would be both wrong
        # and a credential leak.
        deepseek_key: str | None = None
        if secrets is not None:
            deepseek_key = secrets.lookup_sync("DEEPSEEK_API_KEY")
        if deepseek_key is None:
            deepseek_key = os.environ.get("DEEPSEEK_API_KEY")
        if deepseek_key is None:
            raise ConfigError(
                f"model spec {spec!r} needs a DEEPSEEK_API_KEY (env var "
                "or Secrets backend). Using DeepSeek through an "
                "OpenAI-compatible gateway instead? Construct the "
                "adapter directly:\n"
                f"  OpenAIModel({spec!r}, api_key=..., "
                "base_url='https://<gateway>/v1')"
            )
        return OpenAIModel(
            spec,
            api_key=deepseek_key,
            base_url="https://api.deepseek.com",
        )
    if spec == "echo":
        return EchoModel()
    if spec.startswith(_LITELLM_PREFIXES):
        from ..model.litellm import LiteLLMModel

        # ``litellm/<inner>`` strips the explicit-opt-in prefix.
        inner = spec[len("litellm/"):] if spec.startswith("litellm/") else spec
        return LiteLLMModel(inner, secrets=secrets)
    raise ConfigError(
        f"unknown model spec: {spec!r}. Recognised prefixes:\n"
        "  claude-*, gpt-*, o1, o3, o1-*, o3-*, o4-*, deepseek-* "
        "(direct adapters)\n"
        "  mistral-, command-, bedrock/, vertex_ai/, ollama/, "
        "gemini/, groq/, together_ai/, replicate/, azure/ "
        "(via LiteLLM)\n"
        "  echo (zero-key fake)\n"
        "Or pass a Model-protocol instance directly. To force the "
        "LiteLLM path for any spec, prefix with 'litellm/'."
    )


def _coerce_tool_host(
    tools: list[Tool | Callable[..., object]]
    | ToolHost
    | Tool
    | Callable[..., object]
    | None,
) -> ToolHost:
    """Normalize ``tools=`` to a ``ToolHost``.

    Accepts:

    * ``None`` -> empty in-process host
    * a ``ToolHost`` instance (anything with ``list_tools`` + ``call``)
    * a list of ``Tool`` / callable
    * a single ``Tool`` (auto-wrapped in a one-tool list)
    * a single callable (auto-wrapped via ``@tool``)

    The single-callable / single-``Tool`` shorthand is friendlier
    when you only have one tool; ``tools=my_fn`` is shorter and
    less error-prone than ``tools=[my_fn]``.
    """
    if tools is None:
        return InProcessToolHost([])
    # Duck-type: anything with ``list_tools`` and ``call`` is a host.
    if hasattr(tools, "list_tools") and hasattr(tools, "call"):
        return tools  # type: ignore[return-value]
    if isinstance(tools, list):
        return InProcessToolHost(tools)
    if isinstance(tools, Tool):
        return InProcessToolHost([tools])
    if callable(tools):
        return InProcessToolHost([tools])
    raise TypeError(
        f"tools= must be None, a list, a Tool, a callable, or a "
        f"ToolHost; got {type(tools).__name__}: {tools!r}.\n"
        f"Valid forms:\n"
        f"  • tools=None — no tools\n"
        f"  • tools=[my_fn, other_fn] — list of @tool functions / callables\n"
        f"  • tools=my_fn — single tool (auto-wrapped in a list)\n"
        f"  • tools=my_tool_host — a ToolHost instance (has list_tools + call)"
    )


def _mcp_spec_from_dict(entry: Mapping[str, Any]) -> Any:
    """Translate a parsed-from-config dict into an :class:`MCPServerSpec`.

    Schema::

        { name = "git",
          transport = "stdio",         # or "http"
          # stdio:
          command = "uvx",
          args = ["mcp-server-git", "--repo", "."],
          env = { GIT_PAGER = "cat" }, # optional
          # http:
          url = "https://example.com/mcp",
          headers = { Authorization = "Bearer ..." },
          description = "...",         # optional, free-form
        }
    """
    from ..core.errors import ConfigError
    from ..mcp import MCPServerSpec

    name = entry.get("name")
    transport = entry.get("transport")
    if not isinstance(name, str) or not name:
        raise ConfigError(
            "Agent.from_dict: mcp[*] entry needs a non-empty 'name' string."
        )
    if transport not in ("stdio", "http"):
        raise ConfigError(
            f"Agent.from_dict: mcp[{name!r}].transport must be 'stdio' or "
            f"'http' (got {transport!r})."
        )
    description = entry.get("description", "")
    if not isinstance(description, str):
        raise ConfigError(
            f"Agent.from_dict: mcp[{name!r}].description must be a string."
        )
    if transport == "stdio":
        command = entry.get("command")
        if not isinstance(command, str):
            raise ConfigError(
                f"Agent.from_dict: mcp[{name!r}] stdio transport needs "
                "a string 'command'."
            )
        args = entry.get("args") or []
        if not isinstance(args, list) or not all(
            isinstance(a, str) for a in args
        ):
            raise ConfigError(
                f"Agent.from_dict: mcp[{name!r}].args must be a list of strings."
            )
        env = entry.get("env")
        if env is not None and not (
            isinstance(env, Mapping)
            and all(
                isinstance(k, str) and isinstance(v, str)
                for k, v in env.items()
            )
        ):
            raise ConfigError(
                f"Agent.from_dict: mcp[{name!r}].env must be a string→string mapping."
            )
        return MCPServerSpec.stdio(
            name,
            command,
            list(args),
            env=dict(env) if env is not None else None,
            description=description,
        )
    # http
    url = entry.get("url")
    if not isinstance(url, str):
        raise ConfigError(
            f"Agent.from_dict: mcp[{name!r}] http transport needs a string 'url'."
        )
    headers = entry.get("headers")
    if headers is not None and not (
        isinstance(headers, Mapping)
        and all(
            isinstance(k, str) and isinstance(v, str)
            for k, v in headers.items()
        )
    ):
        raise ConfigError(
            f"Agent.from_dict: mcp[{name!r}].headers must be a string→string mapping."
        )
    return MCPServerSpec.http(
        name,
        url,
        headers=dict(headers) if headers is not None else None,
        description=description,
    )


