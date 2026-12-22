"""Architecture protocol + supporting types.

Three pieces:

* :class:`AgentSession` — mutable per-run state shared between
  :class:`Agent` and the :class:`Architecture`. The architecture
  reads ``messages`` and writes ``turns``, ``output``,
  ``cumulative_usage``, ``interrupted``, ``interruption_reason``,
  and ``metadata`` as iteration progresses. The :class:`Agent` reads
  the final state to build a :class:`RunResult`.

* :class:`Dependencies` — every protocol implementation an
  architecture might need (model, memory, runtime, tools, budget,
  permissions, hooks, telemetry, audit log, ``max_turns``), bundled
  into one struct so an architecture's ``run()`` signature stays
  short. Stable for the lifetime of a run.

* :class:`Architecture` — the protocol architectures implement. One
  method (``run``) plus a ``name`` and ``declared_workers`` for
  introspection.

Setup events (``Event.started``) and teardown events
(``Event.completed``) are emitted by :class:`Agent`, NOT the
architecture. Architectures yield the events that happen *during*
iteration: per-turn, per-tool, per-step, budget warnings, errors.

This keeps every architecture's ``run()`` focused on its own
strategy without re-implementing setup/teardown plumbing.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from ..core.context import RunContext
from ..core.protocols import (
    Budget,
    Memory,
    Model,
    Permissions,
    Runtime,
    Telemetry,
    ToolHost,
)
from ..core.types import Event, Message, ToolCall, Usage
from ..security.audit import AuditLog
from ..security.hooks import HookRegistry

if TYPE_CHECKING:
    from ..agent.api import Agent
    from ..governance.rate_limit import RateLimiter
    from ..guardrails.base import Guardrail

# How deep sub-agent delegation may nest by default (a supervisor's
# worker that is itself a supervisor, and so on) before ``delegate``
# refuses. Deep enough for real hierarchies, shallow enough to stop a
# cycle (A delegates to B delegates to A) long before it burns a budget.
DEFAULT_MAX_DELEGATION_DEPTH = 5

# Set by a parent (``SubagentInvocation`` / the ``delegate`` tool)
# around a sub-agent run: a synchronous callback the sub-agent's
# ``Agent._loop`` calls with what it has spent so far when it does NOT
# finish normally (it raised, timed out or was cancelled) — the only
# way that spend reaches the parent, since no ``completed`` event and
# no ``RunResult`` exist then. ``None`` (the default) outside a
# delegation.
partial_usage_sink_var: ContextVar[Callable[[Usage], None] | None] = ContextVar(
    "loomflow_partial_usage_sink", default=None
)

# Set around every gated tool call: how a tool that runs agents itself
# (``Workflow.as_tool()``) reports what they spent, as ``(budget they
# were charged to, usage)``, to the run that called the tool. ``None``
# (the default) outside a tool call.
tool_spend_sink_var: ContextVar[
    Callable[[Any, Usage], Awaitable[None]] | None
] = ContextVar("loomflow_tool_spend_sink", default=None)


@dataclass
class ApprovalDecision:
    """Rich outcome of an approval handler (G8 HITL).

    ``bool`` returns stay fully supported — ``True`` means allow,
    ``False`` means deny — so pre-G8 handlers keep working. Return an
    :class:`ApprovalDecision` when you need more than allow/deny:

    * ``"allow"`` / ``"deny"`` — same as ``True`` / ``False``, but with
      an optional ``reason`` surfaced in the deny message + audit log.
    * ``"edit"`` — run the tool with ``edited_args`` instead of the
      model-planned args. The framework swaps the args (a copy of the
      original :class:`ToolCall` — the model's transcript is not
      rewritten) and proceeds as allowed; the tool host re-validates
      the edited args at execute time exactly as it would the
      originals. When ``edited_args`` is ``None``, the original args
      are kept (plain allow).
    * ``"remember_allow"`` / ``"remember_deny"`` — decide AND cache the
      decision for ``(user_id, tool_name)`` for the remainder of this
      run. Subsequent ``ask`` gates for the same user + tool are
      resolved from the cache without re-invoking the handler. The
      cache is session-scoped (``Dependencies.approval_memory``,
      re-initialised per run) and never persisted.

    A raising handler is still fail-closed: the pending call is denied.

    **Interrupt / park pattern.** Approval handlers are async and the
    runtime signal channel is public, so a handler can park the run
    until an out-of-band decision arrives — no framework support
    needed beyond the signal API::

        async def approve(call: ToolCall, user_id: str | None):
            await notify_slack(call, user_id)          # out-of-band ask
            payload = await runtime.wait_for_signal(   # park the run
                session_id, "approval"
            )
            # caller unblocks with:
            #   await agent.signal(session_id, "approval",
            #                      {"action": "allow"})
            return ApprovalDecision(action=payload["action"])

    ``Agent.signal(session_id, name, payload)`` is the convenience
    entry point for the delivering side; architectures can park via
    :func:`loomflow.architecture.helpers.wait_for_user_signal`.
    """

    action: Literal[
        "allow", "deny", "edit", "remember_allow", "remember_deny"
    ]
    edited_args: dict[str, Any] | None = None
    reason: str | None = None


# An approval handler is the bridge between a permissions policy
# returning ``Decision.ask_(...)`` and an actual decision. The
# framework calls the handler with the pending tool call and the
# resolved ``user_id`` for the run; the handler returns ``True``
# to allow the call or ``False`` to deny — or an
# :class:`ApprovalDecision` for the rich HITL actions (edit-args,
# remember-decision; see the dataclass docstring). Handlers are
# async so they can await UI prompts, Slack approvals, ticketing
# systems, etc. without blocking the agent loop.
ApprovalHandler = Callable[
    [ToolCall, str | None], Awaitable["ApprovalDecision | bool"]
]


@dataclass
class AgentSession:
    """Mutable per-run state shared between :class:`Agent` and an
    :class:`Architecture`.

    The :class:`Agent` constructs this once per run, the architecture
    mutates it as iteration progresses, and the :class:`Agent` reads
    the final state to build a :class:`RunResult`.

    ``metadata`` is a free-form dict architectures use for things
    that don't deserve their own field — multi-agent architectures
    stash worker handoff state, planners stash plans, etc.
    """

    id: str
    instructions: str
    messages: list[Message] = field(default_factory=list)
    turns: int = 0
    output: str = ""
    cumulative_usage: Usage = field(default_factory=Usage)
    interrupted: bool = False
    interruption_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
    """Why the model stopped on its most recent call, as the provider
    reported it (``stop``, ``length``, ``max_tokens``,
    ``content_filter``, ...). Written by the architecture after each
    model call; surfaced as ``RunResult.finish_reason``."""
    turns_at_start: int = 0
    """``turns`` already spent when this ``Agent.run`` / ``resume``
    call began — non-zero only for a run restored from a checkpoint.
    ``max_turns`` is an allowance per call, so architectures compare
    ``turns - turns_at_start`` against it: a resumed run keeps counting
    ``turns`` up (step names stay unique) but gets a fresh allowance."""


@dataclass
class Dependencies:
    """Bundled protocol implementations passed to every architecture.

    Constructed once per run from the :class:`Agent`'s configured
    backends. Architectures treat this as read-only — they call
    methods on the contained protocols but don't mutate the struct
    itself.

    Multi-agent architectures (Supervisor, Router, etc.) may grow
    helper methods on this class — ``fresh_session``,
    ``scope_for_worker``, ``with_extra_tools`` — as they land.
    Today it is a passive struct; dynamic sub-agent spawning is
    planned as a Supervisor *tool*, not a method here.
    """

    model: Model
    memory: Memory
    runtime: Runtime
    tools: ToolHost
    budget: Budget
    permissions: Permissions
    hooks: HookRegistry
    telemetry: Telemetry
    audit_log: AuditLog | None
    max_turns: int
    approval_handler: ApprovalHandler | None = None
    """Resolves :class:`Decision.ask_` outcomes from the permissions
    layer. When unset, an ``ask`` decision is treated as a deny —
    historical behaviour preserved so single-tenant code without an
    approval flow still works. When set, the architecture calls
    this handler and uses the returned bool as the decision."""
    output_schema: Any | None = None
    """Pydantic ``BaseModel`` subclass requested via
    ``Agent.run(output_schema=...)``. Forwarded by the architecture
    to ``model.complete()`` / ``model.stream()`` so adapters with
    native structured-output support (OpenAI ``response_format``,
    Anthropic forced-tool-call, LiteLLM passthrough) can constrain
    the model to produce valid JSON. Adapters without native support
    ignore it silently and the prompt-augmentation path (system
    prompt carries the schema) still applies."""
    effort: str | None = None
    """Reasoning-effort dial — one of ``"minimal" | "low" | "medium"
    | "high" | "xhigh" | "max"``. Forwarded to ``model.complete()``
    / ``model.stream()`` where each adapter translates it into the
    provider's native shape (OpenAI ``reasoning_effort``, Anthropic
    ``thinking`` / ``output_config.effort``, LiteLLM passthrough).
    Models that don't support reasoning effort emit a one-time
    warning per ``(model, effort)`` pair and drop the kwarg — opt
    into hard-fail via ``strict_effort=True`` on the Agent."""
    strict_effort: bool = False
    """When True, ``effort`` against an unsupported model raises
    ``EffortNotSupportedError`` instead of warn-and-drop. Useful for
    pipelines where silently downgrading a reasoning request would
    be worse than failing fast."""
    prompt_caching: Any = None
    """Resolved :class:`~loomflow.core.types.PromptCacheConfig`
    (or ``None`` when caching is disabled). Forwarded to
    ``model.complete()`` / ``model.stream()`` so the Anthropic
    adapter can inject ``cache_control`` markers and the OpenAI
    adapter can pass an optional ``prompt_cache_key``. Typed as
    ``Any`` here to avoid pulling a value-type dependency into
    the architecture base module — the consuming adapters know
    the shape."""
    streaming: bool = False
    """Whether a downstream consumer is reading from
    ``agent.stream()``. When True, architectures should preserve
    real-time event-arrival semantics so a consumer that breaks
    out of the iterator triggers prompt cancellation. When False
    (the default for ``agent.run()``), architectures may batch
    events for fewer task-group / channel allocations on the
    hot path."""

    # ---------------------------------------------------------------
    # Fast-mode flags — auto-set by Agent._loop based on which
    # protocol implementations are no-op defaults vs production-
    # configured. Hot paths skip integration points when their
    # layer is no-op so users with a default agent get LangChain-
    # class latency. The moment a user wires up a real audit log /
    # telemetry exporter / permissions policy / etc., the
    # corresponding flag flips False and the integration point
    # becomes active.
    # ---------------------------------------------------------------
    fast_audit: bool = True
    """Skip ``_audit(...)`` calls when ``audit_log`` is ``None``."""
    fast_telemetry: bool = True
    """Skip ``telemetry.trace(...)`` contextmanagers + ``emit_metric``
    calls when ``telemetry`` is ``NoTelemetry``."""
    fast_permissions: bool = True
    """Skip per-tool ``permissions.check(...)`` when permissions is
    the no-op ``AllowAll``."""
    fast_hooks: bool = True
    """Skip ``hooks.pre_tool`` / ``hooks.post_tool`` dispatch when
    no hooks have been registered."""
    fast_runtime: bool = True
    """Inline ``await fn(*args)`` (skipping ``runtime.step(...)``
    wrapping + idempotency-key derivation) when runtime is
    ``InProcRuntime``."""
    fast_budget: bool = True
    """Skip ``budget.allows_step()`` and ``budget.consume(...)``
    when budget is ``NoBudget``."""
    fast_stop_hooks: bool = True
    """Skip the stop-hook re-invocation loop when no stop hooks
    are registered. Auto-set ``False`` when
    ``Agent(stop_hooks=[...])`` is non-empty OR a framework auto-
    registered hook fires (e.g. ``living_plan=True``). When True,
    ``Agent._loop`` runs ``architecture.run(...)`` exactly once
    and proceeds to teardown; when False, ``_loop`` wraps the
    architecture in the Ralph-loop bounded by
    ``Agent.max_stop_hook_iterations``."""
    fast_tool_summary: bool = True
    """Skip tool-result summarisation when no summariser model was
    wired via ``Agent(tool_result_summarizer=...)``. When False, the
    ReAct loop hands each tool result to
    :func:`loomflow.tools.result_summarizer.summarize_tool_result`
    before turning it into a ``Role.TOOL`` message — long results
    get compressed via the summariser model (typically Haiku) so
    they don't bloat subsequent turns' input tokens."""

    tool_result_summarizer: Model | None = None
    """Small fast model used to compress oversized tool results
    before they enter conversation history. ``None`` (the default)
    disables summarisation entirely — original results ship
    verbatim. Set ``Agent(tool_result_summarizer=<model>)`` to
    enable; see :mod:`loomflow.tools.result_summarizer` for the
    summariser prompt and fall-back semantics."""

    tool_timeout_s: float | None = 120.0
    """Wall-clock cap on a single tool invocation, enforced in the
    shared tool-execution helper
    (:func:`loomflow.architecture.helpers.run_single_tool`). Set with
    ``Tuning(tool_timeout=...)``; a tool's own ``@tool(timeout=...)``
    (``ToolDef.timeout``) wins over it. On timeout the tool returns
    ``ToolResult.error_(call_id, "tool timed out after Ns ...")`` so
    the model can observe the failure and react, instead of the whole
    run hanging on one stuck tool. ``None`` disables the backstop."""

    parallel_tool_calls: bool = True
    """Whether the tool calls a model emits in one turn may run
    concurrently. ``False`` (``Tuning(parallel_tool_calls=False)``)
    runs them one at a time in the order emitted. Calls to tools
    marked ``destructive`` are ALWAYS run alone, in emitted order,
    whatever this says — only the non-destructive calls between them
    run in parallel."""

    compact_context: Callable[[AgentSession], Awaitable[Event | None]] | None = None
    """Called by ReAct before each model call; compacts
    ``session.messages`` when past the agent's
    ``auto_compact_at_tokens`` and returns the ``auto_compacted``
    event (``None`` when nothing was done). ``None`` (the default)
    when auto-compact is off."""

    tool_result_max_chars: int = 50_000
    """Unconditional ceiling on the formatted tool-result text that
    enters conversation history. Applied AFTER the optional LLM
    summariser (``tool_result_summarizer``) — this is the hard floor
    beneath it, so a pathological multi-megabyte tool output can
    never blow up the next model call's input tokens. Truncated
    results carry a ``…[truncated N chars]`` marker."""

    goal_checker: Model | None = None
    """Small fast model the :class:`~loomflow.GoalStopHook`
    (``Agent(run_until=...)``) uses to judge whether the run's stop
    condition is met after each architecture pass. ``None`` (the
    default) means the hook falls back to ``deps.model`` — correct but
    slower; set ``Agent(run_until={"checker": <model>})`` to wire a
    cheap checker (typically Haiku). Forwarded into the hook via
    ``deps``; the hook never holds its own model."""

    goal_decider: Any | None = None
    """Optional System One goal check
    (:class:`~loomflow.decisions.DecisionModel`), wired via
    ``Agent(run_until={"decider": ...})``. The hook asks one Noul
    ("is the stop condition satisfied?"): a decisive probability
    settles the check without an LLM call; the uncertain middle band
    falls through to ``goal_checker`` / ``deps.model``. Typed ``Any``
    to keep ``loomflow.decisions`` off the core import path."""

    tool_result_summary_threshold: int = 500
    """Char count below which a tool result is shipped verbatim
    (the summariser round-trip would cost more than it saves).
    Default 500 ≈ 100 tokens; tune higher for cheap-model setups
    where the summariser cost dominates the win, lower for
    expensive-model setups where every saved token matters."""

    fast_snip: bool = True
    """Skip the snip pass when ``snip_window=0`` (the default).
    Architectures honour this by short-circuiting the
    :func:`loomflow.agent.snip.snip_messages` call right after
    seed-message rehydration."""

    fast_rate_limit: bool = True
    """Skip the pre-step ``rate_limiter.acquire(...)`` call in
    :func:`loomflow.architecture.helpers.budget_gate` when no rate
    limiter is wired (``Agent(rate_limiter=None)``, the default) —
    computed like the other ``fast_*`` flags so the no-limiter path
    stays zero-overhead."""

    rate_limiter: RateLimiter | None = None
    """Per-tenant QPS limiter (G5) — typically a
    :class:`~loomflow.governance.rate_limit.TokenBucketRateLimiter`.
    ``budget_gate`` calls ``await rate_limiter.acquire(user_id=
    context.user_id)`` before EVERY model step (independently of the
    budget layer, so a ``NoBudget`` agent can still be paced). In
    throttle mode the acquire waits; in raise mode it raises
    :class:`~loomflow.core.errors.RateLimitExceeded`, which
    propagates out of the run. ``None`` disables rate limiting
    (see ``fast_rate_limit``)."""

    approval_memory: dict[tuple[str | None, str], bool] | None = None
    """Per-run cache of remembered approval decisions (G8), keyed by
    ``(user_id, tool_name)``. Populated when an approval handler
    returns ``remember_allow`` / ``remember_deny``; consulted BEFORE
    the handler on subsequent ``ask`` gates so the human is asked at
    most once per (user, tool) per run. Initialised to a fresh dict by
    ``Agent._loop`` on every run — session-scoped, never persisted.
    ``None`` disables remembering (e.g. Dependencies built outside the
    Agent loop)."""

    guardrails: tuple[Guardrail, ...] = ()
    """G13 — ordered guard chain (see :mod:`loomflow.guardrails`).
    Empty (the default) disables the layer entirely; see
    ``fast_guardrails``. Guards subscribed to the ``tool_result``
    stage run in :func:`loomflow.architecture.helpers
    .run_single_tool` on every successful tool result BEFORE the
    text enters conversation history (and before the
    ``tool_result_max_chars`` truncation, so injected delimiters
    survive); ``input`` / ``output`` stage guards run in
    ``Agent._loop`` around the architecture pass."""

    fast_guardrails: bool = True
    """Skip the guardrail call sites entirely when no guardrails are
    configured (``Agent(guardrails=None)``, the default) — computed
    like the other ``fast_*`` flags so the no-guard hot path stays
    zero-overhead."""

    guardrail_emit: Callable[[Event], Awaitable[None]] | None = None
    """Event channel for ``guardrail.triggered`` events fired from
    the tool-result path (:func:`~loomflow.architecture.helpers
    .run_single_tool` returns a ``ToolResult``, not events, so it
    can't yield). Set by ``Agent._loop`` to the run's ``emit``
    callback when guardrails are active; ``None`` skips emission."""

    snip_window: int = 0
    """Number of user-anchored turn groups to keep in the
    rehydrated message list before sending to the model. Zero
    (default) disables snipping; positive integer trims older
    turns. Snip is the cheap always-on context-budget defence
    that runs alongside ``tool_result_summarizer`` (0.10.14) and
    the future auto-compact (0.10.19) — see
    :mod:`loomflow.agent.snip` for the slicing rules."""

    tool_search: bool = False
    """G1 — Tool Search / deferred tool loading. When True AND the
    estimated token weight of the full tool-def block exceeds
    ``tool_search_threshold_tokens``, the ReAct loop ships stubbed
    defs (name + one-liner + permissive schema) instead of full
    schemas, keeps ``tool_search_keep`` + already-used tools full,
    and relies on the auto-installed ``search_tools`` tool for
    catalogue discovery. Default False — zero behaviour change.
    See :mod:`loomflow.tools.search`."""

    tool_search_threshold_tokens: int = 10_000
    """Estimated tool-def token weight (chars/4 heuristic) above
    which stubbing kicks in. Below the threshold the full defs ship
    even when ``tool_search`` is True — small tool sets don't pay
    the indirection."""

    tool_search_keep: tuple[str, ...] = ()
    """Tool names whose FULL definitions always ship (never stubbed)
    when tool search is active — the always-on core set (read /
    search / etc.). ``search_tools`` itself is implicitly kept."""

    memory_token_budget: int | None = None
    """G7 — token budget (chars/4 heuristic) for the seed-time memory
    injection block. ``None`` (default) preserves the historical
    item-count behaviour byte-for-byte. When set, working blocks are
    injected first (pinned: counted against the budget but never
    dropped) and facts + episodes are ranked
    ``relevance x recency-decay`` and greedily packed into the
    remainder — see :mod:`loomflow.memory.injection`."""

    memory_decay_half_life: float | None = None
    """Half-life in DAYS for the recency decay applied to memory
    items under ``memory_token_budget``. ``None`` (default) disables
    decay — items score on relevance alone. Only consulted when
    ``memory_token_budget`` is set."""

    # ---------------------------------------------------------------
    # Per-run context — populated from :class:`~loomflow.RunContext`
    # at the top of :meth:`Agent.run`. Architectures forward
    # ``context.user_id`` to :meth:`Memory.recall` so episodic /
    # factual recall is namespace-partitioned, and pass the whole
    # ``context`` to spawned sub-agents (with possibly-derived
    # ``session_id``) so multi-agent orchestration preserves
    # isolation. The same ``RunContext`` is also installed in a
    # :class:`contextvars.ContextVar` for the duration of the run
    # so tools and hooks can read it via ``get_run_context()``.
    # ---------------------------------------------------------------
    context: RunContext = field(default_factory=RunContext)
    """Typed scope for the run — ``user_id`` (memory namespace),
    ``session_id`` (conversation thread), ``run_id`` (this specific
    invocation), and ``metadata`` (free-form app context). See
    :class:`~loomflow.RunContext` for the per-field semantics."""


@runtime_checkable
class Architecture(Protocol):
    """Strategy interface for driving the agent loop.

    Implementations are async generators: they ``yield`` :class:`Event`
    values for every milestone they want surfaced (model chunks, tool
    calls, tool results, budget warnings, errors, architecture-specific
    progress events).

    See ``Subagent.md`` for the catalogue of architectures and the
    design rationale behind the protocol shape.
    """

    name: str

    def run(
        self,
        session: AgentSession,
        deps: Dependencies,
        prompt: str,
    ) -> AsyncIterator[Event]:
        """Drive iteration; yield events as they happen.

        The architecture mutates ``session`` (turns, output,
        cumulative_usage, messages, interrupted, interruption_reason,
        metadata) as it iterates and yields :class:`Event`\\ s for the
        caller to forward (or ignore, in non-streaming runs).

        Implementations are *async generators* — declared
        ``async def run(...) -> AsyncIterator[Event]:`` with ``yield``
        statements in the body.

        **Re-invocation contract.** ``Agent._loop`` MAY call
        ``run(session, deps, new_prompt)`` a second (or Nth) time
        on the same ``session`` when a registered
        :class:`~loomflow.StopHook` votes to continue. The new
        ``prompt`` should be treated as a fresh user turn
        appended to the running conversation; implementations
        MAY assume ``len(session.messages) > 0`` on re-entry and
        SHOULD append ``prompt`` as a ``Role.USER`` message to
        preserve the conversation. Built-in architectures (ReAct,
        Reflexion, Supervisor, …) all honour this contract; third-
        party architectures that ignore ``prompt`` on re-entry
        will silently drop the StopHook's directive — document
        the deviation prominently if your custom architecture
        differs.
        """
        ...

    def declared_workers(self) -> dict[str, Agent]:
        """Sub-Agents this architecture composes, keyed by role name.

        Used by multi-agent architectures (Supervisor, Actor-Critic,
        Debate, Router, Blackboard, Swarm) to expose their workers for
        introspection (logging, telemetry, eval). Single-agent
        architectures return ``{}``.
        """
        ...
