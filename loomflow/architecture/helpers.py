"""Cross-architecture helpers.

Small utilities multiple architectures need. Putting them here keeps
each architecture's module focused on its strategy and avoids
circular re-implementation:

* :func:`text_only_model_call` — run a single model call with no
  tools, collecting the response text and usage. Used by Self-Refine
  (critic / refiner), Reflexion (evaluator / reflector),
  Plan-and-Execute (planner / replanner), Router (classifier), and
  any other architecture that needs a one-shot structured LLM call.
* :func:`add_usage` — sum two :class:`Usage` records.
* :func:`budget_gate` — the canonical pre-step budget check
  (``allows_step`` with ``user_id`` forwarding + legacy fallback,
  blocked/warn event construction, session interruption marking).
  ONE implementation so per-user budget caps can't silently drift
  out of sync between architectures.
* :func:`consume_usage` — the canonical post-model-call accounting
  (``budget.consume`` with ``user_id`` + legacy fallback, cumulative
  usage rollup, optional turn increment).
* :func:`parse_fenced_json` / :func:`strip_markdown_fences` —
  tolerant JSON parsing of model output that may be wrapped in
  markdown code fences. Used by every architecture with a
  structured-output planner / coordinator / critic step.
* :func:`run_single_tool` — the gated tool executor shared by ReAct
  and ReWOO: hooks.pre_tool → permissions.check → approval handler
  → (timeout-bounded) tool host call → hooks.post_tool. Any
  architecture that executes model-planned tool calls MUST route
  through this so destructive tools hit the same gates everywhere.
* :func:`run_gated_tool` — :func:`run_single_tool` wrapped with the
  tool_call / tool_result audit-log writes.
* :func:`parse_score` — extract a 0-1 confidence number from
  free-form evaluator output. Used by Reflexion and Tree of Thoughts;
  any architecture with an evaluator step.
* :class:`SubagentInvocation` — run a sub-:class:`Agent` and stream
  its events through to the parent's generator while capturing the
  final :class:`RunResult` separately. Used by Swarm, Supervisor,
  Router, ActorCritic, Debate, and Blackboard so the inner agent's
  ``MODEL_CHUNK`` / ``TOOL_CALL`` / ``TOOL_RESULT`` events surface
  in the outermost ``agent.stream(...)`` consumer.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import inspect
import itertools
import json
import logging
import math
import re
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NoReturn

import anyio
from pydantic import BaseModel

from ..core._deprecation import warn_legacy_protocol
from ..core._guard import charge_guard, cleared, guard_status, run_guard_var, stops_while_asking
from ..core.context import RunContext, _tool_gate_var, get_run_context
from ..core.streaming import stream_from
from ..core.types import (
    TRUNCATED_FINISH_REASONS,
    Event,
    Message,
    PermissionDecision,
    Role,
    ToolCall,
    ToolDef,
    ToolResult,
    Usage,
)
from ..guardrails.base import apply_guardrails
from ..observability.semconv import set_span_attributes, tool_attrs
from ..security.audit import AuditLog, wants_full_transcripts
from ..studio import _hooks as _studio
from .base import (
    ApprovalDecision,
    Dependencies,
    partial_usage_sink_var,
    tool_spend_sink_var,
)

if TYPE_CHECKING:
    from ..agent.api import Agent
    from ..core.protocols import Model
    from ..tools.registry import Tool
    from .base import AgentSession

# Module-level singleton no-op async context manager.
# ``contextlib.nullcontext`` implements both the sync and async
# protocols (since Python 3.10), so we can reuse a single instance
# everywhere a hot path wants to *maybe* enter a telemetry span via
# ``async with (_NULL_CTX if fast else tel.trace(...)):``.
_NULL_CTX: contextlib.nullcontext[None] = contextlib.nullcontext()


@functools.lru_cache(maxsize=1024)
def _function_accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        # No introspectable signature (some builtins / C callables):
        # assume the current protocol.
        return True
    param = params.get(name)
    if param is not None:
        return param.kind is not inspect.Parameter.POSITIONAL_ONLY
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def accepts_kwarg(fn: Any, name: str) -> bool:
    """Whether callable ``fn`` can be called with keyword ``name``.

    How the framework tells a current protocol implementation from a
    legacy one that predates a keyword (``user_id=`` on budgets, hooks,
    permissions, audit logs, memory): by looking at the signature, not
    by calling it and catching ``TypeError``. The catch-and-retry probe
    ran the callee TWICE whenever the ``TypeError`` came from a bug
    inside it, and hid that bug behind the second call. Results are
    cached per underlying function.
    """
    target = getattr(fn, "__func__", fn)
    try:
        return _function_accepts_kwarg(target, name)
    except TypeError:  # unhashable callable: inspect without the cache
        return bool(_function_accepts_kwarg.__wrapped__(target, name))


def raise_from_task_group(group: BaseExceptionGroup[BaseException]) -> NoReturn:
    """Re-raise what a task group of tool dispatches failed with as a
    plain exception.

    A task group raises an ``ExceptionGroup`` even when a single task
    failed, so ``agent.run()`` surfaced ``ExceptionGroup('unhandled
    errors in a TaskGroup', [ConnectionError(...)])`` and a caller's
    ``except ConnectionError`` never matched. One failure is raised as
    itself. Several (parallel calls that all hit the same broken
    dependency) raise the first, chained ``from`` the group so the
    others stay visible in the traceback. A non-``Exception`` leaf
    (``KeyboardInterrupt``) takes precedence.
    """
    leaves: list[BaseException] = []
    stack: list[BaseException] = [group]
    while stack:
        exc = stack.pop(0)
        if isinstance(exc, BaseExceptionGroup):
            stack[0:0] = list(exc.exceptions)
        else:
            leaves.append(exc)
    if not leaves:
        raise group
    chosen = next((e for e in leaves if not isinstance(e, Exception)), leaves[0])
    if len(leaves) == 1:
        raise chosen from None
    raise chosen from group


class _StandInKey:
    """A secrets backend that answers every lookup with a placeholder,
    so a role-model spec can be checked before the Agent's own secrets
    are bound."""

    def lookup_sync(self, ref: str) -> str | None:
        return "unbound-role-model-key"

    async def lookup(self, ref: str) -> str | None:
        return self.lookup_sync(ref)


def resolve_role_model(spec: str | Model | None) -> Model | None:
    """Resolve a per-role model kwarg (``planner_model=`` etc.).

    Architectures let callers assign a *different* model to an
    internal role — e.g. a Haiku-class scorer for
    ``TreeOfThoughts(evaluator_model=...)`` while ``deps.model``
    stays on the frontier model. Accepts the same forms as
    ``Agent(model=)``: a spec string (``"claude-haiku-4-5"``), a
    ``Model`` instance (incl. ``RetryingModel`` / ``FallbackModel``
    wrappers — role models are NOT auto-wrapped with retries, same
    convention as the ``run_until`` checker), or ``None`` meaning
    "use the agent's main model".

    A spec string is resolved here (so a bad spec fails at
    construction) and remembered: the Agent that owns the architecture
    rebuilds it with its ``secrets=`` backend (see
    :func:`bind_role_model_secrets`), so the role model authenticates
    like the main model instead of falling back to the environment.
    The import is lazy to avoid the agent<->architecture module cycle.
    """
    if spec is None or not isinstance(spec, str):
        return spec
    from ..agent.api import _resolve_model  # lazy, cycle-safe

    try:
        model = _resolve_model(spec)
    except Exception:  # noqa: BLE001 — a bad spec raises again below
        # The provider key may live only in the Agent's secrets backend,
        # which isn't bound yet (an OpenAI client needs its key when it
        # is built). Check the spec with a stand-in key; the Agent
        # rebuilds the model with its real secrets.
        model = _resolve_model(spec, secrets=_StandInKey())
    try:
        model._loom_role_spec = spec  # type: ignore[attr-defined]
    except (AttributeError, TypeError):  # slotted / frozen model classes
        pass
    return model


def bind_role_model_secrets(architecture: Any, secrets: Any) -> None:
    """Rebuild the role models ``architecture`` resolved from spec
    strings (and those of architectures it wraps, such as
    ``SelfRefine(base=...)``) with the owning Agent's secrets."""
    from ..agent.api import _resolve_model  # lazy, cycle-safe

    seen: set[int] = set()

    def visit(obj: Any) -> None:
        if id(obj) in seen or not hasattr(obj, "__dict__"):
            return
        seen.add(id(obj))
        for name, value in list(vars(obj).items()):
            spec = getattr(value, "_loom_role_spec", None)
            if isinstance(spec, str):
                rebuilt = _resolve_model(spec, secrets=secrets)
                try:
                    rebuilt._loom_role_spec = spec  # type: ignore[attr-defined]
                except (AttributeError, TypeError):
                    pass
                setattr(obj, name, rebuilt)
            elif hasattr(value, "run") and hasattr(value, "declared_workers"):
                visit(value)

    visit(architecture)


async def text_only_model_call(
    deps: Dependencies,
    step_name: str,
    messages: list[Message],
    model: Model | None = None,
    *,
    output_schema: Any | None = None,
) -> tuple[str, Usage]:
    """Run a single text-only model call (no tools exposed).

    Returns ``(text, usage)``. Used for one-shot structured prompts
    (critique, evaluation, classification, planning, synthesis).

    Mirrors ReAct's model-call paths:

    * **Non-streaming fast path** — when nobody is reading from
      ``agent.stream()`` and the adapter exposes ``complete()``,
      prefer the single-shot call (no SSE overhead, no per-chunk
      allocations). Journaled via ``runtime.step`` unless
      ``deps.fast_runtime`` lets us inline.
    * **Streaming path** — journaled ``runtime.stream_step`` so
      replays are deterministic.

    ``deps.prompt_caching`` is always forwarded so adapters can apply
    ``cache_control`` markers / cache keys on these calls too.

    ``model`` overrides which model handles the call; it defaults to
    ``deps.model`` so existing callers are unchanged. The
    :class:`~loomflow.GoalStopHook` passes ``deps.goal_checker`` here so
    a cheap checker model can judge the stop condition.

    ``output_schema`` lets final-answer-producing call sites (ReWOO
    solver, Plan-and-Execute synthesizer, SelfRefine refiner) forward
    ``deps.output_schema`` so native structured-output adapters can
    constrain the response. Defaults to ``None`` — intermediate calls
    (critics, planners, classifiers) must NOT be schema-constrained.
    """
    mdl = model if model is not None else deps.model
    with _studio.text_call(
        step_name, mdl, messages, effort=deps.effort, output_schema=output_schema
    ) as recorded:
        text, usage = await _text_only_model_call(
            deps, step_name, messages, mdl, recorded, output_schema=output_schema
        )
        recorded.done(text=text, usage=usage)
    return text, usage


async def _text_only_model_call(
    deps: Dependencies,
    step_name: str,
    messages: list[Message],
    mdl: Model,
    recorded: Any,
    *,
    output_schema: Any | None,
) -> tuple[str, Usage]:
    if not deps.streaming and hasattr(mdl, "complete"):
        if deps.fast_runtime:
            text, _tool_calls, usage, _finish_reason = await mdl.complete(
                messages,
                tools=None,
                output_schema=output_schema,
                effort=deps.effort,
                strict_effort=deps.strict_effort,
                prompt_caching=deps.prompt_caching,
            )
        else:
            text, _tool_calls, usage, _finish_reason = (
                await deps.runtime.step(  # type: ignore[func-returns-value]
                    step_name,
                    recorded.track(mdl.complete),
                    messages,
                    tools=None,
                    output_schema=output_schema,
                    effort=deps.effort,
                    strict_effort=deps.strict_effort,
                    prompt_caching=deps.prompt_caching,
                )
            )
        return text, usage

    text_parts: list[str] = []
    usage = Usage()

    chunks = deps.runtime.stream_step(
        step_name,
        recorded.track(mdl.stream),
        messages,
        tools=None,
        output_schema=output_schema,
        effort=deps.effort,
        strict_effort=deps.strict_effort,
        prompt_caching=deps.prompt_caching,
    )
    async for chunk in chunks:
        recorded.chunk(chunk)
        if chunk.kind == "text" and chunk.text is not None:
            text_parts.append(chunk.text)
        elif chunk.kind == "finish" and chunk.usage is not None:
            usage = chunk.usage

    return "".join(text_parts), usage


# ---------------------------------------------------------------------------
# Task context for architectures that plan / answer with one-shot calls
# (Plan-and-Execute, ReWOO, Tree of Thoughts, Router's classifier).
# ---------------------------------------------------------------------------


async def build_task_context(
    deps: Dependencies, session: AgentSession, prompt: str
) -> list[Message]:
    """What ReAct starts a run with — the agent's instructions, working
    memory, recall, this conversation's history and the task — as
    messages a text-only call can send.

    The last message is the task itself. Tool calls and results in the
    history are left out: providers refuse them in a call that offers
    no tools. Build it once per run and pass it to
    :func:`with_role_prompt` for each call.
    """
    from .react import _build_seed_messages  # lazy: react imports helpers

    if session.messages:
        # Restored from a checkpoint: the transcript is the context.
        seeded = [*session.messages, Message(role=Role.USER, content=prompt)]
    else:
        seeded = await _build_seed_messages(deps, session.instructions, prompt)
    context: list[Message] = []
    for message in seeded[:-1]:
        if message.role == Role.TOOL or not message.content.strip():
            continue
        if message.tool_calls:
            message = message.model_copy(update={"tool_calls": ()})
        context.append(message)
    return [*context, seeded[-1]]


def with_role_prompt(
    context: list[Message],
    role_prompt: str,
    content: str | None = None,
    *,
    final: bool = False,
) -> list[Message]:
    """Messages for one role's call: the agent's own instructions and
    memory first, ``role_prompt`` as the last system message (so its
    output format has the last word), the conversation so far, then
    ``content`` (default: the task itself).

    Pass ``final=True`` for the call that writes the user's answer.
    Any other call drops the ``output_schema`` directive from the
    instructions: a planner must answer with its plan, not with the
    final JSON object.
    """
    system = [m for m in context[:-1] if m.role == Role.SYSTEM]
    history = [m for m in context[:-1] if m.role != Role.SYSTEM]
    if not final:
        system = [
            m.model_copy(update={"content": stripped})
            for m in system
            if (stripped := _without_schema_directive(m.content)).strip()
        ]
    task = context[-1]
    if content is not None:
        task = task.model_copy(update={"content": content})
    return [*system, Message(role=Role.SYSTEM, content=role_prompt), *history, task]


def _without_schema_directive(instructions: str) -> str:
    from ..agent.api import _SCHEMA_DIRECTIVE_TEMPLATE  # lazy, cycle-safe

    head, tail = _SCHEMA_DIRECTIVE_TEMPLATE.split("{schema_json}")
    start = instructions.find(head)
    if start < 0:
        return instructions
    end = instructions.find(tail, start)
    rest = instructions[end + len(tail):] if end >= 0 else ""
    return instructions[:start] + rest


# ---------------------------------------------------------------------------
# Budget helpers — ONE implementation of the allows_step / consume
# dance so per-user caps can't silently drift between architectures.
# ---------------------------------------------------------------------------


async def budget_gate(
    deps: Dependencies, session: AgentSession
) -> tuple[bool, list[Event]]:
    """Canonical pre-step budget check.

    Returns ``(blocked, events)``. Callers yield the returned events
    and stop iterating when ``blocked`` is True (``session.interrupted``
    / ``interruption_reason`` are already set by then).

    Always forwards ``deps.context.user_id`` to ``allows_step`` so
    per-user budget caps fire in EVERY architecture; legacy budget
    impls that predate the kwarg (told apart by signature, see
    :func:`accepts_kwarg`) are called without it. Skipped entirely on
    the ``fast_budget`` path (``NoBudget`` returns OK unconditionally).

    Also the per-tenant QPS choke point (G5): when a rate limiter is
    wired (``deps.fast_rate_limit`` False), ``acquire`` runs BEFORE
    the budget check and independently of ``fast_budget``, so a
    ``NoBudget`` agent is still paced. Throttle mode blocks here via
    ``anyio.sleep`` until a token frees up; raise mode lets
    :class:`~loomflow.core.errors.RateLimitExceeded` propagate to
    the caller.
    """
    if (spent_out := guard_status()) is not None:
        # The cap over the whole run, sub-agents included (core/_guard.py).
        session.interrupted = True
        session.interruption_reason = f"budget:{spent_out.reason}"
        return True, [Event.budget_exceeded(session.id, spent_out)]
    if not deps.fast_rate_limit and deps.rate_limiter is not None:
        await deps.rate_limiter.acquire(user_id=deps.context.user_id)
    if deps.fast_budget:
        return False, []
    if accepts_kwarg(deps.budget.allows_step, "user_id"):
        status = await deps.budget.allows_step(
            user_id=deps.context.user_id
        )
    else:
        # Legacy budget impls without the user_id kwarg.
        status = await deps.budget.allows_step()
    if status.blocked:
        session.interrupted = True
        session.interruption_reason = f"budget:{status.reason}"
        if not deps.fast_telemetry:
            await deps.telemetry.emit_metric(
                "loom.budget.exceeded",
                1,
                reason=status.reason,
            )
        return True, [Event.budget_exceeded(session.id, status)]
    if status.warn:
        return False, [Event.budget_warning(session.id, status)]
    return False, []


async def consume_usage(
    deps: Dependencies,
    session: AgentSession,
    usage: Usage,
    *,
    count_turn: bool = True,
) -> None:
    """Canonical post-model-call accounting.

    ``budget.consume`` with ``user_id`` forwarding (+ legacy
    fallback), cumulative-usage rollup on the session, and — for
    architectures that count each helper model call as a turn —
    the turn increment. ReAct increments its turn counter at the
    top of its loop, so it passes ``count_turn=False``.
    """
    charge_guard(usage)
    if not deps.fast_budget:
        await charge_budget(deps.budget, usage, user_id=deps.context.user_id)
    session.cumulative_usage = add_usage(session.cumulative_usage, usage)
    if count_turn:
        session.turns += 1


def usage_from_result_dict(result: Mapping[str, Any]) -> Usage:
    """Convert a ``RunResult``-shaped dict (``SubagentInvocation
    .result``) into a :class:`Usage`.

    Mind the field-name swap: RunResult dicts use ``tokens_in`` /
    ``tokens_out`` / ``cached_tokens_in`` while ``Usage`` uses
    ``input_tokens`` / ``output_tokens`` / ``cached_input_tokens``
    — the rest line up.
    """
    return Usage(
        input_tokens=int(result.get("tokens_in", 0) or 0),
        cached_input_tokens=int(
            result.get("cached_tokens_in", 0) or 0
        ),
        cache_write_tokens=int(
            result.get("cache_write_tokens", 0) or 0
        ),
        output_tokens=int(result.get("tokens_out", 0) or 0),
        cost_usd=float(result.get("cost_usd", 0) or 0),
    )


async def consume_worker_usage(
    deps: Dependencies,
    worker: Any,
    usage: Usage,
) -> None:
    """Charge a completed sub-agent's spend against the PARENT budget.

    Budget-only counterpart of :func:`consume_usage`. Multi-agent
    architectures roll a worker's usage into
    ``session.cumulative_usage`` via ``SubagentInvocation(
    rollup_into=session)`` (or an inline ``add_usage``), so calling
    :func:`consume_usage` here would double-count the session
    totals — this helper touches ONLY ``deps.budget``.

    Skipped when:

    * ``deps.fast_budget`` — parent budget is ``NoBudget``.
    * the worker :class:`Agent` shares the parent's budget INSTANCE
      — the worker's own run already consumed against it, and
      charging again here would double-bill.
    * the usage is all-zero (nothing to charge).
    """
    if deps.fast_budget:
        return
    if getattr(worker, "budget", None) is deps.budget:
        return
    if not (
        usage.input_tokens
        or usage.cached_input_tokens
        or usage.output_tokens
        or usage.cost_usd
    ):
        return
    await charge_budget(deps.budget, usage, user_id=deps.context.user_id)


async def charge_budget(
    budget: Any, usage: Usage, *, user_id: str | None
) -> None:
    """``budget.consume`` with ``user_id`` forwarding; legacy impls
    without the kwarg (told apart by signature) are called without."""
    if accepts_kwarg(budget.consume, "user_id"):
        await budget.consume(
            tokens_in=usage.input_tokens,
            tokens_out=usage.output_tokens,
            cost_usd=usage.cost_usd,
            user_id=user_id,
        )
    else:
        await budget.consume(
            tokens_in=usage.input_tokens,
            tokens_out=usage.output_tokens,
            cost_usd=usage.cost_usd,
        )


# ---------------------------------------------------------------------------
# Fenced-JSON parsing — shared by every architecture that asks the
# model for structured JSON and needs to tolerate markdown fences.
# ---------------------------------------------------------------------------


def strip_markdown_fences(text: str) -> str:
    """Strip a wrapping markdown code fence (```/```json) if present."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        while lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def fill_template(template: str, **values: Any) -> str:
    """``template.format(**values)``, or — when the template has other
    braces, such as a JSON example a user put in a custom prompt —
    just its ``{name}`` placeholders replaced, other text untouched."""
    try:
        return template.format(**values)
    except (KeyError, IndexError, ValueError):
        out = template
        for name, value in values.items():
            out = out.replace("{" + name + "}", str(value))
        return out


_FENCE_RE = re.compile(r"```[\w+-]*[ \t]*\n(.*?)```", re.DOTALL)
# Candidate start positions tried when JSON sits inside prose; bounds
# the work on long replies full of braces.
_MAX_JSON_STARTS = 64


def parse_fenced_json(text: str) -> Any | None:
    """The JSON value a model reply carries, or ``None``.

    Tries the whole reply (with a wrapping code fence stripped), then
    each fenced code block, then the first ``{`` / ``[`` in the prose
    that starts a complete JSON value — so "Here is my review:
    ```json {...}```" and "{...} Let me know if ..." both parse.
    Callers decide what a failed parse means (empty plan, no-op
    coordinator decision, zero-score critique, ...).
    """
    try:
        return json.loads(strip_markdown_fences(text))
    except (json.JSONDecodeError, ValueError):
        pass
    for block in _FENCE_RE.findall(text):
        try:
            return json.loads(block)
        except (json.JSONDecodeError, ValueError):
            continue
    decoder = json.JSONDecoder()
    starts = (i for i, ch in enumerate(text) if ch in "{[")
    for _, i in zip(range(_MAX_JSON_STARTS), starts, strict=False):
        try:
            value, _end = decoder.raw_decode(text, i)
        except (json.JSONDecodeError, ValueError):
            continue
        return value
    return None


# ---------------------------------------------------------------------------
# Gated tool execution — shared by ReAct and ReWOO (and any future
# architecture that executes model-planned tool calls). Hooks →
# permissions → approval handler → journaled + timeout-bounded tool
# host call → post-hook, with audit-log writes in the *_gated_*
# wrapper. ONE implementation so a destructive tool hits the same
# gates and audit trail regardless of which architecture planned it.
# ---------------------------------------------------------------------------


_DEFAULT_REPR_RE = re.compile(r"^<.* object at 0x[0-9a-fA-F]+>$", re.DOTALL)


def _json_fallback(value: Any) -> Any:
    """``json.dumps(default=)`` for the values tools actually return."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, set | frozenset | tuple):
        return list(value)
    if isinstance(value, bytes | bytearray):
        return bytes(value).decode("utf-8", "replace")
    text = str(value)
    if _DEFAULT_REPR_RE.match(text):
        # ``<pkg.Thing object at 0x10f3...>``: the address is noise and
        # tells the model nothing; keep the type name.
        cls = type(value)
        return f"<{cls.__module__}.{cls.__qualname__} object>"
    return text


def render_tool_output(output: Any) -> str:
    """The text of a successful tool result as the model sees it.

    Strings pass through; ``dict`` / ``list`` / ``tuple`` / Pydantic
    models / dataclasses are sent as JSON (a Python ``repr`` —
    ``{'ok': True, 'items': None}`` — is not something a model, or
    anything downstream parsing its echo, should have to read). Other
    scalars use ``str()``. Values JSON can't carry fall back to
    ``str()``, with the type name instead of a memory address.
    """
    if isinstance(output, str):
        return output
    structured = isinstance(output, dict | list | tuple | BaseModel) or (
        dataclasses.is_dataclass(output) and not isinstance(output, type)
    )
    if structured:
        try:
            return json.dumps(
                _json_fallback(output)
                if not isinstance(output, dict | list | tuple)
                else output,
                default=_json_fallback,
                ensure_ascii=False,
            )
        except (TypeError, ValueError):
            pass  # circular / non-string keys: fall through to str()
    fallback = _json_fallback(output)
    return fallback if isinstance(fallback, str) else str(output)


def tool_result_payload(
    *,
    call: ToolCall,
    result: ToolResult,
    turn: int,
    audit_log: AuditLog | None,
) -> dict[str, Any]:
    """Build the ``tool_result`` audit payload, adding the result
    body when a :class:`FullTranscriptAuditLog` is wired."""
    payload: dict[str, Any] = {
        "tool": call.tool,
        "call_id": result.call_id,
        "ok": result.ok,
        "denied": result.denied,
        "error": result.error,
        "reason": result.reason,
        "turn": turn,
    }
    if wants_full_transcripts(audit_log):
        payload["output"] = result.output
        payload["duration_ms"] = result.duration_ms
    return payload


async def audit(
    audit_log: AuditLog | None,
    session_id: str,
    actor: str,
    action: str,
    payload: dict[str, Any],
    *,
    user_id: str | None = None,
) -> None:
    """Append an audit entry, tolerating legacy AuditLog impls."""
    if audit_log is None:
        return
    if accepts_kwarg(audit_log.append, "user_id"):
        await audit_log.append(
            session_id=session_id,
            actor=actor,
            action=action,
            payload=payload,
            user_id=user_id,
        )
    else:
        # Legacy AuditLog impls without the user_id kwarg.
        warn_legacy_protocol("AuditLog", "append")
        await audit_log.append(
            session_id=session_id,
            actor=actor,
            action=action,
            payload=payload,
        )


_APPROVAL_ACTIONS = frozenset(
    {"allow", "deny", "edit", "remember_allow", "remember_deny"}
)


async def _resolve_ask_decision(
    call: ToolCall,
    handler: Any,  # ApprovalHandler | None — Any keeps the import flat
    user_id: str | None,
    *,
    approval_memory: dict[tuple[str | None, str], bool] | None = None,
) -> tuple[bool, ToolCall, str | None]:
    """Translate a ``Decision.ask_`` permissions outcome into an
    allow/deny by invoking the registered approval handler.

    Returns ``(approved, call, reason)``. ``call`` is the (possibly
    edited) tool call to execute — identical to the input unless the
    handler returned ``ApprovalDecision(action="edit")``, in which
    case its ``args`` are replaced by the handler's ``edited_args``.
    ``reason`` is the handler-supplied explanation (deny messages /
    audit), ``None`` when the handler gave none.

    Handler return shapes (G8):

    * ``bool`` — legacy allow/deny, 100% back-compat.
    * an action name (``"allow"``, ``"deny"``, ...) — same as the
      matching :class:`~loomflow.architecture.base.ApprovalDecision`.
    * :class:`~loomflow.architecture.base.ApprovalDecision` — rich
      actions: ``allow`` / ``deny`` / ``edit`` (swap args, proceed as
      allowed) / ``remember_allow`` / ``remember_deny`` (decide and
      cache under ``(user_id, tool_name)`` in ``approval_memory`` so
      the handler is not re-invoked for the same user + tool this
      run).

    ``approval_memory`` (when not ``None``) is consulted BEFORE the
    handler; a remembered decision short-circuits entirely.

    Fail-closed: no handler wired, a raising handler, or an
    unrecognised decision shape all resolve to deny — a buggy
    approval flow never silently green-lights a tool the policy
    explicitly wanted gated.
    """
    log = logging.getLogger("loomflow.architecture.helpers")
    memory_key = (user_id, call.tool)
    if approval_memory is not None and memory_key in approval_memory:
        remembered = approval_memory[memory_key]
        return (
            remembered,
            call,
            None if remembered else "denied by remembered decision",
        )
    if handler is None:
        return False, call, None
    try:
        decision = await handler(call, user_id)
    except Exception as exc:  # noqa: BLE001 — defensive: handlers
        # may raise from UI plumbing / network failures. We must
        # not turn a buggy approval flow into a permissive one.
        log.warning(
            "approval_handler raised for tool=%s; treating as deny: %s",
            call.tool,
            exc,
        )
        return False, call, None

    if isinstance(decision, bool):
        return decision, call, None
    if isinstance(decision, str) and decision in _APPROVAL_ACTIONS:
        decision = ApprovalDecision(action=decision)  # type: ignore[arg-type]
    if not isinstance(decision, ApprovalDecision):
        # ``"deny"`` or ``{"approved": False}`` are truthy: reading
        # them with ``bool()`` approved the call. Only ``True``, an
        # action name or an ApprovalDecision can allow.
        log.warning(
            "approval_handler returned %r for tool=%s (expected bool, "
            "action name or ApprovalDecision); treating as deny",
            decision,
            call.tool,
        )
        return False, call, None

    # Widen to ``str``: the Literal annotation on the dataclass is not
    # enforced at runtime, so a handler CAN hand back a bogus action —
    # the final fail-closed branch below must stay reachable.
    action: str = decision.action
    if action == "allow":
        return True, call, decision.reason
    if action == "deny":
        return False, call, decision.reason
    if action == "edit":
        if decision.edited_args is not None:
            call = call.model_copy(
                update={"args": dict(decision.edited_args)}
            )
        return True, call, decision.reason
    if action == "remember_allow":
        if approval_memory is not None:
            approval_memory[memory_key] = True
        return True, call, decision.reason
    if action == "remember_deny":
        if approval_memory is not None:
            approval_memory[memory_key] = False
        return False, call, decision.reason
    # Unrecognised action (should be unreachable given the Literal
    # type) — fail closed.
    log.warning(
        "approval_handler returned unknown action %r for tool=%s; "
        "treating as deny",
        action,
        call.tool,
    )
    return False, call, decision.reason


async def run_single_tool(
    deps: Dependencies,
    call: ToolCall,
    *,
    turn: int,
    slot: int,
    step_name: str | None = None,
    destructive_map: Mapping[str, bool] | None = None,
    tool_defs: Mapping[str, ToolDef] | None = None,
) -> ToolResult:
    """Hooks → permission → journaled tool host call → post-hook.

    Layers (hooks / permissions / runtime / telemetry) are skipped
    when their corresponding ``fast_*`` flag on ``deps`` is set —
    e.g. ``AllowAll`` permissions short-circuit the ``check`` call,
    an empty ``HookRegistry`` short-circuits ``pre_tool`` /
    ``post_tool`` dispatch, and ``InProcRuntime`` lets us inline
    the tool host call (skipping idempotency-key derivation).

    ``step_name`` names the ``runtime.step`` for journaled replay;
    defaults to the ReAct-shaped ``tool_call_{turn}_{slot}``.
    Architectures with their own deterministic naming (ReWOO's
    ``rewoo_step_{id}``) pass it explicitly.

    ``destructive_map`` (``{tool_name: destructive}``) lets callers
    who already fetched ``list_tools()`` this turn stamp the
    destructive flag without a second round-trip to the tool host;
    when ``None`` we fall back to fetching the defs here.

    ``tool_defs`` (``{tool_name: ToolDef}``, same source) supplies the
    tool's own ``timeout`` override and whether a timeout can actually
    stop it.

    ``deps.tool_timeout_s`` (or the tool's ``@tool(timeout=...)``)
    bounds the actual tool execution — a stuck tool becomes a
    ``ToolResult.error_`` the model can react to instead of hanging
    the whole run.

    A call whose arguments the model adapter could not use
    (:attr:`ToolCall.args_error` — invalid or cut-off JSON) is never
    executed: it returns a tool error straight away, before hooks,
    permissions or an approval prompt.
    """
    started = anyio.current_time()
    result: ToolResult
    if call.args_error is not None:
        result = ToolResult.error_(
            call.id,
            f"invalid tool call: {call.args_error}. The tool was NOT run. "
            "Call it again with complete, valid JSON arguments.",
        )
        _studio.tool_refused(call, result)
        return result
    tool_def = tool_defs.get(call.tool) if tool_defs is not None else None

    tool_trace: contextlib.AbstractAsyncContextManager[Any] = (
        _NULL_CTX
        if deps.fast_telemetry
        else deps.telemetry.trace(
            "loom.tool",
            tool=call.tool,
            call_id=call.id,
            turn=turn,
            **tool_attrs(call.tool, call_id=str(call.id)),
        )
    )

    async with tool_trace as tool_span:
        # Studio: the arguments now, so a cancelled call has them.
        recorded = _studio.tool_started(call)
        run_user_id = deps.context.user_id
        # Stamp ``call.destructive`` from the tool host BEFORE any
        # permission check. Background: ``ToolCall.destructive``
        # defaults to False, and model adapters (openai, anthropic)
        # construct ToolCall from the model's tool_use response
        # without consulting the original Tool's ``destructive``
        # flag — so a call to a ``destructive=True`` tool would
        # arrive at permissions.check with ``destructive=False`` and
        # auto-approve, bypassing the approval handler entirely.
        # Tool.to_def() now propagates the flag (registry.py), so
        # any well-behaved adapter could stamp it themselves; this
        # block is the defensive backstop that fixes the bug for
        # adapters (current OpenAI/Anthropic ones included) that
        # don't. Prefer the caller-supplied ``destructive_map``
        # (built once per turn from an already-fetched list_tools)
        # over a fresh round-trip to the tool host.
        if not call.destructive:
            if destructive_map is not None:
                if destructive_map.get(call.tool, False):
                    call = call.model_copy(update={"destructive": True})
            else:
                try:
                    defs = await deps.tools.list_tools()
                    for d in defs:
                        if d.name != call.tool:
                            continue
                        if tool_def is None:
                            tool_def = d
                        if d.destructive:
                            call = call.model_copy(
                                update={"destructive": True}
                            )
                        break
                except Exception as exc:  # noqa: BLE001 — host may be flaky; never crash here
                    # FAIL CLOSED. If we can't fetch the tool defs we
                    # don't know whether this tool is destructive —
                    # letting the call proceed as destructive=False
                    # would silently skip the ask/approval gate for a
                    # possibly-destructive tool. Stamping True routes
                    # it through the approval handler; the worst case
                    # of the wrong polarity is an unnecessary
                    # approval prompt, not an ungated destructive
                    # call.
                    logging.getLogger(
                        "loomflow.architecture.helpers"
                    ).warning(
                        "list_tools() failed while stamping the "
                        "destructive flag for tool=%s; failing "
                        "closed (treating call as destructive): %s",
                        call.tool,
                        exc,
                    )
                    call = call.model_copy(
                        update={"destructive": True}
                    )
        if deps.fast_hooks:
            hook_decision: PermissionDecision = PermissionDecision.allow_()
        else:
            if accepts_kwarg(deps.hooks.pre_tool, "user_id"):
                hook_decision = await deps.hooks.pre_tool(
                    call, user_id=run_user_id
                )
            else:
                # Legacy HookHost without the kwarg. Warn once
                # per-process so callers know to add it.
                warn_legacy_protocol("HookHost", "pre_tool")
                hook_decision = await deps.hooks.pre_tool(call)

        if hook_decision.deny:
            result = ToolResult.denied_(
                call.id, hook_decision.reason or "denied by hook"
            )
            set_span_attributes(tool_span, {"loom.permission": "denied by hook"})
        else:
            if deps.fast_permissions:
                # AllowAll always allows — skip the dataclass round-trip.
                perm: PermissionDecision = PermissionDecision.allow_()
            else:
                if accepts_kwarg(deps.permissions.check, "user_id"):
                    perm = await deps.permissions.check(
                        call, context={}, user_id=run_user_id
                    )
                else:
                    # Legacy Permissions without the kwarg. Warn
                    # once per-process so callers know to add it.
                    warn_legacy_protocol("Permissions", "check")
                    perm = await deps.permissions.check(call, context={})
            # Decide whether to execute, then either set a deny
            # result here or fall into the execute-and-post-hook
            # block below. ``execute_call`` stays True only when
            # every gate (deny / ask) approved.
            execute_call = True
            guard = run_guard_var.get()
            policy_asked = False  # a policy's "ask" the guard's person answers
            # An ``ask`` from permissions ALWAYS routes through the
            # approval handler. The hook layer cannot pre-approve it:
            # ``HookRegistry.pre_tool`` is "first deny wins, otherwise
            # allow", so its ``allow_()`` is a no-opinion default —
            # never an explicit approval. An earlier version treated
            # that default as explicit whenever ANY hook was attached
            # (``not fast_hooks and hook_decision.allow``), which
            # silently disabled the approval gate for every agent with
            # a hook registered — destructive writes/edits/bash ran
            # ungated. Hooks influence the gate by DENYING only.
            # The decision on the span (no arguments, no content):
            # allow, deny, or ask plus what the approver decided.
            set_span_attributes(tool_span, {
                "loom.permission": "deny" if perm.deny else "ask" if perm.ask else "allow",
                "loom.permission.reason": perm.reason,
            })
            if perm.deny:
                result = ToolResult.denied_(
                    call.id, perm.reason or "denied by policy"
                )
                execute_call = False
            elif perm.ask and guard is not None and guard.answers_for(deps.approval_handler):
                policy_asked = True
            elif perm.ask:
                # Permissions returned ``ask`` — route the decision
                # through the configured approval handler. When no
                # handler is wired, fall back to a deny so the agent
                # never silently bypasses the approval gate.
                # ``_resolve_ask_decision`` handles the G8 rich shapes
                # (edit-args, remember-decision) and returns the
                # possibly-edited call to execute.
                original_call = call
                with _studio.waiting(recorded):
                    approved, call, ask_reason = await _resolve_ask_decision(
                        call,
                        deps.approval_handler,
                        run_user_id,
                        approval_memory=deps.approval_memory,
                    )
                set_span_attributes(tool_span, {
                    "loom.approval": "approved" if approved else "declined",
                    "loom.approval.edited": call is not original_call or None,
                })
                if not approved:
                    result = ToolResult.denied_(
                        call.id,
                        ask_reason
                        or perm.reason
                        or (
                            "approval required; no approver"
                            if deps.approval_handler is None
                            else "approval declined"
                        ),
                    )
                    execute_call = False
                elif call is not original_call:
                    _studio.tool_edited(call)
                if approved and call is not original_call and not deps.fast_audit:
                    # The approval handler edited the args — leave an
                    # explicit audit entry so the trail reflects the
                    # call that actually executed, not just the
                    # model-planned one recorded by ``run_gated_tool``.
                    await audit(
                        deps.audit_log,
                        deps.context.session_id or "",
                        "user",
                        "tool_call_edited",
                        {
                            "tool": call.tool,
                            "call_id": call.id,
                            "args": dict(call.args),
                            "original_args": dict(original_call.args),
                            "turn": turn,
                        },
                        user_id=run_user_id,
                    )
            if execute_call and guard is not None:
                # Last, on the arguments that would run: it can only refuse.
                waits = guard.asks_about(call, policy_asked=policy_asked) is not None
                with _studio.waiting(recorded if waits else None):
                    asked, refusal = await guard.review(
                        call, policy_asked=policy_asked, policy_reason=perm.reason
                    )
                if asked:
                    set_span_attributes(tool_span, {
                        "loom.approval": "approved" if refusal is None else "declined",
                    })
                if refusal is not None:
                    result = ToolResult.denied_(call.id, refusal)
                    execute_call = False
            if execute_call:
                resolved_step = (
                    step_name
                    if step_name is not None
                    else f"tool_call_{turn}_{slot}"
                )
                # The tool's own ``@tool(timeout=...)`` wins over the
                # agent default; ``inf`` means "no cap for this tool".
                timeout_s = deps.tool_timeout_s
                if tool_def is not None and tool_def.timeout is not None:
                    timeout_s = (
                        None
                        if math.isinf(tool_def.timeout)
                        else tool_def.timeout
                    )
                # Tool calls this tool makes itself (code mode) go
                # through the same gates as this one.
                gate_token = _tool_gate_var.set(
                    _nested_tool_gate(deps, turn=turn, parent_step=resolved_step)
                )

                async def _timed_host_call(
                    tool: str, args: dict[str, Any], *, call_id: str
                ) -> ToolResult:
                    # Measured inside the journaled step, so a replayed
                    # result keeps the duration of the run that did it.
                    began = anyio.current_time()
                    hosted: ToolResult = await deps.tools.call(
                        tool, args, call_id=call_id
                    )
                    return _with_duration(hosted, began)

                async def _call_host(
                    call: ToolCall = call, resolved_step: str = resolved_step
                ) -> ToolResult:
                    if deps.fast_runtime:
                        return await _timed_host_call(
                            call.tool,
                            call.args,
                            call_id=call.id,
                        )
                    stepped: ToolResult = await deps.runtime.step(
                        resolved_step,
                        _timed_host_call,
                        call.tool,
                        call.args,
                        call_id=call.id,
                        # Position + content: replays on resume,
                        # runs again for a retry in a later turn.
                        idempotency_key=(
                            f"{resolved_step}:{call.idempotency_key()}"
                        ),
                    )
                    return stepped

                exec_began = anyio.current_time()
                try:
                    if timeout_s is None:
                        with _NULL_CTX if guard is None else cleared(call):
                            result = await _call_host()
                    else:
                        # ``move_on_after`` + ``cancelled_caught``, not
                        # ``fail_after``: only OUR deadline counts as
                        # the tool timing out. A ``TimeoutError`` the
                        # tool (or its host) raised itself is an
                        # ordinary tool failure, reported as such.
                        with (
                            anyio.move_on_after(timeout_s) as timeout_scope,
                            stops_while_asking(timeout_scope),
                            _NULL_CTX if guard is None else cleared(call),
                        ):
                            result = await _call_host()
                        if timeout_scope.cancelled_caught:
                            result = ToolResult.error_(
                                call.id,
                                _timeout_message(timeout_s, tool_def),
                            )
                except Exception as exc:  # noqa: BLE001
                    _studio.raised(exc)
                    result = ToolResult.from_exception(call.id, exc)
                finally:
                    _tool_gate_var.reset(gate_token)
                # A timeout or a raised exception never got a duration
                # from the host call; time the attempt from here.
                result = _with_duration(result, exec_began)

                if not deps.fast_hooks:
                    if accepts_kwarg(deps.hooks.post_tool, "user_id"):
                        await deps.hooks.post_tool(
                            call, result, user_id=run_user_id
                        )
                    else:
                        warn_legacy_protocol("HookHost", "post_tool")
                        await deps.hooks.post_tool(call, result)

        # A failed or refused call marks its span as an error.
        error_type = _tool_error_type(result)
        if error_type is not None and tool_span is not None:
            set_span_attributes(tool_span, {"error.type": error_type})

    if not deps.fast_telemetry:
        elapsed = anyio.current_time() - started
        await deps.telemetry.emit_metric(
            "loom.tool.duration_ms",
            elapsed * 1000,
            tool=call.tool,
            ok=result.ok,
            denied=result.denied,
        )
        await deps.telemetry.emit_metric(
            "gen_ai.execute_tool.duration",
            elapsed,
            **{
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": call.tool,
                "error.type": _tool_error_type(result),
            },
        )
    # G13 — tool_result-stage guardrails. Applied HERE (at the shared
    # gated executor, where the ToolResult is finalised) so every
    # architecture's tool path hits the same trust boundary, and
    # BEFORE the architecture-side summarisation / truncation so
    # injected delimiters survive. A failed call's error is guarded
    # too: it carries the tool's exception text, which is as untrusted
    # as its output. Denial reasons are not. Zero-cost when unset
    # (fast flag).
    if not deps.fast_guardrails and not result.denied and (
        result.output is not None if result.ok else result.error
    ):
        result = await _guard_tool_result(deps, result)
    _studio.tool_finished(recorded, result)
    return result


def _with_duration(result: ToolResult, began: float) -> ToolResult:
    """``result`` with ``duration_ms`` filled in from ``began`` (an
    ``anyio.current_time()`` reading), unless it already has one."""
    if not isinstance(result, ToolResult) or result.duration_ms is not None:
        return result
    return result.model_copy(
        update={"duration_ms": (anyio.current_time() - began) * 1000}
    )


def _timeout_message(timeout_s: float, tool_def: ToolDef | None) -> str:
    """Error text for a tool call that hit its timeout.

    A synchronous tool runs in a worker thread, and a thread cannot be
    stopped: the function carries on after the model has been told the
    call failed, so its side effect (a charge, a write, an email) may
    still land. The model must be told that, or it will retry and do
    it twice.
    """
    base = f"tool timed out after {timeout_s}s"
    if tool_def is not None and not tool_def.cancellable:
        return (
            f"{base}, but it could not be stopped and is still running "
            "in the background; do not assume it didn't happen. Check "
            "whether its effect took place before calling it again."
        )
    return (
        f"{base} and was cancelled; anything it had already started "
        "may still have taken effect."
    )


def _tool_error_type(result: ToolResult) -> str | None:
    """``error.type`` for a tool call that didn't succeed."""
    if result.ok:
        return None
    if result.denied:
        return "permission_denied"
    if result.error and "timed out" in result.error:
        return "timeout"
    return "tool_error"


async def _guard_tool_result(
    deps: Dependencies, result: ToolResult
) -> ToolResult:
    """Run tool_result-stage guardrails over a result: its output, or
    its error text when the call failed.

    Ordered composition (each guard sees the previous transform);
    a block rewrites that text to a ``[tool output blocked by
    guardrail:<name>: <reason>]`` marker the model can observe and
    react to. ``guardrail.triggered`` events (block or
    annotate-with-detection) go out through ``deps.guardrail_emit``
    — this helper returns a ToolResult, so it can't yield events
    itself.
    """
    # The text the model would see (JSON for structured results).
    field = "output" if result.ok else "error"
    original = render_tool_output(getattr(result, field))
    outcome = await apply_guardrails(
        deps.guardrails,
        original,
        stage="tool_result",
        context=deps.context,
    )
    if deps.guardrail_emit is not None:
        for trig in outcome.triggered:
            await deps.guardrail_emit(
                Event.architecture_event(
                    deps.context.session_id or "",
                    "guardrail.triggered",
                    guard=trig.guard,
                    stage=trig.stage,
                    action=trig.action,
                    reason=trig.reason,
                )
            )
    if outcome.blocked:
        return result.model_copy(
            update={
                field: (
                    f"[tool output blocked by guardrail:"
                    f"{outcome.guard}: {outcome.reason}]"
                )
            }
        )
    if outcome.text != original:
        return result.model_copy(update={field: outcome.text})
    return result


def _nested_tool_gate(
    deps: Dependencies, *, turn: int, parent_step: str
) -> Callable[[ToolCall, Any], Awaitable[ToolResult]]:
    """Gate for tool calls a running tool makes on ``host`` (code mode).

    Each call gets the full treatment a model-issued call gets: the
    destructive stamp from ``host``'s defs, hooks, permissions, the
    approval handler, the timeout, guardrails and audit entries.
    """
    counter = itertools.count()

    async def gate(call: ToolCall, host: Any) -> ToolResult:
        slot = next(counter)
        session_id = deps.context.session_id or ""
        if not deps.fast_audit:
            await audit(
                deps.audit_log,
                session_id,
                "model",
                "tool_call",
                {
                    "tool": call.tool,
                    "call_id": call.id,
                    "args": dict(call.args),
                    "turn": turn,
                    "via": parent_step,
                },
                user_id=deps.context.user_id,
            )
        result = await run_single_tool(
            replace(deps, tools=host),
            call,
            turn=turn,
            slot=slot,
            step_name=f"{parent_step}.{slot}",
        )
        if not deps.fast_audit:
            await audit(
                deps.audit_log,
                session_id,
                "system",
                "tool_result",
                tool_result_payload(
                    call=call, result=result, turn=turn, audit_log=deps.audit_log
                ),
                user_id=deps.context.user_id,
            )
        return result

    return gate


def stamp_destructive(
    call: ToolCall, destructive_map: Mapping[str, bool] | None
) -> ToolCall:
    """``call`` marked ``destructive`` when its tool is declared so.

    Model adapters build a :class:`ToolCall` from the model's reply
    without the tool's ``destructive`` flag. Stamping it before the
    ``tool_call`` event and audit entry makes both report what the
    permission check will see. :func:`run_single_tool` still stamps
    (and fails closed) on its own when no map is given.
    """
    if call.destructive or not destructive_map:
        return call
    if not destructive_map.get(call.tool, False):
        return call
    return call.model_copy(update={"destructive": True})


async def run_gated_tool(
    deps: Dependencies,
    session: AgentSession,
    call: ToolCall,
    *,
    slot: int,
    step_name: str | None = None,
    destructive_map: Mapping[str, bool] | None = None,
    tool_defs: Mapping[str, ToolDef] | None = None,
) -> ToolResult:
    """:func:`run_single_tool` bracketed by audit-log writes.

    Emits the ``tool_call`` audit entry before execution and the
    ``tool_result`` entry after, exactly as ReAct's dispatch workers
    do — so architectures that execute planned tool calls outside a
    ReAct turn (ReWOO) leave the same audit trail.
    """
    call = stamp_destructive(call, destructive_map)
    if not deps.fast_audit:
        await audit(
            deps.audit_log,
            session.id,
            "model",
            "tool_call",
            {
                "tool": call.tool,
                "call_id": call.id,
                "args": dict(call.args),
                "destructive": call.destructive,
                "turn": session.turns,
            },
            user_id=deps.context.user_id,
        )

    async def _tool_spent(budget: Any, usage: Usage) -> None:
        # The tool ran agents of its own: their spend is this run's.
        session.cumulative_usage = add_usage(session.cumulative_usage, usage)
        if not deps.fast_budget and budget is not deps.budget:
            await charge_budget(deps.budget, usage, user_id=deps.context.user_id)

    spend_token = tool_spend_sink_var.set(_tool_spent)
    try:
        result = await run_single_tool(
            deps,
            call,
            turn=session.turns,
            slot=slot,
            step_name=step_name,
            destructive_map=destructive_map,
            tool_defs=tool_defs,
        )
    finally:
        tool_spend_sink_var.reset(spend_token)
    if not deps.fast_audit:
        await audit(
            deps.audit_log,
            session.id,
            "system",
            "tool_result",
            tool_result_payload(
                call=call,
                result=result,
                turn=session.turns,
                audit_log=deps.audit_log,
            ),
            user_id=deps.context.user_id,
        )
    return result


async def wait_for_user_signal(
    deps: Dependencies,
    session_id: str,
    name: str = "resume",
    *,
    emit: Callable[[Event], Awaitable[None]] | None = None,
) -> Any:
    """Park the run until a user-delivered runtime signal arrives (G8).

    The interrupt primitive for human-in-the-loop flows: an
    architecture (or any code holding ``deps``) calls this to pause
    until the application unblocks it via
    ``Agent.signal(session_id, name, payload)`` (or
    ``runtime.signal(...)`` directly). Returns the delivered payload.

    Behaviour:

    * When the runtime supports the duck-typed signal channel
      (``wait_for_signal`` — implemented by ``InProcRuntime`` and
      ``JournaledRuntime`` + subclasses), an
      ``Event.architecture_event(session_id, "interrupt.waiting",
      signal=name)`` is emitted through ``emit`` (when provided — an
      architecture forwards its own event channel here; ``None`` skips
      the event) and the task parks on
      ``runtime.wait_for_signal(session_id, name)``.
    * When the runtime has no signal support, a warning is logged and
      ``None`` is returned immediately — the run proceeds rather than
      deadlocking on a channel that can never be written.
    """
    waiter = getattr(deps.runtime, "wait_for_signal", None)
    if waiter is None:
        logging.getLogger("loomflow.architecture.helpers").warning(
            "runtime %r does not support signals; wait_for_user_signal"
            "(%s, %r) returns None without parking",
            getattr(deps.runtime, "name", type(deps.runtime).__name__),
            session_id,
            name,
        )
        return None
    if emit is not None:
        await emit(
            Event.architecture_event(
                session_id, "interrupt.waiting", signal=name
            )
        )
    return await waiter(session_id, name)


class UsageTap:
    """Wrap a model and add up the usage its calls report.

    For helper model calls made through code that only returns text
    (the tool-result summariser, the auto-compact summariser): the
    caller reads :attr:`usage` afterwards and accounts for it, so that
    spend shows up in ``RunResult`` and the budget like any other.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.usage = Usage()

    @property
    def name(self) -> str:
        return str(getattr(self._inner, "name", "model"))

    @property
    def spent(self) -> bool:
        """Whether any tokens or cost were recorded."""
        u = self.usage
        return bool(
            u.input_tokens
            or u.cached_input_tokens
            or u.cache_write_tokens
            or u.output_tokens
            or u.cost_usd
        )

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._inner, attr)

    async def stream(self, messages: list[Message], **kwargs: Any) -> AsyncIterator[Any]:
        async for chunk in self._inner.stream(messages, **kwargs):
            usage = getattr(chunk, "usage", None)
            if getattr(chunk, "kind", None) == "finish" and isinstance(usage, Usage):
                self.usage = add_usage(self.usage, usage)
            yield chunk


def add_usage(a: Usage, b: Usage) -> Usage:
    return Usage(
        input_tokens=a.input_tokens + b.input_tokens,
        cached_input_tokens=a.cached_input_tokens + b.cached_input_tokens,
        cache_write_tokens=a.cache_write_tokens + b.cache_write_tokens,
        output_tokens=a.output_tokens + b.output_tokens,
        cost_usd=a.cost_usd + b.cost_usd,
    )


# "score: 0.7", "**Score:** 7/10", "Score (0-1): 0.3", "rating = 40%",
# "Score: 2 out of 10". Group 1 is the number, then an optional
# percent sign or denominator (groups 2 / 3).
_SCORE_LINE_RE = re.compile(
    r"\b(?:score|rating)\b[*_\s]*(?:\([^)\n]{0,20}\))?[*_\s]*[:=][*_\s]*"
    r"(-?\d*\.?\d+)\s*(?:(%)|(?:/|\bout\s+of\b)\s*(\d+(?:\.\d+)?))?",
    re.IGNORECASE,
)
# An unlabelled "8/10" or "2 out of 10".
_FRACTION_RE = re.compile(
    r"(?<![\d/.])(\d*\.?\d+)\s*(?:/|\bout\s+of\b)\s*(\d+(?:\.\d+)?)(?![\d/])",
    re.IGNORECASE,
)
# Prose fallback: DECIMAL forms only (``0.85``, ``1.0``). Bare
# integers are deliberately excluded — "0 errors found" or "1 issue
# remains" must not parse as a score of 0.0 / 1.0.
_FALLBACK_DECIMAL_RE = re.compile(r"\b(0?\.\d+|1\.0+)\b")
# Whole-line fallback: a line that is NOTHING but a plausible 0-1
# number ("0", "1", "0.7") is unambiguous even for bare integers.
_WHOLE_LINE_NUMBER_RE = re.compile(r"[01](?:\.\d+)?")


# Reserved RunContext.metadata key: how many sub-agent hops deep the
# current run is (0 = a top-level ``Agent.run``).
_DELEGATION_DEPTH_KEY = "_loomflow_delegation_depth"


def delegation_depth(context: RunContext | None = None) -> int:
    """How many sub-agent hops deep ``context`` (default: the current
    run's) is — 0 for a top-level run, 1 for a worker it delegated to,
    and so on."""
    ctx = context if context is not None else get_run_context()
    try:
        return max(0, int(ctx.metadata.get(_DELEGATION_DEPTH_KEY, 0)))
    except (TypeError, ValueError):
        return 0


# Reserved RunContext.metadata key: the tightest delegation depth
# limit set by any coordinator above the current run.
_DELEGATION_LIMIT_KEY = "_loomflow_delegation_limit"


def delegation_limit(
    max_depth: int, context: RunContext | None = None
) -> int:
    """The depth limit that applies to a coordinator configured with
    ``max_depth``: its own, or a tighter one set by a coordinator
    above it (see :func:`with_delegation_limit`)."""
    ctx = context if context is not None else get_run_context()
    try:
        inherited = int(ctx.metadata[_DELEGATION_LIMIT_KEY])
    except (KeyError, TypeError, ValueError):
        return max_depth
    return min(max_depth, inherited)


def with_delegation_limit(
    max_depth: int, context: RunContext | None = None
) -> RunContext:
    """``context`` (default: the current run's) carrying the depth
    limit in force, so a nested coordinator's own larger
    ``max_delegation_depth`` can't loosen an outer one."""
    ctx = context if context is not None else get_run_context()
    return ctx.with_overrides(
        metadata={
            **ctx.metadata,
            _DELEGATION_LIMIT_KEY: delegation_limit(max_depth, ctx),
        }
    )


def child_run_context(context: RunContext | None = None) -> RunContext:
    """``context`` (default: the current run's) for a sub-agent: the
    same scope, one delegation level deeper."""
    ctx = context if context is not None else get_run_context()
    return ctx.with_overrides(
        metadata={
            **ctx.metadata,
            _DELEGATION_DEPTH_KEY: delegation_depth(ctx) + 1,
        }
    )


def truncation_note(finish_reason: str | None) -> str | None:
    """A sentence for the model when ``finish_reason`` says its reply
    was cut off by the output-token limit, else ``None``."""
    if finish_reason not in TRUNCATED_FINISH_REASONS:
        return None
    return (
        f"your reply was cut off by the output token limit "
        f"(finish_reason={finish_reason}) before this tool call was "
        f"complete; send the call again, with shorter arguments if needed"
    )


class SubagentInvocation:
    """Run a sub-Agent and stream its events to the parent.

    Use this from any multi-agent architecture instead of calling
    ``await worker.run(prompt, ...)`` directly. The plain ``run()``
    drops events on the floor; this helper forwards them to the
    parent generator so token-level streaming works end-to-end.

    Usage from inside an architecture's ``run()`` async generator::

        invocation = SubagentInvocation(
            worker, prompt, session_id="...", extra_tools=[...]
        )
        async for event in invocation.events():
            yield event
        result = invocation.result   # dict version of RunResult

    Filtering policy:

    * **Suppressed** in the parent stream: ``STARTED`` and
      ``COMPLETED`` from the sub-agent — those are internal framing
      events; the parent owns its own STARTED/COMPLETED. The
      sub-agent's ``RunResult`` (carried in its ``COMPLETED`` event
      payload) is captured into ``self.result`` for the architecture
      to read.
    * **Forwarded** as-is: ``MODEL_CHUNK`` (token-level streaming),
      ``TOOL_CALL`` / ``TOOL_RESULT`` (with full args / output),
      ``BUDGET_WARNING`` / ``BUDGET_EXCEEDED``, ``ERROR``,
      ``ARCHITECTURE_EVENT`` (so a nested architecture's progress
      events bubble up too).
    """

    def __init__(
        self,
        agent: Agent,
        prompt: str,
        *,
        session_id: str | None = None,
        context: RunContext | None = None,
        extra_tools: list[Tool] | None = None,
        buffer_size: int = 128,
        rollup_into: AgentSession | None = None,
    ) -> None:
        self._agent = agent
        self._prompt = prompt
        self._session_id = session_id
        # Sub-agents inherit the parent's :class:`RunContext` by
        # default — read the live context off the contextvar that
        # ``Agent._loop`` installed when the parent run started.
        # That propagates ``user_id`` and ``metadata`` down a
        # multi-agent tree without each architecture having to
        # plumb them by hand. ``session_id`` (if supplied) overrides
        # the parent's so each spawn gets its own conversation
        # thread; if not, the framework auto-generates a fresh one.
        # When called outside an active parent run,
        # ``get_run_context`` returns the empty default — sub-agents
        # then run anonymously, same as direct ``Agent.run`` with
        # no kwargs.
        # Either way the sub-agent runs one delegation level deeper.
        base_ctx = child_run_context(
            context if context is not None else get_run_context()
        )
        # Subagent parent-attribution (0.10.18): record the parent's
        # session_id + run_id under reserved metadata keys so the
        # child agent (and any downstream telemetry / audit /
        # custom tools) can attribute its work back to the spawning
        # parent. Reserved keys are namespaced with ``_loomflow_``
        # so they can't collide with user metadata. When the
        # caller supplied an explicit ``context``, we still augment
        # — the explicit context wins on user_id/session_id, but
        # parent attribution is additive metadata that helps
        # observability without overriding intent.
        parent_session = base_ctx.session_id
        parent_run = base_ctx.run_id
        if parent_session or parent_run:
            merged_metadata: dict[str, Any] = dict(base_ctx.metadata)
            if parent_session:
                merged_metadata.setdefault(
                    "_loomflow_parent_session_id", parent_session
                )
            if parent_run:
                merged_metadata.setdefault(
                    "_loomflow_parent_run_id", parent_run
                )
            base_ctx = base_ctx.with_overrides(
                metadata=merged_metadata
            )
        self._context = base_ctx
        self._extra_tools = extra_tools
        self._buffer_size = buffer_size
        # When provided, the sub-agent's ``RunResult`` usage (input /
        # cached / cache-write / output tokens + cost) is rolled into
        # ``rollup_into.cumulative_usage`` the moment the sub-agent's
        # ``completed`` event fires. Without this, every architecture
        # using SubagentInvocation silently under-counts: the
        # parent's RunResult.cost_usd would reflect only the parent's
        # own model calls, not the worker's. Architectures pass
        # ``rollup_into=session`` from their ``run()`` to get correct
        # accounting "for free." Optional so callers outside the
        # architecture protocol can still use the helper.
        self._rollup_into = rollup_into
        self.result: dict[str, Any] = {}
        # What the sub-agent had spent when it did NOT finish (raised,
        # timed out, cancelled) — reported by its ``Agent._loop``
        # through ``partial_usage_sink_var`` and rolled into
        # ``rollup_into`` just like a completed run's usage. ``None``
        # while running and after a normal completion.
        self.partial_usage: Usage | None = None

    @property
    def usage(self) -> Usage:
        """The sub-agent's spend: its ``RunResult`` usage when it
        completed, else what it had spent when it was cut short."""
        if self.result:
            return usage_from_result_dict(self.result)
        return self.partial_usage if self.partial_usage is not None else Usage()

    def _on_partial_usage(self, usage: Usage) -> None:
        # Synchronous on purpose: called from the sub-agent's teardown,
        # possibly while it is being cancelled (no ``await`` allowed).
        self.partial_usage = usage
        if self._rollup_into is not None:
            self._rollup_into.cumulative_usage = add_usage(
                self._rollup_into.cumulative_usage, usage
            )

    async def events(self) -> AsyncGenerator[Event, None]:
        """Yield the sub-agent's events (filtered) as they happen.

        After the iterator drains, ``self.result`` contains the
        sub-agent's :class:`RunResult` as a dict (with ``output``,
        ``turns``, ``tokens_in``, ``tokens_out``, ``cost_usd``,
        ``interrupted``, ``interruption_reason``).
        """
        async def _run_worker(send: Callable[[Event], Awaitable[None]]) -> None:
            async def _capture(ev: Event) -> None:
                if ev.kind.value == "completed":
                    # Capture the result dict; don't forward — parent
                    # emits its own COMPLETED at the end of its own loop.
                    result = ev.payload.get("result", {}) or {}
                    self.result.update(result)
                    # Roll worker usage into the parent session so the
                    # parent's RunResult.cost_usd / tokens reflect work
                    # the sub-agent did (field-name swap handled by
                    # ``usage_from_result_dict``).
                    if self._rollup_into is not None:
                        sub_usage = usage_from_result_dict(result)
                        self._rollup_into.cumulative_usage = add_usage(
                            self._rollup_into.cumulative_usage, sub_usage
                        )
                elif ev.kind.value == "started":
                    # Suppress sub-agent's STARTED; parent owns framing.
                    return
                else:
                    await send(ev)

            # Runs in this worker's own task, so the sink is scoped
            # to exactly this sub-agent run.
            sink_token = partial_usage_sink_var.set(self._on_partial_usage)
            try:
                await self._agent.run(
                    self._prompt,
                    session_id=self._session_id,
                    context=self._context,
                    extra_tools=self._extra_tools,
                    emit=_capture,
                )
            finally:
                partial_usage_sink_var.reset(sink_token)

        # The worker runs as its own task (core/streaming.py), so no
        # cancel scope is held across ``yield``.
        async with contextlib.aclosing(
            stream_from(_run_worker, buffer_size=self._buffer_size)
        ) as events:
            async for ev in events:
                yield ev


def _scaled(value: float, denominator: float | None = None, percent: bool = False) -> float:
    """``value`` on a 0-1 scale: ``7/10`` → 0.7, ``40%`` → 0.4, and a
    bare value from 2 up read as out of 10 (``8`` → 0.8) or, above 10,
    out of 100. A slight overshoot (``1.5``) clamps to 1.0."""
    if percent:
        value /= 100
    elif denominator is not None:
        value = value / denominator if denominator > 0 else 0.0
    elif value >= 2:
        value = value / 10 if value <= 10 else value / 100
    return max(0.0, min(1.0, value))


def parse_score(text: str) -> float:
    """Extract a 0-1 score from free-form evaluator output.

    Parsing order:

    1. A ``"score"`` field of a JSON object in the reply.
    2. The ``score: X`` (or ``score=X``, ``rating: X``) pattern
       anywhere in the text — the documented evaluator format —
       including markdown (``**Score:** 0.3``), a parenthetical
       (``Score (0-1): 0.3``), and a scale: ``7/10``, ``2 out of
       10``, ``40%``.
    3. An unlabelled fraction (``"8/10"``, ``"2 out of 10"``).
    4. A line that consists of NOTHING but a 0-1 number (``"0.7"``,
       ``"1"``) — unambiguous even for bare integers.
    5. A decimal-form number in prose (``"scored 0.6 overall"``).
       Bare integers in prose are deliberately NOT matched — a
       critique like ``"0 errors found"`` or ``"1 issue remains"``
       is not a score and previously parsed as 0.0 / 1.0.

    A value of 2 or more with no scale is read as out of 10 (or 100),
    so "score: 7" is 0.7, not a perfect score. Clamps to ``[0.0, 1.0]``
    (negative values are 0.0). Returns 0.0 on parse failure (treated
    as a failed evaluation — let the caller decide what that means).

    Used by :class:`~loomflow.architecture.Reflexion` (attempt
    score), :class:`~loomflow.architecture.TreeOfThoughts`
    (per-thought evaluation) and the ActorCritic fallback.
    """
    if "{" in text:
        parsed = parse_fenced_json(text)
        value = parsed.get("score") if isinstance(parsed, dict) else None
        if isinstance(value, int | float) and not isinstance(value, bool):
            return _scaled(float(value))
        if isinstance(value, str) and value.strip():
            # "7/10", "40%": read it as a labelled score line.
            return parse_score(f"score: {value.strip()}")
    match = _SCORE_LINE_RE.search(text)
    if match is not None:
        try:
            value = float(match.group(1))
            denominator = float(match.group(3)) if match.group(3) else None
        except ValueError:
            return 0.0
        return _scaled(value, denominator, percent=match.group(2) is not None)
    fraction = _FRACTION_RE.search(text)
    if fraction is not None:
        return _scaled(float(fraction.group(1)), float(fraction.group(2)))
    for line in text.strip().splitlines():
        if _WHOLE_LINE_NUMBER_RE.fullmatch(line.strip()):
            return max(0.0, min(1.0, float(line.strip())))
    fallback = _FALLBACK_DECIMAL_RE.search(text)
    if fallback is None:
        return 0.0
    try:
        value = float(fallback.group(1))
    except ValueError:
        return 0.0
    return max(0.0, min(1.0, value))
