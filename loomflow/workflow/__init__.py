"""Workflow — developer-controlled step graphs (directed, cycles
allowed with visit caps).

Loom ships **two peer primitives** for building LLM systems:

* :class:`~loomflow.Agent` — the LLM controls the loop. Open-ended
  reasoning, dynamic tool selection, ReAct-style think/act/observe.
* :class:`Workflow` (this module) — *the developer* controls the
  graph. Predictable steps, deterministic branching, audit-friendly.

Picking between them is an engineering decision, not a stylistic one
(see ``docs/workflow_vs_agent.md``). Production systems usually need
both, composed together. This module is the answer to "I have parts
of both."

Three ways to use it, ordered by ceremony:

1. **Plain Python with ``@step``.** Decorate any ``async def`` and
   it picks up telemetry + audit hooks automatically when it runs
   inside a workflow. Control flow stays as ``if/await/return``::

       @step
       async def classify(text: str) -> str: ...

       @step
       async def respond(text: str, label: str) -> str: ...

       async def my_workflow(text: str, user_id: str) -> str:
           label = await classify(text)
           return await respond(text, label)

2. **Sugar constructors for common shapes.** No graph builder
   needed; one call makes a fully wired Workflow::

       wf = Workflow.chain([classify, respond])
       wf = Workflow.route(classifier, {"a": fn_a, "b": fn_b})
       wf = Workflow.parallel([fn_a, fn_b, fn_c], merge=combine)

3. **Explicit graph builder.** For cases where the graph IS the
   artifact (compliance flows, BPMN-like approval chains)::

       wf = Workflow("triage")
       wf.add_node("classify", classify)
       wf.add_node("billing", billing_agent)
       wf.add_node("tech", tech_agent)
       wf.set_start("classify")
       wf.add_router("classify", lambda r: r.lower(),
                     {"billing": "billing", "tech": "tech"})
       wf.add_edge("billing", END)
       wf.add_edge("tech", END)

Beyond the shape of the graph:

* :func:`pause` — a node stops the run to wait for a person;
  :meth:`Workflow.resume` hands it the answer.
* :class:`WorkflowState` — values every node can read and write,
  beside the output each passes to the next.
* :meth:`Workflow.map` / :meth:`Workflow.add_map` — one step per item
  of a list.
* ``checkpointer=`` — a run that failed or crashed continues from its
  completed nodes.

Composition with :class:`~loomflow.Agent`:

* **Agent inside a Workflow.** Pass an ``Agent`` instance as a node;
  the framework calls ``.run(input)`` automatically and threads the
  live :class:`~loomflow.RunContext` (user_id / session_id /
  metadata) through to the inner agent run.
* **Workflow inside an Agent.** Call ``wf.as_tool()`` to get a
  :class:`~loomflow.Tool` that an Agent can invoke. The whole
  workflow runs as one tool call from the agent's perspective.

Both directions reuse the same observability spine — telemetry
spans, audit-log entries, ``user_id`` partition. A trace shows
exactly which decisions were workflow-deterministic and which
were LLM-driven, tagged via the ``pattern`` span attribute.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import inspect
import math
import warnings
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import AbstractContextManager, aclosing
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import anyio

from ..core.context import (
    RunContext,
    _ambient_memory_var,
    _ambient_response_tone_var,
    _ambient_workspace_var,
    _ctx_var,
    get_run_context,
)
from ..core.ids import new_id
from ..core.protocols import Memory, Telemetry
from ..core.streaming import stream_from
from ..core.types import Event, EventKind, Usage
from ..observability.tracing import NoTelemetry
from ..runtime.journaled import journal_container
from ..studio import _hooks as _studio
from ..tools.registry import Tool
from ._runtime import (
    NonRetryableError,
    RetryOn,
    WorkflowBusyError,
    WorkflowError,
    WorkflowLimitError,
    WorkflowPauseError,
    WorkflowRequest,
    WorkflowRoutingError,
    WorkflowState,
    _as_pause,
    _copied,
    _current_state,
    _Frame,
    _frame_var,
    _PauseSignal,
    _reduce,
    _wants_state,
    _with_policy,
    pause,
    pause_for_approval,
)
from .checkpoint import (
    InMemoryCheckpointer,
    SqliteCheckpointer,
    WorkflowCheckpointer,
    WorkflowCheckpointError,
    WorkflowStoredError,
    check_value,
    checkpoint_key,
    decode_state,
    encode_state,
    fingerprint,
)
from .neo4j_checkpoint import Neo4jCheckpointer
from .postgres_checkpoint import PostgresCheckpointer

if TYPE_CHECKING:
    # ``Agent`` isn't referenced in annotations here (we import it
    # lazily at runtime inside ``_coerce_step`` to avoid a circular
    # import). ``AuditLog`` IS used in a string annotation on the
    # ``Workflow`` constructor, so it stays.
    from pathlib import Path  # noqa: F401

    from anyio.abc import TaskGroup  # noqa: F401

    from ..security.audit import AuditLog  # noqa: F401

__all__ = [
    "END",
    "START",
    "InMemoryCheckpointer",
    "Neo4jCheckpointer",
    "NonRetryableError",
    "PostgresCheckpointer",
    "SqliteCheckpointer",
    "Workflow",
    "WorkflowBusyError",
    "WorkflowCheckpointError",
    "WorkflowCheckpointer",
    "WorkflowError",
    "WorkflowLimitError",
    "WorkflowPauseError",
    "WorkflowRequest",
    "WorkflowResult",
    "WorkflowRoutingError",
    "WorkflowState",
    "WorkflowStoredError",
    "pause",
    "pause_for_approval",
    "step",
]


# ---------------------------------------------------------------------------
# Sentinels — graph entry / exit markers
# ---------------------------------------------------------------------------


class _Sentinel:
    """Distinct token for ``START`` / ``END``. Compared by identity."""

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        self._name = name

    def __repr__(self) -> str:
        return self._name

    def __str__(self) -> str:
        return self._name


START = _Sentinel("START")
"""Sentinel source for ``add_edge(START, node)`` — alias for
``set_start(node)``. Lets graphs read symmetrically with ``END``:
``add_edge(START, "first")`` and ``add_edge("last", END)``."""

END = _Sentinel("END")
"""Sentinel target for ``add_edge(node, END)`` — terminates the run."""


# ---------------------------------------------------------------------------
# Result + event types
# ---------------------------------------------------------------------------


@dataclass
class WorkflowResult:
    """Outcome of a :meth:`Workflow.run` call.

    * ``output`` — the final node's return value. Type matches the
      last step's return type; users who want stronger typing can
      use a Pydantic model as the per-step value.
    * ``visited`` — list of node names in execution order, with
      repeats preserved. A linear flow visits each node once; a
      cyclic flow (``A → B → classify → C → B → classify → END``)
      shows the full trace so callers can see how many iterations
      ran. Use ``set(result.visited)`` for "which nodes were
      touched at all," and ``Counter(result.visited)`` for per-node
      visit counts.
    * ``per_step`` — mapping of node name -> the *last* value that
      node produced. With cycles, intermediate values for revisits
      are NOT preserved here (the event stream from ``stream()``
      has the full per-iteration history if you need it).
    * ``interrupted`` / ``interruption_reason`` — set when an Agent
      (or nested Workflow) node came back interrupted (its
      ``max_turns``, budget, a guardrail): the run stops there, the
      reason reads ``"<node>:<reason>"``, and ``output`` is the last
      value a node completed before it — not the interrupted node's
      partial answer, which downstream nodes never see.
    * ``usage`` / ``cost_usd`` — tokens and cost of the run's Agent
      nodes added up (nested Workflow nodes and ``parallel`` branches
      included). An agent a plain function node calls itself is not
      counted — the workflow never sees that run's result.
    * ``resumed`` — True when the run continued from a checkpoint
      (``checkpointer=``): ``visited`` / ``per_step`` / ``usage`` then
      cover the earlier attempt's completed nodes as well.
    * ``paused`` / ``requests`` — set when a node called
      :func:`pause`: the run stopped to wait for an answer, and
      ``requests`` lists what each paused node asked. Answer with
      :meth:`Workflow.resume`. ``output`` is the last value a node
      completed, as for an interrupted run.
    * ``state`` — the run's shared state at the end (see
      :class:`WorkflowState`); empty when the workflow uses none.
    """

    output: Any
    visited: list[str] = field(default_factory=list)
    per_step: dict[str, Any] = field(default_factory=dict)
    interrupted: bool = False
    interruption_reason: str | None = None
    usage: Usage = field(default_factory=Usage)
    resumed: bool = False
    paused: bool = False
    requests: list[WorkflowRequest] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)

    @property
    def cost_usd(self) -> float:
        """What the run's Agent nodes cost together (``usage.cost_usd``)."""
        return self.usage.cost_usd


@dataclass
class _Interrupted:
    """An Agent / nested Workflow node's interrupted result."""

    output: Any
    reason: str


_USAGE_KEY = "_workflow_usage"

# While a workflow runs as an agent's tool (``Workflow.as_tool``): what
# each of its Agent nodes spent, with the budget it was charged to, for
# the agent that called the tool.
_tool_spend_var: ContextVar[list[tuple[Any, Usage]] | None] = ContextVar(
    "loomflow_workflow_tool_spend", default=None
)

_NO_ANSWER = _Sentinel("NO_ANSWER")
"""``Workflow.resume()`` without an answer (``None`` is a valid one)."""

_DROPPED = _Sentinel("DROPPED")
"""A restored history entry whose output was not kept (an earlier
visit of a node that ran again later)."""

# Checkpoints with a run in progress in this process, as
# ``(id(checkpointer), key)``: a second run on one would overwrite it.
_RUNNING: set[tuple[int, str]] = set()


@dataclass
class _Resume:
    answer: Any


def _isolated(state: Mapping[str, Any]) -> dict[str, Any]:
    """A node's own copy of the shared state, so changing a value in
    place can't leak into the run (a value that can't be copied — a
    client, a lock — is shared as it is)."""
    return {key: _copied(value) for key, value in state.items()}


def _match_answers(
    workflow: str, answer: Any, paused: Mapping[str, list[tuple[str, Any]]]
) -> dict[str, Any]:
    """Which open request each part of a ``resume`` answer is for."""
    open_ids = [path for requests in paused.values() for path, _ in requests]
    if not open_ids:
        raise WorkflowPauseError(
            f"workflow {workflow!r} is not waiting for an answer; call resume() "
            "without one to continue a run that failed or was interrupted"
        )
    if isinstance(answer, Mapping) and answer and set(answer) <= set(open_ids):
        return dict(answer)
    if len(open_ids) == 1:
        return {open_ids[0]: answer}
    raise WorkflowPauseError(
        f"workflow {workflow!r} is waiting for {len(open_ids)} answers; pass them "
        f"by request id, e.g. {{{open_ids[0]!r}: ...}}. Open requests: {open_ids}"
    )


async def _run_branches(
    labels: list[str],
    fns: list[Callable[[Any], Awaitable[Any]]],
    values: list[Any],
    *,
    span_prefix: str,
    max_concurrency: int | None,
    return_exceptions: bool,
) -> Any:
    """Run ``fns[i](values[i])`` concurrently inside one node — the
    engine under :meth:`Workflow.parallel` and :meth:`Workflow.add_map`.

    Returns the results in order, or an :class:`_Interrupted` when an
    Agent / Workflow branch came back interrupted. Each branch has its
    own telemetry span, its own :func:`pause` answers (request id
    ``"<node>/<label>"``) and its own state writes, applied in branch
    order. With a checkpointer a finished branch is saved at once, and
    a branch saved by an earlier attempt of the run is not run again.
    """
    frame = _frame_var.get()
    ctx = get_run_context()
    tel: Telemetry = (ctx.metadata or {}).get("_workflow_telemetry") or NoTelemetry()
    count = len(fns)
    results: list[Any] = [None] * count
    writes: list[list[tuple[str, Any]]] = [[] for _ in range(count)]
    saved: Mapping[str, Any] = frame.partials if frame is not None else {}
    limiter = anyio.CapacityLimiter(max_concurrency if max_concurrency is not None else max(count, 1))
    failures: list[BaseException] = []
    interrupts: dict[int, _Interrupted] = {}
    pauses: dict[int, _PauseSignal] = {}

    async def _one(i: int, scope: anyio.CancelScope) -> None:
        label = labels[i]
        child = frame.child(label) if frame is not None else None
        if child is not None:
            _frame_var.set(child)  # this task's own context
        try:
            async with limiter, tel.trace(
                "loom.workflow.step",
                step=f"{span_prefix}.{label}",
                user_id=ctx.user_id,
                session_id=ctx.session_id,
                pattern="workflow",
            ):
                _studio.step_input(values[i])
                try:
                    results[i] = await fns[i](values[i])
                except BaseException as exc:
                    signal = _as_pause(exc)
                    if signal is None:
                        raise
                    pauses[i] = signal
                    _studio.step_paused(signal)
                    return
                _studio.step_output(results[i])
            if isinstance(results[i], _Interrupted):
                # An interrupted Agent / Workflow branch stops the
                # run, as an interrupted node does: nothing downstream
                # sees a partial answer. Like a failure, it cancels
                # the siblings unless ``return_exceptions``.
                interrupts[i] = results[i]
                if not return_exceptions:
                    scope.cancel()
                return
            if child is not None and frame is not None:
                writes[i] = list(child.writes)
                if frame.durable and frame.save_partial is not None:
                    part = {"v": results[i], "w": [list(w) for w in child.writes]}
                    try:
                        check_value(part, f"the result of {child.path!r}")
                    except WorkflowCheckpointError:
                        # Not storable (the node's merged output may
                        # still be): this branch just runs again after
                        # a crash, as the whole node used to.
                        return
                    await frame.save_partial(label, part)
        except Exception as exc:  # noqa: BLE001
            if not return_exceptions:
                # First failure wins; cancel the siblings and
                # re-raise it unwrapped below.
                failures.append(exc)
                scope.cancel()
                return
            # Gather-style: record the failure at this branch's
            # slot; siblings keep running. (The span above already
            # recorded the exception.)
            results[i] = exc

    async with anyio.create_task_group() as tg:
        for i in range(count):
            part = saved.get(labels[i])
            if part is not None:
                results[i] = part["v"]
                writes[i] = [(key, value) for key, value in part["w"]]
            else:
                tg.start_soon(_one, i, tg.cancel_scope)
    if failures:
        raise failures[0]
    if interrupts:
        first = min(interrupts)
        return _Interrupted(
            interrupts[first].output, f"{labels[first]}:{interrupts[first].reason}"
        )
    if pauses:
        keep: dict[str, int] = {}
        for signal in pauses.values():
            keep.update(signal.keep)
        raise _PauseSignal(
            [request for i in sorted(pauses) for request in pauses[i].requests], keep
        )
    if frame is not None:
        for branch in writes:
            frame.writes.extend(branch)
    return results


def _record_usage(usage: Usage) -> None:
    """Add an Agent / nested Workflow node's usage to the live
    workflow run's total (``WorkflowResult.usage``)."""
    totals = (get_run_context().metadata or {}).get(_USAGE_KEY)
    if isinstance(totals, list):
        totals.append(usage)


def _sum_usage(parts: list[Usage]) -> Usage:
    return Usage(
        input_tokens=sum(u.input_tokens for u in parts),
        cached_input_tokens=sum(u.cached_input_tokens for u in parts),
        cache_write_tokens=sum(u.cache_write_tokens for u in parts),
        output_tokens=sum(u.output_tokens for u in parts),
        cost_usd=sum(u.cost_usd for u in parts),
    )


def _usage_payload(parts: list[Usage]) -> dict[str, Any]:
    """``{"usage": ...}`` for the WORKFLOW_COMPLETED payload — only
    when a node reported usage, so a graph without Agent nodes emits
    the same events it always did."""
    return {"usage": _sum_usage(parts).model_dump()} if parts else {}


def _node_kwargs() -> dict[str, Any]:
    """The live run's user, session and metadata, for a nested Agent /
    Workflow run (framework keys — ``_workflow*`` — stay behind)."""
    ctx = get_run_context()
    metadata = {k: v for k, v in (ctx.metadata or {}).items() if not str(k).startswith("_")}
    return {"user_id": ctx.user_id, "session_id": ctx.session_id, "metadata": metadata}


# ---------------------------------------------------------------------------
# Step normalization — turn Agent / callable / Workflow into an awaitable
# ---------------------------------------------------------------------------


# A "step" in user terms can be:
#   * an async function     (await fn(input))
#   * a sync function       (run on a worker thread)
#   * an Agent instance     (call .run(input).output)
#   * a Workflow instance   (call .run(input).output)
#
# ``_StepFn`` is the normalized internal type; everything user-facing
# accepts ``StepLike`` and we coerce.
_StepFn = Callable[[Any], Awaitable[Any]]
StepLike = Any  # exposed permissively; runtime-validated in _coerce_step


def _coerce_step(s: StepLike) -> _StepFn:
    """Normalize anything the user passes as a step into the
    internal ``_StepFn`` shape.

    Accepts:
      * ``Agent`` — calls ``await s.run(input, **ctx).output``
      * ``Workflow`` — calls ``await s.run(input, **ctx).output``
      * ``async def`` — awaited directly with the previous output
      * ``def`` — dispatched to a worker thread via anyio. The wait
        is cancellable (a failing sibling, a ``timeout=``, an outer
        timeout return promptly) but a thread can't be interrupted:
        the function keeps running in the background until it
        returns, and its result is discarded.

    Agent and Workflow nodes run with the live run's ``user_id``,
    ``session_id`` and ``metadata``; an interrupted result comes back
    as :class:`_Interrupted` so the scheduler stops the run. Their
    usage is added to the run's total (``WorkflowResult.usage``).
    """
    # Avoid circular import: Agent lives in loomflow.agent.api
    from ..agent.api import Agent

    if isinstance(s, Workflow):
        async def _run_wf(inp: Any) -> Any:
            forward = _forwarder()
            if forward is None:
                res = await s.run(inp, **_node_kwargs())
            else:
                events: list[Event] = []
                async with aclosing(
                    s._stream_impl(inp, **_node_kwargs(), nested=True)
                ) as stream:
                    async for ev in stream:
                        events.append(ev)
                        await forward(ev)
                res = _result_from_events(events)
            _record_usage(res.usage)
            if res.interrupted:
                return _Interrupted(res.output, res.interruption_reason or "interrupted")
            return res.output
        return _run_wf

    if isinstance(s, Agent):
        async def _run_agent(inp: Any) -> Any:
            forward = _forwarder()
            extra: dict[str, Any] = {} if forward is None else {"emit": forward}
            res = await s.run(_as_prompt(inp), **_node_kwargs(), **extra)
            usage = Usage(
                input_tokens=res.tokens_in,
                cached_input_tokens=res.cached_tokens_in,
                cache_write_tokens=res.cache_write_tokens,
                output_tokens=res.tokens_out,
                cost_usd=res.cost_usd,
            )
            _record_usage(usage)
            spend = _tool_spend_var.get()
            if spend is not None:
                spend.append((s.budget, usage))
            if res.interrupted:
                return _Interrupted(res.output, res.interruption_reason or "interrupted")
            return res.output
        return _run_agent

    wants_state = _wants_state(s)

    if inspect.iscoroutinefunction(s) or (
        # An object with ``async def __call__``.
        callable(s) and inspect.iscoroutinefunction(getattr(s, "__call__", None))  # noqa: B004
    ):
        async def _run_async(inp: Any) -> Any:
            if wants_state:
                return await _settle(s(inp, state=_current_state()))
            return await _settle(s(inp))
        return _run_async

    if callable(s):
        async def _run_sync(inp: Any) -> Any:
            # ``abandon_on_cancel``: without it a cancelled run waits
            # for the thread — a failing sibling or an outer timeout
            # would hang for as long as the function runs.
            handle = _current_state() if wants_state else None

            def _call() -> Any:
                return s(inp, state=handle) if wants_state else s(inp)

            # A lambda around an async function returns its coroutine.
            return await _settle(
                await anyio.to_thread.run_sync(_call, abandon_on_cancel=True)
            )
        return _run_sync

    raise TypeError(
        f"step must be a callable, Agent, or Workflow; got {type(s).__name__}"
    )


def _route_for(routes: Mapping[str, str], key: Any) -> str | None:
    """The target a router's ``key`` picks: a string as it is (a
    ``str`` enum member equals its value), anything else by its text."""
    if isinstance(key, str) and key in routes:
        return routes[key]
    return routes.get(str(key))


async def _settle(value: Any) -> Any:
    """``value``, awaited first if it is still a coroutine (what a sync
    callable that wraps an async one returns)."""
    return await value if inspect.iscoroutine(value) else value


def _loop_distance(
    nodes: Mapping[str, Any],
    edges: Mapping[tuple[str, str], int],
    back: set[tuple[str, str]],
) -> dict[str, dict[str, int]]:
    """Per node, the nodes it can reach and the fewest loop back edges
    on the way: how many waves later its output can arrive there."""
    succ: dict[str, list[tuple[str, int]]] = {}
    for src, dst in edges:
        succ.setdefault(src, []).append((dst, 1 if (src, dst) in back else 0))
    out: dict[str, dict[str, int]] = {}
    for node in nodes:
        best: dict[str, int] = {}
        todo = [(node, 0)]
        while todo:
            at, cost = todo.pop()
            for dst, step in succ.get(at, ()):
                if cost + step < best.get(dst, len(nodes) + 1):
                    best[dst] = cost + step
                    todo.append((dst, cost + step))
        out[node] = best
    return out


def _as_prompt(inp: Any) -> str:
    """An Agent node's prompt: the input itself when it is text; a
    join's list of texts as paragraphs (not Python's ``['a', 'b']``)."""
    if isinstance(inp, str):
        return inp
    if isinstance(inp, list | tuple) and inp and all(isinstance(i, str) for i in inp):
        return "\n\n".join(inp)
    return str(inp)


def _forwarder() -> Callable[[Event], Awaitable[None]] | None:
    """Where an Agent / nested Workflow node sends its own events when
    the run was started with ``stream(nested=True)``. Each is tagged
    ``payload["workflow_node"]`` with the node that produced it."""
    frame = _frame_var.get()
    if frame is None or frame.emit is None:
        return None
    emit, path = frame.emit, frame.path

    async def _forward(event: Event) -> None:
        inner = event.payload.get("workflow_node")
        tag = f"{path}/{inner}" if inner else path
        await emit(event.model_copy(update={"payload": {**event.payload, "workflow_node": tag}}))

    return _forward


def _result_from_events(events: list[Event]) -> WorkflowResult:
    """A :class:`WorkflowResult` from a run's own events (events a
    nested node forwarded — tagged ``workflow_node`` — are skipped)."""
    result = WorkflowResult(output=None)
    for ev in events:
        if "workflow_node" in ev.payload:
            continue
        if ev.kind == EventKind.WORKFLOW_STARTED:
            result.resumed = bool(ev.payload.get("resumed", False))
        elif ev.kind == EventKind.WORKFLOW_STEP_COMPLETED:
            node = ev.payload["node"]
            result.visited.append(node)
            if not ev.payload.get("superseded"):
                result.per_step[node] = ev.payload["output"]
        elif ev.kind == EventKind.WORKFLOW_COMPLETED:
            # The scheduler picks the output (see the class
            # docstring); with zero steps it is the input.
            result.output = ev.payload.get("output")
            result.interrupted = bool(ev.payload.get("interrupted", False))
            result.interruption_reason = ev.payload.get("interruption_reason")
            result.usage = Usage(**(ev.payload.get("usage") or {}))
            result.paused = bool(ev.payload.get("paused", False))
            result.requests = [
                WorkflowRequest(id=r["id"], node=r["node"], payload=r.get("payload"))
                for r in ev.payload.get("requests", [])
            ]
            result.state = dict(ev.payload.get("state") or {})
    return result


def _step_name(s: StepLike, fallback: str) -> str:
    """Best-effort name extraction for an unannotated step. Used by
    sugar constructors (``chain`` / ``route`` / ``parallel``) so the
    auto-generated graph has stable, debuggable node names."""
    name = getattr(s, "name", None)
    if isinstance(name, str) and name:
        return name
    name = getattr(s, "__name__", None)
    if isinstance(name, str) and name:
        return name
    return fallback


# ---------------------------------------------------------------------------
# Edges
# ---------------------------------------------------------------------------


@dataclass
class _Router:
    """Conditional edge: classify the previous node's output, look
    up the destination in ``routes``, fall through to ``default``
    if no key matches."""

    fn: Callable[[Any], Any]
    routes: dict[str, str]
    default: str | _Sentinel | None = None


# Edge target: either a literal next-node name, an END sentinel, or
# a router that picks based on the previous node's output.
_EdgeTarget = str | _Sentinel | _Router


# ---------------------------------------------------------------------------
# @step decorator — observability for plain Python workflows
# ---------------------------------------------------------------------------


def step(
    fn: Callable[..., Awaitable[Any]] | None = None,
    *,
    name: str | None = None,
    timeout: float | None = None,
    retries: int = 0,
    retry_backoff: float = 0.5,
    retry_on: RetryOn | None = None,
) -> Any:
    """Decorator that adds telemetry + audit hooks to an async step.

    When called inside a running :class:`Workflow`, the step opens a
    ``loom.workflow.step`` span tagged with the step name (when the
    workflow has ``telemetry=``) and writes ``step_started`` /
    ``step_completed`` / ``step_failed`` audit entries carrying
    ``{"step": <name>}`` and the current ``user_id`` (when it has
    ``audit_log=``). It does not journal or replay the step. Outside
    a workflow the decorator is transparent — the function runs with
    no overhead.

    Use either as ``@step`` (uses the function's name) or as
    ``@step(name="custom-step-name")``.

    ``timeout`` (seconds per attempt; raises ``TimeoutError``) and
    ``retries`` (further attempts after a failure, waiting
    ``retry_backoff`` seconds, then twice that, ...) apply wherever
    the step runs, inside a workflow or not — the same options
    :meth:`Workflow.add_node` takes, ``retry_on`` included. Only
    retry a step that is safe to run twice.

    Example::

        @step
        async def classify(text: str) -> str:
            return (await classifier.run(text)).output

        # Plain Python control flow + free observability:
        async def my_workflow(text: str) -> str:
            label = await classify(text)
            return await respond(text, label)
    """

    def _wrap(f: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        # Fail loudly at decoration time when ``@step`` is applied
        # to a sync ``def``. Otherwise the failure surfaces deep in
        # the workflow runner as ``'str' can't be used in 'await'
        # expression``, which gives the user no hint that the issue
        # is on their function. Workflow steps run on the event
        # loop and *must* be awaitable.
        if not inspect.iscoroutinefunction(f):
            qualname = getattr(f, "__qualname__", getattr(f, "__name__", "step"))
            fname = getattr(f, "__name__", "step")
            raise TypeError(
                f"@step requires an async function, but "
                f"{qualname} is synchronous. Either:\n"
                f"  • Add 'async' to the def: "
                f"`async def {fname}(...)` — gives this step "
                f"telemetry and audit entries.\n"
                f"  • Drop @step and pass the plain function "
                f"directly (Workflow.chain / .route accept "
                f"sync callables; they're dispatched to a "
                f"worker thread)."
            )

        raw_name: Any = name or getattr(f, "__name__", "step")
        step_name: str = raw_name if isinstance(raw_name, str) else "step"
        original = f
        f = _with_policy(
            f,
            name=step_name,
            timeout=timeout,
            retries=retries,
            retry_backoff=retry_backoff,
            retry_on=retry_on,
        )

        async def _wrapped(*args: Any, **kwargs: Any) -> Any:
            ctx = get_run_context()
            meta = ctx.metadata or {}
            telemetry: Telemetry | None = meta.get("_workflow_telemetry")
            workflow: Workflow | None = meta.get("_workflow")
            audited = workflow is not None and workflow._audit_log is not None
            traced = telemetry is not None and not isinstance(telemetry, NoTelemetry)
            if not traced and not audited:
                # Outside a live workflow / nothing wired — run the
                # function without overhead. This is the
                # graceful-fallback property: ``@step`` is safe to
                # leave on functions that may be called from a unit
                # test or directly by a user.
                return await f(*args, **kwargs)

            async def _audit(action: str, **extra: Any) -> None:
                if audited and workflow is not None:
                    await workflow._audit(ctx, action, {"step": step_name, **extra})

            trace: contextlib.AbstractAsyncContextManager[Any] = (
                telemetry.trace(
                    "loom.workflow.step",
                    step=step_name,
                    user_id=ctx.user_id,
                    session_id=ctx.session_id,
                    pattern="workflow",
                )
                if traced and telemetry is not None
                else contextlib.nullcontext()
            )
            async with trace:
                if traced:
                    _studio.step_input(
                        args[0] if len(args) == 1 and not kwargs
                        else {"args": args, **kwargs} if args else kwargs
                    )
                await _audit("step_started")
                try:
                    out = await f(*args, **kwargs)
                except Exception as exc:
                    await _audit("step_failed", error=str(exc))
                    raise
                await _audit("step_completed")
                if traced:
                    _studio.step_output(out)
                return out

        # Preserve the original name for introspection helpers.
        # ``__qualname__`` may be missing on partial / lambdas; coerce
        # any non-str fallback through ``str()`` to satisfy the type.
        _wrapped.__name__ = step_name
        qual = getattr(original, "__qualname__", step_name)
        _wrapped.__qualname__ = qual if isinstance(qual, str) else step_name
        _wrapped.__wrapped__ = original  # type: ignore[attr-defined]
        return _wrapped

    if fn is not None:
        return _wrap(fn)
    return _wrap


# ---------------------------------------------------------------------------
# audit_log= resolver — accepts an AuditLog instance, a path string /
# Path (auto-wrapped as ``FileAuditLog``), or ``None``. Validates at
# construction time so a wrong-shape value (e.g. a bare ``list``) fails
# loudly here instead of deep inside ``Workflow._audit`` with the
# cryptic ``list.append() takes no keyword arguments``.
# ---------------------------------------------------------------------------


async def _eval_classifier(
    fn: Callable[..., Any], value: Any, state: Mapping[str, Any] | None = None
) -> Any:
    """Run a router classifier against ``value`` and return the
    routing key. Tolerates both sync and async classifier functions
    so callers can write either:

    .. code-block:: python

        def classify(q: str) -> str: ...                # sync
        async def classify(q: str) -> str: ...          # async — calls a model

    Async classifiers are awaited; sync ones are called directly.
    Without this, an ``async def`` classifier would surface as a
    coroutine object in the routing dict and the router would
    raise ``no matching route``.
    """
    args: tuple[Any, ...] = (value,)
    if state is not None and _wants_state(fn):
        args = (value, WorkflowState(None, state))
    if inspect.iscoroutinefunction(fn):
        return await fn(*args)
    result = fn(*args)
    # Defensive: a sync wrapper may still return a coroutine
    # (e.g. ``lambda v: some_async_fn(v)``). Await it transparently
    # rather than stringifying the coroutine repr.
    if inspect.iscoroutine(result):
        return await result
    return result


def _resolve_audit_log(spec: Any) -> AuditLog | None:
    """Delegate to the public :func:`resolve_audit_log` resolver.

    Kept as a thin module-level wrapper so existing call sites
    (Workflow constructors) stay unchanged. See
    :func:`loomflow.security.resolve_audit_log` for the accepted
    forms — instance, path, dict, or None.
    """
    from ..security.audit import resolve_audit_log

    return resolve_audit_log(spec)


# ---------------------------------------------------------------------------
# Workflow — the main primitive
# ---------------------------------------------------------------------------


class Workflow:
    """Developer-controlled directed graph. Peer of
    :class:`~loomflow.Agent`.

    Not strictly a DAG — cycles are first-class (feedback /
    refinement loops), bounded by the ``max_steps`` and
    ``max_visits_per_node`` safety caps.

    Which primitive when:

    * **Deterministic routing / fixed steps** (the developer
      decides the control flow) → this class. ``Workflow.route``
      covers classify-then-dispatch with *your* classifier
      function.
    * **LLM-driven routing to one specialist** →
      :meth:`loomflow.Team.router` (Router architecture).
    * **LLM-driven delegation across many agents** →
      :meth:`loomflow.Team.supervisor` and friends, or
      ``Agent(architecture=...)``.
    * **Drawing a picture of an agent tree** → ``loomflow.graph``
      (visualization only — it never executes anything).

    Construct with the explicit graph builder (``add_node`` /
    ``add_edge`` / ``set_start``) for full control, or use one of
    the sugar classmethods for common shapes:

    * :meth:`chain` — linear sequence
    * :meth:`route` — classify, then dispatch
    * :meth:`parallel` — fan out, run, merge

    Run with :meth:`run` (collects everything, returns a
    :class:`WorkflowResult`) or :meth:`stream` (yields
    :class:`~loomflow.Event` per step).

    **Parallel scheduling — fan-out and joins.** Execution is
    readiness-based: a node runs as soon as its inputs are complete,
    so independent branches run concurrently (bounded by
    ``max_concurrency``). The data-flow contract:

    * Calling :meth:`add_edge` more than once from the same source
      **fans out** — every target receives the source's output and
      the branches run concurrently.
    * A router (:meth:`add_router`) still picks exactly **one**
      branch per evaluation; untaken branches never run.
    * A node with several in-edges is an **AND-join**: it waits
      until no in-flight (or upstream-pending) node can still
      deliver to it, then runs once. With a single delivered input
      it receives the bare value — exactly the sequential model,
      so router merge points behave as before. With two or more
      delivered inputs it receives a ``list`` of the values ordered
      by edge **declaration** order (the same list contract as
      :meth:`parallel`'s ``merge``), not by completion order.
    * Cycles stay first-class. ``max_steps`` /
      ``max_visits_per_node`` are enforced globally by a single
      scheduler task that owns all counters, so the caps are
      race-free under concurrency. Join buffering is per wave (a
      wave is one loop iteration: a value that travels a loop's edge
      back to its head starts the next wave): a join only ever
      merges inputs delivered in the same wave, and on a later loop
      iteration where only one in-edge delivers, it receives that
      bare value. "Can still deliver" follows the graph's forward
      edges within the wave (a loop's edge back to its head doesn't
      count), so a fan-out inside a loop runs concurrently and its
      join fires once per iteration. A join outside the loop that
      one branch reaches while another loops back fires for each
      wave with what that wave delivered — never with a mix.
    * A failing node cancels in-flight siblings and fails the run
      with the original exception. An interrupted Agent / Workflow
      node stops the run (see :class:`WorkflowResult`).
    * ``result.output`` is the output of the node the run ended on.
      When several branches end without meeting, it is the deepest
      one (longest path from the entry), then the one declared last
      — never whichever finished last, so a slow sibling can't
      change the answer. In a loop, branches that ended in the last
      iteration win over ones that ended in an earlier one.
    * A sync (``def``) node runs on a worker thread. Cancelling the
      run (a failing sibling, a timeout) returns promptly, but the
      thread itself can't be stopped: the function finishes in the
      background and its result is dropped.
    * ``add_node(..., timeout=, retries=)`` bound a node's attempt
      and retry it on failure.
    * With ``telemetry=``, one ``loom.workflow`` span covers the run
      and every ``loom.workflow.step`` span is its child, so a run
      is one trace.
    * A run is not durable unless you pass ``checkpointer=`` (and a
      ``session_id``) to :meth:`run` / :meth:`stream`: then a run
      that failed, was interrupted or crashed continues from its
      completed nodes when run again — see :meth:`run`.
    * Every edge, router route and default must name a registered
      node; a typo fails when the run starts, before any node runs.

    Purely sequential graphs (chains, routers) execute exactly as
    they did under the sequential walker — same events, same order.

    Compose with :class:`~loomflow.Agent`:

    * **Agent as a step** — pass an ``Agent`` instance to
      :meth:`add_node`; the framework calls ``.run`` and threads
      the live :class:`RunContext` through.
    * **Workflow as a tool** — call :meth:`as_tool` to get a
      :class:`Tool` an Agent can invoke.

    Both share the framework's observability spine: ``user_id`` is
    forwarded to nested agent runs, telemetry spans nest correctly,
    audit-log entries carry per-step attribution.
    """

    def __init__(
        self,
        name: str = "workflow",
        *,
        telemetry: Telemetry | None = None,
        audit_log: AuditLog | str | Path | dict[str, Any] | None = None,
        memory: Memory | None = None,
        response_tone: str | None = None,
        max_steps: int = 100,
        max_visits_per_node: int = 25,
        max_concurrency: int = 8,
        workspace: Any | str | Mapping[str, Any] | None = None,
        state: Mapping[str, Any] | None = None,
        reducers: Mapping[str, Callable[[Any, Any], Any]] | None = None,
    ) -> None:
        """Construct an empty workflow.

        Cycles are supported — feedback loops (``A → B → classify
        → (C|D|END) → B`` and similar refinement patterns) are
        first-class. ``max_steps`` and ``max_visits_per_node`` are
        the safety caps that keep a buggy router (always picking
        the same branch) from looping forever.

        * ``max_steps`` — total steps executed in one ``run`` /
          ``stream`` call. Linear workflows visit each node once;
          cyclic flows pay this budget per iteration.
        * ``max_visits_per_node`` — any single node can be entered
          this many times. Tighter than ``max_steps`` because most
          runaways are one node looping on itself.
        * ``max_concurrency`` — how many nodes may execute at the
          same time when the graph fans out (multiple ``add_edge``
          calls from one source). Sequential graphs never have more
          than one ready node, so this cap is invisible to them.

        ``memory`` is the **shared agent memory** for this run.
        Any :class:`~loomflow.Agent` step that did *not* receive
        an explicit ``memory=`` at construction picks this up at
        run time, so episodes / facts written by one agent are
        visible to the next without per-agent wiring. Agents that
        DID specify their own memory keep using it — explicit
        always wins. Pass an instance once and reuse it across
        ``wf.run()`` calls to keep memory across "conversations".

        ``state`` is the starting **shared state** of every run (a
        fresh copy each time; ``run(state=...)`` adds to it), and
        ``reducers`` says how a key combines an old value with a new
        one instead of replacing it (``{"notes": operator.add}``). A
        node or router that declares a ``state`` parameter reads and
        writes it — see :class:`WorkflowState`.

        Hit either cap and the workflow raises
        :class:`WorkflowLimitError` (a ``RuntimeError``) with the
        offending node named.
        """
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if max_visits_per_node < 1:
            raise ValueError("max_visits_per_node must be >= 1")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.name = name
        self._nodes: dict[str, _StepFn] = {}
        self._raw_nodes: dict[str, StepLike] = {}  # for ``as_tool`` schema
        # Out-edges per source node, in declaration order. A source
        # holds EITHER a list of plain targets (several = fan-out)
        # OR a single ``_Router`` (always alone in its list) — the
        # builder methods keep the two shapes mutually exclusive.
        self._edges: dict[str, list[_EdgeTarget]] = {}
        self._start: str | None = None
        # Set when ``add_router(START, ...)`` is called; ``stream``
        # evaluates this on the input to pick the first node when
        # ``_start`` is ``None``. See ``add_router`` for semantics.
        self._entry_router: _Router | None = None
        self._telemetry = telemetry
        self._audit_log = _resolve_audit_log(audit_log)
        self._memory = memory
        # Workflow-level default response tone. Nested ``Agent`` steps
        # that didn't set their own ``response_tone=`` inherit this via
        # an ambient contextvar installed in ``stream``. None = no
        # propagation. See ``loomflow.core.tone`` for preset semantics.
        self._response_tone = response_tone
        # Workflow-level shared notebook. Nested ``Agent`` steps that
        # didn't set their own ``workspace=`` pick this up at run
        # start via :data:`_ambient_workspace_var` and auto-wire the
        # five notebook tools onto themselves. One Workflow + one
        # workspace gives every nested agent a shared scratchpad
        # without per-agent wiring.
        from ..workspace.resolver import resolve_workspace as _resolve_ws
        self._workspace: Any = _resolve_ws(workspace)
        self._max_steps = max_steps
        self._max_visits_per_node = max_visits_per_node
        self._max_concurrency = max_concurrency
        self._state: dict[str, Any] = dict(state or {})
        self._reducers: dict[str, Callable[[Any, Any], Any]] = dict(reducers or {})
        for key, reducer in self._reducers.items():
            if not callable(reducer):
                raise TypeError(f"the reducer for state key {key!r} is not callable")
        # Nodes that always receive a list (``add_node(join="list")``).
        self._list_joins: set[str] = set()
        # Routers' own time limits, by source node (None = the entry).
        self._router_timeouts: dict[str | None, float] = {}

    # ---- graph builder ----------------------------------------------------

    def add_node(
        self,
        name: str,
        fn: StepLike,
        *,
        timeout: float | None = None,
        retries: int = 0,
        retry_backoff: float = 0.5,
        retry_on: RetryOn | None = None,
        join: str = "auto",
    ) -> Workflow:
        """Register a node. ``fn`` can be an ``async def``, a sync
        function, an ``Agent`` instance, or a nested ``Workflow``.

        ``timeout`` is the seconds one attempt may take; an attempt
        that runs out is cancelled and raises ``TimeoutError`` (a sync
        function's thread keeps running in the background — see the
        class docstring). ``retries`` is how many more attempts a
        failed (or timed-out) node gets before the failure fails the
        run, waiting ``retry_backoff`` seconds before the first retry
        and twice as long before each one after. A retried node runs
        again from the start with the same input, so only retry nodes
        that are safe to run twice. An interrupted Agent node is not a
        failure and is not retried.

        Not every failure is retried: a ``TypeError``,
        ``AttributeError``, ``NameError``, ``ImportError`` or
        ``NotImplementedError`` means a bug no second attempt fixes,
        and a node can raise :class:`NonRetryableError` to say the
        same about its own failure. ``retry_on`` (an exception type, a
        tuple of them, or a function ``exc -> bool``) replaces that
        default with your own choice. The wait before a retry is
        capped at 60 seconds and has a little randomness added.

        ``join="list"`` makes the node always receive a list of its
        inputs, also when only one in-edge delivered — use it on a
        join whose number of inputs depends on routing. The default
        ``"auto"`` passes a single input bare.

        A function node that declares a ``state`` parameter (after its
        first one) receives the run's :class:`WorkflowState`.
        """
        if name in self._nodes:
            raise ValueError(f"node {name!r} already registered")
        if join not in ("auto", "list"):
            raise ValueError(f'join must be "auto" or "list", got {join!r}')
        self._nodes[name] = _with_policy(
            _coerce_step(fn),
            name=name,
            timeout=timeout,
            retries=retries,
            retry_backoff=retry_backoff,
            retry_on=retry_on,
        )
        self._raw_nodes[name] = fn
        if join == "list":
            self._list_joins.add(name)
        return self

    def add_map(
        self,
        name: str,
        fn: StepLike,
        *,
        max_concurrency: int | None = None,
        return_exceptions: bool = False,
        timeout: float | None = None,
        retries: int = 0,
        retry_backoff: float = 0.5,
        retry_on: RetryOn | None = None,
    ) -> Workflow:
        """Register a node that runs ``fn`` once per item of the list
        it receives, concurrently, and returns the results as a list
        in the items' order::

            wf.add_node("split", split_into_sections)   # returns a list
            wf.add_map("summarise", summariser_agent, max_concurrency=4)
            wf.add_node("combine", combine)             # receives the list
            wf.add_edge("split", "summarise")
            wf.add_edge("summarise", "combine")

        ``fn`` is anything :meth:`add_node` takes. ``timeout`` /
        ``retries`` / ``retry_on`` apply to **each item**.
        ``max_concurrency`` caps how many items run at once (default:
        all of them). A failing item cancels the others and fails the
        node, unless ``return_exceptions=True``: then the exception
        object takes that item's place in the list. (A checkpoint
        keeps an exception's type name and message; after a resume
        that place holds a :class:`WorkflowStoredError`. Test failed
        items with ``isinstance(item, Exception)``.)

        With a checkpointer every finished item is saved as it
        completes, so a run that stops halfway redoes only the items
        that had not finished. An item may call :func:`pause`; its
        request id is ``"<name>/<index>"``.
        """
        item = _with_policy(
            _coerce_step(fn),
            name=name,
            timeout=timeout,
            retries=retries,
            retry_backoff=retry_backoff,
            retry_on=retry_on,
        )
        if max_concurrency is not None and max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")

        async def _map(value: Any) -> Any:
            if isinstance(value, str | bytes | Mapping) or not hasattr(value, "__iter__"):
                raise WorkflowError(
                    f"map node {name!r} needs a list of items, got {type(value).__name__}"
                )
            items = list(value)
            return await _run_branches(
                [str(i) for i in range(len(items))],
                [item] * len(items),
                items,
                span_prefix=name,
                max_concurrency=max_concurrency,
                return_exceptions=return_exceptions,
            )

        _map._loom_map = fn  # type: ignore[attr-defined]
        return self.add_node(name, _map)

    def add_edge(
        self, source: str | _Sentinel, target: str | _Sentinel
    ) -> Workflow:
        """Add an unconditional edge from ``source`` to ``target``.

        ``source`` can be ``START`` as an alias for
        :meth:`set_start` — ``add_edge(START, "first")`` reads
        symmetrically with ``add_edge("last", END)`` and matches
        the pattern users coming from LangGraph expect. The
        ``target`` of an ``add_edge(START, ...)`` call must be a
        registered node name (not another sentinel).

        Calling ``add_edge`` again with the **same source** fans
        out: every target receives the source's output and the
        branches run concurrently (see the class docstring for the
        join contract). A repeated identical edge is a no-op, and
        adding a plain edge to a source that has a router replaces
        the router (a source is either a fan-out or a router,
        never both).
        """
        if isinstance(source, _Sentinel):
            if source is not START:
                raise ValueError(
                    f"add_edge source must be a node name or START; "
                    f"got sentinel {source!r}. Use add_edge(node, END) "
                    f"to terminate, set_start(name) / "
                    f"add_edge(START, name) to mark entry."
                )
            if isinstance(target, _Sentinel):
                raise ValueError(
                    "add_edge(START, target): target must be a "
                    "registered node name, not a sentinel."
                )
            return self.set_start(target)
        if target is START:
            raise ValueError(
                f"add_edge({source!r}, START): START is only where a run "
                "enters the graph. To loop, point the edge at the first "
                "node; to finish, use END."
            )
        self._validate_source(source)
        existing = self._edges.get(source)
        if existing is None or any(
            isinstance(t, _Router) for t in existing
        ):
            # First edge from this source, or replacing a router
            # (preserves the historical last-call-wins semantics
            # between add_edge and add_router on one source).
            self._edges[source] = [target]
        elif target not in existing:
            existing.append(target)  # fan-out
        return self

    def add_router(
        self,
        source: str | _Sentinel,
        fn: Callable[[Any], Any],
        routes: Mapping[Any, str | _Sentinel],
        *,
        default: str | _Sentinel | None = None,
        timeout: float | None = None,
    ) -> Workflow:
        """Attach a conditional edge to ``source``.

        ``fn`` may be async (a model call) and may declare a ``state``
        parameter to read the run's shared state. ``timeout`` bounds
        it in seconds. A router that fails or times out fails the
        run; with a checkpointer the node before it is kept, and only
        the router runs again on resume.

        At runtime ``fn(previous_output)`` is called; the returned
        key is looked up in ``routes`` to pick the next node. Keys
        not in ``routes`` fall through to ``default`` (or raise if
        no default is set).

        ``source`` can be ``START`` to **branch at the entry of the
        graph** — ``fn(input)`` is evaluated against the workflow's
        input value and the matching node becomes the first node
        executed. Mirrors LangGraph's ``add_conditional_edges(START,
        ...)`` and avoids the no-op "passthrough entry" pattern.
        ``set_start`` and ``add_router(START, ...)`` are mutually
        exclusive — calling one resets the other.
        """
        if timeout is not None and not timeout > 0:
            raise ValueError(f"timeout must be more than 0, got {timeout!r}")
        timeout_key = None if isinstance(source, _Sentinel) else source
        if timeout is None:
            self._router_timeouts.pop(timeout_key, None)
        else:
            self._router_timeouts[timeout_key] = timeout
        # Normalize routes once for both code paths.
        normalized: dict[str, str] = {}
        if default is START or any(v is START for v in routes.values()):
            raise ValueError(
                f"add_router({source!r}, ...): a route can't lead to START, "
                "which is only where a run enters the graph. To loop, route "
                "to the first node; to finish, route to END."
            )
        for k, v in routes.items():
            # ``True`` / ``1`` as route keys: looked up by their text,
            # like the key the router returns (see ``_route_for``).
            if not isinstance(k, str):
                k = str(k)
                if k in routes:
                    continue
            if isinstance(v, _Sentinel):
                normalized[k] = "__END__"
            else:
                normalized[k] = v

        if isinstance(source, _Sentinel):
            if source is not START:
                raise ValueError(
                    f"add_router source must be a node name or START; "
                    f"got sentinel {source!r}. Use add_router(START, ...) "
                    f"to branch at the entry, or add_router(node, ...) "
                    f"for a mid-graph branch."
                )
            # Validate target nodes exist (catches typos at build
            # time rather than at first run). END targets are fine.
            for k, v in normalized.items():
                if v != "__END__" and v not in self._nodes:
                    raise ValueError(
                        f"add_router(START, ...): route {k!r} → {v!r} "
                        f"is not a registered node. Call "
                        f"add_node({v!r}, ...) first."
                    )
            self._entry_router = _Router(
                fn=fn, routes=normalized, default=default
            )
            # Entry router supersedes any explicit set_start — keep
            # _start in sync so introspection stays consistent.
            self._start = None
            return self

        self._validate_source(source)
        # A router always sits alone on its source — it supersedes
        # any previously added plain edges (last call wins, matching
        # the historical overwrite semantics).
        self._edges[source] = [
            _Router(fn=fn, routes=normalized, default=default)
        ]
        return self

    def set_start(self, node: str) -> Workflow:
        """Mark ``node`` as the graph's entry point.

        Mutually exclusive with :meth:`add_router` ``(START, ...)`` —
        whichever is called last wins.
        """
        if node not in self._nodes:
            raise ValueError(f"start node {node!r} is not registered")
        self._start = node
        # Clear any prior entry router so the two never coexist.
        self._entry_router = None
        return self

    # ---- run + stream -----------------------------------------------------

    async def run(
        self,
        input: Any = None,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        checkpointer: WorkflowCheckpointer | None = None,
        state: Mapping[str, Any] | None = None,
    ) -> WorkflowResult:
        """Execute the graph. Each node receives its upstream
        node's return value (an AND-join with several delivered
        inputs receives a list — see the class docstring); the final
        node's return is ``result.output``.

        ``user_id`` / ``session_id`` / ``metadata`` populate the
        live :class:`RunContext` for the duration of the run. Any
        nested :class:`Agent` runs (when a node is an Agent) inherit
        this context automatically. ``state`` adds to (and overrides)
        the workflow's starting shared state for this run.

        **Checkpoint and resume (opt-in).** Pass ``checkpointer=`` (an
        :class:`~loomflow.workflow.InMemoryCheckpointer`, a
        :class:`~loomflow.workflow.SqliteCheckpointer`, a
        :class:`~loomflow.workflow.PostgresCheckpointer`, or anything
        with their ``load`` / ``save`` / ``delete``) together with a
        ``session_id`` you choose. After every node that completes,
        the scheduler saves that node's output and what it needs to
        continue (buffered inputs, the nodes in flight and their
        inputs, the shared state, visit counts, usage). After the run
        failed, was cancelled or the process died, continue it with
        :meth:`resume` (no input needed — it is in the checkpoint), or
        by calling ``run`` again with the same workflow name,
        ``session_id``, ``user_id`` and input: completed nodes are not
        run again (their outputs come from the checkpoint and are
        re-emitted as ``WORKFLOW_STEP_COMPLETED`` events marked
        ``"replayed": True``), and the nodes that were in flight run
        again with the inputs they had. ``result.resumed`` says a
        checkpoint was used.

        The guarantee, precisely:

        * **Resume is between nodes, at-least-once.** A node's side
          effect happens before its checkpoint is written. Every node
          that was in flight when the run stopped — the one that
          failed, siblings cancelled with it, one that had finished
          but whose checkpoint had not been written yet — runs again
          from its start. Give such nodes idempotent side effects (or
          an idempotency key the downstream system honours). A node
          whose checkpoint was written never runs again in that run.
          A nested Workflow is ONE node: it is redone as a whole.
          :meth:`parallel`'s branches and :meth:`add_map`'s items are
          saved one by one: only the unfinished ones are redone.
        * **A paused run waits in its checkpoint.** A node that calls
          :func:`pause` stops the run with ``paused=True`` once its
          running siblings have finished; :meth:`resume` with the
          answer runs that node again from its top.
        * **An interrupted Agent node leaves the run resumable.** The
          run returns ``interrupted=True`` as usual and keeps its
          checkpoint; running again re-runs that node (and any
          sibling cancelled with it) with the same input, then
          carries on downstream. The agent run itself starts over
          unless the agent has its own durable runtime.
        * **A finished run leaves nothing behind.** Its checkpoint is
          deleted, so the next run on the same ``session_id`` starts
          from the first node — a completed run is never replayed
          into a new request. A ``run`` with a *different input* on a
          session that holds an unfinished checkpoint is a new
          request too: it starts over and replaces that checkpoint,
          with a ``UserWarning`` (use :meth:`resume` to continue the
          old one instead).
        * **Only node outputs and the shared state carry over.** The
          workflow input, every node output and every state value
          must be storable (JSON types, tuples, sets, bytes,
          datetimes, enums, dataclasses, Pydantic models); anything
          else raises
          :class:`~loomflow.workflow.WorkflowCheckpointError` naming
          the node, and the run fails there. State a node kept
          elsewhere (``RunContext.metadata``, globals) is not
          restored. In a loop only each node's latest output is kept;
          a replayed event of an earlier visit carries
          ``"superseded": True`` and no output.
        * **The graph must be the same.** A checkpoint written by a
          different graph (nodes or edges changed) is discarded with
          a warning and the run starts over (:meth:`resume` raises
          instead). A change inside a node's code is not detected.
        * One run per (workflow, user, session) at a time. A second
          one on the same checkpointer in the same process raises
          :class:`WorkflowBusyError`; across processes they would
          overwrite each other's checkpoint, so don't.

        Without ``checkpointer=`` nothing is stored and a rerun starts
        from the first node, as before.
        """
        events: list[Event] = []
        async with aclosing(
            self._stream_impl(
                input,
                user_id=user_id,
                session_id=session_id,
                metadata=metadata,
                checkpointer=checkpointer,
                state=state,
            )
        ) as stream:
            async for ev in stream:
                events.append(ev)
        return _result_from_events(events)

    def run_sync(
        self,
        input: Any = None,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        checkpointer: WorkflowCheckpointer | None = None,
        state: Mapping[str, Any] | None = None,
    ) -> WorkflowResult:
        """Blocking version of :meth:`run` for scripts and REPLs. Same
        arguments, same :class:`WorkflowResult`. Each call starts its
        own event loop; inside code that is already async it raises
        ``RuntimeError`` — use ``await wf.run(...)`` there."""
        import asyncio

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "Workflow.run_sync() cannot be called from inside a running "
                "event loop (an async function, a Jupyter notebook, an async "
                "web handler). Use `await workflow.run(...)` there instead."
            )

        async def _run() -> WorkflowResult:
            return await self.run(
                input,
                user_id=user_id,
                session_id=session_id,
                metadata=metadata,
                checkpointer=checkpointer,
                state=state,
            )

        return anyio.run(_run)

    async def resume(
        self,
        answer: Any = _NO_ANSWER,
        *,
        session_id: str,
        checkpointer: WorkflowCheckpointer,
        user_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> WorkflowResult:
        """Continue the unfinished run of ``session_id`` from its
        checkpoint — one that paused, failed, was interrupted or died.
        The input is not needed again: it is in the checkpoint.

        For a paused run pass the ``answer`` its :func:`pause` call is
        waiting for::

            result = await wf.run(order, session_id="o-17", checkpointer=store)
            if result.paused:
                print(result.requests[0].payload)        # what was asked
                result = await wf.resume("approved", session_id="o-17", checkpointer=store)

        When several requests are open, answer by id —
        ``{request.id: answer, ...}`` — all of them or some; the rest
        stay open. Without an ``answer`` a paused run just reports its
        requests again, and nothing runs.

        Raises :class:`WorkflowPauseError` when there is no unfinished
        run for the session, or an answer is given that nothing is
        waiting for, and :class:`WorkflowCheckpointError` when the
        graph changed since the checkpoint was written.
        """
        events: list[Event] = []
        async with aclosing(
            self._stream_impl(
                None,
                user_id=user_id,
                session_id=session_id,
                metadata=metadata,
                checkpointer=checkpointer,
                resume=_Resume(answer),
            )
        ) as stream:
            async for ev in stream:
                events.append(ev)
        return _result_from_events(events)

    async def clear_checkpoint(
        self,
        checkpointer: WorkflowCheckpointer,
        *,
        session_id: str,
        user_id: str | None = None,
    ) -> None:
        """Delete this workflow's checkpoint for ``session_id`` (and
        ``user_id``), so the next run starts from the first node."""
        await checkpointer.delete(checkpoint_key(self.name, session_id, user_id))

    async def stream(
        self,
        input: Any = None,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        checkpointer: WorkflowCheckpointer | None = None,
        state: Mapping[str, Any] | None = None,
        nested: bool = False,
    ) -> Any:  # AsyncIterator[Event] — typed as Any for sphinx-autoapi
        """Execute the graph as an async generator of
        :class:`~loomflow.Event` instances.

        Yields ``WORKFLOW_STARTED``, one ``WORKFLOW_STEP_STARTED`` /
        ``WORKFLOW_STEP_COMPLETED`` pair per visited node, and
        finally ``WORKFLOW_COMPLETED`` — or, when a node fails,
        ``WORKFLOW_STEP_FAILED`` and ``ERROR`` before the exception
        is raised. A node that calls :func:`pause` yields
        ``WORKFLOW_STEP_PAUSED`` instead of its completion, and the
        final ``WORKFLOW_COMPLETED`` then carries ``"paused": True``
        and the open ``"requests"``.
        Consumers can break out of the iterator early to cancel.

        ``nested=True`` also passes on what happens **inside** Agent
        and nested Workflow nodes — model chunks, tool calls, tool
        results, an inner workflow's steps — as they happen, each
        tagged ``payload["workflow_node"]`` with the node it came
        from (``"outer/inner"`` through a nested workflow). Use it to
        show a user the answer being written.

        When the graph fans out, events from concurrently running
        branches may interleave (a branch's ``STEP_STARTED`` can
        appear before a sibling's ``STEP_COMPLETED``); purely
        sequential graphs yield the exact sequence the sequential
        walker produced.

        ``checkpointer=`` makes the run resumable, as in :meth:`run`.
        A resumed run's ``WORKFLOW_STARTED`` carries ``"resumed":
        True`` and is followed by one ``WORKFLOW_STEP_COMPLETED``
        (``"replayed": True``) per node completed earlier.
        """
        async with aclosing(
            self._stream_public(
                input,
                user_id=user_id,
                session_id=session_id,
                metadata=metadata,
                checkpointer=checkpointer,
                state=state,
                nested=nested,
            )
        ) as events:
            async for event in events:
                yield event

    async def resume_stream(
        self,
        answer: Any = _NO_ANSWER,
        *,
        session_id: str,
        checkpointer: WorkflowCheckpointer,
        user_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        nested: bool = False,
    ) -> Any:  # AsyncIterator[Event]
        """:meth:`resume` as a stream of events (see :meth:`stream`)."""
        async with aclosing(
            self._stream_public(
                None,
                user_id=user_id,
                session_id=session_id,
                metadata=metadata,
                checkpointer=checkpointer,
                nested=nested,
                resume=_Resume(answer),
            )
        ) as events:
            async for event in events:
                yield event

    async def _stream_public(self, input: Any, **kwargs: Any) -> AsyncGenerator[Event, None]:
        async def produce(send: Callable[[Event], Awaitable[None]]) -> None:
            # The scheduler (``_stream_impl``) keeps a task group open
            # across its yields, so it is driven to the end, or closed,
            # inside this one producer task; the consumer never holds
            # that cancel scope and may simply ``break``.
            async with aclosing(self._stream_impl(input, **kwargs)) as inner:
                async for event in inner:
                    await send(event)

        events = stream_from(produce)
        try:
            async for event in events:
                yield event
        finally:
            await events.aclose()

    async def _stream_impl(
        self,
        input: Any = None,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        checkpointer: WorkflowCheckpointer | None = None,
        state: Mapping[str, Any] | None = None,
        nested: bool = False,
        resume: _Resume | None = None,
    ) -> AsyncGenerator[Event, None]:
        if checkpointer is not None and session_id is None:
            raise ValueError(
                "checkpointer= needs a session_id: the checkpoint is found again "
                "by (workflow name, user_id, session_id), so pass the same "
                "session_id when you run again to resume"
            )
        # Studio records the run (a no-op unless recording): the
        # workflow's own span, then each step's output from the events.
        sid = session_id if session_id is not None else new_id("wf_session")
        async with _studio.workflow_run(self, input, user_id=user_id, session_id=sid) as studio:
            async with aclosing(
                self._run_graph(
                    input,
                    user_id=user_id,
                    session_id=sid,
                    metadata=metadata,
                    checkpointer=checkpointer,
                    state=state,
                    nested=nested,
                    resume=resume,
                )
            ) as events:
                async for event in events:
                    _studio.workflow_event(studio, event)
                    yield event

    async def _run_graph(
        self,
        input: Any = None,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[Event, None]:
        """The scheduler under one ``loom.workflow`` root span.

        Without the root every step span starts a trace of its own.
        The span is opened on the workflow's own telemetry only:
        Studio records its own workflow span (``_studio.workflow_run``).
        Worker tasks are spawned inside it, so step spans (and the
        Agent runs under them) inherit it as their parent.
        """
        root = self._telemetry
        if root is None or isinstance(root, NoTelemetry):
            async with aclosing(
                self._schedule(input, user_id=user_id, session_id=session_id, **kwargs)
            ) as events:
                async for event in events:
                    yield event
            return
        async with root.trace(
            "loom.workflow",
            workflow=self.name,
            user_id=user_id,
            session_id=session_id,
            pattern="workflow",
        ) as span:
            async with aclosing(
                self._schedule(input, user_id=user_id, session_id=session_id, **kwargs)
            ) as events:
                async for event in events:
                    if event.kind == EventKind.WORKFLOW_COMPLETED and "workflow_node" not in (
                        event.payload
                    ):
                        if event.payload.get("interrupted"):
                            span.attributes["interruption_reason"] = event.payload.get(
                                "interruption_reason"
                            )
                        if event.payload.get("paused"):
                            span.attributes["paused"] = True
                    yield event

    async def _schedule(
        self,
        input: Any = None,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        checkpointer: WorkflowCheckpointer | None = None,
        state: Mapping[str, Any] | None = None,
        nested: bool = False,
        resume: _Resume | None = None,
    ) -> AsyncGenerator[Event, None]:
        if self._start is None and self._entry_router is None:
            raise RuntimeError(
                f"workflow {self.name!r} has no start node; "
                "call set_start(name) / add_edge(START, name) / "
                "add_router(START, ...) or use one of the sugar "
                "constructors (chain / route / parallel)"
            )

        # Auto-generate a session_id if the caller didn't supply
        # one. Every Event needs one (for trace correlation), and
        # downstream consumers expect a stable id per workflow run.
        self._validate_graph()
        sid = session_id if session_id is not None else new_id("wf_session")

        # Install a RunContext so @step decorators and nested agent
        # runs can pick up user_id / session_id / telemetry hookup.
        run_meta = dict(metadata or {})
        # The workflow's telemetry, plus Studio's sink when recording.
        telemetry = _studio.compose(self._telemetry)
        if telemetry is not None:
            run_meta["_workflow_telemetry"] = telemetry
        run_meta["_workflow"] = self  # for @step's audit entries
        # Agent / nested Workflow nodes report their usage here.
        usage_parts: list[Usage] = []
        run_meta[_USAGE_KEY] = usage_parts
        ctx = RunContext(
            user_id=user_id,
            session_id=sid,
            metadata=run_meta,
        )
        token = _ctx_var.set(ctx)
        # Opened once the checkpoint is read (below): a continued run
        # reuses the journal key its checkpoint saved.
        container: AbstractContextManager[None] | None = None
        # Install the workflow's ``memory=`` (if any) as the
        # ambient memory for this run. Nested ``Agent`` steps that
        # didn't get their own ``memory=`` at construction read
        # this contextvar and use it instead of their default.
        # Explicit-on-Agent always wins; we only fill the gap.
        # A workflow without one of its own passes on what it runs
        # inside (an outer workflow's, or a coordinator's memory).
        memory_token = _ambient_memory_var.set(
            self._memory if self._memory is not None else _ambient_memory_var.get()
        )
        # Same pattern for ``response_tone``: nested agents that
        # didn't set their own pick up the workflow-level tone.
        tone_token = _ambient_response_tone_var.set(
            self._response_tone
            if self._response_tone is not None
            else _ambient_response_tone_var.get()
        )
        # Workspace ambient — nested ``Agent`` steps that didn't set
        # their own ``workspace=`` see the workflow's notebook here
        # and auto-wire the five notebook tools at run start.
        workspace_token = _ambient_workspace_var.set(
            self._workspace
            if self._workspace is not None
            else _ambient_workspace_var.get()
        )
        # One run per checkpoint at a time (in this process).
        busy: tuple[int, str] | None = None

        try:
            # ---- checkpoint: find an unfinished run to continue ---
            ckpt_key = checkpoint_key(self.name, sid, user_id)
            input_digest = graph_digest = ""
            restored: dict[str, Any] | None = None
            if checkpointer is not None:
                claim = (id(checkpointer), ckpt_key)
                # A consumer that just broke out of stream() is
                # still being torn down (its generator closes a few
                # loop turns later): give it a moment before refusing.
                for _ in range(40):
                    if claim not in _RUNNING:
                        break
                    await anyio.sleep(0.005)
                if claim in _RUNNING:
                    raise WorkflowBusyError(
                        f"workflow {self.name!r} is already running for session {sid!r} "
                        "on this checkpointer; two runs on one checkpoint would "
                        "overwrite each other. Wait for it, or use another session_id."
                    )
                _RUNNING.add(claim)
                busy = claim
                graph_digest = self._graph_signature()
                blob = await checkpointer.load(ckpt_key)
                saved = (
                    decode_state(blob, workflow=self.name, session_id=sid)
                    if blob is not None
                    else None
                )
                if resume is not None:
                    if saved is None:
                        raise WorkflowPauseError(
                            f"nothing to resume: workflow {self.name!r} has no unfinished "
                            f"run for session {sid!r} (a finished run leaves no checkpoint)"
                        )
                    if saved.get("graph") != graph_digest:
                        raise WorkflowCheckpointError(
                            f"the checkpoint of workflow {self.name!r} for session {sid!r} "
                            "was written by a different graph (nodes or edges changed) and "
                            "can't be resumed; delete it (Workflow.clear_checkpoint) and "
                            "run again"
                        )
                    restored = saved
                    input = saved["input_value"]
                    input_digest = saved["input"]
                else:
                    check_value(input, f"the input of workflow {self.name!r}")
                    input_digest = fingerprint(input)
                    if saved is None:
                        pass
                    elif saved.get("input") != input_digest:
                        # A different input is a new request on this
                        # session, not the old run again: start over.
                        warnings.warn(
                            f"session {sid!r} holds an unfinished run of workflow "
                            f"{self.name!r} with a different input; starting over and "
                            "replacing it. To continue the unfinished run instead, call "
                            "Workflow.resume(session_id=..., checkpointer=...).",
                            UserWarning,
                            stacklevel=2,
                        )
                    elif saved.get("graph") != graph_digest:
                        warnings.warn(
                            f"the checkpoint of workflow {self.name!r} for session "
                            f"{sid!r} was written by a different graph (nodes or "
                            "edges changed); discarding it and starting the run over",
                            UserWarning,
                            stacklevel=2,
                        )
                    else:
                        restored = saved
            elif resume is not None:  # pragma: no cover — the public API requires one
                raise WorkflowPauseError("resume needs a checkpointer")
            if restored is not None:
                # ``Workflow.route`` handlers read the original input
                # from the run's metadata; the classifier that put it
                # there is not run again.
                run_meta.setdefault("_route_original_input", input)

            # ---- journal ----------------------------------------
            # Agent nodes run as child runs of this workflow run on a
            # journaled runtime: separate journal namespaces, no
            # waiting on each other (see ``journal_container``). A run
            # continued from its checkpoint keeps the key it started
            # with, so a node that runs again (a paused node, resumed)
            # replays the steps it journaled, instead of asking the
            # model again. Checkpoints written before the key was
            # saved get a fresh one: their nodes re-run, as they did.
            journal_run = str(
                (restored or {}).get("journal_run") or ctx.run_id or new_id("wfrun")
            )
            container = journal_container(
                sid, user_id, label=f"workflow:{self.name}", run_id=journal_run
            )
            container.__enter__()

            # ---- shared state -----------------------------------
            # ``base_state`` plus the writes in ``write_log``, applied
            # in the order of the graph (loop iteration, depth, node
            # declaration, visit) — never the order siblings happened
            # to finish in. ``wf_state`` is that sum, kept current.
            base_state: dict[str, Any]
            write_log: list[tuple[tuple[int, int, int, int, int], str, Any]] = []
            if restored is not None:
                base_state = dict(restored["state"])
                write_log = [(tuple(order), key, value) for order, key, value in restored["writes"]]
            else:
                base_state = copy.deepcopy(self._state)
                base_state.update(state or {})
                if checkpointer is not None and base_state:
                    check_value(base_state, f"the starting state of workflow {self.name!r}")
            wf_state: dict[str, Any] = {}

            def _fold() -> None:
                wf_state.clear()
                wf_state.update(_isolated(base_state))
                for _, key, value in write_log:
                    _reduce(wf_state, self._reducers, key, value)

            _fold()

            yield Event(
                kind=EventKind.WORKFLOW_STARTED,
                session_id=sid,
                payload={
                    "workflow": self.name,
                    "input": input,
                    **({"resumed": True} if restored is not None else {}),
                },
            )

            tel = telemetry or NoTelemetry()

            # Resolve the first node. When ``add_router(START, ...)``
            # was used, evaluate the entry router on the input to
            # pick the entry node. Otherwise use the explicit start.
            # (A resumed run is past its entry.)
            if restored is not None:
                first = None
            elif self._entry_router is not None:
                key = await self._router_key(self._entry_router, input, wf_state, None, tel)
                target = _route_for(self._entry_router.routes, key)
                if target is None:
                    if self._entry_router.default is None:
                        raise WorkflowRoutingError(
                            f"entry router on {self.name!r} produced "
                            f"key {key!r} with no matching route and "
                            f"no default"
                        )
                    if isinstance(self._entry_router.default, _Sentinel):
                        first = None
                    else:
                        first = self._entry_router.default
                elif target == "__END__":
                    first = None
                else:
                    first = target
            else:
                first = self._start

            # ---- readiness-based scheduler ----------------------
            # A SINGLE scheduler (this generator) owns every piece
            # of mutable state — visit counts, the global step
            # budget, pending-input buffers, the active set, the
            # shared state. Node bodies run in worker tasks spawned
            # into one anyio task group and report lifecycle messages
            # back over a memory channel, so no counter is ever
            # touched by two tasks: caps stay race-free by
            # construction. Cycles are supported up to the
            # per-workflow caps, exactly as under the sequential
            # walker.
            visit_counts: dict[str, int] = {}
            total_steps = 0
            last_value: Any = input

            decl_order, reach, rank, back_edges = self._edge_topology()
            loops = _loop_distance(self._nodes, decl_order, back_edges)
            node_order = {n: i for i, n in enumerate(self._nodes)}
            # Every node execution belongs to a WAVE — a loop
            # iteration. The entry is wave 0; a value that travels a
            # loop's back edge is delivered into the next wave; every
            # other delivery stays in its sender's wave. Waves follow
            # from the graph and the routing decisions alone, never
            # from which sibling finished first, and they are what
            # keeps a join from merging one iteration's input with
            # another's.
            #
            # Outputs of the nodes that ended a path, as node ->
            # (wave, output): the run's output is picked from these by
            # wave, then graph position — never by completion timing.
            ended: dict[str, tuple[int, Any]] = {}
            interrupted_at: tuple[str, str] | None = None
            # Buffered deliveries per (node, wave): (declaration
            # index of the in-edge, arrival sequence, value). Sorted
            # at fire time so an AND-join's input list follows edge
            # declaration order, not completion order.
            pending: dict[tuple[str, int], list[tuple[int, int, Any]]] = {}
            active: dict[str, int] = {}  # node -> running (or paused) instances
            running: dict[tuple[str, int], int] = {}  # (node, wave) -> same
            inflight = 0  # workers spawned but not yet finished
            arrival = 0
            # Pausing (``pause()``): the open requests per paused node
            # — ``(request id, payload)`` — and the answers given so
            # far per request id. A paused node stays "live" (in
            # ``active`` / ``running``) so a join below it keeps
            # waiting, but holds no worker.
            paused: dict[str, list[tuple[str, Any]]] = {}
            answers: dict[str, list[tuple[Any, Any]]] = {}
            # What a fan-out / map node finished before the run
            # stopped: node -> {branch: {"v": result, "w": writes}}.
            partials: dict[str, dict[str, Any]] = {}
            # Nodes that completed but whose router failed.
            unrouted: list[tuple[str, int, Any]] = []

            send, recv = anyio.create_memory_object_stream[
                tuple[str, str, int, Any]
            ](math.inf)
            limiter = anyio.CapacityLimiter(self._max_concurrency)

            def _deliver(dst: str, idx: int, val: Any, wave: int) -> None:
                nonlocal arrival
                arrival += 1
                pending.setdefault((dst, wave), []).append((idx, arrival, val))

            def _ready_nodes() -> list[tuple[str, int]]:
                """``(node, wave)`` pairs whose buffered inputs are
                complete, earliest wave first, then declaration order.

                A node is ready for a wave when it has at least one
                input delivered in that wave, is not itself running,
                and no *other* node that is running, paused or holds
                buffered input **in the same wave** can still reach it
                through the static forward edges — the
                AND-join-by-quiescence rule. (Work in another wave can
                only ever deliver into that other wave's buffer — or,
                through a loop's back edge, into a later one: a loop
                head with several back edges waits for every branch
                that can still loop back to it.) If
                nothing is running or paused and joins would starve
                each other, the first pending one fires as a
                documented tie-break.
                """
                buffered = sorted(
                    (key for key, buf in pending.items() if buf),
                    key=lambda key: (key[1], node_order[key[0]]),
                )
                live = {key for key, count in running.items() if count > 0}
                live.update(buffered)
                ready: list[tuple[str, int]] = []
                for d, wave in buffered:
                    if active.get(d, 0) > 0:
                        continue
                    if any(
                        w == wave and o != d and d in reach.get(o, set())
                        for o, w in live
                    ):
                        continue
                    # A node's iterations run in order: a later one
                    # waits while an earlier one can still be fed
                    # (else a slow or paused branch would let them
                    # swap, and the result would depend on timing).
                    # Likewise while work in an earlier wave can still
                    # loop back into this one.
                    if any(
                        w < wave
                        and (o == d or loops[o].get(d, math.inf) <= wave - w)
                        for o, w in live
                    ):
                        continue
                    ready.append((d, wave))
                if not ready and inflight == 0 and not paused and buffered:
                    return [buffered[0]]
                return ready

            # What a checkpoint needs beyond the buffers above: the
            # completed steps in order (for ``visited`` / ``per_step``)
            # and each running node's wave and input (to run it again).
            history: list[tuple[str, Any]] = []
            in_flight: dict[str, tuple[int, Any]] = {}
            if restored is not None:
                values = restored["values"]
                visit_counts.update(restored["visit_counts"])
                total_steps = int(restored["total_steps"])
                arrival = int(restored["arrival"])
                last_value = values[restored["last_value"]]
                for name, wave_, deliveries in restored["pending"]:
                    pending[(name, wave_)] = [(i, a, values[v]) for i, a, v in deliveries]
                for name, wave_, ref in restored["ended"]:
                    ended[name] = (wave_, values[ref])
                for name, wave_, ref in restored["in_flight"]:
                    in_flight[name] = (wave_, values[ref])
                for name, wave_, ref in restored["unrouted"]:
                    unrouted.append((name, wave_, values[ref]))
                for entry in restored["history"]:
                    history.append((entry[0], values[entry[1]] if len(entry) > 1 else _DROPPED))
                for name, requests in restored["paused"]:
                    paused[name] = [(path, payload) for path, payload in requests]
                for path, given in restored["answers"]:
                    answers[path] = [(asked, answer) for asked, answer in given]
                for name, branches in restored["partials"]:
                    partials[name] = {label: part for label, part in branches}
                earlier = Usage(**restored["usage"])
                if earlier != Usage():
                    usage_parts.append(earlier)
                for name, value in history:
                    dropped = value is _DROPPED
                    yield Event(
                        kind=EventKind.WORKFLOW_STEP_COMPLETED,
                        session_id=sid,
                        payload={
                            "workflow": self.name,
                            "node": name,
                            "output": None if dropped else value,
                            "replayed": True,
                            **({"superseded": True} if dropped else {}),
                        },
                    )

            def _snapshot() -> bytes:
                """The scheduler's state. Values are stored once and
                referred to by position (a node's output usually sits
                in several places: the history, a buffer, the last
                value), and of a node visited several times only the
                latest output is kept."""
                table: list[Any] = []
                seen: dict[int, int] = {}

                def ref(value: Any) -> int:
                    at = seen.get(id(value))
                    if at is None:
                        at = seen[id(value)] = len(table)
                        table.append(value)
                    return at

                latest = {name: i for i, (name, _) in enumerate(history)}
                return encode_state(
                    {
                        "workflow": self.name,
                        "input": input_digest,
                        "input_value": input,
                        "graph": graph_digest,
                        "journal_run": journal_run,
                        "visit_counts": dict(visit_counts),
                        "total_steps": total_steps,
                        "arrival": arrival,
                        "last_value": ref(last_value),
                        "pending": [
                            [name, wave_, [[i, a, ref(v)] for i, a, v in buf]]
                            for (name, wave_), buf in pending.items()
                            if buf
                        ],
                        "ended": [[n, w, ref(v)] for n, (w, v) in ended.items()],
                        "in_flight": [[n, w, ref(v)] for n, (w, v) in in_flight.items()],
                        "unrouted": [[n, w, ref(v)] for n, w, v in unrouted],
                        "history": [
                            [n, ref(v)] if latest[n] == i and v is not _DROPPED else [n]
                            for i, (n, v) in enumerate(history)
                        ],
                        "state": dict(base_state),
                        "writes": [[list(order), key, value] for order, key, value in write_log],
                        "paused": [
                            [n, [[path, payload] for path, payload in reqs]]
                            for n, reqs in paused.items()
                        ],
                        "answers": [
                            [path, [[asked, answer] for asked, answer in given]]
                            for path, given in answers.items()
                        ],
                        "partials": [
                            [n, [[label, part] for label, part in branches.items()]]
                            for n, branches in partials.items()
                            if branches
                        ],
                        "usage": _sum_usage(usage_parts).model_dump(),
                        "values": table,
                    }
                )

            unsaved = False  # a branch result waiting for the next save

            async def _save() -> None:
                """Persist the scheduler's state (one atomic write)."""
                nonlocal unsaved
                unsaved = False
                if checkpointer is not None:
                    await checkpointer.save(ckpt_key, _snapshot())

            def _commit(node: str, wave: int, writes: list[tuple[str, Any]]) -> None:
                """Add a completed node's state writes at their place
                in the graph's order, and fold away the writes nothing
                still running can come before."""
                if writes:
                    place = (
                        wave,
                        rank.get(node, 0),
                        node_order.get(node, 0),
                        visit_counts.get(node, 0),
                    )
                    for i, (key, value) in enumerate(writes):
                        write_log.append(((*place, i), key, value))
                    write_log.sort(key=lambda entry: entry[0])
                live = [w for (_, w), count in running.items() if count > 0]
                live += [w for (_, w), buf in pending.items() if buf]
                # This node's own wave too: what it leads to is not
                # delivered yet (``_route`` runs after this).
                live.append(wave)
                floor = min(live)
                settled = [e for e in write_log if e[0][0] < floor]
                if settled:
                    for _, key, value in settled:
                        _reduce(base_state, self._reducers, key, value)
                    write_log[:] = [e for e in write_log if e[0][0] >= floor]
                if writes or settled:
                    _fold()

            def _requests() -> list[dict[str, Any]]:
                return [
                    {"id": path, "node": n, "payload": payload}
                    for n, reqs in paused.items()
                    for path, payload in reqs
                ]

            async def _run_node(node: str, wave: int, fn: _StepFn, val: Any) -> None:
                # Worker: take a concurrency slot, announce start,
                # run the node under its telemetry span, report the
                # outcome. Never raises (short of cancellation) —
                # failures travel over the channel so the scheduler
                # can emit STEP_FAILED and fail the run with the
                # RAW exception, not a task-group ExceptionGroup.
                async with limiter:
                    await send.send(("started", node, wave, None))

                    async def _partial(label: str, part: Any) -> None:
                        await send.send(("partial", node, wave, (label, part)))

                    async def _emit(event: Event) -> None:
                        await send.send(("event", node, wave, event))

                    # This task's own frame (a task has its own copy
                    # of the context, so nothing to reset).
                    frame = _Frame(
                        node=node,
                        path=node,
                        durable=checkpointer is not None,
                        answers=answers,
                        partials=dict(partials.get(node, {})),
                        snapshot=_isolated(wf_state),
                        reducers=self._reducers,
                        save_partial=_partial,
                        emit=_emit if nested else None,
                    )
                    _frame_var.set(frame)
                    try:
                        # Per-step telemetry span. Nested agent runs
                        # land under this span automatically.
                        async with tel.trace(
                            "loom.workflow.step",
                            step=node,
                            user_id=user_id,
                            session_id=sid,
                            pattern="workflow",
                        ):
                            _studio.step_input(val)
                            await self._audit(
                                ctx, "step_started", {"node": node}
                            )
                            try:
                                # The agent runs inside this visit of
                                # the node get their journal keys from
                                # (node, wave), not from how many runs
                                # the workflow opened before: a resumed
                                # run skips the nodes that finished, so
                                # only this keeps a paused node on the
                                # journal it wrote before the pause,
                                # and two visits of a loop apart.
                                with journal_container(
                                    sid, user_id, label=f"node:{node}#{wave}", run_id=""
                                ):
                                    out = await fn(val)
                            except BaseException as exc:
                                signal = _as_pause(exc)
                                if signal is not None:
                                    _studio.step_paused(signal)
                                    await self._audit(ctx, "step_paused", {"node": node})
                                    await send.send(("paused", node, wave, signal))
                                    return
                                if isinstance(exc, Exception):
                                    await self._audit(
                                        ctx,
                                        "step_failed",
                                        {"node": node, "error": str(exc)},
                                    )
                                raise
                            _studio.step_output(out)
                            await self._audit(
                                ctx, "step_completed", {"node": node}
                            )
                    except Exception as exc:  # noqa: BLE001
                        await send.send(("failed", node, wave, exc))
                        return
                    await send.send(("completed", node, wave, (out, list(frame.writes))))

            def _fire(scope: TaskGroup, node: str, wave: int) -> None:
                nonlocal inflight, total_steps
                total_steps += 1
                if total_steps > self._max_steps:
                    raise WorkflowLimitError(
                        f"workflow {self.name!r} exceeded max_steps="
                        f"{self._max_steps} at node {node!r}; "
                        "raise the cap or fix the routing logic that "
                        "keeps re-entering nodes"
                    )
                visit_counts[node] = visit_counts.get(node, 0) + 1
                if visit_counts[node] > self._max_visits_per_node:
                    raise WorkflowLimitError(
                        f"workflow {self.name!r} re-entered {node!r} "
                        f"more than max_visits_per_node="
                        f"{self._max_visits_per_node} times; the router "
                        "controlling the loop probably never picks the "
                        "termination branch"
                    )
                buf = sorted(pending.pop((node, wave)), key=lambda d: d[:2])
                vals = [v for _, _, v in buf]
                # Join contract: one delivered input -> the bare
                # value (sequential semantics); several -> a list in
                # edge declaration order (``parallel()``'s contract).
                # ``join="list"`` nodes always get the list.
                node_input = vals if len(vals) != 1 or node in self._list_joins else vals[0]
                in_flight[node] = (wave, node_input)
                _spawn(scope, node, wave, node_input)

            def _hold(node: str, wave: int) -> None:
                active[node] = active.get(node, 0) + 1
                running[(node, wave)] = running.get((node, wave), 0) + 1

            def _spawn(scope: TaskGroup, node: str, wave: int, node_input: Any) -> None:
                nonlocal inflight
                _hold(node, wave)
                inflight += 1
                scope.start_soon(_run_node, node, wave, self._nodes[node], node_input)

            def _fire_ready(scope: TaskGroup) -> None:
                for nxt, nxt_wave in _ready_nodes():
                    # One instance of a node at a time: its other
                    # waves wait their turn.
                    if active.get(nxt, 0) == 0:
                        _fire(scope, nxt, nxt_wave)

            async def _route(node: str, wave: int, data: Any) -> None:
                """Send a completed node's output where its edges say.
                A router that fails leaves the node in ``unrouted``
                (and in the checkpoint), so a resume asks the router
                again instead of running the node again."""
                try:
                    taken = await self._taken_targets(node, data, wf_state, tel)
                except WorkflowRoutingError:
                    # The router answered, with a key that leads
                    # nowhere: the node's output is what is wrong, so
                    # the node runs again on resume (as it always did).
                    raise
                except BaseException:
                    unrouted.append((node, wave, data))
                    with anyio.CancelScope(shield=True):
                        await _save()
                    raise
                if not taken and (node not in ended or wave >= ended[node][0]):
                    # This path ended here. (Never cleared when
                    # another node passes its output on: that made the
                    # result depend on which sibling finished first.)
                    ended[node] = (wave, data)
                for dst in taken:
                    _deliver(
                        dst,
                        decl_order[(node, dst)],
                        data,
                        wave + 1 if (node, dst) in back_edges else wave,
                    )

            # A run failure (failing node, cap exceeded, router
            # error) is recorded here and re-raised AFTER the task
            # group has drained, so callers see the original RAW
            # exception — never an anyio ExceptionGroup — exactly
            # like the sequential walker.
            run_failure: BaseException | None = None

            async with send, recv:
                async with anyio.create_task_group() as tg:
                    try:
                        if restored is not None:
                            if resume is not None and resume.answer is not _NO_ANSWER:
                                given = _match_answers(self.name, resume.answer, paused)
                                check_value(given, "the answer passed to Workflow.resume")
                                asked = {
                                    path: payload
                                    for requests in paused.values()
                                    for path, payload in requests
                                }
                                for path, value in given.items():
                                    answers.setdefault(path, []).append((asked[path], value))
                                for name in list(paused):
                                    if any(path in given for path, _ in paused[name]):
                                        del paused[name]
                                # The answers are durable before the
                                # nodes that asked run again.
                                await _save()
                            # Routers that failed last time go first.
                            for name, wave_, value in list(unrouted):
                                unrouted.remove((name, wave_, value))
                                await _route(name, wave_, value)
                            # The nodes that were in flight run again
                            # with the inputs they had (at-least-once;
                            # already counted against the caps). One
                            # still waiting for its answer stays put.
                            for name, (wave_, value) in list(in_flight.items()):
                                if name in paused:
                                    _hold(name, wave_)
                                else:
                                    _spawn(tg, name, wave_, value)
                            _fire_ready(tg)
                        elif first is not None:
                            _deliver(first, -1, input, 0)
                            _fire_ready(tg)
                            # Saved as soon as the first nodes start, so
                            # a run that fails or dies before any node
                            # finishes is unfinished too: resuming it
                            # keeps its journal key, and a durable
                            # agent's finished tools don't run again.
                            await _save()
                        while inflight > 0:
                            if unsaved and recv.statistics().current_buffer_used == 0:
                                await _save()
                            msg_kind, node, wave, data = await recv.receive()
                            if msg_kind == "started":
                                yield Event(
                                    kind=EventKind.WORKFLOW_STEP_STARTED,
                                    session_id=sid,
                                    payload={
                                        "workflow": self.name,
                                        "node": node,
                                    },
                                )
                            elif msg_kind == "event":
                                yield data
                            elif msg_kind == "partial":
                                label, part = data
                                partials.setdefault(node, {})[label] = part
                                # Saved once the queue is empty: a
                                # burst of finished items is one write.
                                unsaved = True
                            elif msg_kind == "paused":
                                # The worker is gone; the node stays
                                # live (``active`` / ``running``) so
                                # nothing below it fires. Siblings
                                # run on to their own end.
                                inflight -= 1
                                check_value(
                                    [payload for _, payload in data.requests],
                                    f"what node {node!r} passed to pause()",
                                )
                                for path, count in data.keep.items():
                                    # A strict pause asked something
                                    # new: later answers were for the
                                    # old question.
                                    if path in answers:
                                        del answers[path][count:]
                                paused[node] = list(data.requests)
                                data = data.requests
                                # Saved before it is announced: a
                                # consumer may stop at this event.
                                await _save()
                                yield Event(
                                    kind=EventKind.WORKFLOW_STEP_PAUSED,
                                    session_id=sid,
                                    payload={
                                        "workflow": self.name,
                                        "node": node,
                                        "requests": [
                                            {"id": path, "node": node, "payload": payload}
                                            for path, payload in data
                                        ],
                                    },
                                )
                            elif msg_kind == "failed":
                                yield Event(
                                    kind=EventKind.WORKFLOW_STEP_FAILED,
                                    session_id=sid,
                                    payload={
                                        "workflow": self.name,
                                        "node": node,
                                        "error": str(data),
                                    },
                                )
                                # Fail the run with the node's
                                # original exception; cancelling
                                # the scope tears down the
                                # in-flight siblings.
                                raise data
                            else:  # completed
                                data, writes = data
                                inflight -= 1
                                active[node] -= 1
                                running[(node, wave)] -= 1
                                if isinstance(data, _Interrupted):
                                    yield Event(
                                        kind=EventKind.WORKFLOW_STEP_COMPLETED,
                                        session_id=sid,
                                        payload={
                                            "workflow": self.name,
                                            "node": node,
                                            "output": data.output,
                                            "interrupted": True,
                                            "interruption_reason": data.reason,
                                        },
                                    )
                                    # Stop: nothing downstream runs on
                                    # a partial answer. The node stays
                                    # in flight in the checkpoint (saved
                                    # before the scope is cancelled), so
                                    # a later run can try it again.
                                    interrupted_at = (node, data.reason)
                                    await _save()
                                    tg.cancel_scope.cancel()
                                    break
                                if checkpointer is not None:
                                    check_value(
                                        data,
                                        f"the output of node {node!r} in workflow {self.name!r}",
                                    )
                                in_flight.pop(node, None)
                                partials.pop(node, None)
                                for path in [
                                    p for p in answers if p == node or p.startswith(node + "/")
                                ]:
                                    del answers[path]
                                _commit(node, wave, writes)
                                if checkpointer is not None:
                                    for key in {key for key, _ in writes}:
                                        check_value(
                                            wf_state[key],
                                            f"state[{key!r}] after node {node!r}",
                                        )
                                history.append((node, data))
                                last_value = data
                                yield Event(
                                    kind=EventKind.WORKFLOW_STEP_COMPLETED,
                                    session_id=sid,
                                    payload={
                                        "workflow": self.name,
                                        "node": node,
                                        "output": data,
                                    },
                                )
                                await _route(node, wave, data)
                                _fire_ready(tg)
                                # After the routing: the checkpoint
                                # holds this node's output, where it
                                # went, and what just started.
                                await _save()
                    except BaseException as exc:
                        # BaseException on purpose: besides node /
                        # scheduler errors this must also catch
                        # GeneratorExit (consumer broke out of the
                        # iterator early) and cancellation, cancel
                        # the in-flight workers, and re-raise AFTER
                        # the task group has drained — otherwise
                        # anyio would wrap the original exception
                        # in an ExceptionGroup.
                        run_failure = exc
                        tg.cancel_scope.cancel()

            if run_failure is not None:
                if isinstance(run_failure, Exception):
                    yield Event.error(sid, run_failure)
                raise run_failure

            state_payload = {"state": dict(wf_state)} if wf_state else {}

            if interrupted_at is not None:
                yield Event(
                    kind=EventKind.WORKFLOW_COMPLETED,
                    session_id=sid,
                    payload={
                        "workflow": self.name,
                        "output": last_value,
                        "interrupted": True,
                        "interruption_reason": f"{interrupted_at[0]}:{interrupted_at[1]}",
                        **_usage_payload(usage_parts),
                        **state_payload,
                    },
                )
                return

            if paused:
                # Waiting for answers: the checkpoint stays, and
                # ``resume`` picks the run up from it.
                yield Event(
                    kind=EventKind.WORKFLOW_COMPLETED,
                    session_id=sid,
                    payload={
                        "workflow": self.name,
                        "output": last_value,
                        "paused": True,
                        "requests": _requests(),
                        **_usage_payload(usage_parts),
                        **state_payload,
                    },
                )
                return

            if checkpointer is not None:
                # Finished: a later run on this session starts over.
                await checkpointer.delete(ckpt_key)

            # The last wave's endings, then the deepest, then the one
            # declared last: fixed by the graph, not by timing.
            final = (
                ended[
                    max(
                        ended,
                        key=lambda n: (ended[n][0], rank.get(n, 0), node_order.get(n, 0)),
                    )
                ][1]
                if ended
                else last_value
            )
            yield Event(
                kind=EventKind.WORKFLOW_COMPLETED,
                session_id=sid,
                payload={
                    "workflow": self.name,
                    "output": final,
                    **_usage_payload(usage_parts),
                    **state_payload,
                },
            )
        finally:
            if busy is not None:
                _RUNNING.discard(busy)
            _ambient_workspace_var.reset(workspace_token)
            _ambient_response_tone_var.reset(tone_token)
            _ambient_memory_var.reset(memory_token)
            if container is not None:
                container.__exit__(None, None, None)
            _ctx_var.reset(token)

    # ---- visualisation ----------------------------------------------------

    def to_mermaid(self) -> str:
        """Render the workflow graph as a Mermaid ``flowchart TD``
        diagram.

        Returns a string suitable for:

        * Pasting into Markdown (GitHub renders Mermaid natively).
        * https://mermaid.live for online editing / PNG / SVG export.
        * Jupyter via ``IPython.display.Markdown(...)`` — or just
          type ``wf`` into a cell; ``_repr_markdown_`` calls this
          method for you.

        Conventions:
        * Solid arrows are unconditional edges.
        * Labelled solid arrows are explicit router branches.
        * Dotted arrows are router *default* branches.
        * ``START`` and ``END`` are stadium-shaped nodes; user
          steps are rounded rectangles.
        """
        lines = ["flowchart TD"]
        if not self._nodes:
            lines.append('    empty["(empty workflow)"]')
            return "\n".join(lines)

        # Mermaid node IDs are restricted; sanitise to a safe alias
        # while keeping the user's name as the visible label.
        def _alias(name: str) -> str:
            safe = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
            return f"n_{safe}"

        # Declare each node with its display label first so later
        # edge lines can reference the alias without re-declaring.
        for name in self._nodes:
            lines.append(f'    {_alias(name)}["{name}"]')

        if self._entry_router is not None:
            # START itself branches conditionally.
            for label, dst in self._entry_router.routes.items():
                if dst == "__END__":
                    lines.append(
                        f"    START([START]) -->|{label}| END([END])"
                    )
                else:
                    lines.append(
                        f"    START([START]) -->|{label}| {_alias(dst)}"
                    )
            if self._entry_router.default is not None:
                if isinstance(self._entry_router.default, _Sentinel):
                    lines.append(
                        "    START([START]) -.->|default| END([END])"
                    )
                else:
                    lines.append(
                        f"    START([START]) -.->|default| "
                        f"{_alias(self._entry_router.default)}"
                    )
        elif self._start is not None:
            lines.append(
                f"    START([START]) --> {_alias(self._start)}"
            )

        for src, targets in self._edges.items():
            src_id = _alias(src)
            for target in targets:
                if isinstance(target, _Router):
                    for label, dst in target.routes.items():
                        if dst == "__END__":
                            lines.append(
                                f"    {src_id} -->|{label}| END([END])"
                            )
                        else:
                            lines.append(
                                f"    {src_id} -->|{label}| {_alias(dst)}"
                            )
                    # Default branch — dotted to distinguish from
                    # explicit-key branches at a glance.
                    if target.default is not None:
                        if isinstance(target.default, _Sentinel):
                            lines.append(
                                f"    {src_id} -.->|default| END([END])"
                            )
                        else:
                            lines.append(
                                f"    {src_id} -.->|default| "
                                f"{_alias(target.default)}"
                            )
                elif isinstance(target, _Sentinel):
                    lines.append(f"    {src_id} --> END([END])")
                else:
                    lines.append(f"    {src_id} --> {_alias(target)}")

        return "\n".join(lines)

    def to_dot(self) -> str:
        """Render the workflow as a Graphviz DOT digraph.

        Pipe through ``dot -Tpng -o graph.png`` or paste into
        https://dreampuf.github.io/GraphvizOnline. Use
        :meth:`to_mermaid` if you don't want a Graphviz install —
        Mermaid renders inline on GitHub and in Jupyter without
        any external tool.
        """
        lines = [f'digraph "{self.name}" {{', "    rankdir=TB;"]
        if not self._nodes:
            lines.append('    empty [label="(empty workflow)"];')
            lines.append("}")
            return "\n".join(lines)

        for name in self._nodes:
            lines.append(f'    "{name}" [shape=box, style=rounded];')

        end_seen_start = False
        if self._entry_router is not None or self._start is not None:
            lines.append(
                '    "__start__" [label="START", shape=oval];'
            )
        if self._entry_router is not None:
            for label, dst in self._entry_router.routes.items():
                if dst == "__END__":
                    lines.append(
                        f'    "__start__" -> "__end__" '
                        f'[label="{label}"];'
                    )
                    end_seen_start = True
                else:
                    lines.append(
                        f'    "__start__" -> "{dst}" '
                        f'[label="{label}"];'
                    )
            if self._entry_router.default is not None:
                if isinstance(self._entry_router.default, _Sentinel):
                    lines.append(
                        '    "__start__" -> "__end__" '
                        '[label="default", style=dashed];'
                    )
                    end_seen_start = True
                else:
                    lines.append(
                        f'    "__start__" -> '
                        f'"{self._entry_router.default}" '
                        f'[label="default", style=dashed];'
                    )
        elif self._start is not None:
            lines.append(
                f'    "__start__" -> "{self._start}";'
            )

        end_seen = False
        for src, targets in self._edges.items():
            for target in targets:
                if isinstance(target, _Router):
                    for label, dst in target.routes.items():
                        if dst == "__END__":
                            lines.append(
                                f'    "{src}" -> "__end__" '
                                f'[label="{label}"];'
                            )
                            end_seen = True
                        else:
                            lines.append(
                                f'    "{src}" -> "{dst}" '
                                f'[label="{label}"];'
                            )
                    if target.default is not None:
                        if isinstance(target.default, _Sentinel):
                            lines.append(
                                f'    "{src}" -> "__end__" '
                                f'[label="default", style=dashed];'
                            )
                            end_seen = True
                        else:
                            lines.append(
                                f'    "{src}" -> "{target.default}" '
                                f'[label="default", style=dashed];'
                            )
                elif isinstance(target, _Sentinel):
                    lines.append(f'    "{src}" -> "__end__";')
                    end_seen = True
                else:
                    lines.append(f'    "{src}" -> "{target}";')

        if end_seen or end_seen_start:
            lines.append('    "__end__" [label="END", shape=oval];')
        lines.append("}")
        return "\n".join(lines)

    def _repr_markdown_(self) -> str:
        """Auto-render in Jupyter when the user types ``wf`` in a
        cell. Wraps :meth:`to_mermaid` in a fenced Mermaid block;
        Jupyter (and JupyterLab >= 4 / VS Code) renders it inline."""
        return f"```mermaid\n{self.to_mermaid()}\n```"

    # ---- composition ------------------------------------------------------

    def as_tool(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        input_arg: str = "input",
    ) -> Tool:
        """Expose this workflow as a :class:`~loomflow.Tool` an
        Agent can call.

        From the agent's perspective the whole workflow runs as one
        tool invocation. ``input_arg`` names the single string
        parameter the tool accepts (default ``"input"``); the
        framework forwards that value to :meth:`run` and returns
        ``result.output``, prefixed with ``[interrupted: <reason>]``
        when the workflow was cut short. What the workflow's Agent
        nodes spend counts towards the calling agent's usage and
        budget.
        """
        tool_name = name or self.name
        tool_desc = description or f"Run the {self.name!r} workflow."

        async def _call(**kwargs: Any) -> Any:
            value = kwargs.get(input_arg, "")
            from ..architecture.base import tool_spend_sink_var
            from ..architecture.helpers import render_tool_output

            spend: list[tuple[Any, Usage]] = []
            token = _tool_spend_var.set(spend)
            try:
                res = await self.run(value, **_node_kwargs())
            finally:
                _tool_spend_var.reset(token)
                report = tool_spend_sink_var.get()
                if report is not None and spend:
                    with anyio.CancelScope(shield=True):
                        for budget, usage in spend:
                            await report(budget, usage)
            if res.interrupted:
                # As ``delegate`` marks a worker's: the model must not
                # take a partial answer for a finished one.
                return (
                    f"[interrupted: {res.interruption_reason or 'unknown'}]\n"
                    f"{'' if res.output is None else render_tool_output(res.output)}"
                )
            return res.output

        return Tool(
            name=tool_name,
            description=tool_desc,
            fn=_call,
            input_schema={
                "type": "object",
                "properties": {input_arg: {"type": "string"}},
                "required": [input_arg],
            },
        )

    # ---- sugar constructors (most users start here) ----------------------

    @classmethod
    def chain(
        cls,
        steps: list[StepLike],
        *,
        name: str = "chain",
        telemetry: Telemetry | None = None,
        audit_log: AuditLog | str | Path | dict[str, Any] | None = None,
        memory: Memory | None = None,
        response_tone: str | None = None,
        max_steps: int = 100,
        max_visits_per_node: int = 25,
        workspace: Any | str | Mapping[str, Any] | None = None,
        state: Mapping[str, Any] | None = None,
        reducers: Mapping[str, Callable[[Any, Any], Any]] | None = None,
        timeout: float | None = None,
        retries: int = 0,
        retry_backoff: float = 0.5,
        retry_on: RetryOn | None = None,
    ) -> Workflow:
        """Linear sequence: ``steps[0] → steps[1] → ... → steps[-1]``.

        Each step receives the previous step's return value. The
        final step's return is the workflow's output.

        Pass ``telemetry`` / ``audit_log`` / ``memory`` /
        ``max_steps`` / ``max_visits_per_node`` here for the sugar
        constructor too — otherwise these kwargs would only be
        reachable via the explicit ``Workflow(...)`` constructor.
        ``timeout`` / ``retries`` / ``retry_backoff`` / ``retry_on``
        apply to every step (see :meth:`add_node`).
        """
        if not steps:
            raise ValueError("chain requires at least one step")
        wf = cls(
            name,
            telemetry=telemetry,
            audit_log=audit_log,
            memory=memory,
            response_tone=response_tone,
            max_steps=max_steps,
            max_visits_per_node=max_visits_per_node,
            workspace=workspace,
            state=state,
            reducers=reducers,
        )
        policy: dict[str, Any] = {
            "timeout": timeout,
            "retries": retries,
            "retry_backoff": retry_backoff,
            "retry_on": retry_on,
        }
        names: list[str] = []
        for i, s in enumerate(steps):
            n = _step_name(s, f"step_{i}")
            # Disambiguate duplicates so chain([fn, fn]) works.
            base = n
            j = 1
            while n in wf._nodes:
                n = f"{base}_{j}"
                j += 1
            wf.add_node(n, s, **policy)
            names.append(n)
        wf.set_start(names[0])
        for cur, nxt in zip(names, names[1:], strict=False):
            wf.add_edge(cur, nxt)
        wf.add_edge(names[-1], END)
        return wf

    @classmethod
    def route(
        cls,
        classifier: StepLike,
        routes: Mapping[str, StepLike],
        *,
        default: StepLike | None = None,
        name: str = "route",
        telemetry: Telemetry | None = None,
        audit_log: AuditLog | str | Path | dict[str, Any] | None = None,
        memory: Memory | None = None,
        response_tone: str | None = None,
        max_steps: int = 100,
        max_visits_per_node: int = 25,
        workspace: Any | str | Mapping[str, Any] | None = None,
        state: Mapping[str, Any] | None = None,
        reducers: Mapping[str, Callable[[Any, Any], Any]] | None = None,
        timeout: float | None = None,
        retries: int = 0,
        retry_backoff: float = 0.5,
        retry_on: RetryOn | None = None,
    ) -> Workflow:
        """Classify-then-dispatch.

        The ``classifier`` step's output is converted to ``str`` and
        used as a key into ``routes``. The matching step runs with
        the *original* input (not the classifier's output), so
        handlers see what the user asked, not the routing label.
        Pass ``default`` for a fallback when no key matches; without
        one, an unmatched key raises. ``timeout`` / ``retries`` /
        ``retry_backoff`` / ``retry_on`` apply to the classifier and
        to every handler (see :meth:`add_node`).
        """
        if not routes:
            raise ValueError("route requires at least one entry in routes")
        wf = cls(
            name,
            telemetry=telemetry,
            audit_log=audit_log,
            memory=memory,
            response_tone=response_tone,
            max_steps=max_steps,
            max_visits_per_node=max_visits_per_node,
            workspace=workspace,
            state=state,
            reducers=reducers,
        )
        policy: dict[str, Any] = {
            "timeout": timeout,
            "retries": retries,
            "retry_backoff": retry_backoff,
            "retry_on": retry_on,
        }
        wf.add_node("classify", classifier, **policy)
        classify = wf._nodes["classify"]

        # Wire each route as a node with edge → END.
        keys = list(routes.keys())
        for k, s in routes.items():
            n = f"route_{k}"
            wf.add_node(n, s, **policy)
            wf.add_edge(n, END)
        if default is not None:
            wf.add_node("route_default", default, **policy)
            wf.add_edge("route_default", END)

        # The classifier produces a routing key; the router picks
        # the matching node, but each handler needs the ORIGINAL
        # input. Carry it through PER-RUN state — ``stream()``
        # installs a fresh ``RunContext`` (with a fresh ``metadata``
        # dict) for every run, so concurrent ``run()`` calls on this
        # one Workflow instance each see their own captured input.
        # (A construction-time closure dict here would be shared
        # across runs: request B's classifier could overwrite the
        # captured value before request A's handler reads it — a
        # cross-request data leak under the normal build-once,
        # run-per-request server pattern.)
        input_key = "_route_original_input"

        async def _capture_classifier(value: Any) -> Any:
            md = get_run_context().metadata
            if isinstance(md, dict):
                md[input_key] = value
            # Run the user's classifier with the original input.
            return await classify(value)

        # Replace the classify node with the capturing wrapper.
        wf._nodes["classify"] = _capture_classifier

        wf.set_start("classify")

        target_map: dict[str, str | _Sentinel] = {
            k: f"route_{k}" for k in keys
        }
        wf.add_router(
            "classify",
            lambda v: str(v).strip(),
            target_map,
            default="route_default" if default is not None else None,
        )

        # Each handler needs the original input, not the classifier
        # output. Wrap the registered handlers to substitute in the
        # per-run captured value from RunContext.metadata.
        def _make_shim(_inner: _StepFn) -> _StepFn:
            async def _shim(_value: Any) -> Any:
                md = get_run_context().metadata
                return await _inner(md.get(input_key))
            return _shim

        for k in keys:
            handler_name = f"route_{k}"
            wf._nodes[handler_name] = _make_shim(wf._nodes[handler_name])
        if default is not None:
            wf._nodes["route_default"] = _make_shim(
                wf._nodes["route_default"]
            )

        return wf

    @classmethod
    def parallel(
        cls,
        steps: list[StepLike],
        *,
        merge: Callable[[list[Any]], Any] | None = None,
        return_exceptions: bool = False,
        max_concurrency: int | None = None,
        name: str = "parallel",
        telemetry: Telemetry | None = None,
        audit_log: AuditLog | str | Path | dict[str, Any] | None = None,
        memory: Memory | None = None,
        response_tone: str | None = None,
        max_steps: int = 100,
        max_visits_per_node: int = 25,
        workspace: Any | str | Mapping[str, Any] | None = None,
        state: Mapping[str, Any] | None = None,
        reducers: Mapping[str, Callable[[Any, Any], Any]] | None = None,
        timeout: float | None = None,
        retries: int = 0,
        retry_backoff: float = 0.5,
        retry_on: RetryOn | None = None,
    ) -> Workflow:
        """Fan-out, run all steps with the *same* input, then merge.

        ``merge(results)`` produces the workflow's final output;
        defaults to returning the list of results unchanged. Steps
        run concurrently via :mod:`anyio` task groups.

        ``return_exceptions=True`` gives gather-style error
        handling: a failing branch no longer cancels its siblings —
        the raised exception *object* is placed at that branch's
        index in the results list handed to ``merge``, and the
        workflow completes normally with the partial results. With
        the default ``False``, the first branch exception cancels
        the remaining branches and propagates as itself (not wrapped
        in an ``ExceptionGroup``). An Agent or Workflow branch that
        comes back interrupted stops the run the same way, without
        calling ``merge``: ``WorkflowResult.interrupted`` is set and
        ``interruption_reason`` names the branch
        (``"fan_out:<branch>:<reason>"``). ``max_concurrency`` caps how
        many branches run at once (default: all).

        Each branch runs under its own ``loom.workflow.step``
        telemetry span (``step="fan_out.<branch>"``, named after the
        step function) nested inside the ``fan_out`` node's span, so
        per-branch latency and failures show up in traces even
        though the event stream reports the fan-out as one node.

        ``workspace`` flows through to every nested Agent step via
        the same ambient-contextvar mechanism as the regular
        :class:`Workflow` constructor — one notebook shared across
        all parallel branches.

        ``timeout`` / ``retries`` / ``retry_backoff`` / ``retry_on``
        apply to **each branch**. With a checkpointer every branch
        that finishes is saved at once: a run that stops while others
        are still going redoes only those. A branch may call
        :func:`pause`; its request id is ``"fan_out/<branch>"``.
        """
        if not steps:
            raise ValueError("parallel requires at least one step")
        if max_concurrency is not None and max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        coerced = [
            _with_policy(
                _coerce_step(s),
                name=_step_name(s, f"branch_{i}"),
                timeout=timeout,
                retries=retries,
                retry_backoff=retry_backoff,
                retry_on=retry_on,
            )
            for i, s in enumerate(steps)
        ]
        merge_fn = merge if merge is not None else (lambda xs: xs)
        # Stable, disambiguated branch names for per-branch spans.
        branch_names: list[str] = []
        for i, s in enumerate(steps):
            n = _step_name(s, f"branch_{i}")
            base, j = n, 1
            while n in branch_names:
                n = f"{base}_{j}"
                j += 1
            branch_names.append(n)

        async def _fan_out(value: Any) -> Any:
            results = await _run_branches(
                branch_names,
                coerced,
                [value] * len(coerced),
                span_prefix="fan_out",
                max_concurrency=max_concurrency,
                return_exceptions=return_exceptions,
            )
            if isinstance(results, _Interrupted):
                return results
            return await _settle(merge_fn(results))

        wf = cls(
            name,
            telemetry=telemetry,
            audit_log=audit_log,
            memory=memory,
            response_tone=response_tone,
            max_steps=max_steps,
            max_visits_per_node=max_visits_per_node,
            workspace=workspace,
            state=state,
            reducers=reducers,
        )
        # The branches, for diagrams (loomflow.graph draws them).
        _fan_out._loom_branches = tuple(zip(branch_names, steps, strict=True))  # type: ignore[attr-defined]
        wf.add_node("fan_out", _fan_out)
        wf.set_start("fan_out")
        wf.add_edge("fan_out", END)
        return wf

    @classmethod
    def map(
        cls,
        fn: StepLike,
        *,
        max_concurrency: int | None = None,
        return_exceptions: bool = False,
        name: str = "map",
        telemetry: Telemetry | None = None,
        audit_log: AuditLog | str | Path | dict[str, Any] | None = None,
        memory: Memory | None = None,
        response_tone: str | None = None,
        workspace: Any | str | Mapping[str, Any] | None = None,
        state: Mapping[str, Any] | None = None,
        reducers: Mapping[str, Callable[[Any, Any], Any]] | None = None,
        timeout: float | None = None,
        retries: int = 0,
        retry_backoff: float = 0.5,
        retry_on: RetryOn | None = None,
    ) -> Workflow:
        """Run ``fn`` on every item of the input list, concurrently,
        and return the results as a list in the same order::

            wf = Workflow.map(summariser_agent, max_concurrency=4)
            result = await wf.run(["doc one ...", "doc two ...", "doc three ..."])
            result.output      # three summaries, in order

        One :meth:`add_map` node named ``"map"`` — see it for the
        options and what a checkpointer saves.
        """
        wf = cls(
            name,
            telemetry=telemetry,
            audit_log=audit_log,
            memory=memory,
            response_tone=response_tone,
            workspace=workspace,
            state=state,
            reducers=reducers,
        )
        wf.add_map(
            "map",
            fn,
            max_concurrency=max_concurrency,
            return_exceptions=return_exceptions,
            timeout=timeout,
            retries=retries,
            retry_backoff=retry_backoff,
            retry_on=retry_on,
        )
        wf.set_start("map")
        wf.add_edge("map", END)
        return wf

    # ---- internals --------------------------------------------------------

    def _validate_graph(self) -> None:
        """Every edge, route and default must name a registered node."""
        unknown: list[str] = []
        for src, targets in self._edges.items():
            for target in targets:
                if isinstance(target, _Router):
                    names = [t for t in target.routes.values() if t != "__END__"]
                    if isinstance(target.default, str):
                        names.append(target.default)
                elif isinstance(target, _Sentinel):
                    continue
                else:
                    names = [target]
                unknown += [f"{src} -> {n}" for n in names if n not in self._nodes]
        entry = self._entry_router
        if entry is not None and isinstance(entry.default, str) and entry.default not in self._nodes:
            unknown.append(f"START -> {entry.default}")
        if unknown:
            raise ValueError(
                f"workflow {self.name!r} has edges to unregistered nodes: "
                + ", ".join(unknown)
                + ". add_node() them or fix the names."
            )

    def _graph_signature(self) -> str:
        """Digest of the graph's shape — nodes, edges, routes, entry —
        so a checkpoint is only resumed by the graph that wrote it."""

        def _router(router: _Router) -> str:
            routes = ",".join(f"{k}={v}" for k, v in router.routes.items())
            return f"router({routes};default={router.default!r})"

        parts = [f"start={self._start!r}", "nodes=" + "\x1f".join(self._nodes)]
        if self._entry_router is not None:
            parts.append("entry=" + _router(self._entry_router))
        for src, targets in self._edges.items():
            described = [
                _router(t) if isinstance(t, _Router) else repr(t) for t in targets
            ]
            parts.append(f"{src}->" + "|".join(described))
        return hashlib.sha256("\n".join(parts).encode()).hexdigest()

    def _validate_source(self, source: str) -> None:
        if source not in self._nodes:
            raise ValueError(
                f"source node {source!r} is not registered; "
                f"call add_node({source!r}, ...) first"
            )

    async def _router_key(
        self,
        router: _Router,
        value: Any,
        state: Mapping[str, Any],
        source: str | None,
        tel: Telemetry,
    ) -> Any:
        """Ask a router for its key, under its own span and time limit."""
        label = "START" if source is None else source
        timeout = self._router_timeouts.get(source)
        async with tel.trace("loom.workflow.router", step=label, pattern="workflow"):
            if timeout is None:
                return await _eval_classifier(router.fn, value, state)
            with anyio.move_on_after(timeout):
                return await _eval_classifier(router.fn, value, state)
            raise TimeoutError(f"the router on {label!r} timed out after {timeout:g}s")

    async def _taken_targets(
        self, current: str, value: Any, state: Mapping[str, Any], tel: Telemetry
    ) -> list[str]:
        """Resolve which out-edges of ``current`` fire after it
        produced ``value``. Plain edges all fire (fan-out); a router
        fires exactly one branch (or none, when the pick is END); an
        END sentinel edge fires nothing. Returns the taken next-node
        names in edge declaration order."""
        taken: list[str] = []
        for edge in self._edges.get(current, []):
            if isinstance(edge, _Sentinel):
                continue
            if isinstance(edge, _Router):
                key = await self._router_key(edge, value, state, current, tel)
                target = _route_for(edge.routes, key)
                if target is None:
                    if edge.default is None:
                        raise WorkflowRoutingError(
                            f"router on {current!r} produced key {key!r} "
                            f"with no matching route and no default"
                        )
                    if not isinstance(edge.default, _Sentinel):
                        taken.append(edge.default)
                elif target != "__END__":
                    taken.append(target)
                continue
            # Plain string target.
            if edge not in taken:
                taken.append(edge)
        return taken

    def _edge_topology(
        self,
    ) -> tuple[
        dict[tuple[str, str], int],
        dict[str, set[str]],
        dict[str, int],
        set[tuple[str, str]],
    ]:
        """Precompute static edge metadata for one scheduler run.

        Returns ``(decl_order, reach, rank, back)``:

        * ``decl_order`` — ``(source, target) -> declaration index``
          across ALL potential edges (plain targets, every router
          route, router defaults). AND-join inputs are sorted by
          this index so the joined list follows edge declaration
          order.
        * ``reach`` — per node, the set of nodes reachable from it
          through static *forward* edges (routers over-approximated
          as "could take any branch"; a loop's back edges — found by
          a depth-first search from the entry — left out). Used by
          the readiness rule: a join must not fire while an in-flight
          or pending node could still deliver to it in this pass.
        * ``rank`` — each node's depth along the forward edges, for
          picking the output among branches that end separately.
        * ``back`` — the loops' back edges ``(source, target)``: a
          delivery along one starts the next wave.
        """
        decl: dict[tuple[str, str], int] = {}
        succ: dict[str, list[str]] = {}
        idx = 0
        for src, targets in self._edges.items():
            for target in targets:
                dsts: list[str] = []
                if isinstance(target, _Router):
                    for dst in target.routes.values():
                        if dst != "__END__":
                            dsts.append(dst)
                    if target.default is not None and not isinstance(
                        target.default, _Sentinel
                    ):
                        dsts.append(target.default)
                elif isinstance(target, _Sentinel):
                    continue
                else:
                    dsts.append(target)
                for dst in dsts:
                    if (src, dst) not in decl:
                        decl[(src, dst)] = idx
                        idx += 1
                    if dst not in succ.setdefault(src, []):
                        succ[src].append(dst)

        # Back edges: an edge to a node still on the DFS stack. Roots
        # are the entry points first, then every node (declaration
        # order) so unreachable parts are covered deterministically.
        roots: list[str] = []
        if self._start is not None:
            roots.append(self._start)
        if self._entry_router is not None:
            roots += [t for t in self._entry_router.routes.values() if t != "__END__"]
            if isinstance(self._entry_router.default, str):
                roots.append(self._entry_router.default)
        roots += list(self._nodes)
        back: set[tuple[str, str]] = set()
        state: dict[str, int] = {}  # 1 = on the stack, 2 = finished
        postorder: list[str] = []
        for root in roots:
            if root in state or root not in self._nodes:
                continue
            state[root] = 1
            stack: list[tuple[str, int]] = [(root, 0)]
            while stack:
                node, i = stack[-1]
                children = succ.get(node, [])
                if i < len(children):
                    stack[-1] = (node, i + 1)
                    child = children[i]
                    if state.get(child) == 1:
                        back.add((node, child))
                    elif child not in state and child in self._nodes:
                        state[child] = 1
                        stack.append((child, 0))
                else:
                    state[node] = 2
                    postorder.append(node)
                    stack.pop()
        forward = {
            src: [d for d in dsts if (src, d) not in back]
            for src, dsts in succ.items()
        }
        # Depth along the forward edges (longest path from an entry):
        # branches that don't depend on each other tie, and the tie
        # goes to declaration order.
        rank: dict[str, int] = {}
        for node in reversed(postorder):  # a topological order
            rank.setdefault(node, 0)
            for d in forward.get(node, ()):
                rank[d] = max(rank.get(d, 0), rank[node] + 1)

        reach: dict[str, set[str]] = {}
        for node in self._nodes:
            seen: set[str] = set()
            todo = list(forward.get(node, ()))
            while todo:
                nxt = todo.pop()
                if nxt in seen:
                    continue
                seen.add(nxt)
                todo.extend(forward.get(nxt, ()))
            reach[node] = seen
        return decl, reach, rank, back

    async def _audit(
        self, ctx: RunContext, action: str, payload: dict[str, Any]
    ) -> None:
        if self._audit_log is None or ctx.session_id is None:
            return
        entry_payload = {"workflow": self.name, **payload}
        try:
            await self._audit_log.append(
                session_id=ctx.session_id,
                actor="workflow",
                action=action,
                payload=entry_payload,
                user_id=ctx.user_id,
            )
        except TypeError:
            # Legacy AuditLog without the user_id kwarg.
            await self._audit_log.append(
                session_id=ctx.session_id,
                actor="workflow",
                action=action,
                payload=entry_payload,
            )
