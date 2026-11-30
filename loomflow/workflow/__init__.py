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
import hashlib
import inspect
import math
import warnings
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import aclosing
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
from .checkpoint import (
    InMemoryCheckpointer,
    SqliteCheckpointer,
    WorkflowCheckpointer,
    WorkflowCheckpointError,
    check_value,
    checkpoint_key,
    decode_state,
    encode_state,
    fingerprint,
)
from .neo4j_checkpoint import Neo4jCheckpointer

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
    "SqliteCheckpointer",
    "Workflow",
    "WorkflowCheckpointError",
    "WorkflowCheckpointer",
    "WorkflowResult",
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
    """

    output: Any
    visited: list[str] = field(default_factory=list)
    per_step: dict[str, Any] = field(default_factory=dict)
    interrupted: bool = False
    interruption_reason: str | None = None
    usage: Usage = field(default_factory=Usage)
    resumed: bool = False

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


def _with_policy(
    fn: Callable[..., Awaitable[Any]],
    *,
    name: str,
    timeout: float | None,
    retries: int,
    retry_backoff: float,
) -> Callable[..., Awaitable[Any]]:
    """``fn`` with a per-attempt ``timeout`` and up to ``retries``
    further attempts after a failure (exponential backoff:
    ``retry_backoff``, then twice that, ...). A timed-out attempt
    raises ``TimeoutError`` and is retried like any other failure."""
    if timeout is not None and not timeout > 0:
        raise ValueError(f"timeout must be more than 0, got {timeout!r}")
    if retries < 0:
        raise ValueError(f"retries must be >= 0, got {retries!r}")
    if retry_backoff < 0:
        raise ValueError(f"retry_backoff must be >= 0, got {retry_backoff!r}")
    if timeout is None and retries == 0:
        return fn

    async def _attempt(*args: Any, **kwargs: Any) -> Any:
        if timeout is None:
            return await fn(*args, **kwargs)
        with anyio.move_on_after(timeout):
            return await fn(*args, **kwargs)
        raise TimeoutError(f"step {name!r} timed out after {timeout:g}s")

    async def _guarded(*args: Any, **kwargs: Any) -> Any:
        attempt = 0
        while True:
            try:
                return await _attempt(*args, **kwargs)
            except Exception:
                if attempt >= retries:
                    raise
            await anyio.sleep(retry_backoff * (2**attempt))
            attempt += 1

    return _guarded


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
            res = await s.run(inp, **_node_kwargs())
            _record_usage(res.usage)
            if res.interrupted:
                return _Interrupted(res.output, res.interruption_reason or "interrupted")
            return res.output
        return _run_wf

    if isinstance(s, Agent):
        async def _run_agent(inp: Any) -> Any:
            res = await s.run(
                str(inp) if not isinstance(inp, str) else inp,
                **_node_kwargs(),
            )
            _record_usage(
                Usage(
                    input_tokens=res.tokens_in,
                    cached_input_tokens=res.cached_tokens_in,
                    cache_write_tokens=res.cache_write_tokens,
                    output_tokens=res.tokens_out,
                    cost_usd=res.cost_usd,
                )
            )
            if res.interrupted:
                return _Interrupted(res.output, res.interruption_reason or "interrupted")
            return res.output
        return _run_agent

    if inspect.iscoroutinefunction(s):
        async def _run_async(inp: Any) -> Any:
            return await s(inp)
        return _run_async

    if callable(s):
        async def _run_sync(inp: Any) -> Any:
            # ``abandon_on_cancel``: without it a cancelled run waits
            # for the thread — a failing sibling or an outer timeout
            # would hang for as long as the function runs.
            return await anyio.to_thread.run_sync(lambda: s(inp), abandon_on_cancel=True)
        return _run_sync

    raise TypeError(
        f"step must be a callable, Agent, or Workflow; got {type(s).__name__}"
    )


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
    :meth:`Workflow.add_node` takes. Only retry a step that is safe
    to run twice.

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
            f, name=step_name, timeout=timeout, retries=retries, retry_backoff=retry_backoff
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
                await _audit("step_started")
                try:
                    out = await f(*args, **kwargs)
                except Exception as exc:
                    await _audit("step_failed", error=str(exc))
                    raise
                await _audit("step_completed")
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


async def _eval_classifier(fn: Callable[[Any], Any], value: Any) -> Any:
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
    if inspect.iscoroutinefunction(fn):
        return await fn(value)
    result = fn(value)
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

        Hit either cap and the workflow raises ``RuntimeError`` with
        the offending node named.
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

    # ---- graph builder ----------------------------------------------------

    def add_node(
        self,
        name: str,
        fn: StepLike,
        *,
        timeout: float | None = None,
        retries: int = 0,
        retry_backoff: float = 0.5,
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
        """
        if name in self._nodes:
            raise ValueError(f"node {name!r} already registered")
        self._nodes[name] = _with_policy(
            _coerce_step(fn),
            name=name,
            timeout=timeout,
            retries=retries,
            retry_backoff=retry_backoff,
        )
        self._raw_nodes[name] = fn
        return self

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
        routes: Mapping[str, str | _Sentinel],
        *,
        default: str | _Sentinel | None = None,
    ) -> Workflow:
        """Attach a conditional edge to ``source``.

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
        # Normalize routes once for both code paths.
        normalized: dict[str, str] = {}
        for k, v in routes.items():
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
    ) -> WorkflowResult:
        """Execute the graph. Each node receives its upstream
        node's return value (an AND-join with several delivered
        inputs receives a list — see the class docstring); the final
        node's return is ``result.output``.

        ``user_id`` / ``session_id`` / ``metadata`` populate the
        live :class:`RunContext` for the duration of the run. Any
        nested :class:`Agent` runs (when a node is an Agent) inherit
        this context automatically.

        **Checkpoint and resume (opt-in).** Pass ``checkpointer=`` (an
        :class:`~loomflow.workflow.InMemoryCheckpointer`, a
        :class:`~loomflow.workflow.SqliteCheckpointer`, or anything
        with their ``load`` / ``save`` / ``delete``) together with a
        ``session_id`` you choose. After every node that completes,
        the scheduler saves that node's output and what it needs to
        continue (buffered inputs, the nodes in flight and their
        inputs, visit counts, usage). Run again with the same
        workflow name, ``session_id``, ``user_id`` and input after
        the run failed, was cancelled or the process died, and it
        continues: completed nodes are not run again (their outputs
        come from the checkpoint and are re-emitted as
        ``WORKFLOW_STEP_COMPLETED`` events marked ``"replayed":
        True``), and the nodes that were in flight run again with the
        inputs they had. ``result.resumed`` says a checkpoint was used.

        The guarantee, precisely:

        * **Resume is between nodes, at-least-once.** A node's side
          effect happens before its checkpoint is written. Every node
          that was in flight when the run stopped — the one that
          failed, siblings cancelled with it, one that had finished
          but whose checkpoint had not been written yet — runs again
          from its start. Give such nodes idempotent side effects (or
          an idempotency key the downstream system honours). A node
          whose checkpoint was written never runs again in that run.
          ``Workflow.parallel``'s fan-out and a nested Workflow are
          each ONE node: they are redone as a whole.
        * **An interrupted Agent node leaves the run resumable.** The
          run returns ``interrupted=True`` as usual and keeps its
          checkpoint; running again re-runs that node (and any
          sibling cancelled with it) with the same input, then
          carries on downstream. The agent run itself starts over
          unless the agent has its own durable runtime.
        * **A finished run leaves nothing behind.** Its checkpoint is
          deleted, so the next run on the same ``session_id`` starts
          from the first node — a completed run is never replayed
          into a new request. A run with a *different input* on a
          session that holds an unfinished checkpoint is a new
          request too: it starts over and replaces that checkpoint.
        * **Only node outputs carry over.** The workflow input and
          every node output must be storable (JSON types, tuples,
          sets, bytes, datetimes, enums, dataclasses, Pydantic
          models); anything else raises
          :class:`~loomflow.workflow.WorkflowCheckpointError` naming
          the node, and the run fails there. State a node kept
          elsewhere (``RunContext.metadata``, globals) is not
          restored.
        * **The graph must be the same.** A checkpoint written by a
          different graph (nodes or edges changed) is discarded with
          a warning and the run starts over. A change inside a node's
          code is not detected.
        * One run per (workflow, user, session) at a time: two
          concurrent runs on the same key overwrite each other's
          checkpoint.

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
            )
        ) as stream:
            async for ev in stream:
                events.append(ev)

        # Reconstruct WorkflowResult from the event stream so
        # ``run`` and ``stream`` share execution.
        visited: list[str] = []
        per_step: dict[str, Any] = {}
        output: Any = None
        interrupted = False
        reason: str | None = None
        usage = Usage()
        resumed = False
        for ev in events:
            if ev.kind == EventKind.WORKFLOW_STARTED:
                resumed = bool(ev.payload.get("resumed", False))
            elif ev.kind == EventKind.WORKFLOW_STEP_COMPLETED:
                node = ev.payload["node"]
                visited.append(node)
                per_step[node] = ev.payload["output"]
            elif ev.kind == EventKind.WORKFLOW_COMPLETED:
                # The scheduler picks the output (see the class
                # docstring); with zero steps it is the input.
                output = ev.payload.get("output")
                interrupted = bool(ev.payload.get("interrupted", False))
                reason = ev.payload.get("interruption_reason")
                usage = Usage(**(ev.payload.get("usage") or {}))
        return WorkflowResult(
            output=output,
            visited=visited,
            per_step=per_step,
            interrupted=interrupted,
            interruption_reason=reason,
            usage=usage,
            resumed=resumed,
        )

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
    ) -> Any:  # AsyncIterator[Event] — typed as Any for sphinx-autoapi
        """Execute the graph as an async generator of
        :class:`~loomflow.Event` instances.

        Yields ``WORKFLOW_STARTED``, one ``WORKFLOW_STEP_STARTED`` /
        ``WORKFLOW_STEP_COMPLETED`` pair per visited node, and
        finally ``WORKFLOW_COMPLETED`` — or, when a node fails,
        ``WORKFLOW_STEP_FAILED`` and ``ERROR`` before the exception
        is raised.
        Consumers can break out of the iterator early to cancel.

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

        async def produce(send: Callable[[Event], Awaitable[None]]) -> None:
            # The scheduler (``_stream_impl``) keeps a task group open
            # across its yields, so it is driven to the end, or closed,
            # inside this one producer task; the consumer never holds
            # that cancel scope and may simply ``break``.
            async with aclosing(
                self._stream_impl(
                    input,
                    user_id=user_id,
                    session_id=session_id,
                    metadata=metadata,
                    checkpointer=checkpointer,
                )
            ) as inner:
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
        metadata: dict[str, Any] | None = None,
        checkpointer: WorkflowCheckpointer | None = None,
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
                self._schedule(
                    input,
                    user_id=user_id,
                    session_id=session_id,
                    metadata=metadata,
                    checkpointer=checkpointer,
                )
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
                self._schedule(
                    input,
                    user_id=user_id,
                    session_id=session_id,
                    metadata=metadata,
                    checkpointer=checkpointer,
                )
            ) as events:
                async for event in events:
                    if event.kind == EventKind.WORKFLOW_COMPLETED and event.payload.get(
                        "interrupted"
                    ):
                        span.attributes["interruption_reason"] = event.payload.get(
                            "interruption_reason"
                        )
                    yield event

    async def _schedule(
        self,
        input: Any = None,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        checkpointer: WorkflowCheckpointer | None = None,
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
        # Agent nodes run as child runs of this workflow run on a
        # journaled runtime: separate journal namespaces, no waiting
        # on each other (see ``journal_container``).
        container = journal_container(
            sid, user_id, label=f"workflow:{self.name}", run_id=ctx.run_id or new_id("wfrun")
        )
        container.__enter__()
        # Install the workflow's ``memory=`` (if any) as the
        # ambient memory for this run. Nested ``Agent`` steps that
        # didn't get their own ``memory=`` at construction read
        # this contextvar and use it instead of their default.
        # Explicit-on-Agent always wins; we only fill the gap.
        memory_token = _ambient_memory_var.set(self._memory)
        # Same pattern for ``response_tone``: nested agents that
        # didn't set their own pick up the workflow-level tone.
        tone_token = _ambient_response_tone_var.set(self._response_tone)
        # Workspace ambient — nested ``Agent`` steps that didn't set
        # their own ``workspace=`` see the workflow's notebook here
        # and auto-wire the five notebook tools at run start.
        workspace_token = _ambient_workspace_var.set(self._workspace)

        try:
            # ---- checkpoint: find an unfinished run to continue ---
            ckpt_key = checkpoint_key(self.name, sid, user_id)
            input_digest = graph_digest = ""
            restored: dict[str, Any] | None = None
            if checkpointer is not None:
                check_value(input, f"the input of workflow {self.name!r}")
                input_digest = fingerprint(input)
                graph_digest = self._graph_signature()
                blob = await checkpointer.load(ckpt_key)
                if blob is not None:
                    state = decode_state(blob, workflow=self.name, session_id=sid)
                    if state.get("input") != input_digest:
                        # A different input is a new request on this
                        # session, not the old run again: start over.
                        restored = None
                    elif state.get("graph") != graph_digest:
                        warnings.warn(
                            f"the checkpoint of workflow {self.name!r} for session "
                            f"{sid!r} was written by a different graph (nodes or "
                            "edges changed); discarding it and starting the run over",
                            UserWarning,
                            stacklevel=2,
                        )
                    else:
                        restored = state
            if restored is not None:
                # ``Workflow.route`` handlers read the original input
                # from the run's metadata; the classifier that put it
                # there is not run again.
                run_meta.setdefault("_route_original_input", input)

            yield Event(
                kind=EventKind.WORKFLOW_STARTED,
                session_id=sid,
                payload={
                    "workflow": self.name,
                    "input": input,
                    **({"resumed": True} if restored is not None else {}),
                },
            )

            # Resolve the first node. When ``add_router(START, ...)``
            # was used, evaluate the entry router on the input to
            # pick the entry node. Otherwise use the explicit start.
            # (A resumed run is past its entry.)
            if restored is not None:
                first = None
            elif self._entry_router is not None:
                key = await _eval_classifier(self._entry_router.fn, input)
                target = self._entry_router.routes.get(str(key))
                if target is None:
                    if self._entry_router.default is None:
                        raise RuntimeError(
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
            # budget, pending-input buffers, the active set. Node
            # bodies run in worker tasks spawned into one anyio
            # task group and report lifecycle messages back over a
            # memory channel, so no counter is ever touched by two
            # tasks: caps stay race-free by construction. Cycles
            # are supported up to the per-workflow caps, exactly as
            # under the sequential walker.
            visit_counts: dict[str, int] = {}
            total_steps = 0
            last_value: Any = input

            decl_order, reach, rank, back_edges = self._edge_topology()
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
            active: dict[str, int] = {}  # node -> running instances
            running: dict[tuple[str, int], int] = {}  # (node, wave) -> same
            inflight = 0  # workers spawned but not yet finished
            arrival = 0

            send, recv = anyio.create_memory_object_stream[
                tuple[str, str, int, Any]
            ](math.inf)
            limiter = anyio.CapacityLimiter(self._max_concurrency)
            tel = telemetry or NoTelemetry()

            def _deliver(dst: str, idx: int, val: Any, wave: int) -> None:
                nonlocal arrival
                arrival += 1
                pending.setdefault((dst, wave), []).append((idx, arrival, val))

            def _ready_nodes() -> list[tuple[str, int]]:
                """``(node, wave)`` pairs whose buffered inputs are
                complete, earliest wave first, then declaration order.

                A node is ready for a wave when it has at least one
                input delivered in that wave, is not itself running,
                and no *other* node that is running or holds buffered
                input **in the same wave** can still reach it through
                the static forward edges — the AND-join-by-quiescence
                rule. (Work in another wave can only ever deliver into
                that other wave's buffer.) If nothing is running and
                joins would starve each other, the first pending one
                fires as a documented tie-break.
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
                    ready.append((d, wave))
                if not ready and inflight == 0 and buffered:
                    return [buffered[0]]
                return ready

            # What a checkpoint needs beyond the buffers above: the
            # completed steps in order (for ``visited`` / ``per_step``)
            # and each running node's wave and input (to run it again).
            history: list[tuple[str, Any]] = []
            in_flight: dict[str, tuple[int, Any]] = {}
            if restored is not None:
                visit_counts.update(restored["visit_counts"])
                total_steps = int(restored["total_steps"])
                arrival = int(restored["arrival"])
                last_value = restored["last_value"]
                for name, wave_, deliveries in restored["pending"]:
                    pending[(name, wave_)] = [(i, a, v) for i, a, v in deliveries]
                for name, wave_, value in restored["ended"]:
                    ended[name] = (wave_, value)
                for name, wave_, value in restored["in_flight"]:
                    in_flight[name] = (wave_, value)
                history.extend((name, value) for name, value in restored["history"])
                earlier = Usage(**restored["usage"])
                if earlier != Usage():
                    usage_parts.append(earlier)
                for name, value in history:
                    yield Event(
                        kind=EventKind.WORKFLOW_STEP_COMPLETED,
                        session_id=sid,
                        payload={
                            "workflow": self.name,
                            "node": name,
                            "output": value,
                            "replayed": True,
                        },
                    )

            async def _save() -> None:
                """Persist the scheduler's state (one atomic write)."""
                if checkpointer is None:
                    return
                await checkpointer.save(
                    ckpt_key,
                    encode_state(
                        {
                            "workflow": self.name,
                            "input": input_digest,
                            "graph": graph_digest,
                            "visit_counts": dict(visit_counts),
                            "total_steps": total_steps,
                            "arrival": arrival,
                            "last_value": last_value,
                            "pending": [
                                [name, wave_, [list(d) for d in buf]]
                                for (name, wave_), buf in pending.items()
                                if buf
                            ],
                            "ended": [[n, w, v] for n, (w, v) in ended.items()],
                            "in_flight": [[n, w, v] for n, (w, v) in in_flight.items()],
                            "history": [[n, v] for n, v in history],
                            "usage": _sum_usage(usage_parts).model_dump(),
                        }
                    ),
                )

            async def _run_node(node: str, wave: int, fn: _StepFn, val: Any) -> None:
                # Worker: take a concurrency slot, announce start,
                # run the node under its telemetry span, report the
                # outcome. Never raises (short of cancellation) —
                # failures travel over the channel so the scheduler
                # can emit STEP_FAILED and fail the run with the
                # RAW exception, not a task-group ExceptionGroup.
                async with limiter:
                    await send.send(("started", node, wave, None))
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
                            await self._audit(
                                ctx, "step_started", {"node": node}
                            )
                            try:
                                out = await fn(val)
                            except Exception as exc:  # noqa: BLE001
                                await self._audit(
                                    ctx,
                                    "step_failed",
                                    {"node": node, "error": str(exc)},
                                )
                                raise
                            await self._audit(
                                ctx, "step_completed", {"node": node}
                            )
                    except Exception as exc:  # noqa: BLE001
                        await send.send(("failed", node, wave, exc))
                        return
                    await send.send(("completed", node, wave, out))

            def _fire(scope: TaskGroup, node: str, wave: int) -> None:
                nonlocal inflight, total_steps
                total_steps += 1
                if total_steps > self._max_steps:
                    raise RuntimeError(
                        f"workflow {self.name!r} exceeded max_steps="
                        f"{self._max_steps} at node {node!r}; "
                        "raise the cap or fix the routing logic that "
                        "keeps re-entering nodes"
                    )
                visit_counts[node] = visit_counts.get(node, 0) + 1
                if visit_counts[node] > self._max_visits_per_node:
                    raise RuntimeError(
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
                node_input = vals[0] if len(vals) == 1 else vals
                in_flight[node] = (wave, node_input)
                _spawn(scope, node, wave, node_input)

            def _spawn(scope: TaskGroup, node: str, wave: int, node_input: Any) -> None:
                nonlocal inflight
                active[node] = active.get(node, 0) + 1
                running[(node, wave)] = running.get((node, wave), 0) + 1
                inflight += 1
                scope.start_soon(_run_node, node, wave, self._nodes[node], node_input)

            def _fire_ready(scope: TaskGroup) -> None:
                for nxt, nxt_wave in _ready_nodes():
                    # One instance of a node at a time: its other
                    # waves wait their turn.
                    if active.get(nxt, 0) == 0:
                        _fire(scope, nxt, nxt_wave)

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
                            # The nodes that were in flight run again
                            # with the inputs they had (at-least-once;
                            # already counted against the caps).
                            for name, (wave_, value) in list(in_flight.items()):
                                _spawn(tg, name, wave_, value)
                            _fire_ready(tg)
                        elif first is not None:
                            _deliver(first, -1, input, 0)
                            _fire_ready(tg)
                        while inflight > 0:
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
                                taken = await self._taken_targets(node, data)
                                if not taken and (
                                    node not in ended or wave >= ended[node][0]
                                ):
                                    # This path ended here. (Never
                                    # cleared when another node passes
                                    # its output on: that made the
                                    # result depend on which sibling
                                    # finished first.)
                                    ended[node] = (wave, data)
                                for dst in taken:
                                    _deliver(
                                        dst,
                                        decl_order[(node, dst)],
                                        data,
                                        wave + 1 if (node, dst) in back_edges else wave,
                                    )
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
                payload={"workflow": self.name, "output": final, **_usage_payload(usage_parts)},
            )
        finally:
            _ambient_workspace_var.reset(workspace_token)
            _ambient_response_tone_var.reset(tone_token)
            _ambient_memory_var.reset(memory_token)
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
        ``result.output``.
        """
        tool_name = name or self.name
        tool_desc = description or f"Run the {self.name!r} workflow."

        async def _call(**kwargs: Any) -> Any:
            value = kwargs.get(input_arg, "")
            res = await self.run(value, **_node_kwargs())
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
    ) -> Workflow:
        """Linear sequence: ``steps[0] → steps[1] → ... → steps[-1]``.

        Each step receives the previous step's return value. The
        final step's return is the workflow's output.

        Pass ``telemetry`` / ``audit_log`` / ``memory`` /
        ``max_steps`` / ``max_visits_per_node`` here for the sugar
        constructor too — otherwise these kwargs would only be
        reachable via the explicit ``Workflow(...)`` constructor.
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
        )
        names: list[str] = []
        for i, s in enumerate(steps):
            n = _step_name(s, f"step_{i}")
            # Disambiguate duplicates so chain([fn, fn]) works.
            base = n
            j = 1
            while n in wf._nodes:
                n = f"{base}_{j}"
                j += 1
            wf.add_node(n, s)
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
    ) -> Workflow:
        """Classify-then-dispatch.

        The ``classifier`` step's output is converted to ``str`` and
        used as a key into ``routes``. The matching step runs with
        the *original* input (not the classifier's output), so
        handlers see what the user asked, not the routing label.
        Pass ``default`` for a fallback when no key matches; without
        one, an unmatched key raises.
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
        )
        wf.add_node("classify", classifier)

        # Wire each route as a node with edge → END.
        keys = list(routes.keys())
        for k, s in routes.items():
            n = f"route_{k}"
            wf.add_node(n, s)
            wf.add_edge(n, END)
        if default is not None:
            wf.add_node("route_default", default)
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
            return await _coerce_step(classifier)(value)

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
        """
        if not steps:
            raise ValueError("parallel requires at least one step")
        if max_concurrency is not None and max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        coerced = [_coerce_step(s) for s in steps]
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
            results: list[Any] = [None] * len(coerced)
            # Per-branch telemetry — same ambient hookup as @step:
            # ``stream()`` stashes the workflow's telemetry in the
            # per-run RunContext metadata.
            ctx = get_run_context()
            tel: Telemetry = (
                ctx.metadata.get("_workflow_telemetry") or NoTelemetry()
            )

            limiter = anyio.CapacityLimiter(
                max_concurrency if max_concurrency is not None else len(coerced)
            )
            failures: list[BaseException] = []
            interrupts: dict[int, _Interrupted] = {}

            async def _one(i: int, fn: _StepFn, scope: anyio.CancelScope) -> None:
                try:
                    async with limiter, tel.trace(
                        "loom.workflow.step",
                        step=f"fan_out.{branch_names[i]}",
                        user_id=ctx.user_id,
                        session_id=ctx.session_id,
                        pattern="workflow",
                    ):
                        results[i] = await fn(value)
                    if isinstance(results[i], _Interrupted):
                        # An interrupted Agent / Workflow branch stops
                        # the run, as an interrupted node does: merge
                        # never sees a partial answer. Like a failure,
                        # it cancels the siblings unless
                        # ``return_exceptions``.
                        interrupts[i] = results[i]
                        if not return_exceptions:
                            scope.cancel()
                except Exception as exc:  # noqa: BLE001
                    if not return_exceptions:
                        # First failure wins; cancel the siblings and
                        # re-raise it unwrapped below.
                        failures.append(exc)
                        scope.cancel()
                        return
                    # Gather-style: record the failure at this
                    # branch's slot; siblings keep running. (The
                    # span above already recorded the exception.)
                    results[i] = exc

            async with anyio.create_task_group() as tg:
                for i, fn in enumerate(coerced):
                    tg.start_soon(_one, i, fn, tg.cancel_scope)
            if failures:
                raise failures[0]
            if interrupts:
                first = min(interrupts)
                return _Interrupted(
                    interrupts[first].output,
                    f"{branch_names[first]}:{interrupts[first].reason}",
                )
            return merge_fn(results)

        wf = cls(
            name,
            telemetry=telemetry,
            audit_log=audit_log,
            memory=memory,
            response_tone=response_tone,
            max_steps=max_steps,
            max_visits_per_node=max_visits_per_node,
            workspace=workspace,
        )
        # The branches, for diagrams (loomflow.graph draws them).
        _fan_out._loom_branches = tuple(zip(branch_names, steps, strict=True))  # type: ignore[attr-defined]
        wf.add_node("fan_out", _fan_out)
        wf.set_start("fan_out")
        wf.add_edge("fan_out", END)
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

    async def _taken_targets(self, current: str, value: Any) -> list[str]:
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
                key = await _eval_classifier(edge.fn, value)
                target = edge.routes.get(str(key))
                if target is None:
                    if edge.default is None:
                        raise RuntimeError(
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
