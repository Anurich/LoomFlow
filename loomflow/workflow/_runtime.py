"""What a running :class:`~loomflow.Workflow` node can reach: the
errors it raises, :func:`pause`, the shared :class:`WorkflowState`,
and the retry policy.

Each node execution has a *frame* (a context variable) that holds its
answers to earlier :func:`pause` calls, its buffered state writes and
the results a fan-out saved before the run stopped. The scheduler owns
everything durable; a frame only reads it and reports back.
"""

from __future__ import annotations

import copy
import inspect
import random
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import anyio

from ..core._guard import stops_while_asking
from ..core.errors import LoomError
from ..core.types import Event
from ..studio import _hooks as _studio
from .checkpoint import WorkflowCheckpointError, check_value

__all__ = [
    "NonRetryableError",
    "WorkflowBusyError",
    "WorkflowError",
    "WorkflowLimitError",
    "WorkflowPauseError",
    "WorkflowRequest",
    "WorkflowRoutingError",
    "WorkflowState",
    "pause",
    "pause_for_approval",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class WorkflowError(LoomError):
    """Base class for the errors a workflow run raises itself."""


class WorkflowLimitError(WorkflowError, RuntimeError):
    """``max_steps`` or ``max_visits_per_node`` was exceeded."""


class WorkflowRoutingError(WorkflowError, RuntimeError):
    """A router returned a key with no matching route and no default."""


class WorkflowPauseError(WorkflowError):
    """:func:`pause` was called where a run can't be paused, or a
    resume didn't match what the run is waiting for."""


class WorkflowBusyError(WorkflowError):
    """The same (workflow, user, session) is already running on this
    checkpointer in this process."""


class NonRetryableError(WorkflowError):
    """Raise from a node to fail it at once, whatever ``retries=``
    says — a rejected payment, a missing record, a bad request::

        raise NonRetryableError("card declined") from exc
    """


@dataclass(frozen=True)
class WorkflowRequest:
    """What a paused node is waiting for. ``id`` is what a resume
    answers (the node's name; ``"<node>/<branch>"`` inside a fan-out
    or a map), ``payload`` is what the node passed to :func:`pause`."""

    id: str
    node: str
    payload: Any = None


class _PauseSignal(BaseException):
    """Unwinds a node that called :func:`pause` with no answer yet.

    A ``BaseException`` so a node's own ``except Exception`` and its
    retry policy leave it alone."""

    def __init__(
        self, requests: list[tuple[str, Any]], keep: dict[str, int] | None = None
    ) -> None:
        super().__init__("workflow paused")
        self.requests = requests
        # Request id -> how many of its earlier answers still hold (a
        # ``strict`` pause that asked something new drops the rest).
        self.keep = keep or {}


def _as_pause(exc: BaseException) -> _PauseSignal | None:
    """``exc`` as one pause, when it is a pause or a task group's
    exception group holding nothing but pauses (a node that called
    :func:`pause` from a task it started itself)."""
    if isinstance(exc, _PauseSignal):
        return exc
    if not isinstance(exc, BaseExceptionGroup):
        return None
    requests: list[tuple[str, Any]] = []
    keep: dict[str, int] = {}
    for inner in exc.exceptions:
        signal = _as_pause(inner)
        if signal is None:
            return None
        requests.extend(r for r in signal.requests if r not in requests)
        keep.update(signal.keep)
    return _PauseSignal(requests, keep)


# ---------------------------------------------------------------------------
# The per-node frame
# ---------------------------------------------------------------------------


@dataclass
class _Frame:
    node: str
    path: str
    durable: bool
    answers: Mapping[str, list[tuple[Any, Any]]]  # (what was asked, the answer)
    partials: Mapping[str, Any]
    snapshot: Mapping[str, Any]
    reducers: Mapping[str, Callable[[Any, Any], Any]]
    save_partial: Callable[[str, Any], Awaitable[None]] | None = None
    emit: Callable[[Event], Awaitable[None]] | None = None
    writes: list[tuple[str, Any]] = field(default_factory=list)
    pause_index: int = 0
    # Bumped when an attempt is abandoned for a retry: a state handle
    # from that attempt (a timed-out sync node's thread may still hold
    # one) can no longer write.
    epoch: int = 0

    def child(self, label: str) -> _Frame:
        """A fan-out branch's frame: its own pause answers and state
        writes, everything else shared with the node."""
        return _Frame(
            node=self.node,
            path=f"{self.path}/{label}",
            durable=self.durable,
            answers=self.answers,
            partials={},
            snapshot=self.snapshot,
            reducers=self.reducers,
            save_partial=None,
            emit=self.emit,
        )

    def rewind(self, pause_index: int, writes: int) -> None:
        """Back to where a retried step started: its failed attempt's
        state writes are dropped and its pauses are asked again in
        the same order."""
        self.pause_index = pause_index
        del self.writes[writes:]
        self.epoch += 1


_frame_var: ContextVar[_Frame | None] = ContextVar("loomflow_workflow_frame", default=None)


def pause(payload: Any = None, *, strict: bool = False) -> Any:
    """Stop the run here until someone answers.

    Call it inside a node of a workflow run with ``checkpointer=``::

        async def approve(draft: str) -> str:
            verdict = pause({"draft": draft, "question": "Send it?"})
            return draft if verdict == "yes" else "cancelled"

    The first time, the run stops: :meth:`Workflow.run` returns with
    ``paused=True`` and ``requests`` holding the ``payload``. Nothing
    stays running while it waits. Calling
    :meth:`Workflow.resume` with the answer runs the node again **from
    its top**, and this time ``pause`` returns the answer. So keep
    anything that must not happen twice after the ``pause`` call (or
    make it idempotent), and keep the calls in a node in a fixed
    order: a node that pauses more than once gets its answers back in
    the order it asked. A node whose tasks pause concurrently should
    pause from one of them at a time, so that order is fixed.

    ``strict=True`` only accepts an earlier answer when it was given
    to the **same** ``payload``: if the node asks something else this
    time (an agent that planned a different tool call on its second
    run), the old answer is dropped and the run pauses again with the
    new question. Use it when an answer must not be applied to
    anything but what was shown to the person.

    ``payload`` must be storable in a checkpoint (JSON types,
    dataclasses, Pydantic models, ...).
    """
    frame = _frame_var.get()
    if frame is None:
        raise WorkflowPauseError("pause() only works inside a node of a running Workflow")
    if not frame.durable:
        raise WorkflowPauseError(
            f"node {frame.path!r} called pause(), but the run has no checkpointer: "
            "pass checkpointer= and a session_id to Workflow.run so the paused run "
            "can be found again and resumed (a nested Workflow node can't pause; "
            "pause in the outer workflow's node instead)"
        )
    answered = frame.answers.get(frame.path, [])
    index = frame.pause_index
    frame.pause_index += 1
    if index < len(answered):
        asked, answer = answered[index]
        if not strict or asked == payload:
            return answer
        # Asked something else this time: that answer, and any after
        # it, were for another question.
        raise _PauseSignal([(frame.path, payload)], {frame.path: index})
    raise _PauseSignal([(frame.path, payload)])


async def pause_for_approval(call: Any, user_id: str | None = None) -> Any:
    """An Agent ``approval_handler`` that stops the run until a person
    answers, instead of denying the call.

    On a plain agent, the run returns paused; continue it later, from
    this process or another::

        agent = Agent(..., permissions=..., approval_handler=pause_for_approval,
                      runtime=SqliteRuntime("runs.db"))
        result = await agent.run("clean up the old logs", session_id="s")
        if result.paused:
            print(result.requests)               # [ApprovalRequest(id=..., tool=..., args=...)]
            result = await agent.resume(session_id="s", answer="allow")

    In a workflow node it pauses the workflow::

        wf = Workflow.chain([agent], name="ops")
        result = await wf.run("clean up the old logs", session_id="s", checkpointer=store)
        request = result.requests[0].payload     # {"kind": "tool_approval", "tool": ..., "args": ...}
        await wf.resume("allow", session_id="s", checkpointer=store)

    Answer with ``True`` / ``False``, an action name (``"allow"``,
    ``"deny"``, ``"remember_allow"``, ``"remember_deny"``), or a dict
    ``{"action": "edit", "edited_args": {...}, "reason": "..."}``.

    On resume the run starts again from its top. With a durable
    runtime (``SqliteRuntime``, ``PostgresRuntime``) its journal
    replays what it did before the pause, so the model doesn't plan
    again and finished tools don't run again; without one the model
    plans again. The answer is only applied if the agent asks to
    approve the same tool with the same arguments; otherwise the run
    pauses again with the new call.
    """
    from ..architecture.base import ApprovalDecision

    if _frame_var.get() is None:
        from ..agent._approvals import ask

        answer = ask(call)
    else:
        answer = pause(
            {"kind": "tool_approval", "tool": call.tool, "args": dict(call.args or {})},
            strict=True,
        )
    if isinstance(answer, Mapping):
        return ApprovalDecision(
            action=answer.get("action", "deny"),
            reason=answer.get("reason"),
            edited_args=answer.get("edited_args"),
        )
    return answer


# A run guard's person (core/_guard.py) answers instead of pausing.
pause_for_approval._loomflow_pauses_run = True  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------


def _reduce(
    state: dict[str, Any],
    reducers: Mapping[str, Callable[[Any, Any], Any]],
    key: str,
    value: Any,
) -> None:
    reducer = reducers.get(key)
    if reducer is None or key not in state:
        state[key] = value
        return
    # Copies: the same writes are folded again for every view of the
    # state, so a reducer that extends a list in place must not change
    # the values it was given.
    state[key] = reducer(_copied(state[key]), _copied(value))


def _copied(value: Any) -> Any:
    """A deep copy, or ``value`` itself when it can't be copied (a
    client, a lock)."""
    try:
        return copy.deepcopy(value)
    except Exception:  # noqa: BLE001
        return value


class WorkflowState:
    """A run's shared state, as a node sees it.

    A node (or a router) that declares a parameter named ``state``
    receives one::

        async def research(question: str, state) -> str:
            state["question"] = question          # write
            return await search(question)

        async def write(findings: str, state) -> str:
            return await draft(state["question"], findings)   # read

    Reads show the state as it was when the node started, plus the
    node's own writes. Writes are applied when the node completes
    (never from a failed attempt), and are saved with the checkpoint.
    A key with a reducer (``Workflow(reducers={"notes": operator.add})``)
    combines the old and the new value instead of replacing it — give
    one to every key that parallel branches write, or only the last
    write is kept. Writes are applied in the graph's order, never in the
    order nodes happen to finish: by loop iteration, then depth in the
    graph, then the order the nodes were added (the branches of one
    ``parallel`` / ``map`` node: branch order). Assign new values rather than mutating one in
    place: each node works on its own copy, so an in-place change is
    lost.
    """

    __slots__ = ("_epoch", "_frame", "_live")

    def __init__(self, frame: _Frame | None, live: Mapping[str, Any] | None = None) -> None:
        self._frame = frame
        self._live = live
        self._epoch = frame.epoch if frame is not None else 0

    def _view(self) -> dict[str, Any]:
        if self._frame is None:
            return dict(self._live or {})
        view = dict(self._frame.snapshot)
        for key, value in self._frame.writes:
            _reduce(view, self._frame.reducers, key, value)
        return view

    def __getitem__(self, key: str) -> Any:
        return self._view()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._view().get(key, default)

    def __contains__(self, key: object) -> bool:
        return key in self._view()

    def __iter__(self) -> Iterator[str]:
        return iter(self._view())

    def __len__(self) -> int:
        return len(self._view())

    def keys(self) -> list[str]:
        return list(self._view())

    def items(self) -> list[tuple[str, Any]]:
        return list(self._view().items())

    def to_dict(self) -> dict[str, Any]:
        return self._view()

    def __setitem__(self, key: str, value: Any) -> None:
        if self._frame is None:
            raise WorkflowError("a router can read the workflow state but not write it")
        if not isinstance(key, str):
            raise TypeError(f"state keys must be strings, got {type(key).__name__}")
        if self._epoch != self._frame.epoch:
            return  # an abandoned attempt (a timed-out thread) writing late
        if self._frame.durable:
            check_value(value, f"state[{key!r}] written by node {self._frame.path!r}")
        self._frame.writes.append((key, value))

    def update(self, values: Mapping[str, Any] | None = None, /, **more: Any) -> None:
        for key, value in {**(values or {}), **more}.items():
            self[key] = value

    def __repr__(self) -> str:
        return f"WorkflowState({self._view()!r})"


def _wants_state(fn: Any) -> bool:
    """True when ``fn`` declares a ``state`` parameter after its first
    one (a node whose only parameter is called ``state`` keeps
    receiving the previous node's output there)."""
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    for position, param in enumerate(params):
        if param.name == "state":
            return position > 0 and param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
    return False


def _current_state() -> WorkflowState:
    return WorkflowState(_frame_var.get())


# ---------------------------------------------------------------------------
# Timeout + retry policy
# ---------------------------------------------------------------------------

RetryOn = type[BaseException] | tuple[type[BaseException], ...] | Callable[[BaseException], bool]

# Failures no second attempt fixes: a bug in the node, or the
# workflow's own refusals.
_NEVER_RETRIED: tuple[type[BaseException], ...] = (
    NonRetryableError,
    WorkflowCheckpointError,
    WorkflowLimitError,
    WorkflowPauseError,
)
_NOT_RETRIED_BY_DEFAULT: tuple[type[BaseException], ...] = (
    TypeError,
    AttributeError,
    NameError,
    ImportError,
    NotImplementedError,
)
_MAX_BACKOFF = 60.0


def _should_retry(exc: BaseException, retry_on: RetryOn | None) -> bool:
    if isinstance(exc, _NEVER_RETRIED):
        return False
    if retry_on is None:
        return not isinstance(exc, _NOT_RETRIED_BY_DEFAULT)
    if isinstance(retry_on, type) or isinstance(retry_on, tuple):
        return isinstance(exc, retry_on)
    return bool(retry_on(exc))


def _with_policy(
    fn: Callable[..., Awaitable[Any]],
    *,
    name: str,
    timeout: float | None,
    retries: int,
    retry_backoff: float,
    retry_on: RetryOn | None = None,
) -> Callable[..., Awaitable[Any]]:
    """``fn`` with a per-attempt ``timeout`` and up to ``retries``
    further attempts after a failure worth retrying.

    The wait before a retry is ``retry_backoff``, then twice that, ...
    (capped at 60 seconds), plus up to a quarter more at random so
    parallel branches that failed together don't retry together. A
    timed-out attempt raises ``TimeoutError`` and is retried like any
    other failure. ``retry_on`` (an exception type, a tuple of them,
    or a predicate) decides which failures get another attempt; by
    default every one does except the ones that mean a bug in the
    node (``TypeError``, ``AttributeError``, ``NameError``,
    ``ImportError``, ``NotImplementedError``). :class:`NonRetryableError`
    is never retried.
    """
    if timeout is not None and not timeout > 0:
        raise ValueError(f"timeout must be more than 0, got {timeout!r}")
    if retries < 0:
        raise ValueError(f"retries must be >= 0, got {retries!r}")
    if retry_backoff < 0:
        raise ValueError(f"retry_backoff must be >= 0, got {retry_backoff!r}")
    if retry_on is not None and not (
        callable(retry_on)
        or (isinstance(retry_on, tuple) and all(isinstance(t, type) for t in retry_on))
    ):
        raise TypeError("retry_on must be an exception type, a tuple of them, or a predicate")
    if timeout is None and retries == 0:
        return fn

    async def _attempt(*args: Any, **kwargs: Any) -> Any:
        if timeout is None:
            return await fn(*args, **kwargs)
        with anyio.move_on_after(timeout) as limit, stops_while_asking(limit):
            return await fn(*args, **kwargs)
        frame = _frame_var.get()
        if frame is not None:
            frame.epoch += 1  # whatever the attempt left running can't write
        raise TimeoutError(f"step {name!r} timed out after {timeout:g}s")

    async def _guarded(*args: Any, **kwargs: Any) -> Any:
        attempt = 0
        frame = _frame_var.get()
        start = (frame.pause_index, len(frame.writes)) if frame is not None else (0, 0)
        while True:
            if frame is not None and attempt:
                frame.rewind(*start)
            try:
                return await _attempt(*args, **kwargs)
            except Exception as exc:
                if attempt >= retries or not _should_retry(exc, retry_on):
                    raise
                _studio.retrying(exc)
            delay = min(retry_backoff * (2**attempt), _MAX_BACKOFF)
            await anyio.sleep(delay * (1 + random.random() / 4))
            attempt += 1

    return _guarded
