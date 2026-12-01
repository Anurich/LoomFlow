"""What a running :class:`~loomflow.Workflow` node can reach: the
errors it raises, :func:`pause`, the shared :class:`WorkflowState`,
and the retry policy.

Each node execution has a *frame* (a context variable) that holds its
answers to earlier :func:`pause` calls, its buffered state writes and
the results a fan-out saved before the run stopped. The scheduler owns
everything durable; a frame only reads it and reports back.
"""

from __future__ import annotations

import inspect
import random
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import anyio

from ..core.errors import LoomError
from ..core.types import Event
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

    def __init__(self, requests: list[tuple[str, Any]]) -> None:
        super().__init__("workflow paused")
        self.requests = requests


# ---------------------------------------------------------------------------
# The per-node frame
# ---------------------------------------------------------------------------


@dataclass
class _Frame:
    node: str
    path: str
    durable: bool
    answers: Mapping[str, list[Any]]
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


def pause(payload: Any = None) -> Any:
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
    the order it asked. Call it from the node's own task (or a branch
    of :meth:`Workflow.parallel` / :meth:`Workflow.add_map`), not from
    a task the node started itself in a task group of its own.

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
        return answered[index]
    raise _PauseSignal([(frame.path, payload)])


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
    state[key] = reducer(state[key], value) if reducer is not None and key in state else value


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
    one to every key that parallel branches write, or the branch that
    finishes last wins. Sibling **nodes** are applied in the order
    they finish, so a reducer for them should not care about order
    (the branches of one ``parallel`` / ``map`` node are applied in
    branch order). Assign new values rather than mutating one in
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
        with anyio.move_on_after(timeout):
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
            delay = min(retry_backoff * (2**attempt), _MAX_BACKOFF)
            await anyio.sleep(delay * (1 + random.random() / 4))
            attempt += 1

    return _guarded
