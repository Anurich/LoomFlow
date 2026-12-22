"""Pausing a plain agent run for a person's approval, and resuming it.

:func:`~loomflow.workflow.pause_for_approval` is the approval handler.
In a Workflow node it pauses the workflow. In a plain ``Agent.run`` (or
``stream``) it raises :class:`_ApprovalPause`, which the outermost run
turns into a paused :class:`~loomflow.core.types.RunResult` after
saving what it takes to continue:

* the prompt, the session and the idempotency key, to run the same run
  again;
* the open requests, and every answer given so far.

``Agent.resume(answer=...)`` runs it again with the answers. On a
durable runtime the journal replays the steps done before the pause:
the model isn't asked to plan again and finished tools don't run
again, so the call comes back exactly as the person saw it and the
answer applies. An answer only ever applies to a call with the same
tool and arguments; anything else pauses again with the new call.

Approvals are checked again on replay (only a tool's own call is
journaled, not its permission check), which is why the record keeps
every answer, not just the newest.

The record lives in the runtime's journal store, in the run's
``(session, user)`` scope, beside the journal it relies on. It goes
stale when a later run on that scope finishes, which moves the scope's
epoch on: the journal it would replay is no longer the current run's.
"""

from __future__ import annotations

import contextvars
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..core.errors import AgentPauseError, ConfigError
from ..core.types import ApprovalRequest, ToolCall
from ..runtime.journal import Checkpoint, journal_scope
from ..runtime.journaled import EPOCH_KEY


class _NoAnswer:
    def __repr__(self) -> str:
        return "NO_ANSWER"


#: ``Agent.resume``'s default: no answer given.
NO_ANSWER: Any = _NoAnswer()

#: Journal key of a scope's paused-run record.
RECORD_KEY = "__approval_pause__"
_RECORD_VERSION = 1


def tool_payload(call: ToolCall) -> dict[str, Any]:
    """What a tool approval asks: the same shape a workflow pause uses."""
    return {"kind": "tool_approval", "tool": call.tool, "args": dict(call.args or {})}


class _ApprovalPause(BaseException):
    """Unwinds an agent run at a tool call that has no answer yet.

    A ``BaseException``, like the workflow's pause, so a tool's own
    ``except Exception`` and the retry layers leave it alone."""

    def __init__(self, requests: list[ApprovalRequest]) -> None:
        super().__init__("waiting for approval: " + ", ".join(r.tool for r in requests))
        self.requests = requests


def as_pause(exc: BaseException) -> _ApprovalPause | None:
    """``exc`` as one pause: a pause, or a task group's exception group
    holding nothing but pauses (parallel tool calls that all asked)."""
    if isinstance(exc, _ApprovalPause):
        return exc
    if not isinstance(exc, BaseExceptionGroup):
        return None
    requests: list[ApprovalRequest] = []
    for inner in exc.exceptions:
        pause = as_pause(inner)
        if pause is None:
            return None
        requests.extend(r for r in pause.requests if r not in requests)
    return _ApprovalPause(requests)


@dataclass
class AnswerBook:
    """The answers one run may use: each applies to one call at most."""

    answers: list[tuple[dict[str, Any], Any]] = field(default_factory=list)
    used: set[int] = field(default_factory=set)

    def take(self, payload: dict[str, Any]) -> tuple[bool, Any]:
        for i, (asked, answer) in enumerate(self.answers):
            if i not in self.used and asked == payload:
                self.used.add(i)
                return True, answer
        return False, None


#: Set by the outermost agent run in this context. A run that finds one
#: already set is nested (a sub-agent, an agent used as a tool) and lets
#: a pause travel up to the outer run, which owns it.
book_var: contextvars.ContextVar[AnswerBook | None] = contextvars.ContextVar(
    "loomflow_approval_book", default=None
)

#: Answers ``Agent.resume`` hands to the run it starts.
resume_answers_var: contextvars.ContextVar[list[tuple[dict[str, Any], Any]] | None] = (
    contextvars.ContextVar("loomflow_resume_answers", default=None)
)


def ask(call: ToolCall) -> Any:
    """``pause_for_approval`` outside a workflow: the answer given for
    this call, or pause the run."""
    book = book_var.get()
    if book is None:
        # Not under Agent.run / Agent.stream: nothing can catch a pause.
        # A plain exception, so the approval layer denies the call.
        raise ConfigError(
            "pause_for_approval can only pause a run started with Agent.run, "
            "Agent.stream or Agent.resume, or a Workflow node"
        )
    found, answer = book.take(tool_payload(call))
    if found:
        return answer
    raise _ApprovalPause(
        [ApprovalRequest(id=call.id, tool=call.tool, args=dict(call.args or {}))]
    )


# ---------------------------------------------------------------------------
# The saved record
# ---------------------------------------------------------------------------


def _store(runtime: Any) -> Any:
    for name in ("store", "idempotency_store"):
        store = getattr(runtime, name, None)
        if hasattr(store, "get_step") and hasattr(store, "put_step"):
            return store
    return None


async def _epoch(store: Any, scope: str) -> int:
    entry = await store.get_step(scope, EPOCH_KEY)
    return int(entry.value) if entry is not None else 0


async def save_pause(
    runtime: Any,
    *,
    user_id: str | None,
    session_id: str,
    prompt: str,
    explicit_session_id: str | None,
    idempotency_key: str | None,
    requests: list[ApprovalRequest],
    answers: list[tuple[dict[str, Any], Any]],
    restore: Checkpoint | None = None,
) -> None:
    """Save what ``Agent.resume`` needs to continue this paused run."""
    store = _store(runtime)
    if store is None:
        raise ConfigError(
            f"pause_for_approval needs a runtime that can save a paused run, and "
            f"{type(runtime).__name__} can't. Use SqliteRuntime or PostgresRuntime "
            "(InProcRuntime, the default, keeps it until the process exits)."
        )
    scope = journal_scope(session_id, user_id)
    await store.put_step(
        scope,
        RECORD_KEY,
        {
            "v": _RECORD_VERSION,
            "open": True,
            "epoch": await _epoch(store, scope),
            "prompt": prompt,
            "explicit_session_id": explicit_session_id,
            "idempotency_key": idempotency_key,
            "requests": [r.model_dump() for r in requests],
            "answers": [[asked, answer] for asked, answer in answers],
            # The checkpoint the run was resumed from, when it was: the
            # next resume starts from it again.
            "restore": restore.model_dump(mode="json") if restore is not None else None,
        },
    )


async def load_pause(runtime: Any, *, user_id: str | None, session_id: str) -> dict[str, Any] | None:
    """The session's paused run, or ``None`` (none, or a later run on
    the session finished since)."""
    store = _store(runtime)
    if store is None:
        return None
    scope = journal_scope(session_id, user_id)
    entry = await store.get_step(scope, RECORD_KEY)
    record = entry.value if entry is not None else None
    if not isinstance(record, dict) or record.get("v") != _RECORD_VERSION or not record.get("open"):
        return None
    if record.get("epoch") != await _epoch(store, scope):
        return None
    return record


async def clear_pause(runtime: Any, *, user_id: str | None, session_id: str) -> None:
    store = _store(runtime)
    if store is not None:
        await store.put_step(
            journal_scope(session_id, user_id), RECORD_KEY, {"v": _RECORD_VERSION, "open": False}
        )


def requests_of(record: Mapping[str, Any]) -> list[ApprovalRequest]:
    return [ApprovalRequest.model_validate(r) for r in record.get("requests", [])]


def restore_of(record: Mapping[str, Any]) -> Checkpoint | None:
    saved = record.get("restore")
    return Checkpoint.model_validate(saved) if saved is not None else None


def answers_of(record: Mapping[str, Any]) -> list[tuple[dict[str, Any], Any]]:
    return [(asked, answer) for asked, answer in record.get("answers", [])]


def match_answers(answer: Any, requests: list[ApprovalRequest]) -> dict[str, Any]:
    """Which open request each part of a ``resume`` answer is for (the
    same rules as ``Workflow.resume``)."""
    open_ids = [r.id for r in requests]
    if isinstance(answer, Mapping) and answer and set(answer) <= set(open_ids):
        return dict(answer)
    if len(open_ids) == 1:
        return {open_ids[0]: answer}
    raise AgentPauseError(
        f"the run is waiting for {len(open_ids)} answers; pass them by request "
        f"id, e.g. {{{open_ids[0]!r}: ...}}. Open requests: {open_ids}"
    )
