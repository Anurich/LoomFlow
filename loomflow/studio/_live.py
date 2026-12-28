"""Running an agent from the web app, a message at a time.

A :class:`Conversation` is one agent, one user id and one session; a
:class:`Turn` is one run in it. Runs happen on the app's event loop,
under a :class:`~loomflow.core._guard.RunGuard`: destructive tools (or
every tool) wait for the person at the page, and the run stops at its
spending limit, sub-agents included. Each run is recorded like any
other, to the file the page shows.

Conversations live in this process only. A throwaway user's memory is
erased when its conversation ends; a real user's never is.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import secrets
import time
from collections.abc import Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import anyio

from ..core._guard import SPENDING_LIMIT, RunGuard, ToolRequest, guarded
from . import _state
from ._evals import Target, recording_settings
from ._html import fmt_cost

_LOG = logging.getLogger("loomflow.studio")

THROWAWAY = "__studio__:"
"""What the user id of a conversation without a real user starts with."""
SESSION = "studio_"
MAX_RUNNING = 4
"""Runs the page may have going at once."""
MAX_KEPT = 30
"""Conversations kept; the oldest idle one ends to make room."""
ANSWER_WITHIN = 1800.0
"""Seconds a tool waits for an answer before it is refused."""
CLOSE_WITHIN = 10.0
DEFAULT_LIMIT = 1.0

Decision = Literal["approve", "approve_rest", "refuse"]


class Busy(Exception):
    """A run can't start now; the message is for the page."""


@dataclass
class Approval:
    """A tool call that waited for the person at the page."""

    id: str
    request: ToolRequest
    agent: str
    asked_at: float = field(default_factory=time.time)
    state: Literal["waiting", "approved", "refused", "stopped", "expired"] = "waiting"
    reason: str = ""
    # Thread-safe: a tool in a worker thread may run an agent of its own.
    answer: Future[str | None] = field(default_factory=Future, repr=False)


@dataclass
class Step:
    """A tool call of the run, as the page shows it."""

    name: str
    agent: str
    # ``cut``: the run was stopped while it worked.
    status: Literal["running", "ok", "failed", "denied", "cut"]
    args: Any = None
    result: Any = None
    duration_ms: float | None = None
    # Of which it waited for an answer.
    waited_ms: float = 0.0


class AskedMetadata(dict[str, Any]):
    """The empty metadata of a run started from the page. It notes what
    the agent's code looks for in it, to say what the run lacked."""

    def __init__(self) -> None:
        super().__init__()
        self.missing: dict[str, None] = {}

    def _note(self, key: Any) -> None:
        if isinstance(key, str) and not key.startswith(("_", "loomflow")):
            self.missing[key] = None

    def __missing__(self, key: str) -> Any:
        self._note(key)
        raise KeyError(key)

    def get(self, key: Any, default: Any = None) -> Any:
        if key not in self.keys():
            self._note(key)
        return super().get(key, default)


@dataclass
class Turn:
    """One message and the run that answers it."""

    number: int
    message: str
    guard: RunGuard
    status: Literal["running", "ok", "stopped", "failed", "cut"] = "running"
    output: str = ""
    problem: str | None = None
    hint: str | None = None
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    trace_id: str | None = None
    approvals: list[Approval] = field(default_factory=list)
    stopping: bool = False
    stop_reason: str = "You stopped it."
    # The tools that were working when it was stopped.
    cut_off: list[str] = field(default_factory=list)
    metadata: AskedMetadata = field(default_factory=AskedMetadata, repr=False)
    task: asyncio.Task[None] | None = field(default=None, repr=False)
    _partial: list[str] = field(default_factory=list, repr=False)
    _fresh: bool = field(default=True, repr=False)
    _trace: Any = field(default=None, repr=False)
    _steps: list[Step] | None = field(default=None, repr=False)

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    @property
    def waiting(self) -> list[Approval]:
        return [a for a in self.approvals if a.state == "waiting"]

    @property
    def cost_usd(self) -> float:
        return self.guard.spent_usd

    @property
    def partial(self) -> str:
        """The reply so far, while the model writes it."""
        return "".join(self._partial)

    @property
    def steps(self) -> list[Step]:
        return self._steps if self._steps is not None else _steps_of(self._trace)

    async def saw(self, event: Any, session_id: str) -> None:
        """An event of the run (``Agent.run(emit=)``)."""
        self.note_trace()
        if str(getattr(event.kind, "value", event.kind)) != "model_chunk" or event.session_id != session_id:
            return
        chunk = event.payload.get("chunk") or {}
        if chunk.get("kind") == "text" and chunk.get("text"):
            if self._fresh:
                self._partial, self._fresh = [], False
            self._partial.append(chunk["text"])
        elif chunk.get("kind") == "finish":
            self._fresh = True

    def note_trace(self) -> None:
        if self._trace is None and (trace := _state.trace_var.get()) is not None:
            self._trace, self.trace_id = trace, trace.trace_id

    def close(self) -> None:
        """The run is over: keep what the page shows, not the trace."""
        self.ended_at = time.time()
        self._steps, self._trace = _steps_of(self._trace), None


def _steps_of(trace: Any) -> list[Step]:
    if trace is None:
        return []
    spans = dict(trace.spans)  # the run goes on in another thread
    steps = []
    for span in spans.values():
        if span.kind != "tool":
            continue
        content = dict(span.content)
        failed = content.get("error") or span.error
        denied = bool(content.get("denied") or span.attributes.get("denied"))
        cut = span.status == "interrupted"
        steps.append(Step(
            name=span.name, agent=_agent_over(spans, span.span_id), args=content.get("args"),
            status="running" if span.ended_at is None else "denied" if denied else "cut" if cut else "failed" if failed else "ok",
            result=content.get("reason") if denied else None if cut else failed or content.get("result"), duration_ms=span.duration_ms,
            waited_ms=float(span.attributes.get("loom.approval.waited_ms") or 0.0),
        ))
    return steps


def _agent_over(spans: Mapping[str, Any], span_id: str | None) -> str:
    """The name of the agent whose step ``span_id`` is."""
    seen = 0
    while span_id is not None and span_id in spans and seen < 100:
        span, seen = spans[span_id], seen + 1
        if span.kind == "agent":
            return str(span.name)
        span_id = span.parent_id
    return ""


@dataclass
class Conversation:
    """Messages to one agent, from the page."""

    id: str
    target: Target
    agent: Any
    project: str
    user_id: str
    throwaway: bool
    ask_all: bool
    limit: float | None
    # A run made to repeat this recorded one: a single turn.
    rerun_of: str | None = None
    # What was changed for it: "instructions", "model", or both.
    changed: tuple[str, ...] = ()
    turns: list[Turn] = field(default_factory=list)
    ended: bool = False
    # What its page says about the agent's tools: listed once, since an
    # MCP server may have to be asked.
    tools: str | None = None

    @property
    def session_id(self) -> str:
        return SESSION + self.id

    @property
    def last(self) -> Turn | None:
        return self.turns[-1] if self.turns else None

    @property
    def running(self) -> bool:
        return any(t.running for t in self.turns)


class Live:
    """The conversations of one web app. Everything that changes them
    runs on the app's event loop."""

    def __init__(self, db_path: Path, targets: Mapping[str, Target]) -> None:
        self.db_path = db_path
        self.targets = targets
        self.conversations: dict[str, Conversation] = {}
        self._ending: set[asyncio.Task[None]] = set()
        self._closed = False

    def open(
        self,
        target: Target,
        *,
        project: str,
        user_id: str | None = None,
        ask_all: bool = False,
        limit: float | None = DEFAULT_LIMIT,
        agent: Any = None,
        rerun_of: str | None = None,
        changed: tuple[str, ...] = (),
    ) -> Conversation:
        """A new conversation, with a user of its own unless ``user_id``
        names a real one."""
        self._check_room()
        kept = list(self.conversations.values())
        for old in [c for c in kept if not c.running][:max(len(kept) - MAX_KEPT + 1, 0)]:
            self.end(old)
        new_id = secrets.token_hex(8)
        conversation = Conversation(
            id=new_id, target=target, agent=agent if agent is not None else target.agent, project=project,
            user_id=user_id or THROWAWAY + new_id, throwaway=not user_id, ask_all=ask_all, limit=limit,
            rerun_of=rerun_of, changed=changed,
        )
        self.conversations[new_id] = conversation
        return conversation

    def _check_room(self) -> None:
        if self._closed:
            raise Busy("Studio is stopping.")
        if sum(1 for c in self.conversations.values() if c.running) >= MAX_RUNNING:
            raise Busy(f"{MAX_RUNNING} runs are going already. Stop one, or wait for one to finish.")

    def say(self, conversation: Conversation, message: str) -> Turn:
        """Start the run that answers ``message``; returns at once."""
        if conversation.ended:
            raise Busy("This conversation has ended. Start a new one.")
        if conversation.running:
            raise Busy("The agent is still working on the last message. Wait for it, or stop it.")
        self._check_room()
        turn = Turn(number=len(conversation.turns) + 1, message=message, guard=RunGuard(
            ask_every_tool=conversation.ask_all, max_cost_usd=conversation.limit))
        turn.guard.approve = lambda request: self._ask(turn, request)
        conversation.turns.append(turn)
        turn.task = asyncio.get_running_loop().create_task(
            self._run(conversation, turn), name=f"loomflow-studio-try-{conversation.id}")
        turn.task.add_done_callback(lambda task: self._never_started(turn))
        return turn

    @staticmethod
    def _never_started(turn: Turn) -> None:
        """A task cancelled before its first step never runs its body."""
        if turn.status == "running":
            turn.status, turn.problem = "stopped", turn.stop_reason
            turn.close()

    async def _ask(self, turn: Turn, request: ToolRequest) -> str | None:
        turn.note_trace()
        trace = _state.trace_var.get()
        agent = _agent_over(dict(trace.spans), _state.parent_var.get()) if trace is not None else ""
        if turn.stopping:
            return "the run was stopped"
        approval = Approval(id=secrets.token_hex(6), request=request, agent=agent)
        turn.approvals.append(approval)
        try:
            return await asyncio.wait_for(asyncio.wrap_future(approval.answer), ANSWER_WITHIN)
        except TimeoutError:
            approval.state = "expired"
            return "nobody answered in time"
        finally:
            if approval.state == "waiting":
                approval.state = "stopped"

    def answer(self, turn: Turn, approval_id: str, decision: Decision, reason: str = "") -> Approval | None:
        """Settle a waiting call. Returns the approval as it now is
        (its ``state`` tells whether this answer counted), or ``None``
        when the run has no such call."""
        approval = next((a for a in turn.approvals if a.id == approval_id), None)
        if approval is None or approval.state != "waiting":
            return approval
        if decision == "refuse":
            approval.state, approval.reason = "refused", reason
            said = f"the developer refused it: {reason}" if reason else "the developer refused it"
        else:
            approval.state, said = "approved", None
            if decision == "approve_rest":
                turn.guard.ask_every_tool = False
        approval.answer.set_result(said)
        return approval

    def stop(self, turn: Turn, reason: str | None = None) -> bool:
        if not turn.running or turn.task is None or turn.ended_at is not None:
            return False  # over: only its recording is still being saved
        if not turn.stopping:
            turn.stopping, turn.stop_reason = True, reason or turn.stop_reason
            held = [a.request.call.tool for a in turn.waiting]
            turn.cut_off = list(dict.fromkeys(
                s.name for s in turn.steps if s.status == "running" and s.name not in held))
            for approval in turn.waiting:
                approval.state = "stopped"
                approval.answer.set_result("the run was stopped")
            # An agent that a tool runs in another thread isn't cancelled
            # with the task: it finds nothing left to spend.
            turn.guard.max_cost_usd = 0.0
            turn.task.cancel()
        return True

    async def _run(self, conversation: Conversation, turn: Turn) -> None:
        settings = recording_settings(self.db_path, conversation.project)
        recorder = _state.recorder_for(settings)
        about = {"studio.started_from": "run again" if conversation.rerun_of else "try it"}
        if conversation.rerun_of:
            about["studio.rerun_of"] = conversation.rerun_of
        if conversation.changed:
            about["studio.changed"] = ", ".join(conversation.changed)
        # Only this task's context.
        _state.scope_var.set(_state.Scope(enabled=True, project=conversation.project, metadata=about, settings=settings))
        status: Any = "failed"
        try:
            with guarded(turn.guard):
                result = await conversation.agent.run(
                    turn.message, user_id=conversation.user_id, session_id=conversation.session_id,
                    metadata=turn.metadata, emit=lambda event: turn.saw(event, conversation.session_id),
                )
            turn.output = result.output if isinstance(result.output, str) else str(result.output)
            status, turn.problem, turn.hint = _ended(result, conversation.limit)
        except asyncio.CancelledError:
            status, turn.problem = "stopped", turn.stop_reason
            if turn.cut_off:
                turn.hint = (f"{', '.join(turn.cut_off)} {'was' if len(turn.cut_off) == 1 else 'were'} running when "
                             "you stopped. A tool that isn't async can't be interrupted, so it may still finish what "
                             "it was doing.")
        except Exception as exc:  # noqa: BLE001 — shown on the page
            _LOG.info("A run started from Studio failed", exc_info=True)
            turn.problem, turn.hint = explain(exc)
        turn.close()
        with contextlib.suppress(Exception):
            # Over once it's on disk, so its links work.
            await anyio.to_thread.run_sync(recorder.flush)
        turn.status = status
        if conversation.rerun_of:
            await self._forget(conversation)

    async def _forget(self, conversation: Conversation) -> None:
        """Erase what a throwaway user left in memory. A real user's
        memory is never touched."""
        if not conversation.throwaway or not conversation.user_id.startswith(THROWAWAY):
            return
        from ..eval.harness import forget_user

        inside = {k: m for t in conversation.turns for k, m in t.guard.memories.items()}
        if not await forget_user(conversation.agent, conversation.user_id, also=inside.values()):
            _LOG.warning("couldn't erase what the agent remembers of Studio's throwaway user %s", conversation.user_id)

    def end(self, conversation: Conversation) -> None:
        """The conversation is over: stop it and erase its throwaway user."""
        if conversation.ended:
            return
        conversation.ended = True
        self.conversations.pop(conversation.id, None)
        task = asyncio.get_running_loop().create_task(self._finish(conversation, None))
        self._ending.add(task)
        task.add_done_callback(self._ending.discard)

    async def _finish(self, conversation: Conversation, reason: str | None) -> None:
        for turn in conversation.turns:
            if turn.task is not None and turn.running:
                self.stop(turn, reason)
                await asyncio.wait([turn.task])
        await self._forget(conversation)

    async def aclose(self) -> None:
        """The server is stopping: stop every run, and tidy up."""
        self._closed = True
        ending = [asyncio.create_task(self._finish(c, "Studio was stopped.")) for c in self.conversations.values()]
        for conversation in self.conversations.values():
            conversation.ended = True
        self.conversations.clear()
        if tasks := [*ending, *self._ending]:
            # A tool that can't be interrupted mustn't keep Studio from stopping.
            await asyncio.wait(tasks, timeout=CLOSE_WITHIN)


# ---------------------------------------------------------------------------
# What went wrong, in words
# ---------------------------------------------------------------------------


def _ended(result: Any, limit: float | None) -> tuple[str, str | None, str | None]:
    """``(status, problem, hint)`` of a run that returned."""
    if getattr(result, "paused", False):
        asks = ", ".join(dict.fromkeys(str(getattr(r, "tool", None) or "a question") for r in result.requests))
        return "cut", f"The agent paused to wait for a person ({asks}).", (
            "Studio can't answer this kind of pause. Continue the run from your own code with "
            "Agent.resume(answer=...), or start a new conversation.")
    if not result.interrupted:
        return "ok", None, None
    reason = result.interruption_reason or "unknown reason"
    if reason == f"budget:{SPENDING_LIMIT}":
        return "cut", f"Stopped at its spending limit of {fmt_cost(limit)} for a message.", (
            "Start a new conversation to choose another limit.")
    if reason in ("max_turns", "max_turns_exceeded"):
        return "cut", "The agent used up its turns before it finished.", (
            "That is Agent(max_turns=...). The run's page shows what it kept doing.")
    return "cut", f"The run ended early: {reason}.", None


def explain(exc: BaseException) -> tuple[str, str | None]:
    """What went wrong, and what to do about it if that's known."""
    from ..core import errors

    message = f"{type(exc).__name__}: {exc}"
    keys = "Studio takes API keys from the terminal it was started in. Set the key there, then start Studio again."
    if isinstance(exc, errors.AuthenticationError):
        return f"The model provider refused the API key. {message}", keys
    if isinstance(exc, errors.ConfigError):
        return message, keys if "API_KEY" in str(exc) or "API key" in str(exc) else None
    if isinstance(exc, errors.RateLimitError):
        return f"The model provider is limiting how fast you may ask. {message}", "Wait a little, then send it again."
    if isinstance(exc, errors.TransientModelError):
        return f"The model provider couldn't be reached, or had a problem. {message}", "It may work if you send it again."
    if isinstance(exc, errors.RunTimeout):
        return message, "That is Agent(timeout=...). Time you take to answer about a tool doesn't count."
    if isinstance(exc, ImportError):
        return message, "Install the missing package where Studio runs, then start Studio again."
    return message, None


def changes_between(recorded: Mapping[str, Any] | None, now: Mapping[str, Any]) -> str | None:
    """How the loaded agent differs from the recorded definition, or
    ``None`` when it is the same."""
    from ._store import describe_changes

    if recorded is None or recorded == now:
        return None
    return describe_changes(recorded, now)
