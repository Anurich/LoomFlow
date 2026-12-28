"""A guard over one whole run: private, used by Studio.

``permissions=``, ``approval_handler=`` and ``budget=`` belong to one
Agent, so a coordinator's never reach the agents it delegates to. A
:class:`RunGuard` does: it lives in a context variable, which every
sub-agent, parallel tool call, workflow step and worker thread started
inside the run inherits. Two places read it:

* the gated tool executor (``architecture.helpers.run_single_tool``)
  asks :meth:`RunGuard.review` before it runs a tool, after hooks and
  permissions, so what those deny stays denied. ``Agent._loop`` also
  puts :class:`GuardedToolHost` under it, for an architecture that calls
  the tool host itself;
* the step gate and the usage accounting (``budget_gate``,
  ``consume_usage``) stop the run at :attr:`RunGuard.max_cost_usd`.

It can't see inside a tool: code a tool runs itself (a shell command,
an HTTP call) is that one tool call. Another process, and a thread that
Python starts without copying the context (``ThreadPoolExecutor``,
``run_in_executor``, ``threading.Thread``), take no context variable with
them, so an agent run there has no guard: nobody is asked about its
tools, and its spending isn't counted. ``loom studio``, whose process
does nothing else, refuses such a run's destructive tools
(:func:`refuse_unguarded_runs`).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal

import anyio

from ._tool_lookup import UNSURE, Found, find_tool
from .types import BudgetStatus, ToolCall, ToolResult, Usage

_LOG = logging.getLogger("loomflow.guard")

Why = Literal["destructive", "policy", "every"]

SPENDING_LIMIT = "spending_limit"
"""The reason a run stopped by the guard's cap is interrupted with
(``RunResult.interruption_reason`` is ``budget:spending_limit``)."""


@dataclass(frozen=True)
class ToolRequest:
    """A tool call waiting for a person."""

    call: ToolCall
    why: Why
    # What the agent's own policy said, when it is the one that asked.
    policy_reason: str | None = None


@dataclass
class _Clock:
    """A time limit that stands still while a person is asked."""

    scope: anyio.CancelScope
    loop: Any
    waiting: int = 0
    left: float = 0.0


_clocks_var: ContextVar[tuple[_Clock, ...]] = ContextVar("loomflow_guard_clocks", default=())
_cleared_var: ContextVar[tuple[str, str] | None] = ContextVar("loomflow_guard_cleared", default=None)


@dataclass
class RunGuard:
    """What one run may do and spend, sub-agents included.

    ``approve`` is asked before a destructive tool runs, before a call
    the agent's policy wants approved when nobody else can answer, and
    with ``ask_every_tool`` before every call. It returns ``None`` to
    let the call run or the reason it may not; raising refuses it.
    Several calls may wait at once.

    ``max_cost_usd`` is checked before each step: the model call that
    crosses it finishes, the next one doesn't start.
    """

    approve: Callable[[ToolRequest], Awaitable[str | None]] | None = None
    ask_every_tool: bool = False
    max_cost_usd: float | None = None
    # Whether ``approve`` also answers an agent's policy that wants a call
    # approved. Off: as without a guard.
    answers_policies: bool = True
    spent_usd: float = 0.0
    # The memories of the agents that ran under it, by id: one inside a
    # tool is found nowhere else.
    memories: dict[int, Any] = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ---- money ---------------------------------------------------------

    def charge(self, usage: Usage) -> None:
        # A lock: a tool in a worker thread may run an agent of its own.
        with self._lock:
            self.spent_usd += usage.cost_usd

    @property
    def spent_out(self) -> bool:
        return self.max_cost_usd is not None and self.spent_usd >= self.max_cost_usd

    # ---- tools ---------------------------------------------------------

    def answers_for(self, handler: Any) -> bool:
        """Whether the person behind this guard answers a policy's "ask":
        when the agent has no approval handler, or one that would pause
        the run to wait for a person. Any other handler decides first."""
        return self.approve is not None and self.answers_policies and (
            handler is None or bool(getattr(handler, "_loomflow_pauses_run", False))
        )

    def asks_about(self, call: ToolCall, *, policy_asked: bool = False) -> Why | None:
        """Why a person is asked before ``call`` runs, or ``None``."""
        if self.approve is None:
            return None
        return ("policy" if policy_asked else "destructive" if call.destructive
                else "every" if self.ask_every_tool else None)

    async def review(
        self, call: ToolCall, *, policy_asked: bool = False, policy_reason: str | None = None
    ) -> tuple[bool, str | None]:
        """``(asked, refusal)`` for a call everything else allowed."""
        why = self.asks_about(call, policy_asked=policy_asked)
        if why is None or self.approve is None:
            return False, None
        with _clocks_stopped():
            try:
                return True, await self.approve(ToolRequest(call, why, policy_reason))
            except Exception as exc:  # noqa: BLE001 — an approver that broke hasn't approved
                _LOG.warning("couldn't ask about tool %s; refusing it: %s", call.tool, exc)
                return True, "the approval couldn't be asked for"


run_guard_var: ContextVar[RunGuard | None] = ContextVar("loomflow_run_guard", default=None)


@contextlib.contextmanager
def guarded(guard: RunGuard) -> Iterator[RunGuard]:
    """Runs started inside the block are under ``guard``."""
    token = run_guard_var.set(guard)
    _active[id(guard)] = guard
    try:
        yield guard
    finally:
        _active.pop(id(guard), None)
        run_guard_var.reset(token)


# The guards of the runs going on in this process.
_active: dict[int, RunGuard] = {}


class _Unguarded(RunGuard):
    """The guard of a run that has none, where every run should."""

    def asks_about(self, call: ToolCall, *, policy_asked: bool = False) -> Why | None:
        if call.destructive:
            return "destructive"
        # It may belong to a run whose every call a person wants to see.
        return "every" if any(g.ask_every_tool for g in list(_active.values())) else None


async def _refuse(request: ToolRequest) -> str | None:
    _LOG.warning(
        "refused %s: an agent called it in a thread that Studio can't follow. A tool that runs an agent has to await"
        " it, or start the thread with anyio.to_thread.run_sync or asyncio.to_thread.", request.call.tool)
    return "it runs in a thread that Studio can't follow, so nobody could be asked"


_unguarded: RunGuard | None = None


def refuse_unguarded_runs(on: bool = True) -> None:
    """For a process that only runs agents under a guard: refuse what a
    run without one would have to ask about."""
    global _unguarded
    _unguarded = _Unguarded(approve=_refuse, answers_policies=False) if on else None


def current_guard() -> RunGuard | None:
    """The guard that reviews the tool calls of the run going on here."""
    return run_guard_var.get() or _unguarded


def charge_guard(usage: Usage | None) -> None:
    """Count what a model call used. ``None``: it didn't say."""
    guard = run_guard_var.get()
    if guard is not None and usage is not None:
        guard.charge(usage)


def guard_status() -> BudgetStatus | None:
    """A blocked status once the run's guard is spent out, else ``None``."""
    guard = run_guard_var.get()
    return BudgetStatus.blocked_(SPENDING_LIMIT) if guard is not None and guard.spent_out else None


# ---------------------------------------------------------------------------
# Time limits, while a person is asked
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def stops_while_asking(scope: anyio.CancelScope) -> Iterator[None]:
    """``scope``'s deadline doesn't run down while the guard waits for an
    answer: an agent's ``timeout=`` or a delegation's limit is for the
    agent's work, not for how fast a person reads."""
    if run_guard_var.get() is None:
        yield
        return
    clock = _Clock(scope, _loop())
    token = _clocks_var.set((*_clocks_var.get(), clock))
    try:
        yield
    finally:
        _clocks_var.reset(token)


@contextlib.contextmanager
def _clocks_stopped() -> Iterator[None]:
    # A scope belongs to its event loop; one in another thread's loop
    # (a sync tool that runs an agent) is left alone.
    loop = _loop()
    clocks = [c for c in _clocks_var.get() if c.loop is loop and loop is not None]
    for clock in clocks:
        if clock.waiting == 0:
            clock.left = clock.scope.deadline - anyio.current_time()
            clock.scope.deadline = float("inf")
        clock.waiting += 1
    try:
        yield
    finally:
        for clock in clocks:
            clock.waiting -= 1
            if clock.waiting == 0:
                clock.scope.deadline = anyio.current_time() + clock.left


def _loop() -> Any:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:  # not asyncio (trio)
        return None


# ---------------------------------------------------------------------------
# Under the gated executor
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def cleared(call: ToolCall) -> Iterator[None]:
    """Around the host call of a tool call that was reviewed."""
    token = _cleared_var.set((call.tool, call.id))
    try:
        yield
    finally:
        _cleared_var.reset(token)


class GuardedToolHost:
    """A run's tool host under a guard: a call that didn't come through
    the gated executor (an architecture of the user's own that calls
    ``deps.tools.call``) is reviewed here."""

    def __init__(self, base: Any, guard: RunGuard) -> None:
        self._base = base
        self._guard = guard

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    async def list_tools(self, *, query: str | None = None) -> list[Any]:
        found: list[Any] = await self._base.list_tools(query=query)
        return found

    async def call(self, tool: str, args: Mapping[str, Any], *, call_id: str = "") -> ToolResult:
        if _cleared_var.get() != (tool, call_id):
            # Not known to be harmless until the host says so.
            found: Found = UNSURE
            with contextlib.suppress(Exception):
                found = await find_tool(self._base, tool)
            destructive = found is UNSURE or (found is not None and found.destructive)
            call = ToolCall(id=call_id or "direct", tool=tool, args=dict(args), destructive=destructive)
            _, refusal = await self._guard.review(call)
            if refusal is not None:
                return ToolResult.denied_(call_id, refusal)
        result: ToolResult = await self._base.call(tool, args, call_id=call_id)
        return result

    async def _find_tool(self, name: str) -> Found:
        return await find_tool(self._base, name)

    async def watch(self) -> AsyncIterator[Any]:
        async for event in self._base.watch():
            yield event
