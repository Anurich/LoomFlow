"""Agent nodes on a durable runtime, across a paused workflow's restart.

A workflow that pauses for a tool approval (``pause_for_approval``)
reruns the agent node from its top on resume. With a durable agent
runtime the node's journal should replay what it already did, so the
model isn't asked to plan the same step again: that costs a call, and
a real model can plan a slightly different call the second time, which
``strict`` pausing then asks the person about all over again.

Each test "restarts" by building every object again (runtime,
checkpointer, agent, workflow) over the same files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from loomflow import (
    Agent,
    ScriptedModel,
    ScriptedTurn,
    StandardPermissions,
    ToolCall,
    Workflow,
    tool,
)
from loomflow.core.types import Role
from loomflow.runtime import SqliteRuntime
from loomflow.workflow import END, SqliteCheckpointer, pause_for_approval

pytestmark = pytest.mark.anyio

PROMPT = "Send ACME their invoice."


class _Planner(ScriptedModel):
    """Asks for ``tool`` until a tool result is in the chat, then
    answers. Every call is logged in ``calls``, shared across
    "restarts"."""

    def __init__(self, calls: list[str], tool_name: str, label: str) -> None:
        super().__init__([])
        self._log = calls
        self._tool = tool_name
        self._label = label

    def _next_turn(self, messages: Any, tools: Any, output_schema: Any, effort: Any) -> ScriptedTurn:
        self._log.append(self._label)
        if any(m.role == Role.TOOL for m in messages):
            return ScriptedTurn(text=f"{self._label}: done")
        return ScriptedTurn(
            tool_calls=[ToolCall(tool=self._tool, args={"to": "acme@example.com"})]
        )


def _email_tool(sent: list[str]) -> Any:
    @tool(destructive=True)
    async def send_email(to: str) -> str:
        """Send the invoice email."""
        sent.append(to)
        return f"email sent to {to}"

    return send_email


def _approving_agent(tmp: Path, calls: list[str], sent: list[str], label: str = "agent") -> Agent:
    return Agent(
        "You send invoices.",
        model=_Planner(calls, "send_email", label),
        tools=[_email_tool(sent)],
        permissions=StandardPermissions(),
        approval_handler=pause_for_approval,
        runtime=SqliteRuntime(str(tmp / "runs.db")),
        auto_extract=False,
    )


async def test_a_paused_agent_node_replays_its_journal_after_a_restart(tmp_path: Path) -> None:
    calls: list[str] = []
    sent: list[str] = []

    wf = Workflow.chain([_approving_agent(tmp_path, calls, sent)], name="invoices")
    first = await wf.run(PROMPT, session_id="inv-1", checkpointer=SqliteCheckpointer(tmp_path / "wf.db"))
    assert first.paused and sent == [] and calls == ["agent"]

    # "Restart": nothing survives but the two database files.
    wf = Workflow.chain([_approving_agent(tmp_path, calls, sent)], name="invoices")
    done = await wf.resume("allow", session_id="inv-1", checkpointer=SqliteCheckpointer(tmp_path / "wf.db"))

    assert done.output == "agent: done"
    assert sent == ["acme@example.com"]
    # One call planned the email (before the pause, replayed after it),
    # one wrote the answer. Planning again would make it three.
    assert calls == ["agent", "agent"]


async def test_the_second_agent_does_not_replay_the_first_agents_journal(tmp_path: Path) -> None:
    # Two agents on one durable runtime and session: the first finishes,
    # the second pauses. On resume only the second runs again, and it
    # must find its own journal, not the first agent's.
    calls: list[str] = []
    first_sent: list[str] = []
    second_sent: list[str] = []

    def build() -> Workflow:
        runtime_path = str(tmp_path / "runs.db")
        first_agent = Agent(
            "You draft invoices.",
            model=_Planner(calls, "send_email", "first"),
            tools=[_email_tool(first_sent)],
            runtime=SqliteRuntime(runtime_path),
            auto_extract=False,
        )
        second_agent = Agent(
            "You send invoices.",
            model=_Planner(calls, "send_email", "second"),
            tools=[_email_tool(second_sent)],
            permissions=StandardPermissions(),
            approval_handler=pause_for_approval,
            runtime=SqliteRuntime(runtime_path),
            auto_extract=False,
        )
        return Workflow.chain([first_agent, second_agent], name="two")

    store = tmp_path / "wf.db"
    first = await build().run(PROMPT, session_id="s", checkpointer=SqliteCheckpointer(store))
    assert first.paused
    assert calls == ["first", "first", "second"] and first_sent == ["acme@example.com"]

    done = await build().resume("allow", session_id="s", checkpointer=SqliteCheckpointer(store))
    assert done.output == "second: done"
    assert first_sent == ["acme@example.com"]  # the finished node didn't run again
    assert second_sent == ["acme@example.com"]
    assert calls == ["first", "first", "second", "second"]


async def test_a_loop_that_visits_an_agent_twice_runs_its_tool_twice(tmp_path: Path) -> None:
    # The same input on two visits of a loop is two pieces of work, not
    # one to replay: a weekly email goes out every week.
    calls: list[str] = []
    sent: list[str] = []
    agent = Agent(
        "You send invoices.",
        model=_Planner(calls, "send_email", "agent"),
        tools=[_email_tool(sent)],
        runtime=SqliteRuntime(str(tmp_path / "runs.db")),
        auto_extract=False,
    )
    visits = {"n": 0}

    def again(_: Any) -> str:
        return PROMPT

    def router(_: Any) -> str:
        visits["n"] += 1
        return "loop" if visits["n"] < 2 else "stop"

    wf = Workflow("weekly")
    wf.add_node("send", agent)
    wf.add_node("again", again)
    wf.add_edge("send", "again")
    wf.add_router("again", router, {"loop": "send", "stop": END})
    wf.set_start("send")

    await wf.run(PROMPT, session_id="weekly", checkpointer=SqliteCheckpointer(tmp_path / "wf.db"))
    assert sent == ["acme@example.com", "acme@example.com"]
    assert calls == ["agent"] * 4


class _FailsAfterTheTool(_Planner):
    """Plans the email; the call after it fails the first time (the
    model API went down), as if the process died mid-node."""

    def __init__(self, calls: list[str], failures: list[int]) -> None:
        super().__init__(calls, "send_email", "agent")
        self._failures = failures

    def _next_turn(self, messages: Any, tools: Any, output_schema: Any, effort: Any) -> ScriptedTurn:
        if any(m.role == Role.TOOL for m in messages) and not self._failures:
            self._failures.append(1)
            self._log.append("agent (failed)")
            raise RuntimeError("model API down")
        return super()._next_turn(messages, tools, output_schema, effort)


async def test_a_failed_agent_node_resumed_does_not_repeat_its_finished_tools(
    tmp_path: Path,
) -> None:
    calls: list[str] = []
    sent: list[str] = []
    failures: list[int] = []

    def build() -> Workflow:
        agent = Agent(
            "You send invoices.",
            model=_FailsAfterTheTool(calls, failures),
            tools=[_email_tool(sent)],
            runtime=SqliteRuntime(str(tmp_path / "runs.db")),
            auto_extract=False,
        )
        return Workflow.chain([agent], name="invoices")

    store = tmp_path / "wf.db"
    with pytest.raises(RuntimeError, match="model API down"):
        await build().run(PROMPT, session_id="inv-2", checkpointer=SqliteCheckpointer(store))
    assert sent == ["acme@example.com"]

    done = await build().resume(session_id="inv-2", checkpointer=SqliteCheckpointer(store))
    assert done.output == "agent: done"
    assert sent == ["acme@example.com"]  # not sent a second time
    assert calls == ["agent", "agent (failed)", "agent"]
