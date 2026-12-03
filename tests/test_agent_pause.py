"""A plain agent run that waits for a person's approval, and resumes.

``approval_handler=pause_for_approval`` on a plain ``Agent``: a tool
call the permissions want approved stops the run (``result.paused``),
and ``Agent.resume(session_id=..., answer=...)`` continues it, from
this process or another. "Restart" in these tests means building the
agent and its runtime again over the same database file.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

import pytest

from loomflow import (
    Agent,
    AgentPauseError,
    ScriptedModel,
    ScriptedTurn,
    StandardPermissions,
    ToolCall,
    pause_for_approval,
    tool,
)
from loomflow.core.types import Role
from loomflow.runtime import SqliteRuntime

pytestmark = pytest.mark.anyio

PROMPT = "Send ACME their invoice."


class _Planner(ScriptedModel):
    """Plans ``plan[n]`` once ``n`` tool results are in the chat, then
    answers. Calls are logged in ``calls`` (shared across restarts)."""

    def __init__(self, calls: list[str], plan: list[list[ToolCall]]) -> None:
        super().__init__([])
        self._log = calls
        self._plan = plan

    def _next_turn(self, messages: Any, tools: Any, output_schema: Any, effort: Any) -> ScriptedTurn:
        self._log.append("call")
        done = sum(1 for m in messages if m.role == Role.TOOL)
        if done < len(self._plan):
            return ScriptedTurn(tool_calls=self._plan[done])
        results = [m.content for m in messages if m.role == Role.TOOL]
        return ScriptedTurn(text="finished: " + " | ".join(str(r) for r in results))


def _email(to: str = "acme@example.com", call_id: str = "call_email") -> ToolCall:
    return ToolCall(id=call_id, tool="send_email", args={"to": to})


class _World:
    """What the tools did, shared across "restarts"."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.sent: list[str] = []
        self.charged: list[int] = []

    def tools(self) -> list[Any]:
        sent, charged = self.sent, self.charged

        @tool(destructive=True)
        async def send_email(to: str) -> str:
            """Send the invoice email."""
            sent.append(to)
            return f"email sent to {to}"

        @tool(destructive=True)
        async def charge_card(cents: int) -> str:
            """Charge the customer's card."""
            charged.append(cents)
            return f"charged {cents}"

        return [send_email, charge_card]

    def agent(self, runtime: Any, plan: list[list[ToolCall]] | None = None, **kw: Any) -> Agent:
        return Agent(
            "You send invoices.",
            model=_Planner(self.calls, plan if plan is not None else [[_email()]]),
            tools=self.tools(),
            permissions=StandardPermissions(),
            approval_handler=pause_for_approval,
            runtime=runtime,
            auto_extract=False,
            **kw,
        )


def _sqlite(tmp: Path) -> SqliteRuntime:
    return SqliteRuntime(str(tmp / "runs.db"))


async def test_a_paused_run_survives_a_restart_and_the_call_runs_once(tmp_path: Path) -> None:
    world = _World()
    first = await world.agent(_sqlite(tmp_path)).run(PROMPT, session_id="inv-1")

    assert first.paused and first.output == ""
    assert [(r.id, r.tool, r.args) for r in first.requests] == [
        ("call_email", "send_email", {"to": "acme@example.com"})
    ]
    assert world.sent == [] and world.calls == ["call"]

    # Restart: a new agent and runtime over the same file.
    done = await world.agent(_sqlite(tmp_path)).resume(session_id="inv-1", answer="allow")

    assert not done.paused
    assert done.output == "finished: email sent to acme@example.com"
    assert world.sent == ["acme@example.com"]
    # The plan was replayed from the journal, not asked for again.
    assert world.calls == ["call", "call"]


async def test_a_denial_reaches_the_model_and_the_tool_never_runs(tmp_path: Path) -> None:
    world = _World()
    await world.agent(_sqlite(tmp_path)).run(PROMPT, session_id="s")
    done = await world.agent(_sqlite(tmp_path)).resume(
        session_id="s", answer={"action": "deny", "reason": "not today"}
    )
    assert world.sent == []
    assert "not today" in done.output


async def test_an_edit_runs_the_call_with_the_persons_arguments(tmp_path: Path) -> None:
    world = _World()
    await world.agent(_sqlite(tmp_path)).run(PROMPT, session_id="s")
    await world.agent(_sqlite(tmp_path)).resume(
        session_id="s",
        answer={"action": "edit", "edited_args": {"to": "billing@acme.com"}},
    )
    assert world.sent == ["billing@acme.com"]


async def test_resume_without_an_answer_reports_the_pause_and_runs_nothing(
    tmp_path: Path,
) -> None:
    world = _World()
    await world.agent(_sqlite(tmp_path)).run(PROMPT, session_id="s")
    again = await world.agent(_sqlite(tmp_path)).resume(session_id="s")
    assert again.paused and [r.tool for r in again.requests] == ["send_email"]
    assert world.calls == ["call"] and world.sent == []


async def test_an_answer_with_nothing_waiting_is_an_error(tmp_path: Path) -> None:
    world = _World()
    with pytest.raises(AgentPauseError, match="no paused run"):
        await world.agent(_sqlite(tmp_path)).resume(session_id="never", answer="allow")


async def test_a_prompt_on_resume_of_a_paused_run_is_an_error(tmp_path: Path) -> None:
    world = _World()
    await world.agent(_sqlite(tmp_path)).run(PROMPT, session_id="s")
    with pytest.raises(AgentPauseError, match="its own prompt"):
        await world.agent(_sqlite(tmp_path)).resume("something else", session_id="s", answer="allow")


async def test_two_approvals_in_a_row_each_call_runs_once(tmp_path: Path) -> None:
    world = _World()
    plan = [[_email()], [ToolCall(id="call_charge", tool="charge_card", args={"cents": 1200})]]
    first = await world.agent(_sqlite(tmp_path), plan).run(PROMPT, session_id="s")
    assert [r.tool for r in first.requests] == ["send_email"]

    second = await world.agent(_sqlite(tmp_path), plan).resume(session_id="s", answer="allow")
    assert second.paused and [r.tool for r in second.requests] == ["charge_card"]
    assert world.sent == ["acme@example.com"] and world.charged == []

    done = await world.agent(_sqlite(tmp_path), plan).resume(session_id="s", answer=True)
    assert not done.paused
    assert world.sent == ["acme@example.com"] and world.charged == [1200]
    # One call per plan step and one for the answer; nothing re-planned.
    assert world.calls == ["call", "call", "call"]


async def test_several_open_requests_are_answered_by_id(tmp_path: Path) -> None:
    world = _World()
    plan = [[_email(call_id="a"), _email(to="ops@acme.com", call_id="b")]]
    agent = world.agent(_sqlite(tmp_path), plan)
    result = await agent.run(PROMPT, session_id="s")
    # However many asked at once, each answer is matched by id.
    while result.paused:
        if len(result.requests) > 1:
            with pytest.raises(AgentPauseError, match="by request id"):
                await agent.resume(session_id="s", answer="allow")
        result = await world.agent(_sqlite(tmp_path), plan).resume(
            session_id="s", answer={r.id: "allow" for r in result.requests}
        )
    assert sorted(world.sent) == ["acme@example.com", "ops@acme.com"]


async def test_an_idempotency_key_finishes_after_the_approval(tmp_path: Path) -> None:
    world = _World()
    first = await world.agent(_sqlite(tmp_path)).run(PROMPT, idempotency_key="inv-2026-12")
    assert first.paused
    # The key isn't finished while the run waits: a repeat just pauses again.
    repeat = await world.agent(_sqlite(tmp_path)).run(PROMPT, idempotency_key="inv-2026-12")
    assert repeat.paused and repeat.session_id == first.session_id

    done = await world.agent(_sqlite(tmp_path)).resume(session_id=first.session_id, answer="allow")
    assert done.output == "finished: email sent to acme@example.com"

    # Now the key holds the finished result.
    again = await world.agent(_sqlite(tmp_path)).run(PROMPT, idempotency_key="inv-2026-12")
    assert again.replayed and again.output == done.output
    assert world.sent == ["acme@example.com"]


async def test_a_sub_agents_request_pauses_the_outer_run(tmp_path: Path) -> None:
    world = _World()

    def build() -> Agent:
        runtime = _sqlite(tmp_path)
        inner = world.agent(runtime)

        @tool
        async def billing_team(task: str) -> str:
            """Hand a billing task to the billing agent."""
            return (await inner.run(task)).output

        class Coordinator(_Planner):
            # Decides from the chat, as a real model would: a
            # positional script would be thrown off by the replay.
            def _next_turn(self, messages: Any, *rest: Any) -> ScriptedTurn:
                if any(m.role == Role.TOOL for m in messages):
                    return ScriptedTurn(text="all done")
                return ScriptedTurn(
                    tool_calls=[ToolCall(id="hand", tool="billing_team", args={"task": PROMPT})]
                )

        return Agent(
            "You coordinate.",
            model=Coordinator([], []),
            tools=[billing_team],
            runtime=runtime,
            auto_extract=False,
        )

    first = await build().run("Bill ACME.", session_id="outer")
    assert first.paused and [r.tool for r in first.requests] == ["send_email"]
    assert world.sent == []

    done = await build().resume(session_id="outer", answer="allow")
    assert done.output == "all done"
    assert world.sent == ["acme@example.com"]


async def test_a_later_finished_run_on_the_session_replaces_the_pause(tmp_path: Path) -> None:
    world = _World()
    await world.agent(_sqlite(tmp_path)).run(PROMPT, session_id="s")
    # A new request on the session that needs no tool finishes...
    plain = world.agent(_sqlite(tmp_path), plan=[])
    await plain.run("Just say hi.", session_id="s")
    # ...so the old pause is over: its journal is no longer current.
    with pytest.raises(AgentPauseError, match="no paused run"):
        await world.agent(_sqlite(tmp_path)).resume(session_id="s", answer="allow")
    assert world.sent == []


async def test_the_default_runtime_pauses_and_resumes_within_one_process() -> None:
    world = _World()
    agent = world.agent(None)
    first = await agent.run(PROMPT, session_id="s")
    assert first.paused
    done = await agent.resume(session_id="s", answer="allow")
    assert done.output == "finished: email sent to acme@example.com"
    assert world.sent == ["acme@example.com"]
    # No journal to replay: the model planned the call again.
    assert world.calls == ["call", "call", "call"]


def test_run_sync_pauses_too(tmp_path: Path) -> None:
    world = _World()
    result = world.agent(_sqlite(tmp_path)).run_sync(PROMPT, session_id="s")
    assert result.paused and world.sent == []


# ---------------------------------------------------------------------------
# Streaming and HTTP
# ---------------------------------------------------------------------------


async def test_a_stream_ends_with_a_paused_event_and_resume_continues(tmp_path: Path) -> None:
    from loomflow.core.types import EventKind

    world = _World()
    events = [e async for e in world.agent(_sqlite(tmp_path)).stream(PROMPT, session_id="s")]
    assert events[-1].kind == EventKind.PAUSED
    assert events[-1].payload["requests"][0]["tool"] == "send_email"
    assert not any(e.kind == EventKind.ERROR for e in events)

    done = await world.agent(_sqlite(tmp_path)).resume(session_id="s", answer="allow")
    assert done.output == "finished: email sent to acme@example.com"
    assert world.sent == ["acme@example.com"]


async def test_over_http_run_reports_the_pause_and_resume_takes_the_answer(
    tmp_path: Path,
) -> None:
    from loomflow.serve import create_app
    from tests.test_idempotency import _request

    world = _World()
    first = await _request(
        create_app(world.agent(_sqlite(tmp_path))), "/run", {"prompt": PROMPT, "session_id": "web-1"}
    )
    assert first.status == 200
    body = first.json()
    assert body["paused"] is True and body["output"] == ""
    assert body["requests"] == [
        {"id": "call_email", "tool": "send_email", "args": {"to": "acme@example.com"}}
    ]

    # Another server process answers it.
    app = create_app(world.agent(_sqlite(tmp_path)))
    done = await _request(app, "/resume", {"session_id": "web-1", "answer": "allow"})
    assert done.status == 200
    assert done.json()["paused"] is False
    assert done.json()["output"] == "finished: email sent to acme@example.com"
    assert world.sent == ["acme@example.com"]

    # Nothing is waiting any more.
    again = await _request(app, "/resume", {"session_id": "web-1", "answer": "allow"})
    assert again.status == 409 and again.json()["error"] == "not_paused"


# ---------------------------------------------------------------------------
# Live Postgres: two runtimes with their own pools stand in for two machines
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not os.environ.get("JEEVES_TEST_PG_DSN"), reason="JEEVES_TEST_PG_DSN not set")
async def test_postgres_pause_on_one_host_and_approve_on_another_live() -> None:
    from loomflow.runtime import PostgresRuntime

    dsn = os.environ["JEEVES_TEST_PG_DSN"]
    session = f"inv-{uuid.uuid4().hex[:8]}"
    world = _World()
    host_a = await PostgresRuntime.connect(dsn)
    host_b = await PostgresRuntime.connect(dsn)
    try:
        await host_a.init_schema()
        first = await world.agent(host_a).run(PROMPT, session_id=session, user_id="alice")
        assert first.paused and world.sent == []

        # Another user can't see, or answer, alice's paused run.
        with pytest.raises(AgentPauseError):
            await world.agent(host_b).resume(session_id=session, user_id="mallory", answer="allow")

        done = await world.agent(host_b).resume(session_id=session, user_id="alice", answer="allow")
        assert done.output == "finished: email sent to acme@example.com"
        assert world.sent == ["acme@example.com"]
        assert world.calls == ["call", "call"]
    finally:
        await host_a.aclose()
        await host_b.aclose()


@pytest.mark.skipif(not os.environ.get("JEEVES_TEST_PG_DSN"), reason="JEEVES_TEST_PG_DSN not set")
async def test_postgres_workflow_agent_node_replays_after_restart_live(tmp_path: Path) -> None:
    from loomflow import Workflow
    from loomflow.runtime import PostgresRuntime
    from loomflow.workflow import PostgresCheckpointer

    dsn = os.environ["JEEVES_TEST_PG_DSN"]
    session = f"wf-{uuid.uuid4().hex[:8]}"
    world = _World()
    hosts = [await PostgresRuntime.connect(dsn) for _ in range(2)]
    checkpointers = [await PostgresCheckpointer.connect(dsn) for _ in range(2)]
    try:
        await hosts[0].init_schema()
        await checkpointers[0].init_schema()
        first = await Workflow.chain([world.agent(hosts[0])], name="invoices").run(
            PROMPT, session_id=session, checkpointer=checkpointers[0]
        )
        assert first.paused and world.sent == []
        done = await Workflow.chain([world.agent(hosts[1])], name="invoices").resume(
            "allow", session_id=session, checkpointer=checkpointers[1]
        )
        assert done.output == "finished: email sent to acme@example.com"
        assert world.sent == ["acme@example.com"]
        assert world.calls == ["call", "call"]
    finally:
        for runtime in hosts:
            await runtime.aclose()
        for checkpointer in checkpointers:
            await checkpointer.aclose()
