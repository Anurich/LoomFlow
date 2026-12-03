"""Follow-up tools for agents, the server lifespan, and the live loop."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import anyio
import pytest

from loomflow import Agent, RunContext, ScriptedModel, ScriptedTurn, ToolCall, set_run_context
from loomflow.core.types import Role
from loomflow.runtime import SqliteRuntime
from loomflow.schedule import ScheduledRun, Scheduler

pytestmark = pytest.mark.anyio

T0 = datetime(2026, 12, 7, 8, 0, tzinfo=UTC)


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now


class _Assistant(ScriptedModel):
    """Calls schedule_task on the first prompt; answers everything else."""

    def __init__(self, log: list[tuple[str, int]], schedule_args: dict[str, Any] | None) -> None:
        super().__init__([])
        self._log = log
        self._args = schedule_args

    def _next_turn(self, messages: Any, *rest: Any) -> ScriptedTurn:
        users = [m for m in messages if m.role == Role.USER]
        prompt = str(users[-1].content)
        self._log.append((prompt, len(users)))
        tool_results = [m for m in messages if m.role == Role.TOOL]
        if self._args is not None and prompt.startswith("Remind me") and not tool_results:
            return ScriptedTurn(tool_calls=[ToolCall(id="s", tool="schedule_task", args=self._args)])
        if tool_results and prompt.startswith("Remind me"):
            return ScriptedTurn(text=f"OK: {tool_results[-1].content}")
        return ScriptedTurn(text=f"did: {prompt}")


def _setup(
    tmp: Path, clock: Clock, log: list[tuple[str, int]], args: dict[str, Any] | None = None, **limits: Any
) -> tuple[Scheduler, Agent]:
    runtime = SqliteRuntime(str(tmp / "app.db"))
    assistant = Agent("You help.", model=_Assistant(log, args), runtime=runtime, auto_extract=False)
    scheduler = Scheduler({"assistant": assistant}, clock=clock)
    for t in scheduler.tools(agent="assistant", **limits):
        assistant.add_tool(t)
    return scheduler, assistant


def _tool(scheduler: Scheduler, name: str, **limits: Any) -> Any:
    return {t.name: t for t in scheduler.tools(agent="assistant", **limits)}[name]


async def test_an_agent_schedules_a_follow_up_in_the_same_conversation(tmp_path: Path) -> None:
    clock, log = Clock(), []
    scheduler, assistant = _setup(
        tmp_path, clock, log, {"task": "Ask Alice whether ACME paid.", "in_minutes": 120}
    )
    reply = await assistant.run("Remind me to chase ACME in two hours.", user_id="alice", session_id="chat-1")
    assert reply.output.startswith("OK: Scheduled job_")

    [job] = await scheduler.list(user_id="alice")
    assert (job.user_id, job.session_id, job.created_by) == ("alice", "chat-1", "agent")
    assert job.next_run_at == T0 + timedelta(minutes=120)
    assert job.label == "Ask Alice whether ACME paid."

    clock.now += timedelta(minutes=121)
    [run] = await scheduler.run_due()
    assert run.status == "finished" and run.result is not None
    assert run.result.session_id == "chat-1"
    prompt, user_turns = log[-1]
    assert prompt.endswith("Ask Alice whether ACME paid.")
    assert user_turns == 2  # it saw the earlier conversation
    assert await scheduler.run_due() == []  # once


async def test_tasks_are_scoped_to_the_user(tmp_path: Path) -> None:
    clock = Clock()
    scheduler, _ = _setup(tmp_path, clock, [])
    schedule = _tool(scheduler, "schedule_task")
    listing = _tool(scheduler, "list_scheduled_tasks")
    cancel = _tool(scheduler, "cancel_scheduled_task")
    await scheduler.add("assistant", "Weekly digest", id="digest", cron="0 9 * * mon", user_id="alice")

    async with set_run_context(RunContext(user_id="alice", session_id="a1")):
        made = await schedule(task="Check the invoice", in_minutes=30)
        job_id = made.split()[1].rstrip(":")
        mine = await listing()
        assert job_id in mine and "Check the invoice" in mine
        assert "digest" in mine and "set by the app (you can't cancel it)" in mine
        assert "can't cancel" in await cancel(task_id="digest")

    async with set_run_context(RunContext(user_id="bob", session_id="b1")):
        assert await listing() == "No scheduled tasks."
        assert await cancel(task_id=job_id) == f"No scheduled task {job_id!r} for this user."

    async with set_run_context(RunContext(user_id="alice", session_id="a1")):
        assert await cancel(task_id=job_id) == f"Cancelled {job_id}."
    assert [j.id for j in await scheduler.list(user_id="alice")] == ["digest"]


async def test_limits_bound_what_an_agent_can_schedule(tmp_path: Path) -> None:
    clock = Clock()
    scheduler, _ = _setup(tmp_path, clock, [])
    schedule = _tool(scheduler, "schedule_task", max_tasks_per_user=2)
    async with set_run_context(RunContext(user_id="alice", session_id="a1")):
        assert (await schedule(task="one", in_minutes=5)).startswith("Scheduled")
        assert (await schedule(task="two", repeat="0 9 * * *")).startswith("Scheduled")
        assert "limit is 2" in await schedule(task="three", in_minutes=5)

    strict = _tool(scheduler, "schedule_task", allow_repeat=False)
    loose = _tool(scheduler, "schedule_task", max_tasks_per_user=50)
    async with set_run_context(RunContext(user_id="carol", session_id="c1")):
        assert "more often than allowed" in await loose(task="spam", repeat="*/5 * * * *")
        assert "aren't allowed" in await strict(task="x", repeat="0 9 * * *")
        assert "has passed" in await loose(task="x", at="2026-12-06T09:00:00+00:00")
        assert "more than 366 days" in await loose(task="x", at="2028-01-01T09:00:00+00:00")
        assert "isn't an ISO 8601" in await loose(task="x", at="next tuesday")
        assert "exactly one" in await loose(task="x", in_minutes=5, at="2026-12-08T09:00:00")
        assert "exactly one" in await loose(task="x")
        assert "unknown time zone" in await loose(task="x", in_minutes=5, timezone="Mars/Base")
        assert "never fires" in await loose(task="x", repeat="0 0 30 2 *")
        assert "empty" in await loose(task="  ", in_minutes=5)
        # An `at` without an offset is read in `timezone`.
        made = await loose(task="x", at="2026-12-08T09:00", timezone="Europe/Berlin")
        assert "2026-12-08 09:00 (Europe/Berlin)" in made
    jobs = await scheduler.list(user_id="carol")
    assert [j.next_run_at for j in jobs] == [datetime(2026, 12, 8, 8, 0, tzinfo=UTC)]


# ---------------------------------------------------------------------------
# The live loop and the server
# ---------------------------------------------------------------------------


async def test_run_keeps_running_jobs_on_the_real_clock(tmp_path: Path) -> None:
    seen: list[ScheduledRun] = []
    enough = anyio.Event()

    async def on_run(run: ScheduledRun) -> None:
        seen.append(run)
        if len(seen) >= 3:
            enough.set()

    agent = Agent("x", model=_Assistant([], None), runtime=SqliteRuntime(str(tmp_path / "a.db")), auto_extract=False)
    scheduler = Scheduler({"w": agent}, poll_interval=0.05, on_run=on_run)
    await scheduler.add("w", "tick", id="tick", every=1)
    with anyio.fail_after(10):
        async with anyio.create_task_group() as tg:
            tg.start_soon(scheduler.run)
            await enough.wait()
            tg.cancel_scope.cancel()
    fire_times = [r.fire_at for r in seen[:3]]
    assert [b - a for a, b in zip(fire_times, fire_times[1:], strict=False)] == [timedelta(seconds=1)] * 2
    assert all(r.status == "finished" for r in seen)


async def test_the_server_runs_the_scheduler_from_startup_to_shutdown(tmp_path: Path) -> None:
    from loomflow.serve import create_app

    ran = anyio.Event()

    async def on_run(run: ScheduledRun) -> None:
        ran.set()

    agent = Agent("x", model=_Assistant([], None), runtime=SqliteRuntime(str(tmp_path / "a.db")), auto_extract=False)
    scheduler = Scheduler({"w": agent}, poll_interval=0.05, on_run=on_run)
    await scheduler.add("w", "hello", id="now", at=datetime.now(UTC))
    app = create_app(agent, scheduler=scheduler)

    to_app_send, to_app = anyio.create_memory_object_stream[dict[str, Any]](10)
    from_app_send, from_app = anyio.create_memory_object_stream[dict[str, Any]](10)

    with anyio.fail_after(10):
        async with anyio.create_task_group() as tg:
            tg.start_soon(app, {"type": "lifespan"}, to_app.receive, from_app_send.send)
            await to_app_send.send({"type": "lifespan.startup"})
            assert (await from_app.receive())["type"] == "lifespan.startup.complete"
            await ran.wait()  # the job ran while the server was up
            await to_app_send.send({"type": "lifespan.shutdown"})
            assert (await from_app.receive())["type"] == "lifespan.shutdown.complete"
    job = await scheduler.get("now")
    assert job is not None and [h.status for h in job.history] == ["finished"]
