"""The scheduler: jobs run once, on time, and survive failures and restarts.

A fake clock drives ``run_due``; "two servers" are two schedulers (and
two runtimes) over the same SQLite file.
"""

from __future__ import annotations

import logging
import os
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import anyio
import pytest

from loomflow import (
    Agent,
    ScriptedModel,
    ScriptedTurn,
    StandardPermissions,
    ToolCall,
    Workflow,
    pause_for_approval,
    tool,
)
from loomflow.core.errors import ConfigError
from loomflow.core.types import Role
from loomflow.runtime import SqliteRuntime
from loomflow.schedule import (
    CronError,
    InMemoryScheduleStore,
    ScheduledRun,
    Scheduler,
    SqliteScheduleStore,
)
from loomflow.schedule import jobs as _jobs

pytestmark = pytest.mark.anyio

T0 = datetime(2026, 12, 7, 8, 0, tzinfo=UTC)  # a Monday


class Clock:
    def __init__(self, now: datetime = T0) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kw: float) -> None:
        self.now += timedelta(**kw)


class _Echo(ScriptedModel):
    """Answers every prompt; logs (prompt, user message count)."""

    def __init__(self, log: list[str]) -> None:
        super().__init__([])
        self._log = log

    def _next_turn(self, messages: Any, tools: Any, output_schema: Any, effort: Any) -> ScriptedTurn:
        prompt = str([m for m in messages if m.role == Role.USER][-1].content)
        self._log.append(prompt)
        return ScriptedTurn(text=f"done: {prompt}")


def _agent(log: list[str], runtime: Any = None) -> Agent:
    return Agent("You do scheduled work.", model=_Echo(log), runtime=runtime, auto_extract=False)


@pytest.fixture(params=["memory", "sqlite"])
def store_kind(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def _scheduler(kind: str, tmp: Path, log: list[str], clock: Clock, **kw: Any) -> Scheduler:
    if kind == "sqlite":
        runtime = SqliteRuntime(str(tmp / "app.db"))
        return Scheduler({"worker": _agent(log, runtime)}, clock=clock, **kw)
    return Scheduler(
        {"worker": _agent(log)}, store=InMemoryScheduleStore(), clock=clock, **kw
    )


# ---------------------------------------------------------------------------
# Adding jobs
# ---------------------------------------------------------------------------


async def test_jobs_are_kept_where_the_agents_runtime_keeps_runs(tmp_path: Path) -> None:
    sqlite = Scheduler({"w": _agent([], SqliteRuntime(str(tmp_path / "a.db")))})
    assert isinstance(sqlite.store, SqliteScheduleStore)
    assert sqlite.store.path == tmp_path / "a.db"
    assert isinstance(Scheduler({"w": _agent([])}).store, InMemoryScheduleStore)


async def test_a_cron_job_is_due_at_its_next_time(store_kind: str, tmp_path: Path) -> None:
    clock = Clock()
    s = _scheduler(store_kind, tmp_path, [], clock)
    job = await s.add("worker", "report", id="r", cron="0 9 * * mon", timezone="Europe/Berlin")
    # 09:00 Berlin is 08:00 UTC in winter: T0 itself, so the next is a week on.
    assert job.next_run_at == T0 + timedelta(days=7)
    assert job.created_by == "app" and job.enabled and job.rev == 1


async def test_adding_the_same_id_updates_the_job(store_kind: str, tmp_path: Path) -> None:
    clock = Clock()
    s = _scheduler(store_kind, tmp_path, [], clock)
    await s.add("worker", "report", id="r", cron="0 10 * * *")
    same = await s.add("worker", "report", id="r", cron="0 10 * * *")
    assert same.rev == 1  # nothing changed, nothing written
    changed = await s.add("worker", "report v2", id="r", cron="30 10 * * *")
    assert changed.rev == 2 and changed.prompt == "report v2"
    assert changed.next_run_at == T0.replace(hour=10, minute=30)
    assert [j.id for j in await s.list()] == ["r"]


async def test_the_same_id_for_two_users_is_two_jobs(store_kind: str, tmp_path: Path) -> None:
    s = _scheduler(store_kind, tmp_path, [], Clock())
    await s.add("worker", "digest", id="digest", cron="0 7 * * *", user_id="alice")
    await s.add("worker", "digest", id="digest", cron="0 8 * * *", user_id="bob")
    assert [j.user_id for j in await s.list()] == ["alice", "bob"]
    assert [j.user_id for j in await s.list(user_id="bob")] == ["bob"]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "exactly one"),
        ({"cron": "* * * * *", "every": 60}, "exactly one"),
        ({"every": 0.5}, "at least 1 second"),
        ({"at": datetime(2026, 12, 24, 9)}, "timezone-aware"),  # noqa: DTZ001
        ({"cron": "0 9 * * *", "timezone": "Nowhere/Land"}, "time zone"),
        ({"cron": "0 9 * * *", "max_attempts": 0}, "max_attempts"),
        ({"cron": "0 9 * * *", "catch_up": "yes"}, "catch_up"),
        ({"cron": "0 9 * * *", "id": "x" * 129}, "id must be"),
    ],
)
async def test_bad_jobs_are_rejected(kwargs: dict[str, Any], match: str) -> None:
    s = Scheduler({"worker": _agent([])}, clock=Clock())
    with pytest.raises(ConfigError, match=match):
        await s.add("worker", "x", **kwargs)


async def test_a_cron_expression_that_never_fires_is_rejected() -> None:
    s = Scheduler({"worker": _agent([])}, clock=Clock())
    with pytest.raises(CronError, match="never fires"):
        await s.add("worker", "x", cron="0 0 30 2 *")


async def test_only_agents_can_be_scheduled() -> None:
    flow = Workflow.chain([_agent([])], name="flow")
    with pytest.raises(ConfigError, match="idempotency_key"):
        Scheduler({"flow": flow})
    with pytest.raises(ConfigError, match="async run"):
        Scheduler({"thing": object()})


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


async def test_a_job_runs_once_when_due(store_kind: str, tmp_path: Path) -> None:
    clock, log = Clock(), []
    s = _scheduler(store_kind, tmp_path, log, clock)
    await s.add("worker", "send the report", id="r", cron="0 9 * * *", user_id="alice")

    assert await s.run_due() == []  # 08:00, not yet
    clock.now = T0.replace(hour=9, second=3)
    runs = await s.run_due()
    assert [(r.status, r.result.output if r.result else None) for r in runs] == [
        ("finished", "done: send the report")
    ]
    assert runs[0].fire_at == T0.replace(hour=9)
    assert await s.run_due() == []  # not again
    assert log == ["send the report"]

    job = await s.get("r", user_id="alice")
    assert job is not None and job.fire is None
    assert job.next_run_at == T0.replace(hour=9) + timedelta(days=1)
    assert [(h.status, h.attempt) for h in job.history] == [("finished", 1)]


async def test_two_servers_run_each_due_job_once(tmp_path: Path) -> None:
    clock, log_a, log_b = Clock(), [], []
    # Two schedulers, two runtimes, one SQLite file: two servers.
    a = Scheduler({"worker": _agent(log_a, SqliteRuntime(str(tmp_path / "app.db")))}, clock=clock, max_concurrent=50)
    b = Scheduler({"worker": _agent(log_b, SqliteRuntime(str(tmp_path / "app.db")))}, clock=clock, max_concurrent=50)
    for n in range(30):
        await a.add("worker", f"job {n}", id=f"j{n}", at=T0 + timedelta(minutes=1))
    clock.advance(minutes=2)

    runs: dict[str, list[ScheduledRun]] = {}

    async def go(name: str, s: Scheduler) -> None:
        runs[name] = await s.run_due()

    async with anyio.create_task_group() as tg:
        tg.start_soon(go, "a", a)
        tg.start_soon(go, "b", b)
    ran = sorted(r.job.id for r in runs["a"] + runs["b"])
    assert ran == sorted(f"j{n}" for n in range(30))  # each once
    assert sorted(log_a + log_b) == sorted(f"job {n}" for n in range(30))


async def test_catch_up_runs_once_after_downtime(store_kind: str, tmp_path: Path) -> None:
    clock, log = Clock(), []
    s = _scheduler(store_kind, tmp_path, log, clock)
    await s.add("worker", "daily", id="d", cron="0 9 * * *")
    clock.now = T0 + timedelta(days=3, hours=4)  # down for three 09:00s
    runs = await s.run_due()
    assert [r.fire_at for r in runs] == [T0.replace(hour=9)]  # once, for the first missed
    assert log == ["daily"]
    job = await s.get("d")
    assert job is not None and job.next_run_at == T0.replace(hour=9) + timedelta(days=4)


async def test_without_catch_up_a_late_run_is_skipped(store_kind: str, tmp_path: Path) -> None:
    clock, log = Clock(), []
    s = _scheduler(store_kind, tmp_path, log, clock)
    await s.add("worker", "daily", id="d", cron="0 9 * * *", catch_up=False)
    clock.now = T0.replace(hour=9, second=30)  # a poll's lag: still runs
    assert len(await s.run_due()) == 1
    clock.now = T0.replace(hour=9) + timedelta(days=1, minutes=5)  # 5 minutes late
    assert await s.run_due() == []
    job = await s.get("d")
    assert job is not None and job.history[-1].status == "missed"
    assert job.next_run_at == T0.replace(hour=9) + timedelta(days=2)
    assert log == ["daily"]


async def test_catch_up_window(store_kind: str, tmp_path: Path) -> None:
    clock, log = Clock(), []
    s = _scheduler(store_kind, tmp_path, log, clock)
    await s.add("worker", "x", id="x", cron="0 9 * * *", catch_up=timedelta(hours=2))
    clock.now = T0.replace(hour=10, minute=59)
    assert len(await s.run_due()) == 1
    clock.now = T0.replace(hour=11, minute=1) + timedelta(days=1)
    assert await s.run_due() == []


async def test_a_one_time_job_runs_once_and_stays_done(store_kind: str, tmp_path: Path) -> None:
    clock, log = Clock(), []
    s = _scheduler(store_kind, tmp_path, log, clock)
    at = datetime(2026, 12, 7, 10, 0, tzinfo=ZoneInfo("Europe/Berlin"))
    await s.add("worker", "remind", id="once", at=at)
    clock.now = at.astimezone(UTC)
    assert len(await s.run_due()) == 1
    clock.advance(days=1)
    assert await s.run_due() == []
    # Declaring it again at the next startup doesn't run it again.
    again = await s.add("worker", "remind", id="once", at=at)
    assert again.next_run_at is None
    assert await s.run_due() == [] and log == ["remind"]


async def test_every_counts_from_when_it_was_added(store_kind: str, tmp_path: Path) -> None:
    clock, log = Clock(), []
    s = _scheduler(store_kind, tmp_path, log, clock)
    job = await s.add("worker", "tick", id="t", every=timedelta(minutes=15))
    assert job.next_run_at == T0 + timedelta(minutes=15)
    clock.advance(minutes=31)
    await s.run_due()
    job2 = await s.get("t")
    assert job2 is not None and job2.next_run_at == T0 + timedelta(minutes=45)


async def test_a_job_never_has_two_runs_at_once(store_kind: str, tmp_path: Path) -> None:
    clock = Clock()
    started, release = anyio.Event(), anyio.Event()
    calls: list[str] = []

    class _Slow(ScriptedModel):
        def __init__(self) -> None:
            super().__init__([])

        async def complete(self, *args: Any, **kwargs: Any) -> Any:
            calls.append("call")
            started.set()
            await release.wait()
            return await super().complete(*args, **kwargs)

        def _next_turn(self, *args: Any) -> ScriptedTurn:
            return ScriptedTurn(text="ok")

    runtime = SqliteRuntime(str(tmp_path / "app.db")) if store_kind == "sqlite" else None
    s = Scheduler(
        {"worker": Agent("x", model=_Slow(), runtime=runtime, auto_extract=False)},
        store=None if runtime else InMemoryScheduleStore(),
        clock=clock,
        lease=600,  # the fake clock moves past the next due time, not the lease
    )
    await s.add("worker", "slow", id="slow", every=60)
    clock.advance(seconds=61)
    async with anyio.create_task_group() as tg:
        tg.start_soon(s.run_due)
        await started.wait()
        clock.advance(seconds=60)  # due again while the first still runs
        assert await s.run_due() == []
        release.set()
    assert calls == ["call"]
    # Once it's done, the run it missed catches up, once.
    assert len(await s.run_due()) == 1


async def test_jobs_for_agents_this_scheduler_lacks_are_left_alone(tmp_path: Path) -> None:
    clock, log = Clock(), []
    web = Scheduler({"worker": _agent(log, SqliteRuntime(str(tmp_path / "app.db")))}, clock=clock)
    other = Scheduler({"mailer": _agent(log, SqliteRuntime(str(tmp_path / "app.db")))}, clock=clock)
    await web.add("worker", "x", id="x", at=T0)
    assert await other.run_due() == []
    assert len(await web.run_due()) == 1


async def test_disable_and_enable(store_kind: str, tmp_path: Path) -> None:
    clock, log = Clock(), []
    s = _scheduler(store_kind, tmp_path, log, clock)
    await s.add("worker", "x", id="x", cron="0 9 * * *")
    off = await s.disable("x")
    assert off is not None and not off.enabled
    clock.now = T0.replace(hour=9) + timedelta(days=2)
    assert await s.run_due() == []
    on = await s.enable("x")
    # Runs missed while it was off don't run; the next one does.
    assert on is not None and on.next_run_at == T0.replace(hour=9) + timedelta(days=3)
    assert await s.run_due() == [] and log == []


async def test_removing_a_job_while_it_runs(store_kind: str, tmp_path: Path) -> None:
    clock = Clock()
    s: Scheduler

    @tool
    async def remove_me() -> str:
        """Remove the job."""
        await s.remove("x")
        return "removed"

    model = ScriptedModel([
        ScriptedTurn(tool_calls=[ToolCall(tool="remove_me", args={})]),
        ScriptedTurn(text="ok"),
    ])
    runtime = SqliteRuntime(str(tmp_path / "app.db")) if store_kind == "sqlite" else None
    agent = Agent("x", model=model, tools=[remove_me], runtime=runtime, auto_extract=False)
    s = Scheduler({"worker": agent}, store=None if runtime else InMemoryScheduleStore(), clock=clock)
    await s.add("worker", "x", id="x", at=T0)
    runs = await s.run_due()
    assert [r.status for r in runs] == ["finished"]
    assert await s.get("x") is None


# ---------------------------------------------------------------------------
# Failures and restarts
# ---------------------------------------------------------------------------


class _FailsOnce(ScriptedModel):
    """Plans send_email, then fails the first time it is asked to finish."""

    def __init__(self, calls: list[str]) -> None:
        super().__init__([])
        self._calls = calls

    def _next_turn(self, messages: Any, *rest: Any) -> ScriptedTurn:
        if not any(m.role == Role.TOOL for m in messages):
            self._calls.append("plan")
            return ScriptedTurn(tool_calls=[ToolCall(id="mail", tool="send_email", args={"to": "a@x.com"})])
        if "failed" not in self._calls:
            self._calls.append("failed")
            raise RuntimeError("model API down")
        self._calls.append("finish")
        return ScriptedTurn(text="sent")


async def test_a_failed_run_is_retried_without_repeating_finished_steps(tmp_path: Path) -> None:
    clock, calls, sent = Clock(), [], []

    @tool
    async def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return "sent"

    def server() -> Scheduler:
        runtime = SqliteRuntime(str(tmp_path / "app.db"))
        agent = Agent("x", model=_FailsOnce(calls), tools=[send_email], runtime=runtime, auto_extract=False)
        return Scheduler({"worker": agent}, clock=clock)

    await server().add("worker", "mail a", id="m", at=T0)
    first = await server().run_due()
    assert [(r.status, r.attempt) for r in first] == [("failed", 1)]
    assert "model API down" in (first[0].job.history[-1].error or "")
    retry_at = first[0].job.history[-1].retry_at
    assert retry_at == T0 + timedelta(seconds=30)

    clock.advance(seconds=29)
    assert await server().run_due() == []
    clock.advance(seconds=2)
    second = await server().run_due()  # a "restarted" server
    assert [(r.status, r.attempt) for r in second] == [("finished", 2)]
    assert sent == ["a@x.com"]  # the email went once
    assert calls == ["plan", "failed", "finish"]  # the plan replayed from the journal
    job = second[0].job
    assert job.fire is None and [h.status for h in job.history] == ["failed", "finished"]


async def test_a_run_that_keeps_failing_gives_up(store_kind: str, tmp_path: Path) -> None:
    clock = Clock()

    class _Down(ScriptedModel):
        def __init__(self) -> None:
            super().__init__([])

        def _next_turn(self, *args: Any) -> ScriptedTurn:
            raise RuntimeError("down")

    runtime = SqliteRuntime(str(tmp_path / "app.db")) if store_kind == "sqlite" else None
    s = Scheduler(
        {"worker": Agent("x", model=_Down(), runtime=runtime, auto_extract=False)},
        store=None if runtime else InMemoryScheduleStore(),
        clock=clock,
    )
    await s.add("worker", "x", id="x", at=T0, max_attempts=3)
    statuses = []
    for wait in (0, 30, 120, 480):
        clock.advance(seconds=wait)
        statuses += [(r.status, r.attempt) for r in await s.run_due()]
    assert statuses == [("failed", 1), ("failed", 2), ("failed", 3)]
    job = await s.get("x")
    assert job is not None and job.fire is None and job.history[-1].retry_at is None


async def test_a_retry_gives_way_to_the_next_scheduled_run(store_kind: str, tmp_path: Path) -> None:
    clock = Clock()

    class _Down(ScriptedModel):
        def __init__(self) -> None:
            super().__init__([])

        def _next_turn(self, *args: Any) -> ScriptedTurn:
            raise RuntimeError("down")

    runtime = SqliteRuntime(str(tmp_path / "app.db")) if store_kind == "sqlite" else None
    s = Scheduler(
        {"worker": Agent("x", model=_Down(), runtime=runtime, auto_extract=False)},
        store=None if runtime else InMemoryScheduleStore(),
        clock=clock,
    )
    await s.add("worker", "x", id="x", every=20)  # next run before a 30s retry
    clock.advance(seconds=20)
    runs = await s.run_due()
    assert runs[0].status == "failed" and runs[0].job.fire is None
    assert runs[0].job.history[-1].retry_at is None


async def test_a_dead_servers_run_is_taken_over_after_its_lease(store_kind: str, tmp_path: Path) -> None:
    clock, log = Clock(), []
    s = _scheduler(store_kind, tmp_path, log, clock, lease=60)
    await s.add("worker", "x", id="x", at=T0)
    # A server claims the run and dies before doing it.
    claimed = await s._claim_due(clock(), 1)
    assert len(claimed) == 1 and log == []
    clock.advance(seconds=59)
    assert await s.run_due() == []  # its lease still holds
    clock.advance(seconds=2)
    runs = await s.run_due()
    assert [(r.status, r.attempt) for r in runs] == [("finished", 2)]
    assert log == ["x"]


async def test_shutting_down_hands_runs_back_without_counting_them(tmp_path: Path) -> None:
    clock = Clock()
    started = anyio.Event()
    calls: list[str] = []

    class _Hangs(ScriptedModel):
        def __init__(self) -> None:
            super().__init__([])

        async def complete(self, *args: Any, **kwargs: Any) -> Any:
            calls.append("call")
            if len(calls) == 1:
                started.set()
                await anyio.sleep_forever()
            return await super().complete(*args, **kwargs)

        def _next_turn(self, *args: Any) -> ScriptedTurn:
            return ScriptedTurn(text="ok")

    def server() -> Scheduler:
        agent = Agent("x", model=_Hangs(), runtime=SqliteRuntime(str(tmp_path / "app.db")), auto_extract=False)
        return Scheduler({"worker": agent}, clock=clock, poll_interval=0.01)

    await server().add("worker", "x", id="x", at=T0)
    async with anyio.create_task_group() as tg:
        tg.start_soon(server().run)
        await started.wait()
        tg.cancel_scope.cancel()  # the server shuts down mid-run
    job = await server().get("x")
    assert job is not None and job.fire is not None
    assert job.fire.owner is None and job.fire.attempt == 0  # handed back, uncounted
    runs = await server().run_due()  # the next server continues it now
    assert [(r.status, r.attempt) for r in runs] == [("finished", 1)]


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


async def test_on_run_gets_each_result_and_its_errors_are_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    clock, seen = Clock(), []

    async def on_run(run: ScheduledRun) -> None:
        seen.append((run.job.id, run.status, run.result.output if run.result else None))
        raise RuntimeError("slack is down")

    s = Scheduler({"worker": _agent([])}, clock=clock, on_run=on_run)
    await s.add("worker", "hello", id="h", at=T0)
    with caplog.at_level(logging.WARNING, logger="loomflow.schedule"):
        runs = await s.run_due()
    assert seen == [("h", "finished", "done: hello")]
    assert runs[0].status == "finished"
    assert "on_run failed" in caplog.text


async def test_a_run_that_needs_approval_pauses_and_resumes(tmp_path: Path) -> None:
    clock, sent = Clock(), []

    @tool(destructive=True)
    async def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return "sent"

    class _Plans(ScriptedModel):
        def __init__(self) -> None:
            super().__init__([])

        def _next_turn(self, messages: Any, *rest: Any) -> ScriptedTurn:
            if any(m.role == Role.TOOL for m in messages):
                return ScriptedTurn(text="emailed")
            return ScriptedTurn(tool_calls=[ToolCall(id="m", tool="send_email", args={"to": "a@x.com"})])

    agent = Agent(
        "x", model=_Plans(), tools=[send_email], permissions=StandardPermissions(),
        approval_handler=pause_for_approval, runtime=SqliteRuntime(str(tmp_path / "app.db")),
        auto_extract=False,
    )
    s = Scheduler({"worker": agent}, clock=clock)
    await s.add("worker", "mail", id="m", at=T0, user_id="alice")
    runs = await s.run_due()
    assert [r.status for r in runs] == ["paused"] and sent == []
    result = runs[0].result
    assert result is not None and [q.tool for q in result.requests] == ["send_email"]
    assert runs[0].job.history[-1].session_id == result.session_id

    done = await agent.resume(session_id=result.session_id, user_id="alice", answer="allow")
    assert done.output == "emailed" and sent == ["a@x.com"]


# ---------------------------------------------------------------------------
# The rules on their own
# ---------------------------------------------------------------------------


def _job(**kw: Any) -> _jobs.ScheduledJob:
    base: dict[str, Any] = {
        "id": "j", "target": "w", "prompt": "p", "cron": "0 9 * * *",
        "created_at": T0, "updated_at": T0, "next_run_at": T0,
    }
    base.update(kw)
    return _jobs.ScheduledJob(**base)


def test_claim_does_not_touch_the_job_it_was_given() -> None:
    job = _job()
    plan = _jobs.claim(job, now=T0, owner="me", lease=timedelta(seconds=60))
    assert plan is not None and plan[1]
    assert job.fire is None and plan[0].fire is not None and plan[0].fire.owner == "me"


def test_only_the_owner_can_renew_or_finish() -> None:
    plan = _jobs.claim(_job(), now=T0, owner="me", lease=timedelta(seconds=60))
    assert plan is not None
    held = plan[0]
    assert _jobs.renew(held, owner="other", now=T0, lease=timedelta(seconds=60)) is None
    assert _jobs.finish(held, owner="other", now=T0, status="finished") is None
    assert _jobs.finish(held, owner="me", now=T0, status="finished") is not None


def test_history_is_bounded() -> None:
    job = _job(every_s=60.0, cron=None)
    for n in range(_jobs.HISTORY_LIMIT + 5):
        now = T0 + timedelta(minutes=n)
        plan = _jobs.claim(job.model_copy(update={"next_run_at": now}), now=now, owner="o", lease=timedelta(seconds=30))
        assert plan is not None
        done = _jobs.finish(plan[0], owner="o", now=now, status="finished")
        assert done is not None
        job = done
    assert len(job.history) == _jobs.HISTORY_LIMIT


async def test_a_stalled_servers_run_is_not_run_twice(tmp_path: Path) -> None:
    """A server stalls past its lease while its run is still going:
    another takes the job over, finds the run's idempotency key held,
    and waits; the stalled run's result is what the job records."""
    clock = Clock()
    started, release = anyio.Event(), anyio.Event()
    calls: list[str] = []

    class _Stalls(ScriptedModel):
        def __init__(self) -> None:
            super().__init__([])

        async def complete(self, *args: Any, **kwargs: Any) -> Any:
            calls.append("call")
            started.set()
            await release.wait()
            return await super().complete(*args, **kwargs)

        def _next_turn(self, *args: Any) -> ScriptedTurn:
            return ScriptedTurn(text="the report")

    def server() -> Scheduler:
        runtime = SqliteRuntime(str(tmp_path / "app.db"))
        agent = Agent("x", model=_Stalls(), runtime=runtime, auto_extract=False)
        return Scheduler({"worker": agent}, clock=clock, lease=60)

    await server().add("worker", "report", id="r", at=T0)
    stalled, other = server(), server()
    async with anyio.create_task_group() as tg:
        tg.start_soon(stalled.run_due)
        await started.wait()
        clock.advance(seconds=61)  # its lease ran out (no renewal on a fake clock)
        assert await other.run_due() == []  # took over, found the run going, backed off
        release.set()

    clock.advance(seconds=61)
    runs = await other.run_due()
    assert [(r.status, r.result.output if r.result else None) for r in runs] == [
        ("finished", "the report")
    ]
    assert runs[0].result is not None and runs[0].result.replayed  # the stalled run's result
    assert calls == ["call"]  # the agent ran once


# ---------------------------------------------------------------------------
# Live Postgres: two runtimes with their own pools stand in for two servers
# ---------------------------------------------------------------------------

_PG = pytest.mark.skipif(not os.environ.get("JEEVES_TEST_PG_DSN"), reason="JEEVES_TEST_PG_DSN not set")


@_PG
async def test_postgres_two_servers_run_each_due_job_once_live() -> None:
    from loomflow.runtime import PostgresRuntime
    from loomflow.schedule import PostgresScheduleStore

    dsn = os.environ["JEEVES_TEST_PG_DSN"]
    tag = uuid.uuid4().hex[:8]
    clock, log_a, log_b = Clock(), [], []
    host_a, host_b = await PostgresRuntime.connect(dsn), await PostgresRuntime.connect(dsn)
    try:
        await host_a.init_schema()
        a = Scheduler({"worker": _agent(log_a, host_a)}, clock=clock, max_concurrent=100)
        b = Scheduler({"worker": _agent(log_b, host_b)}, clock=clock, max_concurrent=100)
        assert isinstance(a.store, PostgresScheduleStore)
        for n in range(40):
            await a.add("worker", f"{tag} job {n}", id=f"{tag}-{n}", at=T0, user_id=f"u{n % 3}")
        clock.advance(minutes=1)
        runs: list[ScheduledRun] = []

        async def go(s: Scheduler) -> None:
            runs.extend(await s.run_due())

        async with anyio.create_task_group() as tg:
            tg.start_soon(go, a)
            tg.start_soon(go, b)
        assert sorted(r.job.id for r in runs) == sorted(f"{tag}-{n}" for n in range(40))
        assert sorted(log_a + log_b) == sorted(f"{tag} job {n}" for n in range(40))
        assert len(await b.list(user_id="u1")) == len([n for n in range(40) if n % 3 == 1])
    finally:
        for n in range(40):
            await a.remove(f"{tag}-{n}", user_id=f"u{n % 3}")
        await host_a.aclose()
        await host_b.aclose()


@_PG
async def test_postgres_a_failed_run_is_retried_on_another_server_live() -> None:
    from loomflow.runtime import PostgresRuntime

    dsn = os.environ["JEEVES_TEST_PG_DSN"]
    job_id = f"mail-{uuid.uuid4().hex[:8]}"
    clock, calls, sent = Clock(), [], []

    @tool
    async def send_email(to: str) -> str:
        """Send an email."""
        sent.append(to)
        return "sent"

    hosts = [await PostgresRuntime.connect(dsn) for _ in range(2)]
    try:
        await hosts[0].init_schema()
        servers = [
            Scheduler(
                {"worker": Agent("x", model=_FailsOnce(calls), tools=[send_email], runtime=h, auto_extract=False)},
                clock=clock,
            )
            for h in hosts
        ]
        await servers[0].add("worker", "mail a", id=job_id, at=T0)
        assert [r.status for r in await servers[0].run_due()] == ["failed"]
        clock.advance(seconds=31)
        assert [(r.status, r.attempt) for r in await servers[1].run_due()] == [("finished", 2)]
        assert sent == ["a@x.com"] and calls == ["plan", "failed", "finish"]
    finally:
        await servers[0].remove(job_id)
        for h in hosts:
            await h.aclose()


async def _two_claims_one_wins(store: Any, job_id: str) -> None:
    """Both servers read the job at the same version and claim it:
    exactly one write may land."""
    clock = Clock()
    s = Scheduler({"worker": _agent([])}, store=store, clock=clock)
    await s.add("worker", "x", id=job_id, at=T0)
    seen_a = await store.get(job_id, user_id=None)
    seen_b = await store.get(job_id, user_id=None)
    assert seen_a.rev == seen_b.rev
    plan_a = _jobs.claim(seen_a, now=T0, owner="a", lease=timedelta(seconds=60))
    plan_b = _jobs.claim(seen_b, now=T0, owner="b", lease=timedelta(seconds=60))
    assert plan_a is not None and plan_b is not None
    wins = [
        await store.replace(plan_a[0], rev=seen_a.rev),
        await store.replace(plan_b[0], rev=seen_b.rev),
    ]
    assert wins == [True, False]
    stored = await store.get(job_id, user_id=None)
    assert stored.fire.owner == "a" and stored.rev == seen_a.rev + 1
    await store.delete(job_id, user_id=None)


async def test_two_claims_on_one_job_one_wins(store_kind: str, tmp_path: Path) -> None:
    store = SqliteScheduleStore(tmp_path / "s.db") if store_kind == "sqlite" else InMemoryScheduleStore()
    await _two_claims_one_wins(store, "race")


@_PG
async def test_postgres_two_claims_on_one_job_one_wins_live() -> None:
    from loomflow.schedule import PostgresScheduleStore

    store = await PostgresScheduleStore.connect(os.environ["JEEVES_TEST_PG_DSN"])
    try:
        await _two_claims_one_wins(store, f"race-{uuid.uuid4().hex[:8]}")
    finally:
        await store.aclose()
