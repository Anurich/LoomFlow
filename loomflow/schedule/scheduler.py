"""Run agents on a schedule: cron, fixed intervals, or once at a time.

::

    from loomflow import Agent
    from loomflow.runtime import PostgresRuntime
    from loomflow.schedule import Scheduler

    runtime = await PostgresRuntime.connect(DSN)
    assistant = Agent("You help with invoices.", model="gpt-5", runtime=runtime)
    scheduler = Scheduler({"assistant": assistant})

    await scheduler.add(
        "assistant",
        "Send this week's overdue-invoice reminders.",
        id="weekly-reminders",
        cron="0 9 * * mon",
        timezone="Europe/Berlin",
    )
    await scheduler.run()  # or create_app(assistant, scheduler=scheduler)

Jobs are kept where the agents' runtime keeps its runs: in the
Postgres database of a ``PostgresRuntime``, the SQLite file of a
``SqliteRuntime``, or in memory for the default ``InProcRuntime``
(lost on exit). ``store=`` picks one yourself.

Every server can run a scheduler on the same database: each due run
happens on exactly one of them. A run holds its job with a lease it
renews; if its server dies, another takes the run over once the lease
runs out (and the agent's run-key lease, see ``lease``), with the same
idempotency key, so on a durable runtime the
agent picks up where it stopped (finished tool calls aren't repeated).
A job never has two runs going at once.
"""

from __future__ import annotations

import builtins
import inspect
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import anyio

from ..core.errors import ConfigError, RunInProgress
from ..core.ids import new_id
from ..core.types import RunResult
from . import jobs as _jobs
from .cron import CronSchedule
from .jobs import ScheduledJob, utcnow
from .store import InMemoryScheduleStore, PostgresScheduleStore, ScheduleStore, SqliteScheduleStore

__all__ = ["ScheduledRun", "Scheduler"]

_log = logging.getLogger("loomflow.schedule")

#: Longest job id, in characters (the run's idempotency key embeds it).
MAX_ID_LENGTH = 128
#: How late a run may start when ``catch_up=False``: a poll can lag.
_ON_TIME_S = 60.0
#: Waits between tries at recording a run that is done.
_RECORD_RETRY_S = (0.1, 0.5, 2.0, 5.0)


@dataclass(frozen=True)
class ScheduledRun:
    """How one run of a job went (what ``on_run`` receives)."""

    job: ScheduledJob
    """The job as it is after the run."""
    fire_at: datetime
    """When the run was due."""
    status: Literal["finished", "paused", "failed"]
    attempt: int
    result: RunResult | None = None
    """The agent's result: ``result.output``, or ``result.requests``
    when ``status`` is ``paused`` (answer with
    ``agent.resume(session_id=result.session_id, answer=...)``)."""
    error: BaseException | None = None


def _store_for(runtime: Any) -> ScheduleStore:
    from ..runtime.postgres import PostgresRuntime
    from ..runtime.sqlite import SqliteRuntime

    if isinstance(runtime, PostgresRuntime):
        return PostgresScheduleStore(runtime.pool)
    if isinstance(runtime, SqliteRuntime):
        return SqliteScheduleStore(runtime.path)
    _log.info(
        "scheduler: jobs are kept in memory (lost on exit, not shared between processes); "
        "use a SqliteRuntime or PostgresRuntime, or pass store=, to keep them"
    )
    return InMemoryScheduleStore()


def _check_agent(name: str, agent: Any) -> None:
    if not isinstance(name, str) or not name:
        raise ConfigError(f"an agent's name must be a non-empty string, not {name!r}")
    run = getattr(agent, "run", None)
    if run is None or not inspect.iscoroutinefunction(run):
        raise ConfigError(f"{name!r}: a scheduler runs Agents; {type(agent).__name__} has no async run()")
    params = inspect.signature(run).parameters
    if "idempotency_key" not in params and not any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        raise ConfigError(
            f"{name!r}: {type(agent).__name__}.run() takes no idempotency_key, which the "
            "scheduler needs to run each job once. Schedule an Agent (it can call a "
            "Workflow as a tool)."
        )


def _catch_up_seconds(catch_up: bool | timedelta) -> float | None:
    if catch_up is True:
        return None
    if catch_up is False:
        return _ON_TIME_S
    if isinstance(catch_up, timedelta) and catch_up >= timedelta(0):
        return catch_up.total_seconds()
    raise ConfigError(f"catch_up must be True, False or a timedelta >= 0, not {catch_up!r}")


def _error_text(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= 500 else text[:497] + "..."


class Scheduler:
    """Runs prompts on agents at set times.

    ``agents`` maps a name to each agent jobs can run (``register``
    adds more). Jobs refer to an agent by that name, so a job saved by
    one deploy runs on the next. A scheduler only picks up jobs for
    the agents registered with it.

    Args:
        agents: ``{name: agent}``.
        runtime: Where to keep jobs; defaults to the first agent's
            runtime. ``store=`` overrides it.
        store: A :class:`~loomflow.schedule.ScheduleStore`.
        poll_interval: Seconds between looks for due jobs.
        lease: Seconds a run holds its job before another server may
            take it over; renewed every third of it while it runs. A
            run whose server died is taken over once this lease and
            the agent's own run-key lease (``Tuning(idempotency_lease_s=)``,
            also 60s by default) have both run out: keep them equal.
        max_concurrent: Runs this scheduler has going at once.
        on_run: ``async (ScheduledRun) -> None``, called after each run
            (finished, paused for approval, or failed): send the
            output to the user, page someone, ... Errors it raises are
            logged.
        clock: Returns "now" (an aware datetime). For tests.
    """

    def __init__(
        self,
        agents: Mapping[str, Any] | None = None,
        *,
        runtime: Any = None,
        store: ScheduleStore | None = None,
        poll_interval: float = 5.0,
        lease: float = 60.0,
        max_concurrent: int = 8,
        on_run: Callable[[ScheduledRun], Awaitable[None]] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not poll_interval > 0:
            raise ConfigError(f"poll_interval must be > 0 seconds, not {poll_interval!r}")
        if not lease > 0:
            raise ConfigError(f"lease must be > 0 seconds, not {lease!r}")
        if not isinstance(max_concurrent, int) or max_concurrent < 1:
            raise ConfigError(f"max_concurrent must be an int >= 1, not {max_concurrent!r}")
        self._agents: dict[str, Any] = {}
        for name, agent in (agents or {}).items():
            self.register(name, agent)
        if store is None:
            if runtime is None and self._agents:
                runtime = getattr(next(iter(self._agents.values())), "runtime", None)
            store = _store_for(runtime)
        self._store: ScheduleStore = store
        self._poll_interval = float(poll_interval)
        self._lease = timedelta(seconds=lease)
        self._max_concurrent = max_concurrent
        self._on_run = on_run
        self._clock = clock or utcnow
        self._running = 0
        self._wake: anyio.Event | None = None  # made inside the event loop, by run()

    @property
    def store(self) -> ScheduleStore:
        return self._store

    def _poke(self) -> None:
        """Make :meth:`run` look for due jobs now instead of at its next poll."""
        if self._wake is not None:
            self._wake.set()

    def register(self, name: str, agent: Any) -> None:
        """Let jobs run ``agent`` under ``name``."""
        _check_agent(name, agent)
        self._agents[name] = agent

    # ---- managing jobs --------------------------------------------------------

    async def add(
        self,
        agent: str,
        prompt: str,
        *,
        id: str | None = None,
        cron: str | None = None,
        every: timedelta | float | None = None,
        at: datetime | None = None,
        timezone: str = "UTC",
        user_id: str | None = None,
        session_id: str | None = None,
        label: str | None = None,
        catch_up: bool | timedelta = True,
        max_attempts: int = 3,
        enabled: bool = True,
        _created_by: Literal["app", "agent"] = "app",
    ) -> ScheduledJob:
        """Schedule ``prompt`` on the agent registered as ``agent``.

        Give exactly one of ``cron`` (a cron expression, in
        ``timezone``), ``every`` (a ``timedelta`` or seconds, at least
        1s, counted from now) or ``at`` (one run, a timezone-aware
        datetime).

        ``id`` names the job for ``user_id``: adding the same id again
        updates the job instead of adding another, so you can declare
        your jobs at every startup. A changed schedule counts from now;
        a run going on finishes first. A one-time job that already ran
        stays done.

        ``catch_up``: True (the default) runs a job once, late, if its
        time passed while no scheduler was up (or its previous run was
        still going); False skips a run more than a minute late; a
        ``timedelta`` allows that much lateness.

        A failed run is tried again (30s, 2 minutes, 8 minutes, ...)
        up to ``max_attempts`` times, unless the job's next run comes
        first.
        """
        if not isinstance(agent, str) or not agent:
            raise ConfigError(f"agent must be the name an agent was registered under, not {agent!r}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ConfigError("prompt must be a non-empty string")
        job_id = new_id("job") if id is None else id
        if not isinstance(job_id, str) or not job_id or len(job_id) > MAX_ID_LENGTH:
            raise ConfigError(f"id must be 1 to {MAX_ID_LENGTH} characters, not {job_id!r}")
        if sum(x is not None for x in (cron, every, at)) != 1:
            raise ConfigError("give exactly one of cron=, every= or at=")
        try:
            ZoneInfo(timezone)
        except (ZoneInfoNotFoundError, ValueError, TypeError) as exc:
            raise ConfigError(f"unknown time zone {timezone!r}") from exc
        now = self._clock()
        every_s: float | None = None
        if cron is not None:
            CronSchedule(cron, timezone).next_after(now)  # raises CronError if bad or never
        elif every is not None:
            every_s = every.total_seconds() if isinstance(every, timedelta) else float(every)
            if not every_s >= 1:
                raise ConfigError(f"every must be at least 1 second, not {every!r}")
        elif at is not None:
            if not isinstance(at, datetime) or at.tzinfo is None:
                raise ConfigError(
                    "at must be a timezone-aware datetime, e.g. "
                    "datetime(2026, 12, 24, 9, tzinfo=ZoneInfo('Europe/Berlin'))"
                )
        if not isinstance(max_attempts, int) or max_attempts < 1:
            raise ConfigError(f"max_attempts must be an int >= 1, not {max_attempts!r}")
        definition: dict[str, Any] = {
            "target": agent,
            "prompt": prompt,
            "label": label,
            "session_id": session_id,
            "cron": cron,
            "every_s": every_s,
            "at": at,
            "timezone": timezone,
            "catch_up_s": _catch_up_seconds(catch_up),
            "max_attempts": max_attempts,
            "enabled": bool(enabled),
            "created_by": _created_by,
        }
        timing = ("cron", "every_s", "at", "timezone")

        for _ in range(10):
            existing = await self._store.get(job_id, user_id=user_id)
            if existing is None:
                job = ScheduledJob(
                    id=job_id,
                    user_id=user_id,
                    created_at=now,
                    updated_at=now,
                    anchor=now if every_s is not None else None,
                    **definition,
                )
                job = job.model_copy(update={"next_run_at": _jobs.first_run_at(job, now)})
                if await self._store.insert(job):
                    job.rev = 1
                    self._poke()
                    return job
                continue  # added meanwhile: update it instead
            if all(getattr(existing, k) == v for k, v in definition.items()):
                return existing
            update = dict(definition, updated_at=now)
            retimed = any(getattr(existing, k) != definition[k] for k in timing)
            if retimed:
                update["anchor"] = now if every_s is not None else None
            job = existing.model_copy(update=update)
            if retimed:
                job = job.model_copy(update={"next_run_at": _jobs.first_run_at(job, now)})
            elif job.enabled and not existing.enabled and job.next_run_at is not None:
                # Turned back on: runs missed while off don't count.
                job = job.model_copy(update={"next_run_at": _resume_at(job, now)})
            if await self._store.replace(job, rev=existing.rev):
                job.rev = existing.rev + 1
                self._poke()
                return job
        raise RuntimeError(f"job {job_id!r} kept changing while it was being saved")

    async def get(self, id: str, *, user_id: str | None = None) -> ScheduledJob | None:
        return await self._store.get(id, user_id=user_id)

    async def list(
        self, *, user_id: str | None = None, agent: str | None = None
    ) -> builtins.list[ScheduledJob]:
        """Jobs, oldest first: ``user_id``'s, or everyone's when it's
        ``None``; only ``agent``'s when given."""
        return await self._store.list(user_id=user_id, all_users=user_id is None, target=agent)

    async def remove(self, id: str, *, user_id: str | None = None) -> bool:
        """Delete a job. A run going on finishes, and nothing more runs."""
        return await self._store.delete(id, user_id=user_id)

    async def enable(self, id: str, *, user_id: str | None = None) -> ScheduledJob | None:
        """Turn a job back on; runs missed while it was off don't run."""
        now = self._clock()

        def _on(job: ScheduledJob) -> ScheduledJob | None:
            if job.enabled:
                return None
            update: dict[str, Any] = {"enabled": True, "updated_at": now}
            if job.next_run_at is not None:
                update["next_run_at"] = _resume_at(job, now)
            return job.model_copy(update=update)

        changed = await self._update(id, user_id, _on)
        self._poke()
        return changed or await self.get(id, user_id=user_id)

    async def disable(self, id: str, *, user_id: str | None = None) -> ScheduledJob | None:
        """Turn a job off: a run going on finishes; no more start."""
        now = self._clock()

        def _off(job: ScheduledJob) -> ScheduledJob | None:
            if not job.enabled:
                return None
            return job.model_copy(update={"enabled": False, "updated_at": now})

        return await self._update(id, user_id, _off) or await self.get(id, user_id=user_id)

    # ---- running ---------------------------------------------------------------

    async def run_due(self, *, now: datetime | None = None) -> builtins.list[ScheduledRun]:
        """Run what's due now, wait for it, and return how each run went.

        One pass of :meth:`run`, for running the scheduler from outside:
        a system cron, a serverless timer, a test. Takes at most
        ``max_concurrent`` jobs per call.
        """
        moment = now or self._clock()
        runs: builtins.list[ScheduledRun] = []
        claimed = await self._claim_due(moment, self._max_concurrent)

        async def _one(job: ScheduledJob, owner: str) -> None:
            run = await self._execute(job, owner)
            if run is not None:
                runs.append(run)

        async with anyio.create_task_group() as tg:
            for job, owner in claimed:
                tg.start_soon(_one, job, owner)
        return runs

    async def run(self) -> None:
        """Run jobs as they come due, until cancelled.

        Cancelling it (a shutdown) stops the runs it has going and hands
        them back, so this or another server continues them on its next
        poll, from where they stopped on a durable runtime.
        """
        async with anyio.create_task_group() as tg:
            while True:
                free = self._max_concurrent - self._running
                if free > 0:
                    try:
                        claimed = await self._claim_due(self._clock(), free)
                    except Exception:  # noqa: BLE001 — a database hiccup: try again next poll
                        _log.warning("scheduler: could not look for due jobs", exc_info=True)
                        claimed = []
                    for job, owner in claimed:
                        self._running += 1
                        tg.start_soon(self._execute_counted, job, owner)
                wake = self._wake = anyio.Event()
                with anyio.move_on_after(self._poll_interval):
                    await wake.wait()

    async def aclose(self) -> None:
        """Close the job store (a pool borrowed from a runtime stays open)."""
        await self._store.aclose()

    # ---- internals -------------------------------------------------------------

    async def _update(
        self,
        job_id: str,
        user_id: str | None,
        change: Callable[[ScheduledJob], ScheduledJob | None],
    ) -> ScheduledJob | None:
        """Apply ``change`` to the stored job, compare-and-set, retrying
        when someone else wrote it first. ``None`` when the job is gone
        or ``change`` had nothing to do."""
        for _ in range(20):
            job = await self._store.get(job_id, user_id=user_id)
            if job is None:
                return None
            updated = change(job)
            if updated is None:
                return None
            if await self._store.replace(updated, rev=job.rev):
                updated.rev = job.rev + 1
                return updated
        raise RuntimeError(f"job {job_id!r} kept changing")

    async def _record(
        self, job: ScheduledJob, change: Callable[[ScheduledJob], ScheduledJob | None]
    ) -> tuple[bool, ScheduledJob | None]:
        """:meth:`_update` for a run that ended, through a database
        hiccup. ``(False, None)`` when it can't be recorded: once the
        lease runs out the job is claimed again, and a finished run
        comes back from its idempotency key instead of running again."""
        for wait in (*_RECORD_RETRY_S, None):
            try:
                return True, await self._update(job.id, job.user_id, change)
            except Exception:  # noqa: BLE001 — never stops the scheduler
                if wait is None:
                    _log.error(
                        "scheduler: could not record the run of job %r; it is looked at "
                        "again once its lease runs out", job.id, exc_info=True,
                    )
                else:
                    await anyio.sleep(wait)
        return False, None

    async def _claim_due(self, now: datetime, limit: int) -> builtins.list[tuple[ScheduledJob, str]]:
        if not self._agents:
            return []
        candidates = await self._store.due(now=now, targets=self._agents.keys(), limit=limit * 2)
        claimed: builtins.list[tuple[ScheduledJob, str]] = []
        for job in candidates:
            if len(claimed) >= limit:
                break
            try:
                got = await self._claim(job, now)
            except Exception:  # noqa: BLE001 — still run the ones claimed; it stays due
                _log.warning("scheduler: could not claim job %r", job.id, exc_info=True)
                continue
            if got is not None:
                claimed.append(got)
        return claimed

    async def _claim(self, job: ScheduledJob, now: datetime) -> tuple[ScheduledJob, str] | None:
        owner = new_id("fire")
        current: ScheduledJob | None = job
        while current is not None:
            plan = _jobs.claim(current, now=now, owner=owner, lease=self._lease)
            if plan is None:
                return None
            updated, has_run = plan
            if await self._store.replace(updated, rev=current.rev):
                updated.rev = current.rev + 1
                if has_run:
                    return updated, owner
                if updated.last_run is not None and updated.last_run.status == "missed":
                    _log.info("scheduler: job %r skipped a missed run", updated.id)
                return None
            # Someone else wrote the job first: look again.
            current = await self._store.get(job.id, user_id=job.user_id)
        return None

    async def _execute_counted(self, job: ScheduledJob, owner: str) -> None:
        try:
            await self._execute(job, owner)
        finally:
            self._running -= 1
            self._poke()  # a slot is free: look again now

    async def _execute(self, job: ScheduledJob, owner: str) -> ScheduledRun | None:
        """Do ``owner``'s run of ``job`` and record how it went."""
        fire = job.fire
        assert fire is not None and fire.owner == owner
        agent = self._agents[job.target]
        key = f"schedule:{job.id}:{fire.fire_at.isoformat()}"
        lease_s = self._lease.total_seconds()
        run_scope = anyio.CancelScope()
        lost = False

        async def keep_lease() -> None:
            nonlocal lost
            held_until = self._clock() + self._lease
            while True:
                await anyio.sleep(lease_s / 3)
                try:
                    renewed = await self._update(
                        job.id,
                        job.user_id,
                        lambda j: _jobs.renew(j, owner=owner, now=self._clock(), lease=self._lease),
                    )
                except Exception:  # noqa: BLE001 — try again until the lease runs out
                    _log.warning("scheduler: could not renew the lease on job %r", job.id, exc_info=True)
                    if self._clock() < held_until:
                        continue
                    renewed = None
                if renewed is None:
                    # Another server may have taken the run over: stop,
                    # so the two don't run side by side.
                    lost = True
                    run_scope.cancel()
                    return
                held_until = self._clock() + self._lease

        result: RunResult | None = None
        error: Exception | None = None
        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(keep_lease)
                try:
                    with run_scope:
                        result = await agent.run(
                            job.prompt,
                            user_id=job.user_id,
                            session_id=job.session_id,
                            idempotency_key=key,
                        )
                except Exception as exc:  # noqa: BLE001 — recorded on the job
                    error = exc
                tg.cancel_scope.cancel()
        except BaseException:
            # Cancelled from outside (a shutdown): hand the run back
            # without counting the attempt.
            with anyio.CancelScope(shield=True):
                try:
                    await self._update(
                        job.id, job.user_id, lambda j: _jobs.release(j, owner=owner, now=self._clock())
                    )
                except Exception:  # noqa: BLE001 — the lease runs out on its own
                    _log.warning("scheduler: could not hand back job %r", job.id, exc_info=True)
            raise

        if lost:
            _log.warning("scheduler: job %r lost its lease; another server continues the run", job.id)
            return None

        if isinstance(error, RunInProgress):
            # Something else holds this exact run: a server that lost
            # the job's lease but not the run's, or a dead one whose
            # run-key lease hasn't run out yet. Look again later.
            _log.info(
                "scheduler: job %r: its run is still held elsewhere; trying again in %ss",
                job.id, lease_s,
            )
            def _later(j: ScheduledJob) -> ScheduledJob | None:
                back = _jobs.release(j, owner=owner, now=self._clock())
                if back is None or back.fire is None:
                    return back
                retry = back.fire.model_copy(update={"lease_until": self._clock() + self._lease})
                return back.model_copy(update={"fire": retry})

            await self._record(job, _later)
            return None

        status: Literal["finished", "paused", "failed"]
        note: str | None = None
        if error is not None or result is None:
            status = "failed"
            note = _error_text(error) if error is not None else "the run returned nothing"
        elif getattr(result, "paused", False):
            status = "paused"
        else:
            status = "finished"
            if result.interrupted:
                note = f"interrupted: {result.interruption_reason}"
        session = result.session_id if result is not None else None
        if error is not None:
            _log.warning("scheduler: job %r failed (attempt %d): %s", job.id, fire.attempt, note)

        with anyio.CancelScope(shield=True):
            recorded, done = await self._record(
                job,
                lambda j: _jobs.finish(
                    j, owner=owner, now=self._clock(), status=status, session_id=session, error=note
                ),
            )
        if not recorded:
            return None
        if done is None:
            try:
                gone = await self._store.get(job.id, user_id=job.user_id)
            except Exception:  # noqa: BLE001 — only decides what to report
                _log.warning("scheduler: could not look up job %r", job.id, exc_info=True)
                return None
            if gone is not None:
                _log.warning(
                    "scheduler: job %r finished after another server took it over", job.id
                )
                return None
            done = job  # removed while it ran
        run = ScheduledRun(
            job=done, fire_at=fire.fire_at, status=status, attempt=fire.attempt,
            result=result, error=error,
        )
        if self._on_run is not None:
            try:
                await self._on_run(run)
            except Exception:  # noqa: BLE001 — the run itself is done and recorded
                _log.warning("scheduler: on_run failed for job %r", job.id, exc_info=True)
        return run

    def tools(self, *, agent: str, **limits: Any) -> builtins.list[Any]:
        """Tools that let ``agent`` schedule follow-ups for the user it
        is talking to. See :func:`loomflow.schedule.scheduling_tools`."""
        from .tools import scheduling_tools

        return scheduling_tools(self, agent=agent, **limits)


def _resume_at(job: ScheduledJob, now: datetime) -> datetime | None:
    """Where a job turned back on picks up: its next time after now
    (a one-time job whose time passed runs now)."""
    if job.at is not None:
        return job.next_run_at
    return _jobs.next_after(job, now)
