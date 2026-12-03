"""Scheduled jobs: what they are, and the rules for running them.

Everything here is plain data and pure functions, shared by every
store. A store only has to read a job, and write it back if nobody
changed it in between (compare-and-set on ``rev``); who gets to run a
due job, what a crash leaves behind and when a failure is retried are
decided here, once.

A job has at most one run going at a time (its ``fire``). While a run
holds the job it renews a lease; if its process dies, the lease runs
out and the next poll, on any server, takes the run over with the same
idempotency key, so the agent continues where it stopped instead of
starting again.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import BaseModel, Field

from .cron import CronSchedule

__all__ = ["Fire", "JobRun", "ScheduledJob"]

RunStatus = Literal["finished", "paused", "failed", "missed", "cancelled"]

#: Runs kept in ``ScheduledJob.history`` (newest last).
HISTORY_LIMIT = 20
#: Longest wait before retrying a failed run.
_MAX_BACKOFF = timedelta(hours=1)


class JobRun(BaseModel):
    """One run of a job, as kept in its history."""

    fire_at: datetime
    """When the run was due."""
    status: RunStatus
    """``finished``; ``paused`` (waiting for a person's approval, see
    ``pause_for_approval``); ``failed``; ``missed`` (too late to run,
    see ``catch_up``); ``cancelled`` (the job was turned off before a
    retry)."""
    started_at: datetime | None = None
    finished_at: datetime
    attempt: int = 1
    session_id: str | None = None
    error: str | None = None
    """The exception, for a failed run (type and message)."""
    retry_at: datetime | None = None
    """For a failed run that will be tried again: when."""


class Fire(BaseModel):
    """The run a job has going, or waiting to be retried."""

    fire_at: datetime
    """When it was due. With the job's id it names the run: a retry or
    a takeover uses the same idempotency key."""
    attempt: int = 1
    owner: str | None = None
    """The process running it; ``None`` while waiting for a retry."""
    lease_until: datetime
    """With an owner: when the lease runs out unless renewed. Without:
    when to retry."""
    started_at: datetime | None = None


class ScheduledJob(BaseModel):
    """A prompt to run on an agent at set times, for a user."""

    id: str
    target: str
    """The name the agent was registered under (``Scheduler.register``)."""
    prompt: str
    label: str | None = None
    """What the job is, in a few words, for people reading a list."""
    user_id: str | None = None
    session_id: str | None = None
    """Run every time in this session (it keeps the conversation), or a
    new session per run when ``None``."""

    cron: str | None = None
    every_s: float | None = None
    at: datetime | None = None
    timezone: str = "UTC"
    anchor: datetime | None = None
    """For ``every``: the moment the intervals count from."""

    catch_up_s: float | None = None
    """How late a run may start: ``None`` for any lateness (after the
    servers were down, the job runs once as soon as one is back),
    otherwise a run more than this many seconds late is skipped."""
    max_attempts: int = 3
    enabled: bool = True
    created_by: Literal["app", "agent"] = "app"
    created_at: datetime
    updated_at: datetime

    next_run_at: datetime | None = None
    """The next time it's due; ``None`` once a one-time job has run."""
    fire: Fire | None = None
    history: list[JobRun] = Field(default_factory=list)

    rev: int = Field(default=0, exclude=True)
    """The store's version of the row, for compare-and-set."""

    @property
    def wake_at(self) -> datetime | None:
        """When the scheduler next needs to look at this job."""
        if self.fire is not None:
            return self.fire.lease_until
        return self.next_run_at if self.enabled else None

    @property
    def last_run(self) -> JobRun | None:
        return self.history[-1] if self.history else None

    def schedule_text(self) -> str:
        """``cron 0 9 * * mon (Europe/Berlin)``, ``every 900s``,
        ``once at 2026-12-24T08:00:00+00:00``."""
        if self.cron is not None:
            return f"cron {self.cron} ({self.timezone})"
        if self.every_s is not None:
            return f"every {self.every_s:g}s"
        assert self.at is not None
        return f"once at {self.at.isoformat()}"


# ---------------------------------------------------------------------------
# Schedule arithmetic
# ---------------------------------------------------------------------------


def next_after(job: ScheduledJob, after: datetime) -> datetime | None:
    """The job's first due time strictly after ``after``; ``None`` for
    a one-time job whose time has passed."""
    if job.cron is not None:
        return CronSchedule(job.cron, job.timezone).next_after(after)
    if job.every_s is not None:
        anchor = job.anchor or job.created_at
        if after < anchor:
            return anchor
        step = timedelta(seconds=job.every_s)
        count = int((after - anchor) / step) + 1
        due = anchor + count * step
        while due <= after:  # float rounding
            due += step
        return due
    return None


def first_run_at(job: ScheduledJob, now: datetime) -> datetime | None:
    if job.at is not None:
        return job.at
    return next_after(job, now)


def _backoff(attempt: int) -> timedelta:
    """30s, 2m, 8m, 32m, then an hour."""
    return min(timedelta(seconds=30 * 4 ** (attempt - 1)), _MAX_BACKOFF)


def _record(job: ScheduledJob, run: JobRun) -> list[JobRun]:
    return [*job.history, run][-HISTORY_LIMIT:]


# ---------------------------------------------------------------------------
# Transitions. Each returns the job as it should be written back, or
# ``None`` when there is nothing to change. They never mutate ``job``.
# ---------------------------------------------------------------------------


def claim(
    job: ScheduledJob, *, now: datetime, owner: str, lease: timedelta
) -> tuple[ScheduledJob, bool] | None:
    """Take what's due on ``job`` for ``owner``.

    Returns ``(job, run)``: the job to write back, and whether ``owner``
    now has a run to do (its ``fire``). ``run`` is False when the claim
    only tidied up: a run skipped as missed, or a retry dropped because
    the job was turned off or ran out of attempts. ``None`` when
    nothing is due.
    """
    changed = False
    fire = job.fire
    if fire is not None:
        if fire.lease_until > now:
            return None  # running elsewhere, or a retry that isn't due yet
        if not job.enabled:
            dropped = JobRun(
                fire_at=fire.fire_at,
                status="cancelled",
                attempt=fire.attempt,
                finished_at=now,
                error="the job was turned off before the run could be retried",
            )
            return job.model_copy(update={"fire": None, "history": _record(job, dropped)}), False
        attempt = fire.attempt + 1
        if attempt <= job.max_attempts:
            taken = Fire(
                fire_at=fire.fire_at,
                attempt=attempt,
                owner=owner,
                lease_until=now + lease,
                started_at=now,
            )
            return job.model_copy(update={"fire": taken}), True
        # Its process died on the last attempt: give up on this run.
        gave_up = JobRun(
            fire_at=fire.fire_at,
            status="failed",
            attempt=fire.attempt,
            started_at=fire.started_at,
            finished_at=now,
            error=f"gave up after {fire.attempt} attempts (the process running it stopped)",
        )
        job = job.model_copy(update={"fire": None, "history": _record(job, gave_up)})
        changed = True
        # ... and fall through: the next scheduled run may be due.

    if not job.enabled or job.next_run_at is None or job.next_run_at > now:
        return (job, False) if changed else None

    due = job.next_run_at
    following = next_after(job, now)
    late = (now - due).total_seconds()
    if job.catch_up_s is not None and late > job.catch_up_s:
        missed = JobRun(
            fire_at=due,
            status="missed",
            finished_at=now,
            error=f"{late:.0f}s late; catch_up allows {job.catch_up_s:.0f}s",
        )
        return job.model_copy(
            update={"next_run_at": following, "history": _record(job, missed)}
        ), False
    taken = Fire(fire_at=due, attempt=1, owner=owner, lease_until=now + lease, started_at=now)
    return job.model_copy(update={"fire": taken, "next_run_at": following}), True


def renew(job: ScheduledJob, *, owner: str, now: datetime, lease: timedelta) -> ScheduledJob | None:
    """Extend ``owner``'s lease; ``None`` when it no longer holds the job."""
    if job.fire is None or job.fire.owner != owner:
        return None
    return job.model_copy(
        update={"fire": job.fire.model_copy(update={"lease_until": now + lease})}
    )


def finish(
    job: ScheduledJob,
    *,
    owner: str,
    now: datetime,
    status: RunStatus,
    session_id: str | None = None,
    error: str | None = None,
) -> ScheduledJob | None:
    """Record how ``owner``'s run ended; ``None`` when it no longer holds
    the job (another process took the run over).

    A failed run is tried again later (with the same idempotency key,
    so finished steps replay) while attempts remain, unless the job's
    next scheduled run comes first.
    """
    fire = job.fire
    if fire is None or fire.owner != owner:
        return None
    run = JobRun(
        fire_at=fire.fire_at,
        status=status,
        started_at=fire.started_at,
        finished_at=now,
        attempt=fire.attempt,
        session_id=session_id,
        error=error,
    )
    if status == "failed" and job.enabled and fire.attempt < job.max_attempts:
        retry_at = now + _backoff(fire.attempt)
        if job.next_run_at is None or retry_at < job.next_run_at:
            waiting = fire.model_copy(update={"owner": None, "lease_until": retry_at})
            run = run.model_copy(update={"retry_at": retry_at})
            return job.model_copy(update={"fire": waiting, "history": _record(job, run)})
    return job.model_copy(update={"fire": None, "history": _record(job, run)})


def release(job: ScheduledJob, *, owner: str, now: datetime) -> ScheduledJob | None:
    """Give ``owner``'s run back without counting the attempt (the
    scheduler is shutting down): any server can take it over now."""
    fire = job.fire
    if fire is None or fire.owner != owner:
        return None
    back = fire.model_copy(
        update={"owner": None, "lease_until": now, "attempt": max(fire.attempt - 1, 0)}
    )
    return job.model_copy(update={"fire": back})


def utcnow() -> datetime:
    return datetime.now(UTC)
