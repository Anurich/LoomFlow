"""Tools that let an agent schedule its own follow-ups.

::

    scheduler = Scheduler({"assistant": assistant})
    for t in scheduler.tools(agent="assistant"):
        assistant.add_tool(t)

The agent can then say "I'll check again tomorrow at 9" and mean it:
``schedule_task`` saves a job that runs the agent later, in the same
conversation, for the same user. Everything is scoped to the user of
the run that calls the tool (``user_id``): an agent can't see, add or
cancel another user's jobs, and it can only cancel the jobs it added,
not the ones your app set up. Limits (how many open tasks per user,
how often a repeat may run, how far ahead) bound what a confused or
manipulated model can do.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..core.context import get_run_context
from ..core.errors import ConfigError
from ..tools.registry import tool
from .cron import CronError, CronSchedule
from .jobs import ScheduledJob

if TYPE_CHECKING:
    from .scheduler import Scheduler

__all__ = ["scheduling_tools"]

#: Longest task text an agent may schedule, in characters.
MAX_TASK_LENGTH = 2000
_PROMPT_PREFIX = "Scheduled task (you set this up earlier, for this user): "


def _when(moment: datetime | None, zone: str) -> str:
    if moment is None:
        return "-"
    return moment.astimezone(ZoneInfo(zone)).strftime(f"%Y-%m-%d %H:%M ({zone})")


def _is_open(job: ScheduledJob) -> bool:
    return job.enabled and (job.next_run_at is not None or job.fire is not None)


def _task_text(job: ScheduledJob) -> str:
    text = job.prompt.removeprefix(_PROMPT_PREFIX)
    return text if len(text) <= 120 else text[:117] + "..."


def _shortest_gap(cron: CronSchedule, start: datetime, fires: int = 60) -> timedelta:
    previous = cron.next_after(start)
    gap = timedelta.max
    for _ in range(fires):
        following = cron.next_after(previous)
        gap = min(gap, following - previous)
        previous = following
    return gap


def scheduling_tools(
    scheduler: Scheduler,
    *,
    agent: str,
    max_tasks_per_user: int = 10,
    min_repeat_interval: timedelta = timedelta(hours=1),
    max_ahead: timedelta = timedelta(days=366),
    allow_repeat: bool = True,
) -> list[Any]:
    """``schedule_task``, ``list_scheduled_tasks`` and
    ``cancel_scheduled_task``, for the agent registered as ``agent``.

    Args:
        scheduler: Where the jobs go.
        agent: The name ``agent`` is registered under in ``scheduler``;
            scheduled tasks run on it.
        max_tasks_per_user: Open tasks the agent may have for one user.
        min_repeat_interval: How often a repeating task may run, at most.
        max_ahead: How far ahead a task may be set.
        allow_repeat: Whether the agent may set repeating tasks at all.
    """
    if max_tasks_per_user < 1:
        raise ConfigError("max_tasks_per_user must be at least 1")

    async def _mine(user_id: str | None) -> list[ScheduledJob]:
        return [
            job
            for job in await scheduler.store.list(user_id=user_id, all_users=False)
            if job.target == agent
        ]

    @tool
    async def schedule_task(
        task: str,
        in_minutes: int | None = None,
        at: str | None = None,
        repeat: str | None = None,
        timezone: str = "UTC",
    ) -> str:
        """Schedule a task for yourself to do later, for the user you're
        talking to: a follow-up, a reminder, a check you promised. When
        it's due you're run with the task as your prompt, in this same
        conversation. Write the task so it makes sense on its own then.

        Give exactly one of in_minutes, at or repeat.

        Args:
            task: What to do, e.g. "Check whether ACME paid invoice 1042;
                if not, draft a polite reminder."
            in_minutes: Run once, this many minutes from now.
            at: Run once at this date and time, ISO 8601, e.g.
                "2026-12-24T09:00:00+01:00" (without an offset it is
                read in `timezone`).
            repeat: Run repeatedly on this 5-field cron schedule, e.g.
                "0 9 * * mon" for 09:00 every Monday, in `timezone`.
            timezone: An IANA time zone such as "Europe/Berlin".
        """
        ctx = get_run_context()
        task = (task or "").strip()
        if not task:
            return "Not scheduled: the task is empty."
        if len(task) > MAX_TASK_LENGTH:
            return f"Not scheduled: the task is longer than {MAX_TASK_LENGTH} characters."
        if sum(x is not None for x in (in_minutes, at, repeat)) != 1:
            return "Not scheduled: give exactly one of in_minutes, at or repeat."
        try:
            zone = ZoneInfo(timezone)
        except (ZoneInfoNotFoundError, ValueError):
            return f"Not scheduled: unknown time zone {timezone!r}."
        open_tasks = [j for j in await _mine(ctx.user_id) if j.created_by == "agent" and _is_open(j)]
        if len(open_tasks) >= max_tasks_per_user:
            return (
                f"Not scheduled: this user already has {len(open_tasks)} open tasks "
                f"(the limit is {max_tasks_per_user}). Cancel one first."
            )
        now = scheduler._clock()
        kwargs: dict[str, Any] = {}
        if in_minutes is not None:
            if in_minutes < 1 or timedelta(minutes=in_minutes) > max_ahead:
                return f"Not scheduled: in_minutes must be 1 to {int(max_ahead.total_seconds() // 60)}."
            kwargs["at"] = now + timedelta(minutes=in_minutes)
        elif at is not None:
            try:
                moment = datetime.fromisoformat(at)
            except ValueError:
                return f"Not scheduled: {at!r} isn't an ISO 8601 date and time."
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=zone)
            if moment < now - timedelta(minutes=1):
                return f"Not scheduled: {_when(moment, timezone)} has passed (it's {_when(now, timezone)} now)."
            if moment > now + max_ahead:
                return f"Not scheduled: that is more than {max_ahead.days} days ahead."
            kwargs["at"] = moment
        else:
            if not allow_repeat:
                return "Not scheduled: repeating tasks aren't allowed here; schedule a single run."
            try:
                cron = CronSchedule(repeat or "", timezone)
                gap = _shortest_gap(cron, now)
            except CronError as exc:
                return f"Not scheduled: {exc}."
            if gap < min_repeat_interval:
                return (
                    f"Not scheduled: {repeat!r} runs every {gap}, more often than allowed "
                    f"(at most once every {min_repeat_interval})."
                )
            kwargs["cron"] = repeat
        job = await scheduler.add(
            agent,
            _PROMPT_PREFIX + task,
            user_id=ctx.user_id,
            session_id=ctx.session_id,
            label=task if len(task) <= 80 else task[:77] + "...",
            timezone=timezone,
            _created_by="agent",
            **kwargs,
        )
        repeats = f", then on {repeat!r}" if repeat is not None else ""
        return f"Scheduled {job.id}: first run {_when(job.next_run_at, timezone)}{repeats}."

    @tool
    async def list_scheduled_tasks() -> str:
        """List the scheduled tasks for the user you're talking to: the
        ones you set and the ones the app set up."""
        ctx = get_run_context()
        jobs = [j for j in await _mine(ctx.user_id) if _is_open(j)]
        if not jobs:
            return "No scheduled tasks."
        lines = []
        for job in jobs:
            last = job.last_run
            parts = [
                f"{job.id}: {_task_text(job)}",
                f"schedule: {job.schedule_text()}",
                f"next: {_when(job.next_run_at, job.timezone)}",
            ]
            if last is not None:
                parts.append(f"last run: {last.status}")
            if job.created_by != "agent":
                parts.append("set by the app (you can't cancel it)")
            lines.append(" | ".join(parts))
        return "\n".join(lines)

    @tool
    async def cancel_scheduled_task(task_id: str) -> str:
        """Cancel a scheduled task you set for the user you're talking to.

        Args:
            task_id: The id schedule_task or list_scheduled_tasks gave.
        """
        ctx = get_run_context()
        job = await scheduler.store.get(task_id, user_id=ctx.user_id)
        if job is None or job.target != agent:
            return f"No scheduled task {task_id!r} for this user."
        if job.created_by != "agent":
            return f"{task_id} was set up by the app; you can't cancel it."
        await scheduler.remove(task_id, user_id=ctx.user_id)
        return f"Cancelled {task_id}."

    return [schedule_task, list_scheduled_tasks, cancel_scheduled_task]
