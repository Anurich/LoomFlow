"""Cron expressions: parsing, and when one fires next.

Five fields, ``minute hour day-of-month month day-of-week``, as in
Vixie cron (the cron on most Linux machines):

* ``*``, a number, a range ``1-5``, a step ``*/15`` or ``1-30/5`` or
  ``5/15``, and comma lists of those, ``1,15,30``;
* month names ``jan``-``dec`` and day names ``sun``-``sat``, any case;
  day-of-week ``0`` and ``7`` are both Sunday;
* the shortcuts ``@hourly``, ``@daily`` (``@midnight``), ``@weekly``,
  ``@monthly`` and ``@yearly`` (``@annually``).

Day-of-month and day-of-week combine as in Vixie cron: if either field
starts with ``*``, a day must match both; otherwise it must match
either. So ``0 9 1 * mon`` is the 1st of the month *and* every Monday,
and ``0 9 */2 * mon`` is Mondays that fall on an odd date.

Times are wall-clock times in the schedule's time zone. When the clocks
go forward, a time that doesn't exist that day fires an hour later
(``30 2 * * *`` in Europe/Berlin fires at 03:30 on the last Sunday of
March). When they go back, a time that happens twice fires once, the
first time; a schedule whose hour field starts with ``*`` (``*/15 * * *
*``, ``0 * * * *``) keeps firing through both passes of the repeated
hour, as Vixie cron does.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

__all__ = ["CronError", "CronSchedule"]

_MONTHS = {
    name: number
    for number, name in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
        start=1,
    )
}
_DAYS = {name: number for number, name in enumerate(["sun", "mon", "tue", "wed", "thu", "fri", "sat"])}
_SHORTCUTS = {
    "@hourly": "0 * * * *",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@weekly": "0 0 * * 0",
    "@monthly": "0 0 1 * *",
    "@yearly": "0 0 1 1 *",
    "@annually": "0 0 1 1 *",
}
_PART = re.compile(r"(\*|[0-9a-z]+(?:-[0-9a-z]+)?)(?:/([0-9]+))?\Z")

#: How far ahead :meth:`CronSchedule.next_after` looks before deciding
#: the expression never fires (``0 0 30 2 *``, February 30th). Long
#: enough for any real date: Feb 29 on a Monday recurs within 28 years.
_HORIZON = timedelta(days=366 * 30)
#: Clock changes shift a wall time by at most this much (2 hours has
#: happened; 1 hour is usual), so the search looks this far back
#: before ``after`` and this far past the first candidate.
_SHIFT = timedelta(hours=3)


class CronError(ValueError):
    """A cron expression that can't be parsed, or never fires."""


def _number(token: str, names: dict[str, int], what: str) -> int:
    if token.isdigit():
        return int(token)
    if token in names:
        return names[token]
    raise CronError(f"bad {what} {token!r}")


def _field(text: str, low: int, high: int, names: dict[str, int], what: str) -> frozenset[int]:
    values: set[int] = set()
    for part in text.split(","):
        match = _PART.match(part)
        if match is None:
            raise CronError(f"bad {what} field {text!r}")
        span, step_text = match.group(1), match.group(2)
        step = int(step_text) if step_text else 1
        if step < 1:
            raise CronError(f"the step in {what} field {text!r} must be at least 1")
        if span == "*":
            start, end = low, high
        elif "-" in span:
            first, last = span.split("-", 1)
            start, end = _number(first, names, what), _number(last, names, what)
        else:
            start = _number(span, names, what)
            end = high if step_text else start
        if not (low <= start <= high and low <= end <= high):
            raise CronError(f"{what} field {text!r} is outside {low}-{high}")
        if start > end:
            raise CronError(f"{what} range {start}-{end} in {text!r} runs backwards")
        values.update(range(start, end + 1, step))
    return frozenset(values)


def _wall(instant: datetime, zone: ZoneInfo) -> datetime:
    # Through UTC: ``astimezone`` into the zone a datetime already has
    # returns it unchanged, so a time in a gap would read back as itself.
    return instant.astimezone(UTC).astimezone(zone).replace(tzinfo=None, fold=0)


class CronSchedule:
    """A cron expression in a time zone.

    ``CronSchedule("0 9 * * mon-fri", "Europe/Berlin").next_after(now)``
    is the next weekday 09:00 in Berlin after ``now``, as a UTC
    datetime. Raises :class:`CronError` for an expression it can't
    parse, or a time zone it doesn't know.
    """

    __slots__ = (
        "_day_and",
        "_doms",
        "_dows",
        "_hours",
        "_minutes",
        "_months",
        "_periodic",
        "_zone",
        "expression",
        "timezone",
    )

    def __init__(self, expression: str, timezone: str = "UTC") -> None:
        self.expression = expression
        self.timezone = timezone
        text = " ".join(expression.lower().split())
        fields = _SHORTCUTS.get(text, text).split(" ")
        if len(fields) != 5:
            raise CronError(
                f"cron expression {expression!r} needs 5 fields: "
                "minute hour day-of-month month day-of-week"
            )
        minute, hour, dom, month, dow = fields
        self._minutes = _field(minute, 0, 59, {}, "minute")
        self._hours = _field(hour, 0, 23, {}, "hour")
        self._doms = _field(dom, 1, 31, {}, "day-of-month")
        self._months = _field(month, 1, 12, _MONTHS, "month")
        self._dows = frozenset(0 if d == 7 else d for d in _field(dow, 0, 7, _DAYS, "day-of-week"))
        self._day_and = dom.startswith("*") or dow.startswith("*")
        self._periodic = hour.startswith("*")
        if not isinstance(timezone, str) or not timezone:
            raise CronError(f"unknown time zone {timezone!r}")
        try:
            self._zone = ZoneInfo(timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise CronError(f"unknown time zone {timezone!r}") from exc

    def __repr__(self) -> str:
        return f"CronSchedule({self.expression!r}, {self.timezone!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CronSchedule):
            return NotImplemented
        return (self.expression, self.timezone) == (other.expression, other.timezone)

    def __hash__(self) -> int:
        return hash((self.expression, self.timezone))

    # ---- matching -----------------------------------------------------------

    def _day_matches(self, day: datetime) -> bool:
        dom_ok = day.day in self._doms
        dow_ok = day.isoweekday() % 7 in self._dows
        return (dom_ok and dow_ok) if self._day_and else (dom_ok or dow_ok)

    def _next_wall_match(self, wall: datetime, limit: datetime) -> datetime | None:
        """The first wall-clock minute at or after ``wall`` that matches."""
        while wall < limit:
            if wall.month not in self._months:
                if wall.month == 12:
                    wall = wall.replace(year=wall.year + 1, month=1, day=1, hour=0, minute=0)
                else:
                    wall = wall.replace(month=wall.month + 1, day=1, hour=0, minute=0)
            elif not self._day_matches(wall):
                wall = (wall + timedelta(days=1)).replace(hour=0, minute=0)
            elif wall.hour not in self._hours:
                wall = (wall + timedelta(hours=1)).replace(minute=0)
            elif wall.minute not in self._minutes:
                wall += timedelta(minutes=1)
            else:
                return wall
        return None

    def _instants(self, wall: datetime) -> list[datetime]:
        """The moments a matching wall-clock minute fires at."""
        first = wall.replace(tzinfo=self._zone, fold=0)
        instants = [first.astimezone(UTC)]
        if self._periodic:
            second = wall.replace(tzinfo=self._zone, fold=1)
            # A time that happens twice (the clocks went back): both
            # folds name a real moment that reads back as ``wall``. In
            # a gap (the clocks went forward) they don't.
            if (
                second.utcoffset() != first.utcoffset()
                and _wall(first, self._zone) == wall
                and _wall(second, self._zone) == wall
            ):
                instants.append(second.astimezone(UTC))
        return instants

    # ---- next ---------------------------------------------------------------

    def next_after(self, after: datetime) -> datetime:
        """The first moment the schedule fires strictly after ``after``
        (a timezone-aware datetime), as a UTC datetime.

        Raises :class:`CronError` for an expression that never fires
        (``0 0 30 2 *``).
        """
        if after.tzinfo is None:
            raise ValueError("after must be timezone-aware")
        after = after.astimezone(UTC)
        start = _wall(after, self._zone).replace(second=0, microsecond=0)
        # Start a little before: when the clocks went forward, a wall
        # time before ``after``'s can fire after it (02:30 fires 03:30).
        wall = start - _SHIFT
        limit = start + _HORIZON
        best: datetime | None = None
        while True:
            found = self._next_wall_match(wall, limit)
            if found is None:
                break
            for instant in self._instants(found):
                if instant > after and (best is None or instant < best):
                    best = instant
            if best is not None:
                # Keep looking a little past the first candidate: a
                # later wall time can still be an earlier moment
                # around a clock change.
                limit = min(limit, found + _SHIFT)
            wall = found + timedelta(minutes=1)
        if best is None:
            raise CronError(f"cron expression {self.expression!r} never fires")
        return best
