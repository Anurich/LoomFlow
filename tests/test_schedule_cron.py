"""Cron parsing and next-fire times, checked against a brute-force walk."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from loomflow.schedule.cron import CronError, CronSchedule

BERLIN = ZoneInfo("Europe/Berlin")
NEW_YORK = ZoneInfo("America/New_York")


def _utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)  # type: ignore[misc]


def _local(zone: ZoneInfo, *args: int, fold: int = 0) -> datetime:
    return datetime(*args, tzinfo=zone, fold=fold).astimezone(UTC)  # type: ignore[misc]


def _fires(expr: str, tz: str, after: datetime, n: int) -> list[datetime]:
    cron = CronSchedule(expr, tz)
    out = []
    for _ in range(n):
        after = cron.next_after(after)
        out.append(after)
    return out


# ---- parsing ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("expr", "field", "expected"),
    [
        ("*/15 * * * *", "_minutes", {0, 15, 30, 45}),
        ("5/20 * * * *", "_minutes", {5, 25, 45}),
        ("1-10/3 * * * *", "_minutes", {1, 4, 7, 10}),
        ("0,30,59 * * * *", "_minutes", {0, 30, 59}),
        ("0 9-17 * * *", "_hours", {9, 10, 11, 12, 13, 14, 15, 16, 17}),
        ("0 0 * jan,JUL-sep *", "_months", {1, 7, 8, 9}),
        ("0 0 * * mon-fri", "_dows", {1, 2, 3, 4, 5}),
        ("0 0 * * 5-7", "_dows", {5, 6, 0}),
        ("0 0 * * 7", "_dows", {0}),
        ("0 0 * * SUN", "_dows", {0}),
    ],
)
def test_fields_parse_like_vixie_cron(expr: str, field: str, expected: set[int]) -> None:
    assert getattr(CronSchedule(expr), field) == frozenset(expected)


@pytest.mark.parametrize(
    ("shortcut", "same_as"),
    [
        ("@hourly", "0 * * * *"),
        ("@daily", "0 0 * * *"),
        ("@midnight", "0 0 * * *"),
        ("@weekly", "0 0 * * 0"),
        ("@monthly", "0 0 1 * *"),
        ("@yearly", "0 0 1 1 *"),
        ("@ANNUALLY", "0 0 1 1 *"),
    ],
)
def test_shortcuts(shortcut: str, same_as: str) -> None:
    after = _utc(2026, 12, 3, 10, 7)
    assert _fires(shortcut, "UTC", after, 5) == _fires(same_as, "UTC", after, 5)


@pytest.mark.parametrize(
    "expr",
    [
        "* * * *",
        "* * * * * *",
        "60 * * * *",
        "* 24 * * *",
        "* * 0 * *",
        "* * 32 * *",
        "* * * 13 *",
        "* * * * 8",
        "*/0 * * * *",
        "5-1 * * * *",
        "* * * * mon-sun",
        "a * * * *",
        "1,,2 * * * *",
        "* * * foo *",
        "-1 * * * *",
        "",
    ],
)
def test_bad_expressions_are_rejected(expr: str) -> None:
    with pytest.raises(CronError):
        CronSchedule(expr)


def test_an_unknown_time_zone_is_rejected() -> None:
    with pytest.raises(CronError, match="time zone"):
        CronSchedule("0 9 * * *", "Mars/Olympus_Mons")
    with pytest.raises(CronError, match="time zone"):
        CronSchedule("0 9 * * *", "")


def test_an_expression_that_never_fires_says_so() -> None:
    cron = CronSchedule("0 0 30 2 *")
    with pytest.raises(CronError, match="never fires"):
        cron.next_after(_utc(2026, 1, 1))


def test_after_must_be_timezone_aware() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        CronSchedule("* * * * *").next_after(datetime(2026, 1, 1))  # noqa: DTZ001


# ---- plain next-fire times -----------------------------------------------------


def test_next_is_strictly_after() -> None:
    cron = CronSchedule("0 9 * * *")
    assert cron.next_after(_utc(2026, 12, 3, 9, 0)) == _utc(2026, 12, 4, 9, 0)
    assert cron.next_after(_utc(2026, 12, 3, 8, 59, 59)) == _utc(2026, 12, 3, 9, 0)


def test_weekdays_in_a_time_zone() -> None:
    # Thursday 2026-12-03, 10:00 in Berlin (UTC+1 in winter).
    after = _local(BERLIN, 2026, 12, 3, 10, 0)
    assert _fires("0 9 * * mon-fri", "Europe/Berlin", after, 3) == [
        _local(BERLIN, 2026, 12, 4, 9, 0),
        _local(BERLIN, 2026, 12, 7, 9, 0),
        _local(BERLIN, 2026, 12, 8, 9, 0),
    ]


def test_day_of_month_or_day_of_week_when_both_are_set() -> None:
    # The 1st of the month and every Monday (Vixie cron's OR rule).
    after = _utc(2027, 1, 30)
    assert _fires("0 9 1 * mon", "UTC", after, 3) == [
        _utc(2027, 2, 1, 9),  # a Monday and the 1st
        _utc(2027, 2, 8, 9),
        _utc(2027, 2, 15, 9),
    ]
    assert _fires("0 9 15 * fri", "UTC", _utc(2026, 12, 3), 3) == [
        _utc(2026, 12, 4, 9),  # Friday
        _utc(2026, 12, 11, 9),  # Friday
        _utc(2026, 12, 15, 9),  # the 15th, a Tuesday
    ]


def test_a_starred_day_field_means_both_must_match() -> None:
    # */2 starts with *: odd dates AND Mondays.
    fires = _fires("0 9 */2 * mon", "UTC", _utc(2026, 12, 1), 4)
    assert all(f.weekday() == 0 and f.day % 2 == 1 for f in fires)
    assert fires[0] == _utc(2026, 12, 7, 9)


def test_leap_day() -> None:
    assert _fires("0 0 29 2 *", "UTC", _utc(2026, 1, 1), 2) == [
        _utc(2028, 2, 29),
        _utc(2032, 2, 29),
    ]
    # Starting on a leap day doesn't trip over the search limit.
    assert CronSchedule("0 0 29 2 *").next_after(_utc(2096, 2, 29, 1)) == _utc(2104, 2, 29)


def test_half_hour_offset_zone() -> None:
    kolkata = ZoneInfo("Asia/Kolkata")
    after = _utc(2026, 12, 3)
    assert CronSchedule("0 9 * * *", "Asia/Kolkata").next_after(after) == datetime(
        2026, 12, 3, 9, tzinfo=kolkata
    ).astimezone(UTC)


# ---- clock changes ------------------------------------------------------------
# Europe/Berlin: 2026-03-29 02:00 CET -> 03:00 CEST (02:xx doesn't exist),
#                2026-10-25 03:00 CEST -> 02:00 CET (02:xx happens twice).


def test_a_time_that_does_not_exist_fires_an_hour_later() -> None:
    after = _local(BERLIN, 2026, 3, 28, 12, 0)
    assert _fires("30 2 * * *", "Europe/Berlin", after, 2) == [
        _local(BERLIN, 2026, 3, 29, 3, 30),  # 01:30 UTC
        _local(BERLIN, 2026, 3, 30, 2, 30),
    ]
    assert _local(BERLIN, 2026, 3, 29, 3, 30) == _utc(2026, 3, 29, 1, 30)


def test_a_time_that_does_not_exist_fires_even_after_the_jump() -> None:
    # 03:05 CEST, just after the jump: 02:30 (now 03:30) is still ahead.
    after = _local(BERLIN, 2026, 3, 29, 3, 5)
    assert CronSchedule("30 2 * * *", "Europe/Berlin").next_after(after) == _utc(2026, 3, 29, 1, 30)


def test_a_time_that_happens_twice_fires_once() -> None:
    after = _local(BERLIN, 2026, 10, 24, 12, 0)
    assert _fires("30 2 * * *", "Europe/Berlin", after, 2) == [
        _utc(2026, 10, 25, 0, 30),  # 02:30 CEST, the first one
        _utc(2026, 10, 26, 1, 30),  # 02:30 CET the next day
    ]


def test_hourly_keeps_firing_through_the_repeated_hour() -> None:
    after = _utc(2026, 10, 24, 22, 30)
    assert _fires("0 * * * *", "Europe/Berlin", after, 5) == [
        _utc(2026, 10, 24, 23),  # 01:00 CEST
        _utc(2026, 10, 25, 0),  # 02:00 CEST
        _utc(2026, 10, 25, 1),  # 02:00 CET
        _utc(2026, 10, 25, 2),  # 03:00 CET
        _utc(2026, 10, 25, 3),
    ]


def test_every_15_minutes_through_both_clock_changes_in_new_york() -> None:
    # Spring: 2026-03-08 02:00 EST -> 03:00 EDT. Fall: 2026-11-01 02:00 EDT -> 01:00 EST.
    for start in (_utc(2026, 3, 8, 5), _utc(2026, 11, 1, 4)):
        fires = _fires("*/15 * * * *", "America/New_York", start, 16)
        gaps = {b - a for a, b in zip(fires, fires[1:], strict=False)}
        assert gaps == {timedelta(minutes=15)}, fires


def test_every_2_hours_does_not_fire_in_the_spring_gap() -> None:
    # 02:00 doesn't exist that night; 0 */2 fires at 00:00, then 03:00
    # (the made-up 02:00), then 04:00.
    after = _local(NEW_YORK, 2026, 3, 7, 23, 0)
    assert _fires("0 */2 * * *", "America/New_York", after, 3) == [
        _local(NEW_YORK, 2026, 3, 8, 0, 0),
        _utc(2026, 3, 8, 7),  # 03:00 EDT
        _local(NEW_YORK, 2026, 3, 8, 4, 0),
    ]


# ---- against a brute-force walk ----------------------------------------------


def _brute_next(cron: CronSchedule, after: datetime, days: int) -> datetime | None:
    """Every wall-clock minute from a little before ``after``: the
    earliest moment a matching one fires at."""
    zone = ZoneInfo(cron.timezone)
    wall = after.astimezone(zone).replace(tzinfo=None, second=0, microsecond=0) - timedelta(hours=3)
    end = wall + timedelta(days=days)
    best = None
    while wall < end:
        if wall.month not in cron._months:  # skip a whole day: nothing in it can match
            wall = (wall + timedelta(days=1)).replace(hour=0, minute=0)
            continue
        if (
            wall.minute in cron._minutes
            and wall.hour in cron._hours
            and wall.month in cron._months
            and cron._day_matches(wall)
        ):
            for instant in cron._instants(wall):
                if instant > after and (best is None or instant < best):
                    best = instant
            if best is not None and wall > best.astimezone(zone).replace(tzinfo=None) + timedelta(
                hours=3
            ):
                break
        wall += timedelta(minutes=1)
    return best


_EXPRESSIONS = [
    "* * * * *",
    "*/7 * * * *",
    "0 * * * *",
    "30 2 * * *",
    "15 1,2,3 * * *",
    "0 */2 * * *",
    "*/20 2 * * *",
    "0 9 * * mon-fri",
    "45 23 * * sun",
    "0 0 1 * *",
    "0 12 1 * mon",
    "0 3 */2 * *",
    "0 0 * 3,10 *",
    "59 1 * * *",
]
_ZONES = ["UTC", "Europe/Berlin", "America/New_York", "Asia/Kolkata", "Australia/Lord_Howe"]
# Instants near the 2026 clock changes of those zones, and ordinary ones.
_AROUND = [
    _utc(2026, 3, 29, 0, 50),  # Berlin spring
    _utc(2026, 10, 25, 0, 10),  # Berlin fall
    _utc(2026, 3, 8, 6, 40),  # New York spring
    _utc(2026, 11, 1, 5, 20),  # New York fall
    _utc(2026, 4, 4, 14, 45),  # Lord Howe (30-minute change) fall
    _utc(2026, 10, 3, 15, 10),  # Lord Howe spring
    _utc(2026, 7, 15, 12, 0),
    _utc(2026, 12, 31, 23, 59),
]


@pytest.mark.parametrize("tz", _ZONES)
def test_matches_a_brute_force_walk(tz: str) -> None:
    rng = random.Random(f"cron-{tz}")
    checked = 0
    for expr in _EXPRESSIONS:
        cron = CronSchedule(expr, tz)
        for base in _AROUND:
            after = base + timedelta(minutes=rng.randint(-150, 150), seconds=rng.randint(0, 59))
            expected = _brute_next(cron, after, days=400)
            assert expected is not None
            assert cron.next_after(after) == expected, (expr, tz, after)
            checked += 1
    assert checked == len(_EXPRESSIONS) * len(_AROUND)


def test_consecutive_fires_never_repeat_or_go_backwards() -> None:
    for tz in _ZONES:
        for expr in _EXPRESSIONS:
            fires = _fires(expr, tz, _utc(2026, 3, 1), 60)
            assert fires == sorted(set(fires)), (expr, tz)
