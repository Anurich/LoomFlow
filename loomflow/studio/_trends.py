"""The strip over the runs list: runs, errors, cost and time per hour or
day, compared with the period before."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from ._html import e, fmt_cost, fmt_int, fmt_ms, plural

HOUR, DAY = 3600.0, 86400.0
RANGES: dict[str, tuple[str, float | None]] = {
    "24h": ("Last 24 hours", DAY), "7d": ("Last 7 days", 7 * DAY), "30d": ("Last 30 days", 30 * DAY),
    "all": ("All time", None),
}


@dataclass(frozen=True)
class Window:
    """The time the list covers: ``since`` and ``until`` (``None``: open),
    and where the period of the same length before it starts."""

    label: str
    since: float | None = None
    until: float | None = None
    previous: float | None = None


def window(range_key: str, start: float | None, end: float | None, now: float) -> Window:
    """What ``range=``, or ``from=`` and ``to=``, ask for."""
    if start is not None or end is not None:
        until = end if end is not None else now
        label = between(start, until) if start is not None else f"Before {moment(until)}"
        length = until - start if start is not None else 0.0
        return Window(label, start, end, start - length if start is not None and length > 0 else None)
    label, seconds = RANGES.get(range_key, RANGES["all"])
    if seconds is None:
        return Window(label)
    return Window(label, now - seconds, None, now - 2 * seconds)


def parse_time(value: str | None) -> float | None:
    """A ``from`` / ``to`` value: a local date or time
    (``2026-12-27T10:00``), or epoch seconds."""
    if not value:
        return None
    try:
        at = float(value)
    except ValueError:
        try:
            return datetime.fromisoformat(value).timestamp()
        except (ValueError, OverflowError, OSError):
            return None
    return at if 0 <= at < 1e11 else None


def as_param(at: float) -> str:
    """``at`` as :func:`parse_time` reads it, to the second."""
    text = datetime.fromtimestamp(at).isoformat(timespec="seconds")
    return text.removesuffix(":00")


def moment(at: float) -> str:
    when = datetime.fromtimestamp(at)
    day = f"{when:%b} {when.day}" + ("" if when.year == datetime.now().year else f", {when.year}")
    return day if (when.hour, when.minute) == (0, 0) else f"{day} {when:%H:%M}"


def between(start: float, end: float) -> str:
    a, b = datetime.fromtimestamp(start), datetime.fromtimestamp(end)
    if (a.hour, a.minute) == (0, 0) and a.date() + timedelta(days=1) == b.date() and (b.hour, b.minute) == (0, 0):
        return moment(start)
    return f"{moment(start)} to {b:%H:%M}" if a.date() == b.date() else f"{moment(start)} to {moment(end)}"


def _step(span: float) -> tuple[str, float]:
    for limit, unit, seconds in ((2 * HOUR, "5 minutes", 300.0), (8 * HOUR, "15 minutes", 900.0),
                                 (49 * HOUR, "hour", HOUR), (62 * DAY, "day", DAY), (400 * DAY, "week", 7 * DAY)):
        if span <= limit:
            return unit, seconds
    return "month", 30 * DAY


def edges(start: float, end: float) -> list[float]:
    """Times that cut ``start`` to ``end`` into 5 or 15 minutes, hours,
    days, weeks or months of the local clock: midnight is yours, not
    UTC's, and a day the clocks change has 23 or 25 hours. The first
    and the last are ``start`` and ``end`` themselves."""
    unit, seconds = _step(end - start)
    first = datetime.fromtimestamp(start).replace(second=0, microsecond=0)
    times = [start]
    if seconds < DAY:
        minutes = int(seconds // 60)
        at = first.replace(minute=first.minute - first.minute % minutes).timestamp() + seconds
        while at < end:
            if at > start:
                times.append(at)
            at += seconds
    else:
        day = first.replace(hour=0, minute=0)
        if unit == "week":
            day -= timedelta(days=day.weekday())
        elif unit == "month":
            day = day.replace(day=1)
        while True:
            if unit == "month":
                day = (day + timedelta(days=32)).replace(day=1)
            else:
                day += timedelta(days=7 if unit == "week" else 1)
            at = day.timestamp()
            if at >= end:
                break
            if at > start:
                times.append(at)
    return [*times, end]


def cutter(win: Window, now: float) -> Callable[[float, float], list[float]]:
    """:func:`edges` over the window, or over the runs there are when it
    has no start."""
    def cut(first: float, last: float) -> list[float]:
        start = win.since if win.since is not None else first
        end = win.until if win.until is not None else now if win.since is not None else max(last + 1, first + 1)
        return edges(start, max(end, start + 1))

    return cut


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

_HEIGHT = 34


def _bucket_name(start: float, unit: str) -> str:
    when = datetime.fromtimestamp(start)
    if unit in ("day", "week"):
        return ("Week of " if unit == "week" else "") + f"{when:%b} {when.day}"
    return f"{when:%b %Y}" if unit == "month" else f"{when:%b} {when.day} {when:%H:%M}"


def _tick(start: float, unit: str) -> str:
    when = datetime.fromtimestamp(start)
    return f"{when:%H:%M}" if unit in ("5 minutes", "15 minutes", "hour") else (
        f"{when:%b %Y}" if unit == "month" else f"{when:%b} {when.day}")


def _changed(now: str, before: str | None, up: bool) -> str:
    """The number, and how it compares, in words."""
    if before is None:
        return f"<strong>{e(now)}</strong>"
    if now == before:
        return f"<strong>{e(now)}</strong>, same as before"
    return f"<strong>{e(now)}</strong>, {'up' if up else 'down'} from {e(before)}"


def _share(part: int, total: int) -> str:
    return f"{100 * part / total:.1f}%" if total else "0%"


def _bars(
    trend: Sequence[Mapping[str, Any]],
    links: Sequence[str],
    names: Sequence[str],
    value: Callable[[Mapping[str, Any]], float],
    text: Callable[[Mapping[str, Any]], str],
    css: str,
    *,
    over: Callable[[Mapping[str, Any]], float] | None = None,
) -> str:
    """One column a bucket, each a link to its runs. ``over`` draws a
    second, paler column behind it with a line on top (the slowest 5%
    behind the median). Hidden from screen readers: the table under the
    strip has the same numbers and links."""
    top = max((max(value(b), over(b) if over else 0.0) for b in trend), default=0.0) or 1.0
    slot = 100 / len(trend)
    width = min(slot * 0.78, 7.0)
    parts = [f'<line class="axis" x1="0" x2="100%" y1="{_HEIGHT + 0.5}" y2="{_HEIGHT + 0.5}"/>']

    def column(amount: float, left: float, cls: str) -> str:
        height = max(amount / top * (_HEIGHT - 3), 2.0)
        return (f'<rect class="{cls}" x="{left:.2f}%" y="{_HEIGHT - height:.1f}" width="{width:.2f}%" '
                f'height="{height:.1f}"/>')

    for i, bucket in enumerate(trend):
        if not bucket["total"]:
            continue
        left = i * slot + (slot - width) / 2
        marks = ""
        if over is not None and over(bucket):
            tall = max(over(bucket) / top * (_HEIGHT - 3), 2.0)
            marks += column(over(bucket), left, "over") + (
                f'<rect class="cap" x="{left:.2f}%" y="{_HEIGHT - tall:.1f}" width="{width:.2f}%" height="1.5"/>')
        if value(bucket):
            marks += column(value(bucket), left, css)
        parts.append(
            f'<a href="{links[i]}" tabindex="-1"><title>{e(names[i])}: {e(text(bucket))}</title>'
            f'<rect class="hit" x="{i * slot:.2f}%" y="0" width="{slot:.2f}%" height="{_HEIGHT}"/>{marks}</a>')
    return f'<svg class="bars" width="100%" height="{_HEIGHT + 1}" aria-hidden="true">{"".join(parts)}</svg>'


def strip(
    data: Mapping[str, Any],
    win: Window,
    link: Callable[..., str],
    now: float,
) -> str:
    """The strip for the list's ``data`` (see ``list_traces``).
    ``link(**changes)`` is the list's address with some of its filters
    changed."""
    trend = data.get("trend") or []
    if not trend or not data["total"]:
        return ""
    before = data.get("previous")
    if before is not None and not before["total"]:
        before = None
    start, end = trend[0]["start"], trend[-1]["end"]
    unit, _ = _step(end - start)
    names = [_bucket_name(b["start"], unit) for b in trend]
    links = [link(range=None, **{"from": as_param(b["start"]), "to": as_param(b["end"])}) for b in trend]

    def was(show: Callable[[Mapping[str, Any]], str]) -> str | None:
        return show(before) if before is not None else None

    def rose(key: str) -> bool:
        return before is not None and (data[key] or 0) > (before[key] or 0)

    def error_rate(t: Mapping[str, Any]) -> str:
        return _share(t["errors"], t["total"])

    more_errors = before is not None and data["errors"] * before["total"] > before["errors"] * data["total"]
    median = _changed(fmt_ms(data["median_ms"]) or "n/a", was(lambda t: fmt_ms(t["median_ms"]) or "n/a"), rose("median_ms"))
    slow = _changed(fmt_ms(data["p95_ms"]) or "n/a", was(lambda t: fmt_ms(t["p95_ms"]) or "n/a"), rose("p95_ms"))
    panels = (
        ("Runs", link(), _changed(fmt_int(data["total"]), was(lambda t: fmt_int(t["total"])), rose("total")),
         _bars(trend, links, names, lambda b: b["total"], lambda b: plural(b["total"], "run"), "runs")),
        ("Errors", link(status="error"),
         _changed(error_rate(data), was(error_rate), more_errors),
         _bars(trend, links, names, lambda b: b["errors"],
               lambda b: f'{b["errors"]} of {plural(b["total"], "run")} failed, {error_rate(b)}', "errors")),
        ("Cost", link(sort="costliest"),
         _changed(fmt_cost(data["cost_usd"]), was(lambda t: fmt_cost(t["cost_usd"])), rose("cost_usd")),
         _bars(trend, links, names, lambda b: b["cost_usd"], lambda b: fmt_cost(b["cost_usd"]), "runs")),
        ("Median time", link(sort="slowest"),
         f"{median}<br>Slowest 5% over {slow}",
         _bars(trend, links, names, lambda b: b["median_ms"] or 0.0,
               lambda b: f'median {fmt_ms(b["median_ms"]) or "n/a"}, slowest 5% over {fmt_ms(b["p95_ms"]) or "n/a"}',
               "runs", over=lambda b: b["p95_ms"] or 0.0)),
    )
    last = "now" if win.until is None and win.since is not None else _tick(trend[-1]["start"], unit)
    ticks = f"<span>{e(_tick(start, unit))}</span><span>{e(last)}</span>"
    columns = "".join(
        f'<div class="trend"><div><h2><a href="{url}">{title}</a></h2><p>{words}</p></div><div>{bars}'
        f'<div class="ticks" aria-hidden="true">{ticks}</div></div></div>'
        for title, url, words, bars in panels
    )
    compared = ""
    if before is not None and win.since is not None and win.previous is not None:
        earlier = link(range=None, **{"from": as_param(win.previous), "to": as_param(win.since)})
        compared = f', compared with <a href="{earlier}">the same time before</a>'
    elif win.previous is not None:
        compared = ". No runs in the same time before to compare with"
    rows = "".join(
        f'<tr><td><a href="{links[i]}">{e(names[i])}</a></td><td class="num">{fmt_int(b["total"])}</td>'
        f'<td class="num">{fmt_int(b["errors"])}</td><td class="num">{error_rate(b)}</td>'
        f'<td class="num">{fmt_int(b["tool_errors"])}</td><td class="num">{e(fmt_cost(b["cost_usd"]))}</td>'
        f'<td class="num">{e(fmt_ms(b["median_ms"]))}</td><td class="num">{e(fmt_ms(b["p95_ms"]))}</td></tr>'
        for i, b in reversed(list(enumerate(trend))) if b["total"]
    )
    return f"""<details class="trends wide-open" data-part="trends"><summary>Trends</summary>
<section aria-label="Trends"><div class="trend-cols">{columns}</div>
<div class="trend-foot"><span>{e(win.label)}{compared}. One bar is {"an" if unit == "hour" else "a" if unit in ("day", "week", "month") else ""} {unit}: click it to see its runs.</span>
<details class="numbers"><summary>As a table</summary><div class="scroll"><table>
<thead><tr><th>From</th><th class="num">Runs</th><th class="num">Errors</th><th class="num">Share</th>
<th class="num">Failed tool calls</th><th class="num">Cost</th><th class="num">Median time</th>
<th class="num">Slowest 5% over</th></tr></thead><tbody>{rows}</tbody></table></div></details></div></section></details>"""
