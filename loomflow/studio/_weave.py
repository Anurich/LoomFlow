"""A run drawn as weaving: every agent is a thread along the time axis,
its model and tool calls are squares on it, and work handed to another
agent crosses over to that agent's thread. Large on a run's page, small
on its row of the runs list."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ._html import e, fmt_ms, plural

Span = Mapping[str, Any]

MAX_THREADS = 12
"""Threads drawn large; the rest are counted under them."""
MAX_DEEP = 4
"""Calls at the same time drawn beside each other on one thread."""
SMALL_WIDTH, SMALL_THREADS = 120, 4
_LINE, _PAD = 14, 9


@dataclass
class Thread:
    """One agent (or workflow), every time it ran."""

    name: str
    runs: list[Span] = field(default_factory=list)
    calls: list[Span] = field(default_factory=list)
    """What it did itself."""
    held: set[str] = field(default_factory=set)
    """Its calls that only waited for another agent."""


def _end(span: Span, now: float) -> float:
    return float(span.get("ended_at") or (now if span.get("status") == "running" else span["started_at"]))


def threads(spans: Sequence[Span]) -> tuple[list[Thread], list[tuple[Span, str, str]]]:
    """The threads in the order they start, and the hand-offs between
    them: ``(the agent's step, from thread, to thread)``."""
    by_id = {s["span_id"]: s for s in spans}
    found: dict[str, Thread] = {}
    crossings: list[tuple[Span, str, str]] = []

    def owner(span: Span) -> Span:
        """The agent a step belongs to: the nearest one over it."""
        seen: set[str] = set()
        while span["kind"] not in ("agent", "workflow") and span["span_id"] not in seen:
            seen.add(span["span_id"])
            over = by_id.get(span.get("parent_id") or "")
            if over is None:
                break
            span = over
        return span

    def thread_of(span: Span) -> Thread:
        name = str(owners[span["span_id"]]["name"])
        return found.setdefault(name, Thread(name))

    owners = {s["span_id"]: owner(s) for s in spans}
    for span in sorted(spans, key=lambda s: s["started_at"]):
        thread = thread_of(span)
        if owners[span["span_id"]] is span:
            if span["kind"] in ("agent", "workflow"):
                thread.runs.append(span)
            over = by_id.get(span.get("parent_id") or "")
            if over is not None and thread_of(over) is not thread:
                crossings.append((span, thread_of(over).name, thread.name))
                # The calls between the two agents only waited for it.
                passed: set[str] = set()
                while over is not None and over["kind"] not in ("agent", "workflow") and over["span_id"] not in passed:
                    passed.add(over["span_id"])
                    if over["kind"] != "turn":
                        thread_of(over).held.add(over["span_id"])
                    over = by_id.get(over.get("parent_id") or "")
        elif span["kind"] in ("model", "tool", "step"):
            thread.calls.append(span)
    return list(found.values()), crossings


def _look(span: Span) -> str:
    if span.get("status") in ("error", "denied"):
        return "k-error"
    return f"k-{e(span['kind'])}"


def words(spans: Sequence[Span]) -> str:
    """The same in words: ``3 model calls, 2 tool calls, 2 agents``."""
    kinds = [s["kind"] for s in spans]
    agents = len({s["name"] for s in spans if s["kind"] == "agent"})
    said = [plural(kinds.count("model"), "model call"), plural(kinds.count("tool"), "tool call")]
    if agents > 1:
        said.append(plural(agents, "agent"))
    if failed := sum(1 for s in spans if s["kind"] in ("model", "tool") and s.get("status") in ("error", "denied")):
        said.append(f"{failed} failed")
    return ", ".join(said)


# ---------------------------------------------------------------------------
# Large
# ---------------------------------------------------------------------------


def ticks(window: float) -> list[tuple[float, str]]:
    """Round times along ``window`` seconds: ``(share of it, label)``."""
    step = 10.0**-4
    while window / step > 6:
        for more in (2, 2.5, 2):  # 1, 2, 5, 10
            step *= more
            if window / step <= 6:
                break
    if window > 90:  # minutes and hours aren't counted in tens
        step = next((s for s in (30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0, 7200.0, 21600.0, 86400.0)
                     if window / s <= 6), step)
    return [(i * step / window, fmt_ms(i * step * 1000).replace(".0 ", " ") if i else "0")
            for i in range(int(window / step) + 1) if i * step / window < 0.96]


def _rows(calls: Sequence[Span], now: float, apart: float) -> tuple[dict[str, int], int]:
    """Which line of its thread each call goes on, so that calls made at
    the same time lie beside each other."""
    ends: list[float] = []
    row: dict[str, int] = {}
    for span in calls:
        free = next((i for i, end in enumerate(ends) if span["started_at"] >= end - apart), len(ends))
        if free >= MAX_DEEP:
            free = min(range(len(ends)), key=ends.__getitem__)
        if free == len(ends):
            ends.append(0.0)
        ends[free] = max(ends[free], _end(span, now))
        row[span["span_id"]] = free
    return row, max(len(ends), 1)


def large(
    spans: Sequence[Span], *, chosen: str | None, start: float, end: float, name: Callable[[Span], str],
    waited: Callable[[Span], float], link: Callable[..., str],
) -> str:
    """The run's own picture. Every square links to its step. It is
    hidden from screen readers: the steps under it say the same."""
    window = max(end - start, 1e-6)
    all_threads, crossings = threads(spans)
    shown = all_threads[:MAX_THREADS]

    def at(when: float) -> float:
        return min(max((when - start) / window * 100, 0.0), 100.0)

    names, marks, top = [], [], 0
    middle: dict[str, float] = {}
    for thread in shown:
        row, deep = _rows(thread.calls, end, window * 0.002)
        height = deep * _LINE + 2 * _PAD
        middle[thread.name] = top + height / 2
        first = thread.runs[0] if thread.runs else None
        label = e(thread.name)
        if first is not None:
            label = (f'<a href="{link(span=first["span_id"])}#s-{e(first["span_id"])}" data-step tabindex="-1"'
                     f'{" class=on" if any(r["span_id"] == chosen for r in thread.runs) else ""}>{label}</a>')
        names.append(f'<span style="height:{height}px" title="{e(thread.name)}">{label}</span>')
        for run in thread.runs:
            left, right = at(run["started_at"]), at(_end(run, end))
            marks.append(f'<i class="thread" style="left:{left:.2f}%;width:{max(right - left, 0.2):.2f}%;'
                         f'top:{middle[thread.name] - 0.5:.1f}px"></i>')
        drawn: set[tuple[int, int, str]] = set()
        for span in thread.calls:
            left, right = at(span["started_at"]), at(_end(span, end))
            if right - left < 0.1 and span["span_id"] != chosen:
                # Thousands of calls: one mark where they'd hide each other.
                spot = (row[span["span_id"]], int(left * 10), _look(span))
                if spot in drawn:
                    continue
                drawn.add(spot)
            y = top + _PAD + row[span["span_id"]] * _LINE + 2
            css = _look(span)
            if span["span_id"] in thread.held:
                css += " held"
            if span.get("status") == "running":
                css += " going"
            took = fmt_ms(span.get("duration_ms"))
            hatch = ""
            if (pause := waited(span)) and right > left:
                share = min(pause / 1000 / window * 100 / (right - left) * 100, 100)
                hatch = f'<i class="bar waited" style="width:{share:.1f}%"></i>'
            marks.append(
                f'<a class="{css}{" on" if span["span_id"] == chosen else ""}" data-step tabindex="-1" '
                f'href="{link(span=span["span_id"])}#s-{e(span["span_id"])}" title="{e(name(span))}{", " + e(took) if took else ""}" '
                f'style="left:{left:.2f}%;width:{right - left:.2f}%;top:{y}px">{hatch}</a>')
        top += height
    for span, source, target in crossings:
        if source in middle and target in middle:
            a, b = sorted((middle[source], middle[target]))
            for when in {span["started_at"], _end(span, end)} if span.get("ended_at") else {span["started_at"]}:
                marks.append(f'<i class="cross" style="left:{at(when):.2f}%;top:{a:.1f}px;height:{b - a:.1f}px"></i>')
    if len(all_threads) > MAX_THREADS:
        more = plural(len(all_threads) - MAX_THREADS, "more agent")
        names.append(f'<span class="faint" style="height:20px">{more}, in the steps below</span>')
    scale = "".join(f'<span style="left:{x * 100:.2f}%">{e(label)}</span>' for x, label in ticks(window))
    lines = "".join(f'<i class="tick" style="left:{x * 100:.2f}%"></i>' for x, _ in ticks(window))
    legend = "".join(
        f'<span><i class="knot {css}"></i>{word}</span>'
        for css, word, there in (
            ("k-model", "Model call", any(s["kind"] == "model" for s in spans)),
            ("k-tool", "Tool call", any(s["kind"] == "tool" for s in spans)),
            ("k-step", "Step", any(s["kind"] == "step" for s in spans)),
            ("k-error", "Failed", any(_look(s) == "k-error" for t in shown for s in t.calls)),
            ("waited", "Waited for approval", any(waited(s) for s in spans)),
        ) if there
    )
    return (f'<div class="weave" data-part="weave" aria-hidden="true"><div class="names">{"".join(names)}</div>'
            f'<div class="cloth" style="height:{top}px">{lines}{"".join(marks)}</div>'
            f'<div class="scale">{scale}</div><div class="legend">{legend}</div></div>')


# ---------------------------------------------------------------------------
# Small
# ---------------------------------------------------------------------------


def small(spans: Sequence[Span], now: float) -> str:
    """The same as a mark in the runs list, from left to right whatever
    the run took: its shape, not its length."""
    if not spans:
        return ""
    found, _ = threads(spans)
    start = min(s["started_at"] for s in spans)
    window = max(max(_end(s, now) for s in spans) - start, 1e-6)

    def at(when: float) -> int:
        return min(max(int((when - start) / window * SMALL_WIDTH), 0), SMALL_WIDTH)

    shown = found[:SMALL_THREADS]
    size, gap = (6, 2) if len(shown) > 1 else (8, 0)
    high = len(shown) * (size + gap) - gap
    parts = []
    for i, thread in enumerate(shown):
        y = i * (size + gap)
        for run in thread.runs:
            left = at(run["started_at"])
            parts.append(f'<rect class="thread" x="{left}" y="{y + size / 2 - 0.5:g}" '
                         f'width="{max(at(_end(run, now)) - left, 1)}" height="1"/>')
        # One column a pixel, so that a run of any length stays small.
        cells = [""] * SMALL_WIDTH
        rank = {"": 0, "k-step": 1, "k-model": 2, "k-tool": 3, "k-error": 4}
        for span in thread.calls:
            css = _look(span)
            if span["span_id"] in thread.held:
                continue
            left = min(at(span["started_at"]), SMALL_WIDTH - 3)
            for x in range(left, max(at(_end(span, now)), left + 3)):
                if x < SMALL_WIDTH and rank.get(css, 0) >= rank.get(cells[x], 0):
                    cells[x] = css
        x = 0
        while x < SMALL_WIDTH:
            stop = x
            while stop < SMALL_WIDTH and cells[stop] == cells[x]:
                stop += 1
            if cells[x]:
                parts.append(f'<rect class="{cells[x]}" x="{x}" y="{y}" width="{max(stop - x - 1, 1)}" height="{size}"/>')
            x = stop
    return (f'<svg class="shape" width="{SMALL_WIDTH}" height="{high}" role="img" aria-label="{e(words(spans))}">'
            f'<title>{e(words(spans))}</title>{"".join(parts)}</svg>')


__all__ = ["large", "small", "threads", "ticks", "words"]
