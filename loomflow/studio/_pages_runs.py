"""The runs list: filters, trends, one line a run."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta
from typing import Any
from urllib.parse import quote, urlencode

from . import _trends, _weave
from ._html import (
    _options,
    current,
    e,
    first_line,
    fmt_cost,
    fmt_count,
    fmt_elapsed,
    fmt_int,
    fmt_ms,
    fmt_score,
    fmt_ts,
    href,
    plural,
    status_html,
)
from ._queries_runs import MENU
from ._trends import RANGES

SORT_LABELS = {
    "newest": "Newest first", "oldest": "Oldest first", "slowest": "Slowest first", "fastest": "Fastest first",
    "costliest": "Highest cost first", "cheapest": "Lowest cost first",
    "most-tokens": "Most tokens first", "fewest-tokens": "Fewest tokens first",
}
STATUS_LABELS = {
    "ok": "ok", "error": "error", "interrupted": "interrupted", "paused": "paused", "tool-errors": "failed tool calls",
    "running": "running", "stopped": "stopped reporting",
}


def list_query(filters: Mapping[str, Any], project: str | None) -> str:
    """The list's own address (its query string), for the pages it links
    to: they come back to it, and step through its runs."""
    clean = {k: v for k, v in {**filters, "project": project}.items() if v not in (None, "", False) and k != "page"}
    return urlencode(clean) or "sort=newest"


def _select(name: str, label: str, values: Sequence[tuple[str, str]], chosen: str | None) -> str:
    known = {v for v, _ in values}
    if chosen and chosen not in known:
        values = [(chosen, chosen), *values]
    options = "".join(
        f'<option value="{e(v)}"{" selected" if v == chosen else ""}>{e(text)}</option>' for v, text in values
    )
    first = f'<option value="">{e(label)}: any</option>' if name != "sort" else ""
    return (f'<label class="sr" for="f-{e(name)}">{e(label)}</label>'
            f'<select id="f-{e(name)}" name="{e(name)}">{first}{options}</select>')


def _filters_form(
    filters: Mapping[str, Any], options: Mapping[str, Sequence[str]], project: str | None,
    agent_labels: Mapping[str, str],
) -> str:
    kept = "".join(
        f'<input type="hidden" name="{k}" value="{e(v)}">'
        for k, v in (("project", project), *((k, filters.get(k)) for k in
                     ("range", "from", "to", "session", "version", "compare")))
        if v not in (None, "")
    )
    users = options.get("users", [])
    hint = "User" if len(users) < MENU else "Type a user"
    in_use = sum(1 for k in ("agent", "user", "model", "status", "problems", "unscored") if filters.get(k))
    agents = [(a, agent_labels.get(a, a)) for a in options.get("agents", [])]
    clear = href("/traces", project=project, compare=filters.get("compare"))
    return f"""<form class="filters run-filters" method="get" action="/traces" role="search">
{kept}
<label class="sr" for="f-q">Search runs</label>
<input id="f-q" type="search" name="q" value="{e(filters.get("q"))}" placeholder="Search inputs, replies, tool calls">
<details class="filter-more wide-open"><summary>Filters{f" ({in_use} on)" if in_use else ""}</summary>
<div class="filter-row">
{_select("agent", "Agent", agents, filters.get("agent"))}
{_select("status", "Status", list(STATUS_LABELS.items()), filters.get("status"))}
<label class="sr" for="f-user">User, or part of a name</label>
<input id="f-user" type="text" name="user" value="{e(filters.get("user"))}" placeholder="{hint}" list="f-users" autocomplete="off">
{_options("f-users", users)}
{_select("model", "Model", [(m, m) for m in options.get("models", [])], filters.get("model"))}
{_select("sort", "Sort", list(SORT_LABELS.items()), filters.get("sort") or "newest")}
<label class="check"><input type="checkbox" name="problems" value="1"{" checked" if filters.get("problems") else ""}> Problems only</label>
<label class="check"><input type="checkbox" name="unscored" value="1"{" checked" if filters.get("unscored") else ""}> Not scored</label>
<button class="btn small apply" type="submit">Apply</button>
{f'<a class="clear" href="{clear}">Clear</a>' if in_use or filters.get("q") else ""}
</div></details></form>"""


def _sortable(title: str, down: str, up: str, sort: str, link: Any, css: str = "") -> str:
    """A column head that sorts by its column; again turns it round."""
    state = {down: "descending", up: "ascending"}.get(sort)
    to = up if sort == down else down
    arrow = f'<span aria-hidden="true">{"↓" if state == "descending" else "↑"}</span>' if state else ""
    aria = f' aria-sort="{state}"' if state else ""
    return (f'<th class="{css}"{aria}><a href="{link(sort=None if to == "newest" else to)}" '
            f'title="{SORT_LABELS[to]}">{title}{arrow}</a></th>')


def _pick_banner(picking: Mapping[str, Any] | None, compare: str | None, stop: str) -> str:
    """What to do while choosing two runs to compare."""
    if not compare:
        return ""
    if picking is None:
        text = "Pick the first of the two runs to compare."
        same = ""
    else:
        a = picking["trace"]
        text = (f'Pick a run to compare with <a href="{href("/traces/" + quote(a["trace_id"]))}">'
                f'{e(first_line(a.get("input"), 70) or "this run")}</a> ({e(fmt_ts(a["started_at"]))}).')
        links = ", ".join(
            f'<a href="{href("/compare", a=a["trace_id"], b=t["trace_id"])}">{e(fmt_ts(t["started_at"]))}'
            f'{" v" + e(t["agent_version"]) if t.get("agent_version") else ""}</a>'
            for t in picking["same"]
        )
        same = f"<br>Runs given the same input: {links}." if links else ""
    return (f'<div class="notice ok pick" role="status"><span>{text}{same}</span>'
            f'<a class="btn small" href="{stop}">Stop</a></div>')


def traces_page(
    data: Mapping[str, Any],
    *,
    filters: Mapping[str, Any],
    options: Mapping[str, Sequence[str]],
    project: str | None,
    page_size: int,
    agent_labels: Mapping[str, str],
    window: _trends.Window,
    picking: Mapping[str, Any] | None = None,
    shapes: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> str:
    """The list. ``filters`` are the address's own parameters;
    ``picking`` is the run chosen to compare another with
    (``trace``, and ``same``: runs given the same input); ``shapes``
    holds each run's steps, to draw it."""
    total, traces, start = data["total"], data["traces"], data["offset"]
    now = time.time()
    page = start // page_size
    sort = filters.get("sort") or "newest"
    compare = filters.get("compare")

    def link(**changes: Any) -> str:
        return href("/traces", project=project, **{**filters, "page": None, **changes})

    rng = None if filters.get("from") or filters.get("to") else filters.get("range") or "all"
    ranges = "".join(
        f'<a href="{link(range=None if key == "all" else key, **{"from": None, "to": None})}"{current(key == rng)}>'
        f'{e(label).replace("Last ", "<span class=long>Last </span>")}</a>'
        for key, (label, _) in RANGES.items()
    )
    counts = [plural(total, "run")]
    for key, value, text in (("errors", "error", "ended in an error"), ("interrupted", "interrupted", "interrupted"),
                             ("tool_errors", "tool-errors", "with failed tool calls")):
        if data[key]:
            counts.append(f'<a href="{link(status=value)}">{fmt_int(data[key])} {text}</a>')
    scope = ""
    if rng is None:
        scope = (f'<p class="lede">Runs from <strong>{e(window.label)}</strong>. '
                 f'<a href="{link(**{"from": None, "to": None})}">Show all time</a></p>')
    if filters.get("session"):
        scope += (f'<p class="lede">Conversation <span class="mono">{e(filters["session"])}</span>, newest run first. '
                  f'<a href="{thread_href(filters["session"], project)}">Read it as a conversation</a> or '
                  f'<a href="{link(session=None)}">show all runs</a>.</p>')
    if filters.get("version") is not None:
        scope += (f'<p class="lede">Only runs of version {e(filters["version"])}. '
                  f'<a href="{link(version=None)}">Show every version</a></p>')
    came_from = list_query(filters, project)
    first = picking["trace"]["trace_id"] if picking else None

    def target(t: Mapping[str, Any]) -> str:
        if first:
            return href("/compare", a=first, b=t["trace_id"])
        if compare:
            return link(compare=t["trace_id"])
        return href("/traces/" + quote(t["trace_id"]), list=came_from)

    # In the order of time, a line for each day; then a row says only the time.
    by_day = sort in ("newest", "oldest")
    listed, day = [], None
    for t in traces:
        if t["trace_id"] == first:
            continue
        if by_day and (its := datetime.fromtimestamp(t["started_at"]).date()) != day:
            day = its
            listed.append(f'<tr class="day" role="row"><th role="cell" colspan="7" scope="colgroup">{e(_day(its))}</th></tr>')
        listed.append(_row(t, target(t), agent_labels, now, (shapes or {}).get(t["trace_id"], ()), clock=by_day))
    rows = "".join(listed)
    if not traces:
        rows = (f'<tr><td colspan="9" class="soft">No runs match. '
                f'<a href="{href("/traces", project=project)}">Clear the filters</a></td></tr>')
    pages = (total + page_size - 1) // page_size
    back, on = ("Newer", "Older") if sort == "newest" else ("Previous", "Next")
    newer = f'<a rel="prev" href="{link(page=page - 1 or None)}">{back}</a>' if page > 0 else ""
    older = f'<a rel="next" href="{link(page=page + 1)}">{on}</a>' if start + len(traces) < total else ""
    place = f"{fmt_int(start + 1)} to {fmt_int(start + len(traces))} of {fmt_int(total)}" if traces else ""
    if pages > 1:
        place += f", page {fmt_int(page + 1)} of {fmt_int(pages)}"
    compare_link = "" if compare or total < 2 else f'<a class="btn small" href="{link(compare="pick")}">Compare two runs</a>'
    return f"""<div class="head"><div><h1>Traces</h1><p class="lede" data-part="counts">{", ".join(counts)}</p></div>
<div class="row-gap">{compare_link}<nav class="ranges" aria-label="Time">{ranges}</nav></div></div>
{scope}{_pick_banner(picking, compare, link(compare=None))}
{_trends.strip(data, window, link, now)}
{_filters_form(filters, options, project, agent_labels)}
<div class="panel runs-panel" data-part="runs">
<table class="runs" role="table">
<thead role="rowgroup"><tr role="row">{_sortable("Started", "newest", "oldest", sort, link, "c-started")}
<th class="c-input">Input</th><th class="c-shape">What it did</th><th class="c-agent">Agent</th><th class="c-user">User</th>
{_sortable("Tokens", "most-tokens", "fewest-tokens", sort, link, "num c-tokens")}{_sortable("Cost", "costliest", "cheapest", sort, link, "num c-cost")}{_sortable("Time", "slowest", "fastest", sort, link, "num c-time")}
<th class="c-score">Score</th></tr></thead>
<tbody role="rowgroup">{rows}</tbody>
</table></div>
<div class="pager"><span>{newer}</span><span>{place}</span><span>{older}</span></div>
"""


def thread_href(session: str, project: str | None, **params: Any) -> str:
    """A conversation's page. Its id may hold anything; ``.`` and ``..``
    can't be a path's last part (browsers resolve them away)."""
    if set(session) <= {"."}:
        return href("/threads/", id=session, project=project, **params)
    return href("/threads/" + quote(session, safe=""), project=project, **params)


def run_status(t: Mapping[str, Any]) -> str:
    """How a run ended, or that it's still going or went quiet; an
    ``ok`` run says when its tools failed."""
    if t.get("stopped"):
        return status_html("stopped")
    failed = t.get("tool_errors") or 0
    if (t.get("status") or "ok") == "ok" and failed:
        return (f'<span class="status tools" title="The run ended ok, but {plural(failed, "tool call")} in it failed">'
                f'{"tool" if failed == 1 else f"{fmt_int(failed)} tools"} failed</span>')
    return status_html(t.get("status"))


def latest_scores(t: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """A run's scores, the latest first."""
    return list(reversed(t.get("scores") or []))


def _day(day: date) -> str:
    today = datetime.now().date()
    if day == today:
        return "Today"
    if day == today - timedelta(days=1):
        return "Yesterday"
    return f"{day:%A}, {day:%b} {day.day}" + ("" if day.year == today.year else f", {day.year}")


def _row(
    t: Mapping[str, Any], link: str, agent_labels: Mapping[str, str], now: float, steps: Sequence[Mapping[str, Any]],
    *, clock: bool,
) -> str:
    name = agent_labels.get(t.get("agent_key") or "", t.get("name") or "run")
    version = f' <span class="ver">v{e(t["agent_version"])}</span>' if t.get("agent_version") else ""
    scores = latest_scores(t)
    score = f"{scores[0]['key']}: {fmt_score(scores[0])}" if scores else ""
    if len(scores) > 1:
        score += f" (+{len(scores) - 1})"
    tokens = (t.get("tokens_in") or 0) + (t.get("tokens_out") or 0)
    took = fmt_ms(t.get("duration_ms"))
    if t.get("status") == "running" and not t.get("stopped"):
        took = fmt_elapsed(now - t["started_at"])
    text = first_line(t.get("input"), 300) or "(no input)"
    started = f"{datetime.fromtimestamp(t['started_at']):%H:%M:%S}" if clock else fmt_ts(t.get("started_at"))
    # A run that went well says so only to a screen reader: what is
    # written on a row is what needs a look.
    fine = (t.get("status") or "ok") == "ok" and not t.get("tool_errors")
    state = '<span class="sr">ok. </span>' if fine else run_status(t)

    def cell(css: str, content: str, full: Any = None) -> str:
        title = f' title="{e(first_line(full, 400))}"' if full else ""
        return f'<td role="cell" class="{css}"{title}>{content}</td>'

    return (
        '<tr class="link" role="row">'
        + cell("c-started soft", e(started), fmt_ts(t.get("started_at")))
        + cell("c-input", f'{state}<a href="{link}">{e(text)}</a>', t.get("error") or t.get("input"))
        + cell("c-shape", _weave.small(steps, t.get("ended_at") or t.get("heartbeat_at") or now if t.get("stopped") else now))
        + cell("c-agent", f"{e(name)}{version}", ", ".join(str(x) for x in (name, t.get("model")) if x))
        + cell("c-user soft", e(t.get("user_id")), t.get("user_id"))
        + cell("num c-tokens", fmt_count(tokens) if tokens else "", f"{fmt_int(tokens)} tokens" if tokens else None)
        + cell("num c-cost", e(fmt_cost(t.get("cost_usd")) if t.get("cost_usd") else ""))
        + cell("num c-time", e(took))
        + cell("c-score soft", e(score), score)
        + "</tr>"
    )
