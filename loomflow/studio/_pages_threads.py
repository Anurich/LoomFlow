"""One conversation: the runs that share a session id, oldest first."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

from ._html import (
    current,
    e,
    first_line,
    fmt_cost,
    fmt_day,
    fmt_elapsed,
    fmt_int,
    fmt_ms,
    fmt_score,
    fmt_ts,
    href,
    plural,
    version_tag,
)
from ._pages_runs import latest_scores, run_status, thread_href
from ._show import View, call_text, value_html

PAGE = 50
"""Runs on one page of a conversation."""
_RESULT = 4_000
"""Characters of a tool's result shown here; its step has all of it."""


def threads_choice_page(session: str, projects: Sequence[Mapping[str, Any]]) -> str:
    """Several projects have a conversation with this id: which one?"""
    rows = "".join(
        f'<li><a href="{thread_href(session, p["project"])}">{e(p["project"])}</a> '
        f'<span class="soft">{plural(p["runs"], "run")}, the last one {e(fmt_ts(p["last"]))}</span></li>'
        for p in projects
    )
    return f"""<div class="head"><h1>Conversation {e(session)}</h1></div>
<div class="panel empty"><p>{len(projects)} projects have a conversation with this id. Pick one:</p>
<ul class="plain-list">{rows}</ul></div>"""


def thread_page(
    thread: Mapping[str, Any],
    *,
    agent_labels: Mapping[str, str],
    keep: Mapping[str, Any] | None = None,
    here: str | None = None,
) -> str:
    """The conversation, a turn a run: what the user said, the reply,
    the tools in between, and the run's figures. ``here`` is the run
    the reader came from."""
    now = time.time()
    keep = {k: v for k, v in (keep or {}).items() if v}
    session, project, total, offset = thread["session_id"], thread["project"], thread["total"], thread["offset"]
    traces = thread["traces"]
    view = View(plain=keep.get("text") == "plain")
    agents = Counter(t.get("agent_key") for t in traces)
    names_shown = len(agents) > 1

    def link(**changes: Any) -> str:
        return thread_href(session, project, **{**keep, **changes})

    turns = "".join(
        _turn(t, offset + i + 1, agent_labels, view, now, name=names_shown, here=t["trace_id"] == here)
        for i, t in enumerate(traces)
    )
    pager = ""
    if total > PAGE:
        page = offset // PAGE
        earlier = f'<a rel="prev" href="{link(page=page - 1 or None)}">Earlier</a>' if page else ""
        later = f'<a rel="next" href="{link(page=page + 1)}">Later</a>' if offset + len(traces) < total else ""
        pager = (f'<div class="pager"><span>{earlier}</span><span>Turns {fmt_int(offset + 1)} to '
                 f"{fmt_int(offset + len(traces))} of {fmt_int(total)}</span><span>{later}</span></div>")
    users = list(dict.fromkeys(t["user_id"] for t in traces if t.get("user_id")))
    facts = [
        ("Project", e(project)),
        ("User", ", ".join(f'<a href="{href("/traces", project=project, user=u)}">{e(u)}</a>' for u in users[:5])
         or "anonymous"),
        ("Runs", fmt_int(total)),
        ("From", e(fmt_ts(thread["first"]))),
        ("To", e(fmt_ts(thread["last"]))),
        ("Time working", e(fmt_ms(thread["duration_ms"]))),
        ("Tokens", fmt_int(thread["tokens"])),
        ("Cost", e(fmt_cost(thread["cost_usd"]))),
    ]
    switch = ""
    if view.formatted:
        switch = (f'<a class="btn small" href="{link(text=None if view.plain else "plain", page=offset // PAGE or None)}">'
                  f'{"Show formatted" if view.plain else "Show plain text"}</a>')
    return f"""<div class="crumbs"><a href="{href("/traces", project=project)}">Traces</a>
<span aria-hidden="true">/</span><span>Conversation</span></div>
<div class="head"><h1 class="thread-id">{e(session)}</h1><div class="row-gap">{switch}
<a class="btn small" href="{href("/traces", project=project, session=session)}">Show as a list</a></div></div>
<div class="with-aside"><div class="main">{pager}
<ol class="turns" data-part="turns" start="{offset + 1}">{turns}</ol>
{pager}</div>
<aside aria-label="About this conversation"><dl class="facts">{"".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in facts if v)}</dl></aside></div>"""


def _turn(
    t: Mapping[str, Any], number: int, agent_labels: Mapping[str, str], view: View, now: float, *, name: bool, here: bool
) -> str:
    root = t.get("root") or {}
    said = root.get("input") if root.get("input") is not None else t.get("input")
    reply = root.get("output") if root.get("output") is not None else t.get("output")
    link = href("/traces/" + quote(t["trace_id"]))
    label = agent_labels.get(t.get("agent_key") or "", t.get("name") or "agent")
    if reply not in (None, ""):
        answer = value_html(reply, view, markdown=True)
    elif t.get("status") == "running" and not t.get("stopped"):
        answer = '<p class="faint">Still running.</p>'
    else:
        answer = '<p class="faint">No reply.</p>'
    trouble = t.get("error") or t.get("interruption_reason")
    if trouble:
        answer += f'<div class="notice">{e(trouble)}</div>'
    took = fmt_ms(t.get("duration_ms"))
    if t.get("status") == "running" and not t.get("stopped"):
        took = f'{fmt_elapsed(now - t["started_at"])} so far'
    tokens = (t.get("tokens_in") or 0) + (t.get("tokens_out") or 0)
    scores = "".join(f'<span class="score-chip">{e(s["key"])} <strong>{e(fmt_score(s))}</strong></span>'
                     for s in latest_scores(t))
    facts = [
        run_status(t),
        f"{e(label)}{version_tag(t.get('agent_version'))}" if name or t.get("agent_version") else "",
        e(took), f"{fmt_int(tokens)} tokens" if tokens else "", e(fmt_cost(t["cost_usd"])) if t.get("cost_usd") else "",
        f'<a href="{href("/experiments/" + quote(t["experiment_id"]))}">eval run</a>' if t.get("experiment_id") else "",
        scores,
    ]
    return f"""<li class="turn panel" id="t-{e(t["trace_id"])}"{current(here)}>
<div class="turn-head"><strong class="turn-no">{number}</strong><span class="soft">{e(fmt_day(t["started_at"]))} {e(time.strftime("%H:%M:%S", time.localtime(t["started_at"])))}</span>
<span class="turn-facts">{"".join(f"<span>{f}</span>" for f in facts if f)}</span><a href="{link}">Open run<span class="sr"> {number}: {e(first_line(said, 60))}</span></a></div>
<div class="msg said"><span class="role">User</span><div class="body">{value_html(said, view) if said not in (None, "") else '<span class="faint">(not recorded)</span>'}</div></div>
{_tools(t, link)}
<div class="msg"><span class="role">Reply</span><div class="body">{answer}</div></div></li>"""


def _tools(t: Mapping[str, Any], link: str) -> str:
    """The tools a turn used: their names in view, each call with its
    arguments and result one click away."""
    tools = t["tools"]
    if not tools:
        return ""
    counts = Counter(s["name"] for s in tools)
    failed = sum(1 for s in tools if s.get("status") == "error")
    names = ", ".join(f"{n} ×{c}" if c > 1 else n for n, c in counts.items())
    calls = "".join(_tool(s, link) for s in tools)
    trouble = f' <span class="bad">{fmt_int(failed)} failed</span>' if failed else ""
    return (f'<div class="msg"><span class="role">Tools</span><div class="body"><details class="fold-text"><summary>'
            f'<span class="mono">{e(names)}</span>{trouble}</summary>{calls}</details></div></div>')


def _tool(step: Mapping[str, Any], link: str) -> str:
    content = step.get("content") or {}
    failed = content.get("error") or step.get("error")
    value = failed or (content.get("reason") if content.get("denied") else content.get("result"))
    word = "failed" if failed else "denied" if content.get("denied") else "answered"
    url = f'{link}?span={e(quote(step["span_id"]))}#s-{e(step["span_id"])}'
    shown = value_html(value, View(left=_RESULT)) if value not in (None, "") else ""
    return (f'<div class="call"><div class="call-line mono">{e(call_text(step["name"], content.get("args")))}</div>'
            f'<div class="answer"><a class="{"bad" if word != "answered" else "faint"}" href="{url}">{word} in '
            f'{e(fmt_ms(step.get("duration_ms")) or "?")}</a>{shown}</div></div>')
