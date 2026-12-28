"""The runs list and one run's page."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

from ._diagram import render as render_diagram
from ._html import (
    _block,
    _options,
    _token_field,
    current,
    e,
    first_line,
    fmt_cost,
    fmt_int,
    fmt_ms,
    fmt_score,
    fmt_ts,
    href,
    pretty,
    status_html,
)

KIND_LABELS = {
    "agent": "Agent run",
    "workflow": "Workflow run",
    "step": "Workflow step",
    "turn": "Turn",
    "model": "Model call",
    "tool": "Tool call",
    "event": "Event",
    "span": "Step",
}


# ---------------------------------------------------------------------------
# Traces
# ---------------------------------------------------------------------------

RANGES = {"24h": ("Last 24 hours", 86400.0), "7d": ("Last 7 days", 7 * 86400.0), "all": ("All time", None)}


def _select(name: str, label: str, values: Sequence[str], current: str | None) -> str:
    options = "".join(
        f'<option value="{e(v)}"{" selected" if v == current else ""}>{e(v)}</option>' for v in values
    )
    return (
        f'<label class="sr" for="f-{e(name)}">{e(label)}</label>'
        f'<select id="f-{e(name)}" name="{e(name)}"><option value="">{e(label)}: any</option>{options}</select>'
    )


def traces_page(
    data: Mapping[str, Any],
    *,
    filters: Mapping[str, Any],
    options: Mapping[str, Sequence[str]],
    project: str | None,
    page: int,
    page_size: int,
    agent_labels: Mapping[str, str],
) -> str:
    total, traces = data["total"], data["traces"]
    rng = filters.get("range") or "all"
    median = fmt_ms(data["median_ms"]) if data["median_ms"] is not None else "n/a"
    noun = "run" if total == 1 else "runs"
    summary = (
        f'{fmt_int(total)} {noun}, {fmt_int(data["errors"])} with errors, '
        f'{fmt_int(data["interrupted"])} interrupted, {fmt_cost(data["cost_usd"])} spent, median {median}.'
    )
    range_links = "".join(
        f'<a class="chip" href="{href("/traces", project=project, **{**filters, "range": key, "page": None})}"'
        f'{current(key == rng)}>{e(label)}</a>'
        for key, (label, _) in RANGES.items()
    )
    hidden = "".join(
        f'<input type="hidden" name="{e(k)}" value="{e(v)}">'
        for k, v in (("project", project), ("range", rng), ("session", filters.get("session")),
                     ("version", filters.get("version")))
        if v
    )
    form = f"""<form class="filters" method="get" action="/traces" role="search">
  {hidden}
  <label class="sr" for="f-q">Search traces</label>
  <input id="f-q" type="search" name="q" value="{e(filters.get("q"))}" placeholder="Search inputs, outputs, messages, tool calls">
  {_select("agent", "Agent", options.get("agents", []), filters.get("agent"))}
  {_select("user", "User", options.get("users", []), filters.get("user"))}
  {_select("model", "Model", options.get("models", []), filters.get("model"))}
  {_select("status", "Status", ["ok", "error", "interrupted", "running"], filters.get("status"))}
  <label class="check"><input type="checkbox" name="problems" value="1"{" checked" if filters.get("problems") else ""}> Problems only</label>
  <label class="check"><input type="checkbox" name="unscored" value="1"{" checked" if filters.get("unscored") else ""}> Not scored</label>
  <button class="btn" type="submit">Filter</button>
  <a class="btn" href="{href("/traces", project=project)}">Clear</a>
</form>"""
    session_note = ""
    if filters.get("session"):
        session_note = (
            f'<p class="lede">Thread <span class="mono">{e(filters["session"])}</span>: every run in this '
            f'conversation, newest first. <a href="{href("/traces", project=project)}">Show all runs</a></p>'
        )
    rows = "".join(_trace_row(t, agent_labels) for t in traces)
    if not traces:
        rows = '<tr><td colspan="10" class="soft">No runs match these filters.</td></tr>'
    start = page * page_size
    newer = (
        f'<a href="{href("/traces", project=project, **{**filters, "page": page - 1 or None})}">Newer</a>'
        if page > 0
        else "<span></span>"
    )
    older = (
        f'<a href="{href("/traces", project=project, **{**filters, "page": page + 1})}">Older</a>'
        if start + len(traces) < total
        else "<span></span>"
    )
    shown = f"Showing {start + 1 if traces else 0}–{start + len(traces)} of {fmt_int(total)}"
    return f"""<div class="head"><div class="row-gap" style="flex-direction:column;align-items:flex-start">
<h1>Traces</h1><p class="lede">{e(summary)}</p></div>
<div class="row-gap">{range_links}</div></div>
{session_note}
{form}
<div class="panel scroll">
<table>
<thead><tr><th>Status</th><th>Started</th><th>Agent</th><th>Input</th><th>User</th><th>Model</th>
<th class="num">Tokens</th><th class="num">Cost</th><th class="num">Time</th><th>Score</th></tr></thead>
<tbody>{rows}</tbody>
</table>
<div class="pager">{newer}<span>{e(shown)}</span>{older}</div>
</div>"""


def _trace_row(t: Mapping[str, Any], agent_labels: Mapping[str, str]) -> str:
    link = href(f"/traces/{quote(t['trace_id'])}")
    name = agent_labels.get(t.get("agent_key") or "", t.get("name") or "")
    version = f'<span class="ver">v{e(t["agent_version"])}</span>' if t.get("agent_version") else ""
    scores = t.get("scores") or []
    score = f"{scores[0]['key']}: {fmt_score(scores[0])}" if scores else ""
    if len(scores) > 1:
        score += f" (+{len(scores) - 1})"
    tokens = (t.get("tokens_in") or 0) + (t.get("tokens_out") or 0)

    def cell(content: str, cls: str = "") -> str:
        return f'<td class="{cls}"><a class="cell" href="{link}" tabindex="-1">{content}</a></td>'

    return (
        '<tr class="link">'
        f'<td><a class="cell" href="{link}">{status_html(t.get("status"))}</a></td>'
        + cell(f'<span class="mono soft">{e(fmt_ts(t.get("started_at")))}</span>')
        + cell(f"<strong>{e(name)}</strong>{version}")
        + cell(e(first_line(t.get("input"))), "clip")
        + cell(e(t.get("user_id")), "soft")
        + cell(f'<span class="mono soft">{e(t.get("model"))}</span>')
        + cell(e(fmt_int(tokens) if tokens else ""), "num")
        + cell(e(fmt_cost(t.get("cost_usd")) if t.get("cost_usd") else ""), "num")
        + cell(e(fmt_ms(t.get("duration_ms"))), "num")
        + cell(e(score), "soft clip")
        + "</tr>"
    )


# ---------------------------------------------------------------------------
# One trace
# ---------------------------------------------------------------------------


def _ordered(spans: Sequence[Mapping[str, Any]]) -> list[tuple[Mapping[str, Any], int]]:
    ids = {s["span_id"] for s in spans}
    children: dict[str | None, list[Mapping[str, Any]]] = defaultdict(list)
    for s in spans:
        parent = s.get("parent_id") if s.get("parent_id") in ids else None
        children[parent].append(s)
    for group in children.values():
        group.sort(key=lambda s: (s["started_at"], s["kind"] == "event"))
    out: list[tuple[Mapping[str, Any], int]] = []

    def walk(parent: str | None, depth: int) -> None:
        for s in children.get(parent, []):
            out.append((s, depth))
            if len(out) < 20_000:
                walk(s["span_id"], depth + 1)

    walk(None, 0)
    return out


def _used(spans: Sequence[Mapping[str, Any]]) -> set[str]:
    """The names a trace's steps go by: agents (and their catalog
    keys), workflow nodes, tools. These light up in the diagram."""
    used: set[str] = set()
    for span in spans:
        if span["kind"] in ("agent", "workflow", "step", "tool"):
            used.add(span["name"])
        key = (span.get("attributes") or {}).get("agent_key")
        if key:
            used.add(key)
    return used


def trace_page(
    trace: Mapping[str, Any],
    *,
    selected: str | None,
    agent_labels: Mapping[str, str],
    structure: Mapping[str, Any] | None = None,
    token: str | None = None,
    notice: str | None = None,
    score_keys: Sequence[str] = (),
    datasets: Sequence[str] = (),
) -> str:
    """The trace page. With a form ``token`` its review bar can score
    the run and add it to a dataset (``datasets``, most recently used
    first); ``notice`` is HTML confirming what was just saved."""
    spans = trace["spans"]
    ordered = _ordered(spans)
    by_id = {s["span_id"]: s for s in spans}
    chosen = by_id.get(selected or "") or (ordered[0][0] if ordered else None)
    t0 = min((s["started_at"] for s in spans), default=trace["started_at"])
    t1 = max((s.get("ended_at") or s["started_at"] for s in spans), default=t0)
    window = max(t1 - t0, 1e-6)
    base = f"/traces/{quote(trace['trace_id'])}"

    rows = []
    for span, depth in ordered:
        kind = span["kind"]
        left = (span["started_at"] - t0) / window * 100
        css = "k-error" if span.get("status") == "error" else f"k-{kind}"
        if kind == "event":
            graphic = f'<span class="mark {css}" style="left:{left:.2f}%" aria-hidden="true"></span>'
        else:
            width = max(((span.get("ended_at") or span["started_at"]) - span["started_at"]) / window * 100, 0.4)
            root = " root" if depth == 0 else ""
            graphic = (
                f'<span class="bar {css}{root}" style="left:{left:.2f}%;width:{width:.2f}%" aria-hidden="true"></span>'
            )
        current = ' aria-current="true"' if chosen is not None and span["span_id"] == chosen["span_id"] else ""
        label_cls = "mono" if kind in ("model", "tool") else ""
        weight = "font-weight:700;" if depth == 0 else ""
        status = "" if span.get("status") in (None, "ok") else f" {status_html(span.get('status'))}"
        rows.append(
            f'<a class="tl-row" id="s-{e(span["span_id"])}" href="{href(base, span=span["span_id"])}'
            f'#s-{e(span["span_id"])}"{current}>'
            f'<span class="tl-name" style="padding-left:{depth * 16}px">'
            f'<span class="dot {css}" aria-hidden="true"></span>'
            f'<span class="label {label_cls}" style="{weight}">{e(span["name"])}</span>{status}</span>'
            f'<span class="track">{graphic}</span>'
            f'<span class="num soft">{e(fmt_ms(span.get("duration_ms")) if kind != "event" else "")}</span></a>'
        )
    ticks = "".join(
        f'<span style="position:absolute;left:{p * 100 - (3 if p else 0):.1f}%">{e(fmt_ms(window * p * 1000))}</span>'
        for p in (0.0, 1 / 3, 2 / 3)
    )
    timeline = f"""<section class="panel scroll" aria-label="Timeline">
<div class="tl">
<div class="panel-head"><h2>Timeline</h2><div class="legend">
<span><span class="swatch k-model" aria-hidden="true"></span>Model call</span>
<span><span class="swatch k-tool" aria-hidden="true"></span>Tool call</span>
<span><span class="swatch k-step" aria-hidden="true"></span>Framework step</span></div></div>
<div class="tl-row tl-axis"><span>Step</span><span class="track">{ticks}</span><span class="num">Time</span></div>
{"".join(rows) or '<p class="soft" style="padding:16px">No steps were recorded.</p>'}
</div></section>"""

    name = agent_labels.get(trace.get("agent_key") or "", trace.get("name") or "run")
    version = f' <span class="ver">v{e(trace["agent_version"])}</span>' if trace.get("agent_version") else ""
    meta = [
        ("Agent" if trace.get("kind") == "agent" else "Workflow", f"<strong>{e(name)}</strong>{version}"),
        ("User", e(trace.get("user_id") or "anonymous")),
    ]
    if trace.get("session_id"):
        runs = trace.get("thread_runs") or 1
        meta.append((
            "Thread",
            f'<a class="mono" href="{href("/traces", project=trace["project"], session=trace["session_id"])}">'
            f'{e(trace["session_id"])}</a> <span class="faint">({runs} run{"s" if runs != 1 else ""})</span>',
        ))
    if trace.get("model"):
        meta.append(("Model", f'<span class="mono">{e(trace["model"])}</span>'))
    meta += [
        ("Started", e(fmt_ts(trace.get("started_at")))),
        ("Duration", e(fmt_ms(trace.get("duration_ms")) or "running")),
        ("Tokens", e(fmt_int((trace.get("tokens_in") or 0) + (trace.get("tokens_out") or 0)))),
        ("Cost", e(fmt_cost(trace.get("cost_usd")))),
        ("Status", status_html(trace.get("status"))),
    ]
    if trace.get("experiment_id"):
        meta.append(("Experiment", f'<a href="{href("/experiments/" + quote(trace["experiment_id"]))}">'
                                   f'case {e(trace.get("case_key"))}</a>'))
    if trace.get("tags"):
        meta.append(("Tags", e(", ".join(trace["tags"]))))
    meta_html = "".join(f"<div><dt>{e(k)}</dt><dd>{v}</dd></div>" for k, v in meta)
    error = ""
    if trace.get("error"):
        error = f'<div class="notice"><strong>Error:</strong> {e(trace["error"])}</div>'
    elif trace.get("interruption_reason"):
        error = f'<div class="notice"><strong>Interrupted:</strong> {e(trace["interruption_reason"])}</div>'
    title = first_line(trace.get("input"), 140) or name
    detail = _span_detail(chosen) if chosen is not None else ""
    architecture = ""
    if structure:
        agents_link = href("/agents/" + quote(trace["agent_key"]), project=trace["project"],
                           version=trace.get("agent_version"))
        architecture = (
            '<section class="panel pad" aria-label="Architecture"><div class="row-gap" '
            'style="justify-content:space-between"><h2>Architecture</h2>'
            '<span class="faint" style="font-size:13px">Highlighted: the agents, steps and tools this run used. '
            f'<a href="{agents_link}">All versions</a></span></div>'
            + render_diagram(structure, uid="trace", title=f"{name} architecture", active=_used(spans))
            + "</section>"
        )
    return f"""<div class="crumbs"><a href="{href("/traces", project=trace["project"])}">Traces</a>
<span aria-hidden="true">/</span><span class="mono">{e(trace["trace_id"][:12])}</span></div>
<div class="head"><h1>{e(title)}</h1><div class="row-gap">
<a class="btn" href="{href(base + ".json")}">JSON</a></div></div>
<dl class="meta">{meta_html}</dl>
{error}
{_review_bar(trace, token=token, keys=score_keys, datasets=datasets, notice=notice)}
<div class="trace-split">
<div class="col">
{timeline}
{architecture}
</div>
<div class="detail">
{detail}
</div></div>"""


def _attr(attrs: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if attrs.get(key) is not None:
            return attrs[key]
    return None


def _span_detail(span: Mapping[str, Any]) -> str:
    kind, attrs, content = span["kind"], span.get("attributes") or {}, span.get("content") or {}
    meta: list[tuple[str, Any]] = []
    if kind == "agent":
        meta = [
            ("Model", attrs.get("model")),
            ("Turns", attrs.get("turns")),
            ("Tokens", _tokens(attrs.get("tokens_in"), attrs.get("tokens_out"))),
            ("Cost", fmt_cost(attrs.get("cost_usd")) if attrs.get("cost_usd") else None),
            ("Fingerprint", attrs.get("fingerprint")),
            ("Run", attrs.get("run_id")),
        ]
    elif kind == "model":
        meta = [
            ("Model", attrs.get("model")),
            ("Input tokens", fmt_int(_attr(attrs, "gen_ai.usage.input_tokens"))),
            ("Output tokens", fmt_int(_attr(attrs, "gen_ai.usage.output_tokens"))),
            ("Cache read", fmt_int(_attr(attrs, "gen_ai.usage.cache_read.input_tokens"))),
            ("Finish", _listed(_attr(attrs, "gen_ai.response.finish_reasons"))),
            ("Cost", fmt_cost(attrs.get("cost_usd")) if attrs.get("cost_usd") else None),
        ]
    elif kind == "tool":
        permission = attrs.get("loom.permission")
        if permission and attrs.get("loom.permission.reason"):
            permission = f"{permission} ({attrs['loom.permission.reason']})"
        meta = [
            ("Tool", attrs.get("tool")),
            ("Permission", permission),
            ("Approval", attrs.get("loom.approval")),
            ("Edited by approver", "yes" if attrs.get("loom.approval.edited") else None),
            ("Denied", "yes" if content.get("denied") else None),
            ("Error", attrs.get("error.type")),
        ]
    elif kind in ("step", "workflow"):
        meta = [("Node" if kind == "step" else "Workflow", span["name"]),
                ("Interrupted", attrs.get("interruption_reason"))]
    meta.append(("Duration", fmt_ms(span.get("duration_ms")) if kind != "event" else None))
    meta.append(("Status", span.get("status") if span.get("status") not in (None, "ok") else None))
    meta_html = "".join(
        f"<div><dt>{e(k)}</dt><dd>{e(v)}</dd></div>" for k, v in meta if v not in (None, "")
    )

    blocks: list[str] = []
    if span.get("error"):
        blocks.append(f'<div class="notice">{e(span["error"])}</div>')
    if kind == "model":
        messages = content.get("messages") or []
        if messages:
            items = "".join(
                f'<div class="msg"><span class="role">{e(m.get("role"))}</span><div class="body">'
                f"{e(m.get('content') if m.get('content') is not None else '(not recorded)')}"
                + "".join(
                    f'<div class="mono soft">calls {e(c.get("tool"))}({e(pretty(c.get("args")))})</div>'
                    for c in m.get("tool_calls") or []
                )
                + "</div></div>"
                for m in messages
            )
            blocks.append(f'<div><h3>Messages sent ({len(messages)})</h3>{items}</div>')
        reply = content.get("reply")
        calls = content.get("tool_calls") or []
        reply_text = reply or ""
        if calls:
            reply_text += ("\n" if reply_text else "") + "\n".join(
                f"tool call  {c.get('tool')}({json.dumps(c.get('args'), ensure_ascii=False, default=str)})"
                for c in calls
            )
        if reply_text or "reply" in content:
            blocks.append(_block("Reply", reply_text or "(empty)"))
    else:
        for key, title in (("input", "Input"), ("args", "Arguments"), ("output", "Output"),
                           ("parsed", "Parsed output"), ("result", "Result"), ("error", "Error"),
                           ("reason", "Reason"), ("message", "Message"), ("data", "Details")):
            if key in content and content[key] not in (None, "", {}, []):
                blocks.append(_block(title, pretty(content[key])))
    if not blocks and kind not in ("turn", "span"):
        blocks.append('<p class="soft">Nothing more was recorded for this step.</p>')
    extra = {k: v for k, v in attrs.items() if not k.startswith("_")}
    attrs_html = (
        f'<details><summary>All attributes</summary>{_block("", pretty(extra))}</details>' if extra else ""
    )
    return f"""<section class="panel pad" id="detail" aria-label="Selected step">
<div><span class="faint" style="font-size:13px">{e(KIND_LABELS.get(kind, kind))}</span>
<h2 class="{"mono" if kind in ("model", "tool") else ""}" style="font-size:19px">{e(span["name"])}</h2></div>
{f'<dl class="grid">{meta_html}</dl>' if meta_html else ""}
{"".join(blocks)}
{attrs_html}
</section>"""


def _listed(value: Any) -> Any:
    return ", ".join(str(v) for v in value) if isinstance(value, list | tuple) else value


def _tokens(tokens_in: Any, tokens_out: Any) -> str | None:
    if tokens_in is None and tokens_out is None:
        return None
    return f"{fmt_int(tokens_in or 0)} in, {fmt_int(tokens_out or 0)} out"


def _score_chip(score: Mapping[str, Any], token: str | None) -> str:
    note = " · ".join(str(x) for x in (score.get("source"), score.get("comment")) if x)
    remove = (
        f'<form class="inline" method="post" action="/scores/{e(score["id"])}/delete">{_token_field(token)}'
        f'<button class="chip-x" type="submit" aria-label="Remove the {e(score["key"])} score" '
        f'title="Remove">×</button></form>'
        if token and score.get("id") is not None
        else ""
    )
    return (f'<span class="score-chip" title="{e(note)}"><span class="mono">{e(score["key"])}</span>'
            f'<strong>{e(fmt_score(score))}</strong>'
            f'{f"<span class=note>{e(note)}</span>" if note else ""}{remove}</span>')


def _review_bar(
    trace: Mapping[str, Any],
    *,
    token: str | None,
    keys: Sequence[str],
    datasets: Sequence[str],
    notice: str | None,
) -> str:
    """Scores as chips, one-click Good / Bad, and two drawers (opened
    by their links, no script): another score, and adding the run to
    a dataset."""
    scores = trace.get("scores") or []
    chips = "".join(_score_chip(s, token) for s in scores) or (
        '<span class="soft">None yet.</span>' if token else
        '<span class="soft">None yet. Add them with <span class="mono">loomflow.studio.score(result, key, '
        "value)</span>.</span>"
    )
    status = f'<div class="notice ok" role="status">{notice}</div>' if notice else ""
    head = f'<div class="review-row"><span class="review-label">Scores</span><div class="chips">{chips}</div>'
    if not token:
        return f'<section class="panel review" id="scores" aria-label="Scores">{head}</div>{status}</section>'
    action = f"/traces/{e(quote(trace['trace_id']))}"

    def text(value: Any) -> str:
        return value if isinstance(value, str) else pretty(value) if value is not None else ""

    suggestions = list(dict.fromkeys(["review", *keys]))
    last = datasets[0] if datasets else ""
    return f"""<section class="panel review" id="scores" aria-label="Scores">
{head}
<div class="review-actions">
<form class="inline" method="post" action="{action}/scores">{_token_field(token)}<input type="hidden" name="key" value="review">
<button class="btn small" type="submit" name="verdict" value="good">Good</button>
<button class="btn small" type="submit" name="verdict" value="bad">Bad</button></form>
<a class="btn small" href="#other-score">Other score…</a>
<a class="btn small" href="#add-to-dataset">Add to dataset…</a>
</div></div>
{status}
<form class="drawer stack" id="other-score" method="post" action="{action}/scores">
{_token_field(token)}
<div class="pair">
<div><label for="s-key">Score</label>
<input id="s-key" type="text" name="key" value="review" list="s-keys" maxlength="64" required>
{_options("s-keys", suggestions)}</div>
<div><label for="s-value">Value</label>
<div class="choices" role="radiogroup" aria-label="Verdict">
<label><input type="radio" name="verdict" value="good"> Good</label>
<label><input type="radio" name="verdict" value="bad"> Bad</label>
<span class="soft">or</span>
<input id="s-value" type="text" name="value" maxlength="200" placeholder="4, 0.8 or a label" style="width:auto;flex:1 1 140px">
</div></div></div>
<label for="s-comment">Comment</label>
<input id="s-comment" type="text" name="comment" maxlength="2000" placeholder="Optional">
<div class="row-gap"><button class="btn primary small" type="submit">Save score</button><a href="#">Cancel</a></div>
</form>
<form class="drawer stack" id="add-to-dataset" method="post" action="{action}/datasets">
{_token_field(token)}
<label for="d-name">Dataset</label>
<input id="d-name" type="text" name="dataset" value="{e(last)}" list="d-names" maxlength="100" required placeholder="Name a new or existing dataset">
{_options("d-names", datasets)}
<div class="pair">
<div><label for="d-input">Input</label>
<textarea id="d-input" name="input" rows="6" required>{e(text(trace.get("input")))}</textarea></div>
<div><label for="d-expected">Expected output</label>
<textarea id="d-expected" name="expected" rows="6">{e(text(trace.get("output")))}</textarea></div>
</div>
<p class="hint">Edit the output into the answer the agent should give: evals compare outputs with it.</p>
<div class="row-gap"><button class="btn primary small" type="submit">Add to dataset</button><a href="#">Cancel</a></div>
</form>
</section>"""


def added_notice(dataset: Mapping[str, Any], *, updated: bool = False) -> str:
    """``updated``: the run was in the dataset already, so its case changed."""
    count = len(dataset.get("cases") or [])
    done = "This run was already there; updated its case in" if updated else "Added to"
    return (f'{done} <a href="/datasets/{e(quote(dataset["id"]))}">{e(dataset["name"])}</a>, '
            f'which has {count} case{"" if count == 1 else "s"}.')
