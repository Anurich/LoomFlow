"""One run's page: its timeline with the chosen step, or every step in
order, and the bar to score it from."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from typing import Any
from urllib.parse import quote

from . import _weave
from ._diagram import render as render_diagram
from ._html import (
    _block,
    _options,
    _token_field,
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
    pretty,
    status_html,
)
from ._pages_runs import run_status, thread_href
from ._show import View, call_text, calls_html, messages_html, section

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
WHOLE_RUN_TEXT = 3_000_000
"""Characters of recorded text on the whole-run page; past them, each
step shows the start of its texts and links to the step."""

PREVIEWS = 300
"""Steps whose row says what went in and out of them."""

Span = Mapping[str, Any]


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------


def _ordered(spans: Sequence[Span]) -> list[tuple[Span, int]]:
    """The steps as the timeline shows them, each with its depth: a step
    before what it did, side by side in the order they started."""
    ids = {s["span_id"] for s in spans}
    children: dict[str | None, list[Span]] = defaultdict(list)
    for s in spans:
        parent = s.get("parent_id") if s.get("parent_id") in ids else None
        children[parent].append(s)
    for group in children.values():
        group.sort(key=lambda s: (s["started_at"], s["kind"] == "event"), reverse=True)
    out: list[tuple[Span, int]] = []
    waiting = [(s, 0) for s in children.get(None, [])]
    while waiting:
        span, depth = waiting.pop()
        out.append((span, depth))
        waiting.extend((s, depth + 1) for s in children.get(span["span_id"], []))
    return out


def _spent(ordered: Sequence[tuple[Span, int]], *, older: bool = False) -> dict[str, tuple[int, float]]:
    """Tokens and cost of every step: a model call's own, and for the
    others the sum of what ran under them, so that they add up to the
    run's total (``TraceState.totals`` counts the same way).

    An agent that finished has its result's totals recorded. Those may
    hold calls no step covers, and leave out helper calls and agents
    called from a plain tool: the larger of the two counts. A replayed
    call wasn't paid again, and a judge's belongs to its eval.
    ``older``: a run recorded before steps left cached input out of
    their input tokens, so only agents' own totals can be trusted."""
    # Under each step: calls agents' results know, others, replays.
    sums: dict[str, list[tuple[int, float]]] = defaultdict(lambda: [(0, 0.0)] * 3)
    spent: dict[str, tuple[int, float]] = {}
    for span, _ in reversed(ordered):  # what ran under a step comes after it
        attrs, own = span.get("attributes") or {}, sums[span["span_id"]]
        if span["kind"] == "model":
            used = ((attrs.get("gen_ai.usage.input_tokens") or 0) + (attrs.get("gen_ai.usage.output_tokens") or 0),
                    attrs.get("cost_usd") or 0.0)
            which = 2 if attrs.get("replayed") else 1 if attrs.get("outside_result") else 0
            own[which] = _plus(own[which], used)
        elif span["kind"] == "agent" and attrs.get("tokens_in") is not None:
            known = (attrs["tokens_in"] + (attrs.get("tokens_out") or 0) - own[2][0],
                     (attrs.get("cost_usd") or 0.0) - own[2][1])
            own[0] = known if older else (max(known[0], own[0][0]), max(known[1], own[0][1]))
        spent[span["span_id"]] = _plus(own[0], own[1])
        parent = span.get("parent_id")
        if parent and not attrs.get("after_run"):
            sums[parent] = [_plus(a, b) for a, b in zip(sums[parent], own, strict=True)]
    return spent


def _plus(a: tuple[int, float], b: tuple[int, float]) -> tuple[int, float]:
    return a[0] + b[0], a[1] + b[1]


def _first_problem(ordered: Sequence[tuple[Span, int]]) -> Span | None:
    """The first step that failed on its own account: one that failed
    with nothing failing under it. A denied tool call counts when
    nothing failed."""
    failed_below = {s.get("parent_id") for s, _ in ordered if s.get("status") == "error"}
    for wanted in ("error", "denied"):
        for span, _ in ordered:
            if span.get("status") == wanted and (wanted == "denied" or span["span_id"] not in failed_below):
                return span
    return None


def _used(spans: Sequence[Span]) -> set[str]:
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


def _tools_after(spans: Sequence[Span], model: Span) -> list[Span]:
    """The tool calls that follow a model call in the same turn."""
    return [s for s in spans if s["kind"] == "tool" and s.get("parent_id") == model.get("parent_id")
            and s["started_at"] >= model["started_at"]]


def chosen_step(trace: Mapping[str, Any], span_id: str | None) -> Span | None:
    """The step the page shows: the one asked for, or the run itself."""
    spans = trace["spans"]
    asked = next((s for s in spans if s["span_id"] == span_id), None) if span_id else None
    if asked is not None or not spans:
        return asked
    first: Span = _ordered(spans)[0][0]
    return first


def steps_to_read(trace: Mapping[str, Any], chosen: Span | None) -> list[str]:
    """The steps whose content the page needs to show ``chosen``, and
    the run's own step, which has its whole input and output."""
    if chosen is None:
        return []
    tools = _tools_after(trace["spans"], chosen) if chosen["kind"] == "model" else []
    root = [s["span_id"] for s in trace["spans"] if s.get("parent_id") is None][:1]
    return list(dict.fromkeys([chosen["span_id"], *root, *(s["span_id"] for s in tools)]))


def steps_to_preview(trace: Mapping[str, Any]) -> list[str]:
    """The steps whose content the list of steps quotes. A model call's
    isn't needed: it holds a whole conversation, and what came of it is
    in the steps around it."""
    return [s["span_id"] for s in trace["spans"] if s["kind"] in ("tool", "agent", "step")][:PREVIEWS]


def _preview(span: Span, asked: Sequence[str], handed: bool, blamed: bool, contents: Mapping[str, Mapping[str, Any]]) -> tuple[str, str]:
    """What a step's row calls it, and what came of it, in a few words.
    ``asked`` are the tools a model call asked for; ``handed``: an agent
    did its work, whose own row says what came of it; ``blamed``: so did
    whatever made it fail."""
    content, name = contents.get(span["span_id"]) or {}, _step_name(span)
    trouble = None if blamed else content.get("error") or span.get("error")
    if span["kind"] == "tool":
        if "args" in content:
            name = call_text(span["name"], content["args"], 120)
        said = trouble or (content.get("reason") if content.get("denied") else None if handed else content.get("result"))
    elif span["kind"] == "model":
        said = trouble or (f"asks for {', '.join(asked)}" if asked else "")
    elif span["kind"] in ("agent", "workflow", "step") and not blamed:
        # The run's own reply is beside the list already.
        said = trouble or (content.get("output") if span.get("parent_id") else None)
    else:
        said = trouble
    text = said if isinstance(said, str) else json.dumps(said, ensure_ascii=False, default=str) if said else ""
    return name, first_line(re.sub(r"\*\*|__|`|^#+ ", "", text[:2_000]), 160)


def _in_full(trace: Mapping[str, Any], contents: Mapping[str, Mapping[str, Any]], key: str) -> Any:
    """The run's ``input`` or ``output``: the trace keeps the start of
    it, its first step all of it."""
    start = trace.get(key)
    root: Span = next((s for s in trace["spans"] if s.get("parent_id") is None), {})
    full = (contents.get(root.get("span_id") or "") or {}).get(key)
    return full if isinstance(full, str) and isinstance(start, str) and full.startswith(start) else start


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------


def trace_page(
    trace: Mapping[str, Any],
    *,
    selected: str | None,
    contents: Mapping[str, Mapping[str, Any]],
    agent_labels: Mapping[str, str],
    structure: Mapping[str, Any] | None = None,
    token: str | None = None,
    notice: str | None = None,
    score_keys: Sequence[str] = (),
    datasets: Sequence[str] = (),
    around: Mapping[str, Any] | None = None,
    keep: Mapping[str, Any] | None = None,
    whole: bool = False,
    can_rerun: bool = False,
    about: str = "",
) -> str:
    """The page of one run. ``selected`` is the step the address asks
    for; ``contents`` is what the steps on the page recorded (see
    :func:`steps_to_read`; all of them when ``whole``). With a form
    ``token`` its review bar can score the run and add it to a dataset
    (``datasets``, most recently used first); ``notice`` is HTML
    confirming what was just saved. ``around`` is the run's place in
    the list it was opened from; ``keep`` holds the address's other
    parameters (``list``, ``text``, ``then``), kept by every link.
    ``can_rerun``: its agent is loaded. ``about`` is HTML on the runs
    made from this one."""
    now = time.time()
    keep = {k: v for k, v in (keep or {}).items() if v}
    base = f"/traces/{quote(trace['trace_id'])}"
    ordered = _ordered(trace["spans"])
    chosen = chosen_step(trace, selected)
    picked = chosen is not None and chosen["span_id"] == selected
    view = View(plain=keep.get("text") == "plain", whole=whole, left=WHOLE_RUN_TEXT if whole else None)

    def link(**changes: Any) -> str:
        return href(base, **{**keep, **changes})

    name = agent_labels.get(trace.get("agent_key") or "", trace.get("name") or "run")
    title = first_line(trace.get("input"), 140) or name
    problem = _first_problem(ordered)
    steps_view = link(span=selected if picked else None)
    views = (f'<div class="steps-bar"><h2>Steps</h2><nav class="ranges steps-as" aria-label="How to show the steps">'
             f'<a href="{steps_view}"{current(not whole)}>One at a time</a>'
             f'<a href="{link(view="all")}"{current(whole)}>All on one page</a></nav></div>')
    if whole:
        steps = _whole_run(trace, ordered, contents, view, link)
        body = f'{views}<div data-part="steps">{steps}</div>{_architecture(trace, structure, name)}'
    else:
        detail = ""
        if chosen is not None:
            detail = _step_detail(chosen, trace["spans"], contents, view, link, close=link() if picked else None,
                                  title=title)
        body = f"""{_cloth(trace, ordered, chosen, link, now)}{views}
<div class="trace-split{" picked" if picked else ""}">
<div class="col">
{_timeline(trace, ordered, chosen, link, now, contents)}
{_architecture(trace, structure, name)}
</div>
<div class="detail" data-part="detail">
{detail}
</div></div>"""
    list_link = "/traces?" + str(keep["list"]) if keep.get("list") else None
    crumbs = f'<a href="{e(list_link) if list_link else href("/traces", project=trace["project"])}">Traces</a>'
    compare = href("/traces", project=trace["project"], agent=trace.get("agent_key"), compare=trace["trace_id"])
    keys = "j and k: next and previous step."
    if around:
        keys += " n and p: next and previous run."
    if token:
        keys += " g: Good. b: Bad."
    return f"""<div class="crumbs">{crumbs}
<span aria-hidden="true">/</span><span class="mono">{e(trace["trace_id"][:12])}</span>{_place(around, keep)}</div>
<div class="head"><h1>{e(title)}</h1><div class="row-gap">
{f'<a class="btn small primary" href="{e(base)}/rerun">Run again</a>' if can_rerun else ""}
<a class="btn small" href="{compare}">Compare with…</a>
<a class="btn small" href="{href(base + ".json")}">JSON</a></div></div>
<dl class="meta" data-part="meta">{_meta(trace, name, now)}</dl>{about}
<div data-part="state">{_state(trace, ordered, now)}{_problem_notice(trace, problem, link)}</div>
{_review_bar(trace, token=token, keys=score_keys, datasets=datasets, notice=notice, keep=keep,
             span=selected if picked else None, around=around,
             case=(_in_full(trace, contents, "input"), _in_full(trace, contents, "output")))}
{body}
<p class="keys">{"Keys: " + keys}</p>"""


def _place(around: Mapping[str, Any] | None, keep: Mapping[str, Any]) -> str:
    """Where the run is in the list it was opened from, and its
    neighbours there."""
    if not around:
        return ""

    def to(which: str, word: str, key: str) -> str:
        if not around.get(which):
            return f'<span class="faint">{word}</span>'
        url = href("/traces/" + quote(around[which]), list=keep.get("list"), then=keep.get("then"))
        return f'<a href="{url}" data-key="{key}">{word}</a>'

    if around["position"]:
        place = f'{fmt_int(around["position"])} of {fmt_int(around["total"])} in your list'
    else:
        place = f'no longer in your list ({fmt_int(around["total"])} left)'
    return (f'<span class="place"><span class="soft">{place}</span>{to("previous", "Previous run", "p")}'
            f'{to("next", "Next run", "n")}</span>')


def _meta(trace: Mapping[str, Any], name: str, now: float) -> str:
    version = f' <span class="ver">v{e(trace["agent_version"])}</span>' if trace.get("agent_version") else ""
    agent = f"<strong>{e(name)}</strong>"
    if trace.get("agent_key"):
        agent = (f'<a href="{href("/agents/" + quote(trace["agent_key"], safe=""), project=trace["project"], version=trace.get("agent_version"))}">'
                 f"{agent}</a>")
    user = "anonymous"
    if trace.get("user_id"):
        user = f'<a href="{href("/traces", project=trace["project"], user=trace["user_id"])}" class="cut" title="{e(trace["user_id"])}">{e(trace["user_id"])}</a>'
    took = e(fmt_ms(trace.get("duration_ms")))
    if trace.get("status") == "running":
        took = "" if trace.get("stopped") else f'{fmt_elapsed(now - trace["started_at"])} so far'
    tokens_in, tokens_out = trace.get("tokens_in") or 0, trace.get("tokens_out") or 0
    cached = f", {fmt_int(trace['cached_tokens'])} from cache" if trace.get("cached_tokens") else ""
    parts = f' <span class="faint">({fmt_int(tokens_in)} in{cached}, {fmt_int(tokens_out)} out)</span>'
    pairs = [("Status", run_status(trace)), ("Agent" if trace.get("kind") == "agent" else "Workflow", agent + version),
             ("Time", took)]
    # A workflow of plain functions: what they spent, if anything, isn't known.
    if trace.get("kind") == "agent" or tokens_in or tokens_out or trace.get("cost_usd"):
        pairs += [("Cost", e(fmt_cost(trace.get("cost_usd")))),
                  ("Tokens", e(fmt_int(tokens_in + tokens_out)) + (parts if tokens_in or tokens_out else ""))]
    pairs += [("Started", e(fmt_ts(trace.get("started_at")))), ("User", user)]
    if trace.get("model"):
        pairs.append(("Model", e(trace["model"])))
    if trace.get("session_id"):
        turns = trace.get("thread_runs") or 1
        url = thread_href(trace["session_id"], trace["project"], run=trace["trace_id"])
        pairs.append(("Conversation", f'<a class="cut" title="{e(trace["session_id"])}" href="{url}#t-{e(trace["trace_id"])}">'
                                      f'{e(trace["session_id"])}</a> <span class="faint">({plural(turns, "run")})</span>'))
    if trace.get("experiment_id"):
        pairs.append(("Experiment", f'<a href="{href("/experiments/" + quote(trace["experiment_id"]))}">'
                                    f'case {e(trace.get("case_key"))}</a>'))
    if trace.get("tags"):
        pairs.append(("Tags", e(", ".join(trace["tags"]))))
    dropped = (trace.get("metadata") or {}).get("studio.dropped_spans")
    if dropped:
        pairs.append(("Not kept", f"{fmt_int(dropped)} more steps"))
    return "".join(f"<div><dt>{e(k)}</dt><dd>{v}</dd></div>" for k, v in pairs if v)


def _state(trace: Mapping[str, Any], ordered: Sequence[tuple[Span, int]], now: float) -> str:
    """What to know about a run that hasn't ended."""
    if trace.get("status") != "running":
        return ""
    steps = max(trace.get("steps") or 0, len(ordered))
    done = f"{plural(steps, 'step')} so far" if steps else "No steps yet"
    if trace.get("stopped"):
        heard = trace.get("heartbeat_at") or trace["started_at"]
        return (f'<div class="notice"><strong>Stopped reporting.</strong> The last word from this run came '
                f"{fmt_elapsed(now - heard)} ago ({done.lower()}). Its process was probably stopped or killed "
                "before the run ended.</div>")
    active = [s for s, _ in ordered if s.get("status") == "running"]
    doing = f", now in <span class=\"mono\">{e(_step_name(active[-1]))}</span>" if active else ""
    return (f'<div class="notice ok"><strong>Running for {fmt_elapsed(now - trace["started_at"])}.</strong> '
            f"{done}{doing}. This page follows the run by itself.</div>")


def _problem_notice(trace: Mapping[str, Any], problem: Span | None, link: Any) -> str:
    jump = ""
    if problem is not None:
        jump = (f' <a href="{link(span=problem["span_id"], view=None)}#s-{e(problem["span_id"])}">Go to the first problem: '
                f'{e(first_line(_step_name(problem), 60))}</a>')
    if trace.get("error"):
        return f'<div class="notice"><strong>Error:</strong> {e(trace["error"])}{jump}</div>'
    if trace.get("interruption_reason"):
        return f'<div class="notice"><strong>Interrupted:</strong> {e(trace["interruption_reason"])}{jump}</div>'
    failed = trace.get("tool_errors") or 0
    if problem is None:
        return ""
    what = f"{plural(failed, 'tool call')} failed" if failed else "A step failed"
    if (trace.get("status") or "ok") == "ok":
        what += ", though the run ended ok"
    return f'<div class="notice"><strong>{what}.</strong>{jump}</div>'


def _architecture(trace: Mapping[str, Any], structure: Mapping[str, Any] | None, name: str) -> str:
    if not structure:
        return ""
    agents_link = href("/agents/" + quote(trace["agent_key"], safe=""), project=trace["project"],
                       version=trace.get("agent_version"))
    return (
        '<section class="built" aria-label="Architecture" data-part="architecture"><div class="built-head"><h2>Architecture</h2>'
        '<span class="faint">What this run used is highlighted. '
        f'<a href="{agents_link}">All versions</a></span></div>'
        + render_diagram(structure, uid="trace", title=f"{name} architecture", active=_used(trace["spans"]))
        + "</section>"
    )


# ---------------------------------------------------------------------------
# Timeline
# ---------------------------------------------------------------------------


def _times(trace: Mapping[str, Any], now: float) -> tuple[float, float, bool]:
    """When the run's picture starts and ends, and whether it is still
    going."""
    spans = trace["spans"]
    live = trace.get("status") == "running" and not trace.get("stopped")
    t0 = min((s["started_at"] for s in spans), default=trace["started_at"])
    t1 = max((s.get("ended_at") or s["started_at"] for s in spans), default=t0)
    if trace.get("status") == "running":
        t1 = max(t1, now if live else trace.get("heartbeat_at") or t1)
    return t0, t1, live


def _cloth(
    trace: Mapping[str, Any], ordered: Sequence[tuple[Span, int]], chosen: Span | None, link: Any, now: float
) -> str:
    if not ordered:
        return ""
    t0, t1, _ = _times(trace, now)
    return _weave.large([s for s, _ in ordered], chosen=chosen["span_id"] if chosen is not None else None,
                        start=t0, end=t1, name=_step_name, waited=_waited, link=link)


def _listed_steps(ordered: Sequence[tuple[Span, int]], chosen: str | None) -> list[tuple[Span, int]]:
    """The steps worth a row, each with its depth among them. A turn
    only groups the call and the tools under it, so it has one when
    something about it needs saying."""
    out: list[tuple[Span, int]] = []
    inside: dict[str, int] = {}  # the depth of what is under each step
    failed_below = {s.get("parent_id") for s, _ in ordered if s.get("error")}
    for span, _ in ordered:
        depth = inside.get(span.get("parent_id") or "", 0)
        shown = span["kind"] != "turn" or span["span_id"] == chosen or (
            bool(span.get("error")) and span["span_id"] not in failed_below)
        inside[span["span_id"]] = depth + shown
        if shown:
            out.append((span, depth))
    return out


def _timeline(
    trace: Mapping[str, Any], ordered: Sequence[tuple[Span, int]], chosen: Span | None, link: Any, now: float,
    contents: Mapping[str, Mapping[str, Any]],
) -> str:
    _, t1, live = _times(trace, now)
    spent = _spent(ordered, older=trace.get("heartbeat_at") is None)
    chosen_id = chosen["span_id"] if chosen is not None else None
    asked: dict[str, dict[str, None]] = defaultdict(dict)  # by model call
    latest: dict[str | None, str] = {}  # the last model call under each step
    for span in trace["spans"]:
        if span["kind"] == "model":
            latest[span.get("parent_id")] = span["span_id"]
        elif span["kind"] == "tool" and span.get("parent_id") in latest:
            asked[latest[span.get("parent_id")]][str(span["name"])] = None
    handed = {s.get("parent_id") for s in trace["spans"] if s["kind"] == "agent"}
    blamed = {s.get("parent_id") for s in trace["spans"] if s.get("error")}
    rows = "".join(
        _timeline_row(s, depth, s["span_id"] == chosen_id, spent[s["span_id"]], t1, live, link,
                      _preview(s, list(asked.get(s["span_id"], ())), s["span_id"] in handed, s["span_id"] in blamed, contents))
        for s, depth in _listed_steps(ordered, chosen_id))
    head = ('<div class="tl-row tl-axis"><span>Step</span><span class="num tl-tokens">Tokens</span>'
            '<span class="num tl-cost">Cost</span><span class="num">Time</span></div>')
    return f"""<section class="timeline" aria-label="Timeline" data-part="timeline">
{head + rows if rows else '<p class="soft">No steps were recorded.</p>'}
</section>"""


def _timeline_row(
    span: Span, depth: int, is_chosen: bool, spent: tuple[int, float], t1: float, live: bool, link: Any,
    words: tuple[str, str],
) -> str:
    kind, status = span["kind"], span.get("status")
    css = "k-error" if status in ("error", "denied") else f"k-{e(kind)}"
    running = status == "running" and span.get("ended_at") is None
    took = "" if kind == "event" else (
        fmt_elapsed(t1 - span["started_at"]) if running and live else fmt_ms(_worked(span)))
    # A step of a run that went quiet didn't end, but it isn't running either.
    shown = "stopped" if running and not live else status
    note = "" if shown in (None, "ok") else " " + status_html(shown)
    if shown == "running" and (span.get("attributes") or {}).get("loom.approval") == "waiting":
        note = ' <span class="status running">waiting for approval</span>'
    elif waits := _waited(span):
        note += f' <span class="faint">waited {e(fmt_ms(waits))}</span>'
    tokens, cost = spent
    span_id = e(span["span_id"])
    name, said = words
    return (
        f'<a class="tl-row{" tl-root" if depth == 0 else ""}" id="s-{span_id}" '
        f'href="{link(span=span["span_id"])}#s-{span_id}"{current(is_chosen)}>'
        f'<span class="tl-name" style="padding-left:{min(depth, 12) * 16}px"><span class="knot {css}" aria-hidden="true"></span>'
        f'<span class="label{" mono" if kind == "tool" else ""}" title="{e(name)}">{e(name)}</span>{note}'
        f'{f"<span class=said>{e(said)}</span>" if said else ""}</span>'
        f'<span class="num soft tl-tokens">{fmt_count(tokens) if tokens else ""}</span>'
        f'<span class="num soft tl-cost">{e(fmt_cost(cost)) if cost else ""}</span>'
        f'<span class="num soft">{e(took)}</span></a>'
    )


# ---------------------------------------------------------------------------
# One step
# ---------------------------------------------------------------------------


def _waited(span: Span) -> float:
    """Milliseconds a tool call waited for approval, when that is worth
    telling apart from its own time."""
    waited = (span.get("attributes") or {}).get("loom.approval.waited_ms")
    return float(waited) if isinstance(waited, int | float) and waited >= 100 else 0.0


def _worked(span: Span) -> float | None:
    """How long a step took, without the wait for approval."""
    took = span.get("duration_ms")
    return None if took is None else max(took - _waited(span), 0.0)


def _step_name(span: Span) -> str:
    """What a step is called on the page: a model call by its model."""
    name = str(span["name"])
    return name.removeprefix("chat ") or name if span["kind"] == "model" else name


def _attr(attrs: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if attrs.get(key) is not None:
            return attrs[key]
    return None


def _listed(value: Any) -> Any:
    return ", ".join(str(v) for v in value) if isinstance(value, list | tuple) else value


def _tokens(tokens_in: Any, tokens_out: Any) -> str | None:
    if tokens_in is None and tokens_out is None:
        return None
    return f"{fmt_int(tokens_in or 0)} in, {fmt_int(tokens_out or 0)} out"


def _facts(span: Span, content: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """The short facts at the top of a step."""
    kind, attrs = span["kind"], span.get("attributes") or {}

    def got(key: str) -> Any:
        return _attr({"a": attrs.get(key), "c": content.get(key)}, "a", "c")

    cost = fmt_cost(attrs.get("cost_usd")) if attrs.get("cost_usd") else None
    facts: list[tuple[str, Any]] = []
    if kind == "agent" and span.get("parent_id") is None:
        # The top of the page already has the run's own figures.
        return [("Turns", attrs["turns"])] if (attrs.get("turns") or 0) > 1 else []
    if kind == "agent":
        facts = [
            ("Model", attrs.get("model")), ("Turns", attrs.get("turns")),
            ("Tokens", _tokens(attrs.get("tokens_in"), attrs.get("tokens_out"))), ("Cost", cost),
            ("Fingerprint", attrs.get("fingerprint")), ("Run", attrs.get("run_id")),
        ]
    elif kind == "model":
        attempts = got("attempts")
        tried = attempts if isinstance(attempts, int) else len(attempts) if isinstance(attempts, list) else None
        ttft = got("ttft_ms")
        facts = [
            ("Model", attrs.get("model")),
            ("Tokens", _tokens(attrs.get("gen_ai.usage.input_tokens"), attrs.get("gen_ai.usage.output_tokens"))),
            ("From cache", fmt_int(attrs.get("gen_ai.usage.cache_read.input_tokens")) or None),
            ("Cost", cost),
            ("First word after", fmt_ms(ttft) if isinstance(ttft, int | float) else None),
            ("Attempts", tried if tried and tried > 1 else None),
            ("Replayed", "yes, from an earlier run's journal" if attrs.get("replayed") else None),
            ("Counted", "with its eval, not in this run's total" if attrs.get("after_run") else None),
            ("Stopped because", _listed(attrs.get("gen_ai.response.finish_reasons"))),
        ]
    elif kind == "tool":
        permission = attrs.get("loom.permission")
        if permission and attrs.get("loom.permission.reason"):
            permission = f"{permission} ({attrs['loom.permission.reason']})"
        facts = [
            ("Permission", permission), ("Approval", attrs.get("loom.approval")),
            ("Edited by approver", "yes" if attrs.get("loom.approval.edited") else None),
            ("Denied", "yes" if content.get("denied") else None), ("Error", attrs.get("error.type")),
        ]
    elif kind in ("step", "workflow"):
        facts = [("Interrupted", attrs.get("interruption_reason")),
                 ("Resumed", "yes" if attrs.get("resumed") else None), ("Paused", "yes" if attrs.get("paused") else None)]
    facts.append(("Waited for approval", fmt_ms(_waited(span) or None) or None))
    facts.append(("Time", fmt_ms(_worked(span)) or None if kind != "event" else None))
    facts.append(("Status", span.get("status") if span.get("status") not in (None, "ok") else None))
    return [(k, v) for k, v in facts if v not in (None, "")]


def _answers(
    span: Span, spans: Sequence[Span], contents: Mapping[str, Mapping[str, Any]], link: Any
) -> list[tuple[str, Mapping[str, Any]] | None]:
    """For each tool a model call asked for, the step that ran it: by
    call id when it was recorded, else the next one of that name."""
    left = [s for s in _tools_after(spans, span) if s["span_id"] in contents]
    out: list[tuple[str, Mapping[str, Any]] | None] = []
    for call in contents[span["span_id"]].get("tool_calls") or []:
        found = next((s for s in left if call.get("id") and (s.get("attributes") or {}).get("call_id") == call["id"]),
                     None) or next((s for s in left if s["name"] == call.get("tool")), None)
        if found is None:
            out.append(None)
            continue
        left.remove(found)
        out.append((f'{link(span=found["span_id"], view=None)}#s-{e(found["span_id"])}', contents[found["span_id"]]))
    return out


def _step_parts(
    span: Span, spans: Sequence[Span], contents: Mapping[str, Mapping[str, Any]], view: View, link: Any,
    before: Mapping[str, Any] | None = None, title: str | None = None,
) -> list[str]:
    """What a step recorded: what came out of it first, except on the
    whole-run page, which reads in the order things happened."""
    kind, content = span["kind"], contents.get(span["span_id"]) or {}
    attrs = span.get("attributes") or {}
    parts: list[str] = []
    # The tool's own message says more than the error's type.
    error = content.get("error") or span.get("error")
    if error:
        parts.append(f'<div class="notice">{e(view.fit(str(error)))}</div>')
    if content.get("traceback"):
        parts.append(section("Traceback", content["traceback"], view, folded=True, code=True))
    if kind == "model":
        reply, calls = content.get("reply"), content.get("tool_calls") or []
        came_out: list[str] = []
        if reply:
            came_out.append(section("Reply", reply, view, markdown=True))
        elif "reply" in content and not calls:
            came_out.append('<div class="part"><h3>Reply</h3><p class="faint">'
                            f'{"(empty)" if reply == "" else "(not recorded)"}</p></div>')
        if calls:
            # On the whole-run page the tools' own steps come next.
            answers = [] if view.whole else _answers(span, spans, contents, link)
            came_out.append(calls_html(calls, answers, view))
        if content.get("reasoning"):
            thought = section("Reasoning", content["reasoning"], view, markdown=True, folded=True)
            came_out.insert(0 if view.whole else len(came_out), thought)
        sent = messages_html(content, view, before=before)
        parts += [sent, *came_out] if view.whole else [*came_out, sent]
        attempts = _attr({"c": content.get("attempts"), "a": attrs.get("attempts")}, "c", "a")
        if isinstance(attempts, list) and attempts:
            parts.append(section("Attempts", attempts, view, folded=True))
        settings = content.get("settings") or attrs.get("settings")
        if settings:
            parts.append(section("Settings", settings, view, folded=True))
    else:
        fields = [("args", "Arguments", False), ("result", "Result", True),
                  ("output", "Reply" if kind == "agent" else "Output", True), ("parsed", "Parsed output", False),
                  ("input", "Input", False), ("reason", "Reason", False), ("message", "Message", False),
                  ("data", "Details", False)]
        if span.get("parent_id") is None and not view.whole and content.get("input") == title:
            fields = [f for f in fields if f[0] != "input"]  # it is the page's title
        if view.whole:
            fields.sort(key=lambda f: f[0] not in ("args", "input"))
        parts += [section(title, content[key], view, markdown=markdown)
                  for key, title, markdown in fields if content.get(key) not in (None, "", {}, [])]
    return [p for p in parts if p]


def _step_detail(
    span: Span, spans: Sequence[Span], contents: Mapping[str, Mapping[str, Any]], view: View, link: Any,
    *, close: str | None, title: str,
) -> str:
    kind, content = span["kind"], contents.get(span["span_id"]) or {}
    parts = _step_parts(span, spans, contents, view, link, title=title)
    if not parts and kind not in ("turn", "span"):
        waiting = span.get("status") == "running"
        parts.append(f'<p class="soft">{"Nothing recorded yet." if waiting else "Nothing more was recorded for this step."}</p>')
    facts = "".join(f"<div><dt>{e(k)}</dt><dd>{e(v)}</dd></div>" for k, v in _facts(span, content))
    extra = {k: v for k, v in (span.get("attributes") or {}).items() if not k.startswith("_")}
    everything = (f'<details class="fold-text"><summary>All attributes</summary>{_block("", pretty(extra))}</details>'
                  if extra else "")
    switch = ""
    if view.formatted:
        here = {"span": span["span_id"]} if close is not None else {}
        switch = (f'<a href="{link(text=None if view.plain else "plain", **here)}">'
                  f'{"Show formatted" if view.plain else "Show plain text"}</a>')
    closing = f'<a class="btn small sheet-close" href="{close}">Close</a>' if close else ""
    return f"""<section class="reader" id="detail" aria-label="Selected step">
<div class="step-title"><div><span class="faint">{e(KIND_LABELS.get(kind, kind))}</span>
<h2{' class="mono"' if kind == "tool" else ""}>{e(_step_name(span))}</h2></div><div class="row-gap">{switch}{closing}</div></div>
{f'<dl class="grid">{facts}</dl>' if facts else ""}
{"".join(parts)}
{everything}
</section>"""


def _whole_run(
    trace: Mapping[str, Any], ordered: Sequence[tuple[Span, int]], contents: Mapping[str, Mapping[str, Any]],
    view: View, link: Any,
) -> str:
    """Every step in order, nothing folded, for reading a run from top
    to bottom and for the browser's own find. A model call shows only
    the messages its agent's previous call didn't already have."""
    by_id = {s["span_id"]: s for s, _ in ordered}
    spent = _spent(ordered, older=trace.get("heartbeat_at") is None)
    previous: dict[str | None, Mapping[str, Any]] = {}

    def agent_of(span: Span) -> str | None:
        parent = by_id.get(span.get("parent_id") or "")
        while parent is not None and parent["kind"] != "agent":
            parent = by_id.get(parent.get("parent_id") or "")
        return parent["span_id"] if parent is not None else None

    out: list[str] = []
    for span, depth in ordered:
        kind, span_id = span["kind"], e(span["span_id"])
        before: Mapping[str, Any] | None = None
        if kind == "model":
            agent = agent_of(span)
            before = previous.get(agent)
            previous[agent] = contents.get(span["span_id"]) or {}
        parts = _step_parts(span, trace["spans"], contents, view, link, before)
        tokens, cost = spent[span["span_id"]]
        facts = [f"{fmt_int(tokens)} tokens" if tokens else "", fmt_cost(cost) if cost else "",
                 fmt_ms(span.get("duration_ms")) if kind != "event" else ""]
        note = "" if span.get("status") in (None, "ok") else status_html(
            "stopped" if span.get("status") == "running" and trace.get("stopped") else span.get("status"))
        out.append(
            f'<section class="step{"" if parts else " bare"}" id="s-{span_id}" style="--depth:{min(depth, 8)}">'
            f'<div class="step-head"><span class="knot {"k-error" if span.get("status") == "error" else "k-" + e(kind)}" aria-hidden="true"></span>'
            f'<h3{" class=mono" if kind == "tool" else ""}>{e(_step_name(span))}</h3>'
            f'<span class="faint">{e(KIND_LABELS.get(kind, kind))}</span>{note}'
            f'<span class="soft">{e(", ".join(f for f in facts if f))}</span>'
            f'<a href="{link(span=span["span_id"], view=None)}#s-{span_id}">Open step</a></div>{"".join(parts)}</section>'
        )
    head = ""
    if view.shortened:
        head += ('<div class="notice">This run recorded more than one page can hold, so long texts further down are '
                 "cut short. Open a step to read all of it.</div>")
    if view.formatted:
        head += (f'<p class="lede switch"><a href="{link(view="all", text=None if view.plain else "plain")}">'
                 f'{"Show formatted" if view.plain else "Show plain text"}</a></p>')
    return head + ('<div class="panel whole">' + "".join(out) + "</div>" if out
                   else '<p class="soft">No steps were recorded.</p>')


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _score_chip(score: Mapping[str, Any], token: str | None, kept: str) -> str:
    note = " · ".join(str(x) for x in (score.get("source"), score.get("comment")) if x)
    remove = (
        f'<form class="inline" method="post" action="/scores/{e(score["id"])}/delete">{_token_field(token)}{kept}'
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
    keys: Collection[str],
    datasets: Sequence[str],
    notice: str | None,
    keep: Mapping[str, Any],
    span: str | None,
    around: Mapping[str, Any] | None,
    case: tuple[Any, Any],
) -> str:
    """Scores as chips, one-click Good / Bad, and two drawers (opened
    by their links, no script): another score, and adding the run to
    a dataset. Opened from a list, it can go on to the next run."""
    scores = trace.get("scores") or []
    kept = "".join(f'<input type="hidden" name="{k}" value="{e(v)}">'
                   for k, v in (("span", span), ("list", keep.get("list")), ("text", keep.get("text"))) if v)
    chips = "".join(_score_chip(s, token, kept) for s in scores) or (
        '<span class="soft">None yet.</span>' if token else
        '<span class="soft">None yet. Add them with <span class="mono">loomflow.studio.score(result, key, '
        "value)</span>.</span>"
    )
    status = f'<div class="notice ok" role="status">{notice}</div>' if notice else ""
    head = f'<div class="review-row"><span class="review-label">Scores</span><div class="chips">{chips}</div>'
    if not token:
        return f'<section class="review" id="scores" aria-label="Scores">{head}</div>{status}</section>'
    action = f"/traces/{e(quote(trace['trace_id']))}"
    go_on = ""
    if around and around.get("next"):
        go_on = (f'<label class="check"><input type="checkbox" name="then" value="next"'
                 f'{" checked" if keep.get("then") == "next" else ""}> then go to the next run</label>')

    def text(value: Any) -> str:
        return value if isinstance(value, str) else pretty(value) if value is not None else ""

    suggestions = list(dict.fromkeys(["review", *keys]))
    last = datasets[0] if datasets else ""
    return f"""<section class="review" id="scores" aria-label="Scores">
{head}
<div class="review-actions">
<form class="inline review-quick" method="post" action="{action}/scores">{_token_field(token)}{kept}<input type="hidden" name="key" value="review">
<button class="btn small" type="submit" name="verdict" value="good" data-key="g">Good</button>
<button class="btn small" type="submit" name="verdict" value="bad" data-key="b">Bad</button>{go_on}</form>
<a class="btn small" href="#other-score">Other score…</a>
<a class="btn small" href="#add-to-dataset">Add to dataset…</a>
</div></div>
{status}
<form class="drawer stack" id="other-score" method="post" action="{action}/scores">
{_token_field(token)}{kept}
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
{_token_field(token)}{kept}
<label for="d-name">Dataset</label>
<input id="d-name" type="text" name="dataset" value="{e(last)}" list="d-names" maxlength="100" required placeholder="Name a new or existing dataset">
{_options("d-names", datasets)}
<div class="pair">
<div><label for="d-input">Input</label>
<textarea id="d-input" name="input" rows="6" required>{e(text(case[0]))}</textarea></div>
<div><label for="d-expected">Expected output</label>
<textarea id="d-expected" name="expected" rows="6">{e(text(case[1]))}</textarea></div>
</div>
<p class="hint">Keep only the few words an answer must have, such as “30 days”. “Contains” looks for this very text in the
reply, so a whole answer rarely passes. To compare whole answers, use the LLM judge.</p>
<div class="row-gap"><button class="btn primary small" type="submit">Add to dataset</button><a href="#">Cancel</a></div>
</form>
</section>"""


def added_notice(dataset: Mapping[str, Any], *, updated: bool = False) -> str:
    """``updated``: the run was in the dataset already, so its case changed."""
    count = len(dataset.get("cases") or [])
    done = "This run was already there; updated its case in" if updated else "Added to"
    return (f'{done} <a href="/datasets/{e(quote(dataset["id"]))}">{e(dataset["name"])}</a>, '
            f'which has {plural(count, "case")}.')


__all__ = ["added_notice", "chosen_step", "steps_to_preview", "steps_to_read", "trace_page"]
