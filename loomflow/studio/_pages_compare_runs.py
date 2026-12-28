"""Two runs side by side: what went in, what came out, and the first
step where they went different ways."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher
from typing import Any
from urllib.parse import quote

from ._html import e, first_line, fmt_cost, fmt_int, fmt_ms, fmt_ts, href, pretty, version_tag
from ._outcomes import word_diff
from ._pages_compare import _marked
from ._pages_run import _ordered, _step_name
from ._pages_runs import run_status
from ._show import View, call_text, value_html

MAX_STEPS = 400
"""Steps of each run lined up."""

Run = Mapping[str, Any]
Step = Mapping[str, Any]


# ---- texts -----------------------------------------------------------------


def _texts(title: str, a: Any, b: Any) -> str:
    """One recorded text of both runs."""
    ta = a if isinstance(a, str) else "" if a is None else pretty(a)
    tb = b if isinstance(b, str) else "" if b is None else pretty(b)
    if not ta and not tb:
        return ""
    if ta == tb:
        return (f'<section class="cmp-text" aria-label="{title}"><h2>{title} <span class="faint">the same in both</span></h2>'
                f"{value_html(a, View(), markdown=title == 'Reply')}</section>")
    diff = word_diff(ta, tb)
    note = {"all": "They have few words in common, so none are marked.",
            "long": "They are too long to mark what differs."}.get(diff.note, "Marked words are not in the other one.")
    empty = '<span class="faint">(nothing)</span>'
    return f"""<section class="cmp-text" aria-label="{title}"><h2>{title}</h2>
<div class="pair"><div><h3>Run A</h3><div class="text" tabindex="0">{_marked(diff.a) if ta else empty}</div></div>
<div><h3>Run B</h3><div class="text" tabindex="0">{_marked(diff.b) if tb else empty}</div></div></div>
{f'<p class="hint">{note}</p>' if ta and tb else ""}</section>"""


# ---- steps -----------------------------------------------------------------


def _steps(run: Run) -> list[Step]:
    """The steps worth lining up: turns only group others."""
    return [s for s, _ in _ordered(run["spans"]) if s["kind"] not in ("turn", "span")]


def _key(step: Step) -> tuple[str, str]:
    # A model call is a model call, whichever model answered it.
    return step["kind"], "" if step["kind"] == "model" else step["name"]


def _same(a: Any, b: Any) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def _difference(a: Step, b: Step, root: bool) -> str | None:
    """How two steps that line up differ, or ``None``."""
    ca, cb = a.get("content") or {}, b.get("content") or {}
    kind = a["kind"]
    if (a.get("status") or "ok") != (b.get("status") or "ok"):
        return f'{a.get("status") or "ok"} in A, {b.get("status") or "ok"} in B'
    if kind == "tool":
        if not _same(ca.get("args"), cb.get("args")):
            return "different arguments"
        if not _same([ca.get("result"), ca.get("error")], [cb.get("result"), cb.get("error")]):
            return "different result"
    elif kind == "model":
        ma, mb = (a.get("attributes") or {}).get("model"), (b.get("attributes") or {}).get("model")
        if ma != mb:
            return "different model"

        def asked(c: Mapping[str, Any]) -> list[Any]:
            return [(x.get("tool"), x.get("args")) for x in c.get("tool_calls") or []]

        if not _same(asked(ca), asked(cb)):
            return "asked for different tools"
        if ca.get("reply") != cb.get("reply"):
            return "different reply"
    elif root:
        return None  # its input and output are compared above
    elif kind == "event":
        return None if _same(ca, cb) else "different details"
    elif not _same(ca.get("input"), cb.get("input")):
        return "different input"
    elif not _same(ca.get("output"), cb.get("output")):
        return "different output"
    return None


def line_up(a: Sequence[Step], b: Sequence[Step]) -> list[tuple[Step | None, Step | None, str | None]]:
    """Both runs' steps in order, matched by kind and name, each row
    with how its two sides differ (``None``: they don't)."""
    keys_a, keys_b = [_key(s) for s in a], [_key(s) for s in b]
    rows: list[tuple[Step | None, Step | None, str | None]] = []
    for op, a0, a1, b0, b1 in SequenceMatcher(None, keys_a, keys_b, autojunk=False).get_opcodes():
        if op == "equal":
            rows += [(x, y, _difference(x, y, x.get("parent_id") is None))
                     for x, y in zip(a[a0:a1], b[b0:b1], strict=True)]
        else:
            rows += [(x, None, "only in A") for x in a[a0:a1]]
            rows += [(None, y, "only in B") for y in b[b0:b1]]
    return rows


def _step_cell(run: Run, step: Step | None) -> str:
    if step is None:
        return '<td class="absent"></td>'
    content, kind = step.get("content") or {}, step["kind"]
    url = f'{href("/traces/" + quote(run["trace_id"]), span=step["span_id"])}#s-{e(step["span_id"])}'
    if kind == "tool":
        name, more = call_text(step["name"], content.get("args"), 120), content.get("error") or content.get("result")
    elif kind == "model":
        name = _step_name(step)
        calls = content.get("tool_calls") or []
        more = content.get("reply") or ("asks for " + ", ".join(str(c.get("tool")) for c in calls) if calls else "")
    elif step.get("parent_id") is None:
        name, more = step["name"], ""
    else:
        name, more = step["name"], content.get("output") or content.get("data")
    said = first_line(more if isinstance(more, str) else json.dumps(more, ensure_ascii=False, default=str), 140) if more else ""
    css = "k-error" if step.get("status") == "error" else f"k-{e(kind)}"
    return (f'<td><div class="cmp-step"><span class="dot {css}" aria-hidden="true"></span>'
            f'<a class="{"mono" if kind in ("tool", "model") else ""}" href="{url}">{e(name)}</a>'
            f'<span class="faint">{e(fmt_ms(step.get("duration_ms")) if kind != "event" else "")}</span></div>'
            f'{f"<div class=soft>{e(said)}</div>" if said else ""}</td>')


# ---- the page --------------------------------------------------------------


def _delta(a: float | None, b: float | None, show: Any) -> str:
    """B against A in words: ``0.8 s less``."""
    if a is None or b is None:
        return ""
    if show(a) == show(b):
        return "the same"
    share = f" ({abs(b - a) / a:.0%})" if a and abs(b - a) / a < 10 else ""
    return f'{show(abs(b - a))} {"more" if b > a else "less"}{share}'


def _tools_used(run: Run) -> str:
    counts = Counter(s["name"] for s in run["spans"] if s["kind"] == "tool")
    return ", ".join(f"{n} ×{c}" if c > 1 else n for n, c in counts.items()) or "none"


def _root(run: Run) -> Mapping[str, Any]:
    root = next((s for s in run["spans"] if s.get("parent_id") is None and s["kind"] != "event"), None)
    return (root.get("content") or {}) if root is not None else {}


def _summary(
    a: Run, b: Run, replies: tuple[Any, Any], first: tuple[Step | None, Step | None, str | None] | None
) -> str:
    """What changed from A to B, in a sentence or two. ``first`` is the
    first row of steps that differs. Small changes of time and cost are
    left to the table."""
    ended = {"ok": "ended ok", "error": "ended in an error", "interrupted": "was interrupted",
             "paused": "is waiting for an answer", "running": "is still running"}
    how_a, how_b = (ended.get(r.get("status") or "", "didn't finish") for r in (a, b))
    said = "" if how_a == how_b else f"A {how_a}, B {how_b}. "
    if replies[0] or replies[1]:
        said += "Both gave the same reply." if _same(*replies) else "Their replies differ."
    changes = [f"{verb} {_delta(a.get(key), b.get(key), show)}" for verb, key, show in (
        ("took", "duration_ms", fmt_ms), ("cost", "cost_usd", fmt_cost),
    ) if a.get(key) and b.get(key) is not None and abs(b[key] - a[key]) >= 0.05 * a[key]]
    then = f"B {' and '.join(changes)}. " if changes else ""
    if first is None:
        then += "They took the same steps."
    else:
        step = first[0] or first[1] or {}
        then += (f'The steps first differ at <a href="#first-difference"><span class="mono">{e(_step_name(step))}</span></a>: '
                 f"{e(first[2])}.")
    return f'<div class="cmp-lead"><h2>{e(said.strip())}</h2><p>{then}</p></div>'


def compare_runs_page(a: Run, b: Run, *, agent_labels: Mapping[str, str]) -> str:
    def name(run: Run) -> str:
        label = agent_labels.get(run.get("agent_key") or "", run.get("name") or "run")
        return f"{e(label)}{version_tag(run.get('agent_version'))}"

    def tokens(run: Run) -> int:
        return (run.get("tokens_in") or 0) + (run.get("tokens_out") or 0)

    def head(run: Run, letter: str) -> str:
        return (f'<th><a href="{href("/traces/" + quote(run["trace_id"]))}">Run {letter}</a> '
                f'<span class="faint">{e(fmt_ts(run["started_at"]))}</span></th>')

    steps_a, steps_b = _steps(a), _steps(b)
    models_a, models_b = (sum(1 for s in x if s["kind"] == "model") for x in (steps_a, steps_b))
    facts = [
        ("Agent", name(a), name(b), "" if name(a) == name(b) else "different"),
        ("Model", e(a.get("model")), e(b.get("model")), "" if a.get("model") == b.get("model") else "different"),
        ("Status", run_status(a), run_status(b), "" if run_status(a) == run_status(b) else "different"),
        ("Time", e(fmt_ms(a.get("duration_ms"))), e(fmt_ms(b.get("duration_ms"))),
         _delta(a.get("duration_ms"), b.get("duration_ms"), fmt_ms)),
        ("Cost", e(fmt_cost(a.get("cost_usd"))), e(fmt_cost(b.get("cost_usd"))),
         _delta(a.get("cost_usd"), b.get("cost_usd"), fmt_cost)),
        ("Tokens", fmt_int(tokens(a)), fmt_int(tokens(b)), _delta(tokens(a), tokens(b), fmt_int)),
        ("Model calls", fmt_int(models_a), fmt_int(models_b), _delta(models_a, models_b, fmt_int)),
        ("Tools called", e(_tools_used(a)), e(_tools_used(b)), "" if _tools_used(a) == _tools_used(b) else "different"),
    ]
    alike = [(k, x) for k, x, _, d in facts if d in ("", "the same")]
    fact_rows = "".join(f'<tr><th scope="row">{k}</th><td>{x}</td><td>{y}</td><td class="soft">{e(d)}</td></tr>'
                        for k, x, y, d in facts if d not in ("", "the same"))
    same = "".join(f"<div><dt>{k}</dt><dd>{x}</dd></div>" for k, x in alike)
    same = f'<div class="cmp-same"><h2>The same in both</h2><dl class="meta">{same}</dl></div>' if same else ""
    rows = line_up(steps_a[:MAX_STEPS], steps_b[:MAX_STEPS])
    first = next((i for i, r in enumerate(rows) if r[2]), None)
    lines = []
    for i, (x, y, why) in enumerate(rows):
        here = i == first
        mark = f'<span class="{"first-diff" if here else "soft"}">{"First difference: " if here else ""}{e(why)}</span>' if why else ""
        lines.append(f'<tr{" id=first-difference" if here else ""}{" class=differs" if why else ""}>'
                     f"{_step_cell(a, x)}{_step_cell(b, y)}<td>{mark}</td></tr>")
    jump = ("Every step is the same in both." if first is None else
            f'{fmt_int(sum(1 for r in rows if r[2]))} of {fmt_int(len(rows))} rows differ. '
            '<a href="#first-difference">Go to the first difference</a>')
    if max(len(steps_a), len(steps_b)) > MAX_STEPS:
        jump += f" Only the first {MAX_STEPS} steps of each run are compared."
    root_a, root_b = _root(a), _root(b)

    def text(run: Run, root: Mapping[str, Any], key: str) -> Any:
        return root[key] if root.get(key) is not None else run.get(key)

    return f"""<div class="crumbs"><a href="{href("/traces", project=b["project"])}">Traces</a>
<span aria-hidden="true">/</span><span>Compare</span></div>
<div class="head"><h1>Two runs compared</h1><div class="row-gap">
<a class="btn small" href="{href("/compare", a=b["trace_id"], b=a["trace_id"])}">Swap A and B</a>
<a class="btn small" href="{href("/traces", project=a["project"], agent=a.get("agent_key"), compare=a["trace_id"])}">Pick another B</a></div></div>
{_summary(a, b, (text(a, root_a, "output"), text(b, root_b, "output")), None if first is None else rows[first])}
<div class="panel scroll"><table class="cmp-facts"><thead><tr><td></td>{head(a, "A")}{head(b, "B")}<th>B against A</th></tr></thead>
<tbody>{fact_rows}</tbody></table></div>{same}
{_texts("Input", text(a, root_a, "input"), text(b, root_b, "input"))}
{_texts("Reply", text(a, root_a, "output"), text(b, root_b, "output"))}
<section class="cmp-text scroll" aria-label="Steps"><div class="built-head"><h2>Steps</h2><span class="soft">{jump}</span></div>
<table class="cmp-steps"><thead><tr><th>Run A</th><th>Run B</th><th>Difference</th></tr></thead><tbody>{"".join(lines)}</tbody></table></section>"""


def compare_problem(message: str) -> str:
    return f"""<div class="head"><h1>Compare two runs</h1></div>
<div class="panel empty"><p>{e(message)}</p><p><a href="/traces?compare=pick">Pick two runs from the list</a></p></div>"""
