"""Two experiments side by side: what changed, in words, then case by
case with both answers."""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

from ._html import _num, current, e, first_line, fmt_cost, fmt_ms, fmt_ts, href
from ._outcomes import (
    VERDICTS,
    CaseChange,
    Verdict,
    case_outcome,
    case_runs,
    compare_cases,
    experiment_state,
    run_outcome,
    score_means,
    telling_run,
    word_diff,
)
from ._pages_evals import CASES_PER_PAGE, case_tag, pager, plural, run_link, text_block, trial_list

SHOWN: dict[str, tuple[Verdict, ...]] = {
    "all": VERDICTS,
    "changed": ("worse", "mixed", "better"),
    "regressed": ("worse",),
    "improved": ("better",),
    "single": ("only_a", "only_b"),
}
"""The ``show=`` filters."""


def _change(old: float | None, new: float | None, *, lower_better: bool = False, fmt: str = "{:+.2f}") -> str:
    if old is None or new is None:
        return '<span class="soft">can\'t compare</span>'
    delta = new - old
    if abs(delta) < 0.005:
        return '<span class="soft">no change</span>'
    word = "better" if (delta < 0) is lower_better else "worse"
    return f'<span class="{word}">{e(fmt.format(delta))} {word}</span>'


def _ratio(old: float | None, new: float | None, *, floor: float) -> float | None:
    """How many times ``old`` a cost or time is now: 1.0 when the change
    is under ``floor`` or 5%, which is noise; ``None`` if unknown."""
    if old is None or new is None or (not old and new >= floor):
        return None
    return 1.0 if abs(new - old) < floor or abs(new - old) / old < 0.05 else new / old


def _ratio_cell(ratio: float | None, more: str, less: str) -> str:
    if ratio is None:
        return '<span class="soft">can\'t compare</span>'
    if ratio == 1.0:
        return '<span class="soft">about the same</span>'
    if ratio >= 2:
        return f'<span class="worse">{ratio:.1f} times</span>'
    return f'<span class="worse">{ratio - 1:.0%} {more}</span>' if ratio > 1 else (
        f'<span class="better">{1 - ratio:.0%} {less}</span>')


def _ratio_words(ratio: float | None, verb: str, *, times: str, more: str, less: str) -> str:
    """The same for the summary, which mentions only a change of 20% or more."""
    if ratio is None or 0.8 < ratio < 1.2:
        return ""
    if ratio >= 2:
        return f"{verb} {ratio:.1f} times {times}"
    return f"{verb} {ratio - 1:.0%} {more}" if ratio > 1 else f"{verb} {1 - ratio:.0%} {less}"


def _mean(cases: Sequence[Mapping[str, Any]], key: str) -> float | None:
    values = [r[key] for c in cases for r in case_runs(c) if r.get(key) is not None]
    return statistics.fmean(values) if values else None


def _median_time(cases: Sequence[Mapping[str, Any]]) -> float | None:
    values = [r["duration_ms"] for c in cases for r in case_runs(c) if r.get("duration_ms") is not None]
    return statistics.median(values) if values else None


def _errored(cases: Sequence[Mapping[str, Any]]) -> int:
    return sum(1 for c in cases for r in case_runs(c) if r.get("error"))


def compare_page(a: Mapping[str, Any], b: Mapping[str, Any], *, show: str = "all", page: int = 0) -> str:
    """``b`` (the newer) compared with ``a``."""
    changes = compare_cases(a["cases"], b["cases"])
    name_a, name_b = a["name"], b["name"]
    if name_a == name_b:  # tell them apart by when they ran
        name_a, name_b = f"{name_a} ({fmt_ts(a['started_at'])})", f"{name_b} ({fmt_ts(b['started_at'])})"
    counts = {key: sum(1 for c in changes if c.verdict in verdicts) for key, verdicts in SHOWN.items()}
    both = [c for c in changes if c.a is not None and c.b is not None]
    # Averages over the cases both ran: others would tilt them.
    cases_a = [c.a for c in both if c.a is not None]
    cases_b = [c.b for c in both if c.b is not None]
    means_a, means_b = score_means(cases_a), score_means(cases_b)
    metrics = list(dict.fromkeys([*means_b, *means_a]))
    several = max(int((x.get("metadata") or {}).get("repeats") or 1) for x in (a, b)) > 1

    cost_a, cost_b = _mean(cases_a, "cost_usd"), _mean(cases_b, "cost_usd")
    time_a, time_b = _median_time(cases_a), _median_time(cases_b)
    cost, time = _ratio(cost_a, cost_b, floor=1e-7), _ratio(time_a, time_b, floor=50.0)
    spent = [w for w in (_ratio_words(cost, "cost", times="as much", more="more", less="less"),
                         _ratio_words(time, "took", times="as long", more="longer", less="less time")) if w]
    rows = [
        (e(m), _num(round(means_a[m], 2)) if m in means_a else "", _num(round(means_b[m], 2)) if m in means_b else "",
         _change(means_a.get(m), means_b.get(m)))
        for m in metrics
    ]
    if cost_a or cost_b:
        rows.append(("cost per run", fmt_cost(cost_a), fmt_cost(cost_b), _ratio_cell(cost, "more", "less")))
    if time_a is not None and time_b is not None:
        rows.append(("typical time per run", fmt_ms(time_a), fmt_ms(time_b), _ratio_cell(time, "longer", "less")))
    errors = _errored(cases_a), _errored(cases_b)
    if any(errors):
        rows.append(("runs that errored", str(errors[0]), str(errors[1]),
                     _change(float(errors[0]), float(errors[1]), lower_better=True, fmt="{:+.0f}")))
    table = "".join(
        f'<tr><td>{label}</td><td class="num">{e(old)}</td><td class="num"><strong>{e(new)}</strong></td><td>{cell}</td></tr>'
        for label, old, new, cell in rows
    )

    shown = [c for c in changes if c.verdict in SHOWN.get(show, SHOWN["all"])]
    base = {"a": a["id"], "b": b["id"]}
    chips = [("all", "All"), ("changed", "Changed"), ("regressed", "Got worse"), ("improved", "Got better"),
             *([("single", "In one only")] if counts["single"] else [])]
    tabs = "".join(
        f'<a class="chip" href="{href("/experiments/compare", **base, show=key if key != "all" else None)}"'
        f"{current(key == show)}>{label} {counts[key]}</a>"
        for key, label in chips
    )
    start = min(page, max(len(shown) - 1, 0) // CASES_PER_PAGE) * CASES_PER_PAGE
    listed = "".join(
        _change_row(c, name_a, name_b, open_=len(changes) == 1) for c in shown[start:start + CASES_PER_PAGE]
    ) or f'<p class="ev-none">{_NOTHING.get(show, "No cases to show.")}</p>'
    pages = pager(start // CASES_PER_PAGE, len(shown),
                  lambda n: href("/experiments/compare", **base, show=show if show != "all" else None, page=n))

    def head(exp: Mapping[str, Any], name: str) -> str:
        version = f"agent v{exp['agent_version']}, " if exp.get("agent_version") else ""
        return (f'<th class="num"><a href="{href("/experiments/" + quote(exp["id"]))}">{e(name)}</a>'
                f'<div class="ev-sub">{e(version)}{e(fmt_ts(exp["started_at"]))}</div></th>')

    summary = _summary(name_a, name_b, changes=changes, means_a=means_a, means_b=means_b, spent=spent)
    chance = ""
    if (counts["regressed"] or counts["improved"]) and not several:
        chance = ('<p class="ev-small soft">Each case ran once, and answers vary from run to run, so a change in a case or '
                  "two can be chance. Set “Runs per case” to 5 or so to be surer.</p>")
    return f"""<div class="crumbs"><a href="{href("/experiments", project=b["project"])}">Experiments</a>
<span aria-hidden="true">/</span><span>{e(b["dataset"])}</span></div>
<div class="head"><div class="ev-title"><h1>{e(name_b)} compared with {e(name_a)}</h1></div>
<a class="btn" href="{href("/experiments/compare", a=b["id"], b=a["id"])}">Swap the two</a></div>
{_warnings(a, b, name_a, name_b, changes)}
<div class="ev-summary"><p class="ev-line"><strong>{e(summary[0])}</strong></p>
{f"<p>{e(summary[1])}</p>" if summary[1] else ""}{chance}</div>
<section class="panel scroll" aria-label="Averages"><table class="ev-avg"><thead><tr><th>Average</th>{head(a, name_a)}
{head(b, name_b)}<th>Change</th></tr></thead><tbody>{table}</tbody></table></section>
<div class="head"><h2>Cases</h2><div class="row-gap">{tabs}</div></div>
<div class="panel ev-cases">{listed}{pages}</div>"""


_NOTHING = {
    "regressed": "No case got worse.",
    "improved": "No case got better.",
    "changed": "No case's scores changed.",
}


def _warnings(
    a: Mapping[str, Any], b: Mapping[str, Any], name_a: str, name_b: str, changes: Sequence[CaseChange]
) -> str:
    """What makes the comparison less than like for like."""
    notes = []
    if a["dataset"] != b["dataset"]:
        notes.append(f"These ran on different datasets, {a['dataset']} and {b['dataset']}.")
    for exp, name in ((a, name_a), (b, name_b)):
        state = experiment_state(exp)
        if state.key == "running":
            notes.append(f"{name} is still running.")
        elif state.key == "stopped":
            notes.append(f"{name} stopped before it finished.")
    only_a = sum(1 for c in changes if c.verdict == "only_a")
    only_b = sum(1 for c in changes if c.verdict == "only_b")
    if only_a or only_b:
        parts = [f"{plural(n, 'case')} ran only in {name}" for n, name in ((only_a, name_a), (only_b, name_b)) if n]
        notes.append(f"{' and '.join(parts)}. {'It is' if only_a + only_b == 1 else 'They are'} listed below but left "
                     "out of the counts and averages.")
    edited = sum(1 for c in changes if c.edited)
    if edited:
        notes.append(f"{plural(edited, 'case')} had {'its' if edited == 1 else 'their'} input or expected answer edited "
                     "between the two.")
    return "".join(f'<div class="notice">{e(n)}</div>' for n in notes)


def _summary(
    name_a: str,
    name_b: str,
    *,
    changes: Sequence[CaseChange],
    means_a: Mapping[str, float],
    means_b: Mapping[str, float],
    spent: Sequence[str],
) -> tuple[str, str]:
    """The comparison in words: the cases, then the averages."""
    count = {v: sum(1 for c in changes if c.verdict == v) for v in ("worse", "better", "mixed", "same")}
    if not sum(count.values()):
        return "The two have no case in common, so there is nothing to compare.", ""
    better, worse = plural(count["better"], "case"), plural(count["worse"], "case")
    if count["better"] and count["worse"]:
        first = f"{name_b} did better on {better} and worse on {count['worse']}."
    elif count["better"] or count["worse"]:
        good = bool(count["better"])
        first = f"{name_b} did {'better' if good else 'worse'} on {better if good else worse} and {'worse' if good else 'better'} on none."
    else:
        first = "No case got better or worse." if not count["mixed"] else f"{name_b} is neither clearly better nor worse."
    if count["mixed"]:
        first += f" {plural(count['mixed'], 'case')} moved both ways, up on one score and down on another."
    if count["same"]:
        first += f" {count['same']} scored the same."
    moves = []
    for metric in [m for m in means_b if m in means_a][:3]:
        old, new = round(means_a[metric], 2), round(means_b[metric], 2)
        moves.append(f"{metric} stayed at {_num(new)}" if old == new else
                     f"{metric} went {'up' if new > old else 'down'} from {_num(old)} to {_num(new)}")
    second = f"On average {_listed(moves)}." if moves else ""
    if spent:
        second += f" A run {' and '.join(spent)}."
    return first, second.strip()


def _listed(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


_VERDICTS: dict[Verdict, str] = {
    "worse": '<span class="worse">got worse</span>',
    "better": '<span class="better">got better</span>',
    "mixed": '<span class="ev-some">mixed</span>',
    "same": '<span class="soft">same</span>',
}


def _marked(pieces: Sequence[tuple[str, bool]]) -> str:
    out = []
    for text, differs in pieces:
        if not differs:
            out.append(e(text))
            continue
        # The space before a word isn't part of the difference.
        word = text.lstrip()
        out.append(f"{e(text[:len(text) - len(word)])}<mark>{e(word)}</mark>")
    return "".join(out)


def _side(case: Mapping[str, Any] | None, name: str, answer: str, shown: int) -> str:
    """One experiment's answer to the case, the one its run ``shown`` gave."""
    if case is None:
        return f'<div class="ev-side"><h3>{e(name)}</h3><p class="soft">Didn\'t run this case.</p></div>'
    runs = case_runs(case)
    run = runs[shown]
    error = f'<p class="ev-error">{e(run["error"])}</p>' if run.get("error") else ""
    text = f'<div class="ev-text">{answer}</div>' if answer else ("" if error else '<p class="soft">It gave no answer.</p>')
    more = ""
    if len(runs) > 1:
        how = {"passed": "passed", "errored": "errored", "unscored": "wasn't scored"}.get(run_outcome(run), "failed")
        more = f"<details><summary>All {len(runs)} runs</summary>{trial_list(case)}</details>"
        text = f'<p class="soft ev-small">Run {shown + 1}, which {how}:</p>{error}{text}'
        error = ""
    return (f'<div class="ev-side"><div class="ev-trial"><h3>{e(name)}</h3>{case_tag(case)}{run_link(run)}</div>'
            f"{error}{text}{more}</div>")


def _change_row(change: CaseChange, name_a: str, name_b: str, *, open_: bool) -> str:
    a, b, case = change.a, change.b, change.case
    scores_a, scores_b = (a or {}).get("scores") or {}, (b or {}).get("scores") or {}
    names = list(dict.fromkeys([*scores_b, *scores_a]))

    def was_now(old: str, new: str) -> str:
        return f"{old} <span class=\"faint\">to</span> <strong>{new}</strong>"

    def value(scores: Mapping[str, Any], side: Mapping[str, Any] | None, name: str) -> str:
        if name in scores:
            return e(_num(round(scores[name], 2)))
        return "error" if side and side.get("error") else "none"

    if a is None or b is None:
        verdict = f'<span class="soft">only in {e(first_line(name_b if a is None else name_a, 30))}</span>'
        brief = "".join(f"<span>{e(n)} <strong>{value(scores_b or scores_a, case, n)}</strong></span>" for n in names)
    else:
        verdict = _VERDICTS[change.verdict]
        brief = "".join(
            f"<span>{e(n)} "
            + (was_now(value(scores_a, a, n), value(scores_b, b, n)) if scores_a.get(n) != scores_b.get(n)
               else f"<strong>{value(scores_b, b, n)}</strong>") + "</span>"
            for n in names
        ) or ("<span>errored in both</span>" if a.get("error") and b.get("error") else "")

    # Of several runs, the ones that show the change.
    good = {"worse": True, "better": False}.get(change.verdict)
    at_a = telling_run(a, good=good) if a else 0
    at_b = telling_run(b, good=None if good is None else not good) if b else 0

    def said(side: Mapping[str, Any], at: int) -> str:
        run = case_runs(side)[at]
        if run.get("error"):
            return f'<span class="ev-error">{e(first_line(run["error"], 110))}</span>'
        return f"<q>{e(first_line(run.get('output'), 110))}</q>" if run.get("output") else "no answer"

    if a is None or b is None or change.verdict == "same":
        sub = f"<span>{said(case, 0)}</span>"
    else:
        sub = f'<span class="ev-own">Was {said(a, at_a)}</span><span class="ev-own">Now {said(b, at_b)}</span>'
        if len(case_runs(a)) > 1 or len(case_runs(b)) > 1:
            old, new = case_outcome(a), case_outcome(b)
            sub = f"<span>Passed {old.passed} of {old.runs}, now {new.passed} of {new.runs}.</span> {sub}"

    text_a = str(case_runs(a)[at_a].get("output") or "") if a else ""
    text_b = str(case_runs(b)[at_b].get("output") or "") if b else ""
    note = ""
    if a is not None and b is not None and text_a and text_b:
        diff = word_diff(text_a, text_b)
        answer_a, answer_b = _marked(diff.a), _marked(diff.b)
        note = {"same": "Both gave the same answer.", "all": "The answers have few words in common, so none are marked.",
                "long": "The answers are too long to mark what differs."}.get(
                    diff.note, "Marked words are not in the other answer.")
    else:
        answer_a, answer_b = e(text_a), e(text_b)

    def moved(name: str) -> str:
        if (a or {}).get("error") and name not in scores_a:
            return '<span class="better">no error now</span>'
        if (b or {}).get("error") and name not in scores_b:
            return '<span class="worse">an error now</span>'
        return _change(scores_a.get(name), scores_b.get(name))

    rows = "".join(
        f'<tr><td>{e(n)}</td><td class="num">{value(scores_a, a, n) if a else ""}</td>'
        f'<td class="num"><strong>{value(scores_b, b, n) if b else ""}</strong></td>'
        f"<td>{moved(n) if a and b else ''}</td></tr>"
        for n in names
    )
    each = " per run" if len(case_runs(case)) > 1 else ""
    if any(x and x.get("cost_usd") for x in (a, b)):
        rows += (f'<tr><td>cost{each}</td><td class="num">{fmt_cost(a["cost_usd"]) if a else ""}</td>'
                 f'<td class="num"><strong>{fmt_cost(b["cost_usd"]) if b else ""}</strong></td><td></td></tr>')
    if any(x and x.get("duration_ms") is not None for x in (a, b)):
        rows += (f'<tr><td>time{each}</td><td class="num">{fmt_ms(a["duration_ms"]) if a else ""}</td>'
                 f'<td class="num"><strong>{fmt_ms(b["duration_ms"]) if b else ""}</strong></td><td></td></tr>')

    asked = [text_block("Input", case.get("input")), text_block("Expected answer", case.get("expected"))]
    if change.edited and a is not None and b is not None:
        # Both versions of each, so an edit is easy to see.
        asked = [
            text_block(title if (a.get(key) or "") == (b.get(key) or "") else f"{title} in {name}", side.get(key))
            for key, title in (("input", "Input"), ("expected", "Expected answer"))
            for side, name in ((a, name_a), (b, name_b))
            if side is b or (a.get(key) or "") != (b.get(key) or "")
        ]
    return (
        f'<details class="ev-case" id="case-{e(case["case_key"])}"{" open" if open_ else ""}><summary>'
        f'<span class="ev-verdict">{verdict}</span><span class="ev-main">'
        f'<span class="ev-input">{e(first_line(case.get("input"), 200)) or "(empty input)"}</span>'
        f'<span class="ev-sub">{sub}</span></span><span class="ev-scores">{brief}</span></summary>'
        f'<div class="ev-body"><div class="ev-sides">{"".join(asked)}</div><div class="ev-sides">{_side(a, name_a, answer_a, at_a)}{_side(b, name_b, answer_b, at_b)}</div>'
        f'{f"<p class={chr(34)}ev-small soft{chr(34)}>{note}</p>" if note else ""}'
        f'<div class="scroll"><table class="ev-scoretable"><thead><tr><th>Score</th><th class="num">{e(first_line(name_a, 40))}</th>'
        f'<th class="num">{e(first_line(name_b, 40))}</th><th>Change</th></tr></thead><tbody>{rows}</tbody></table></div>'
        "</div></details>"
    )
