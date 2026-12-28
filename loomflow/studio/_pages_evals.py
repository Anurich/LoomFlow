"""Experiments: the list, one experiment, and the form that starts one.
(Comparing two is in :mod:`._pages_compare`.)"""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

from ._html import (
    _num,
    _token_field,
    current,
    e,
    first_line,
    fmt_cost,
    fmt_int,
    fmt_ms,
    fmt_ts,
    href,
    version_tag,
)
from ._outcomes import (
    OUTCOMES,
    PASS_MARK,
    TEXT_METRICS,
    Outcome,
    State,
    case_outcome,
    case_runs,
    experiment_state,
    is_long_expected,
    run_outcome,
    score_range,
)

CASES_PER_PAGE = 100


# ---------------------------------------------------------------------------
# Pieces the experiment and comparison pages share
# ---------------------------------------------------------------------------


def plural(count: int, one: str, many: str | None = None) -> str:
    return f"{fmt_int(count)} {one if count == 1 else many or one + 's'}"


def outcome_tag(kind: Outcome, passed: int = 0, runs: int = 1) -> str:
    """How a case or a run did, as a word (``passed 3 of 5`` over
    several runs)."""
    if runs > 1 and kind != "unscored":
        text = f"passed {passed} of {runs}"
        if kind == "passed":
            return f'<span class="status"><span class="dot" aria-hidden="true"></span>{text}</span>'
        return f'<span class="ev-some">{text}</span>' if kind == "sometimes" else f'<span class="worse">{text}</span>'
    return {
        "errored": '<span class="status error">errored</span>',
        "failed": '<span class="worse">failed</span>',
        "unscored": '<span class="soft">not scored</span>',
    }.get(kind, '<span class="status"><span class="dot" aria-hidden="true"></span>passed</span>')


def case_tag(case: Mapping[str, Any]) -> str:
    outcome = case_outcome(case)
    return outcome_tag(outcome.kind, outcome.passed, outcome.runs)


def text_block(title: str, text: Any, *, empty: str = "None") -> str:
    """Recorded text in full, line breaks kept."""
    body = f'<div class="ev-text">{e(text)}</div>' if text else f'<p class="soft">{e(empty)}</p>'
    return f'<div class="ev-block"><h3>{e(title)}</h3>{body}</div>'


def run_link(run: Mapping[str, Any], text: str = "Open run") -> str:
    trace_id = run.get("trace_id")
    return f'<a href="{href("/traces/" + quote(trace_id))}">{e(text)}</a>' if trace_id else ""


def cost_and_time(run: Mapping[str, Any]) -> str:
    parts = [fmt_cost(run["cost_usd"])] if run.get("cost_usd") else []
    if run.get("duration_ms") is not None:
        parts.append(fmt_ms(run["duration_ms"]))
    return ", ".join(parts)


def trial_list(case: Mapping[str, Any]) -> str:
    """The runs of a case that ran several times. Runs that came out the
    same are shown once, with a link to each."""
    groups: dict[tuple[Any, ...], list[tuple[int, Mapping[str, Any]]]] = {}
    for number, run in enumerate(case_runs(case), 1):
        same = (run.get("error"), run.get("output"), tuple((run.get("scores") or {}).items()))
        groups.setdefault(same, []).append((number, run))
    rows = []
    for runs in groups.values():
        run = runs[0][1]
        links = ", ".join(run_link(r, str(n)) or str(n) for n, r in runs)
        scores = ", ".join(f"{k} {_num(round(v, 2))}" for k, v in (run.get("scores") or {}).items())
        body = (f'<p class="ev-error">{e(run["error"])}</p>' if run.get("error") else "") + (
            f'<div class="ev-text">{e(run["output"])}</div>' if run.get("output") else ""
        )
        rows.append(
            f'<li><div class="ev-trial"><span><strong>{"Run" if len(runs) == 1 else "Runs"}</strong> {links}</span>'
            f'{outcome_tag(run_outcome(run))}<span class="soft">{e(scores)}</span></div>'
            f'{body or "<p class=soft>No answer.</p>"}</li>'
        )
    return f'<ol class="ev-trials">{"".join(rows)}</ol>'


def pager(page: int, total: int, link: Any) -> str:
    """Previous and next, when ``total`` cases don't fit one page."""
    if total <= CASES_PER_PAGE:
        return ""
    last = (total - 1) // CASES_PER_PAGE
    start = page * CASES_PER_PAGE
    before = f'<a href="{link(page - 1)}">Previous</a>' if page > 0 else ""
    after = f'<a href="{link(page + 1)}">Next</a>' if page < last else ""
    return (f'<nav class="pager" aria-label="Pages"><span>Cases {start + 1} to {min(start + CASES_PER_PAGE, total)} '
            f'of {fmt_int(total)}</span><span class="row-gap">{before}{after}</span></nav>')


# ---------------------------------------------------------------------------
# The list
# ---------------------------------------------------------------------------


def _metrics_of(exp: Mapping[str, Any]) -> list[str]:
    """Its metrics, in the order the eval listed them."""
    means = exp.get("means") or {}
    named = [m for m in (exp.get("metadata") or {}).get("metrics") or [] if m in means]
    return named + [m for m in means if m not in named]


def _tally(counts: Mapping[Outcome, int]) -> str:
    """The share of cases that passed, as a small bar beside the words."""
    total = sum(counts.values())
    if not total:
        return ""
    parts = (("ok", counts["passed"]), ("some", counts["sometimes"]), ("none", counts["unscored"]),
             ("bad", counts["failed"] + counts["errored"]))
    bars = "".join(f'<span class="{name}" style="flex-grow:{n}"></span>' for name, n in parts if n)
    return f'<span class="ev-tally" aria-hidden="true">{bars}</span>'


def _state_cell(exp: Mapping[str, Any], state: State) -> str:
    counts = exp["outcomes"]
    scored = sum(counts.values())
    passed = f"{counts['passed']} of {scored} passed" if scored else "no results yet"
    unit = "runs" if ((exp.get("metadata") or {}).get("repeats") or 1) > 1 else "cases"
    if state.key == "running":
        return (f'<span class="status running">running</span> <span class="ev-note">{state.done} of {state.total} {unit}'
                f'{", " + passed if scored else ""}</span>')
    if state.key == "failed":
        return f'<span class="status error">failed</span> <span class="ev-note">{e(first_line(state.reason, 60))}</span>'
    if state.key == "stopped":
        return (f'<span class="status interrupted">stopped</span> <span class="ev-note">after {state.done} of '
                f'{state.total} {unit}{", " + passed if scored else ""}</span>')
    return f'{_tally(counts)}<span class="ev-note strong">{passed}</span>'


def _first_steps(*, can_run: bool, has_cases: bool, writable: bool) -> str:
    """What to do when there are no experiments yet."""
    if has_cases:
        collect = '<a href="/datasets">Your datasets</a> have cases to run.'
    elif writable:
        collect = ('<a href="/datasets/new">Make a dataset</a>: a few questions you care about, each with the answer it '
                   "should get. Or open a run and use <strong>Add to dataset</strong>.")
    else:
        collect = "Write a few questions you care about, each with the answer it should get."
    run = (
        '<a href="/evals/new">Run an eval</a>: Studio asks your agent every question and scores the answers.'
        if can_run
        else 'Start Studio with your agent to run it from here: <span class="mono">loom studio --agent app:agent</span>. '
             "Or run it in code:"
    )
    code = "" if can_run else (
        '<pre class="code">import loomflow.studio\nfrom loomflow.eval import Contains, EvalHarness\n\n'
        'loomflow.studio.enable()\ndataset = loomflow.studio.dataset("my questions")\n'
        "await EvalHarness(agent, [Contains()]).run(dataset)</pre>")
    return (f'<div class="panel empty"><h2>No experiments yet</h2><p>An experiment shows how well your agent answers '
            f'a fixed list of questions, so you can tell whether a change made it better.</p>'
            f'<ol class="ev-steps"><li>{collect}</li><li>{run}{code}</li>'
            "<li>Change the agent, run it again, and compare the two here.</li></ol></div>")


def experiments_page(
    experiments: Sequence[Mapping[str, Any]],
    *,
    project: str | None,
    can_run: bool = False,
    running: str | None = None,
    has_cases: bool = False,
    writable: bool = False,
    notice: str | None = None,
) -> str:
    """``running`` is the id of the eval this app is running, if any."""
    run = f'<div class="row-gap"><a class="btn primary" href="{href("/evals/new")}">Run an eval</a></div>' if can_run else ""
    intro = ('<div class="head"><div class="ev-title"><h1>Experiments</h1><p class="lede">Each one ran an agent over a '
             "dataset and scored the answers. Compare two to see what a change did.</p>"
             f"</div>{run}</div>")
    if notice:
        intro += f'<div class="notice ok" role="status">{e(notice)}</div>'
    if not experiments:
        return intro + _first_steps(can_run=can_run, has_cases=has_cases, writable=writable)
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for exp in experiments:
        groups[(exp["project"], exp["dataset"])].append(exp)
    sections = [
        _dataset_section(dataset, exps, running=running, project=None if project else proj, number=n)
        for n, ((proj, dataset), exps) in enumerate(groups.items())
    ]
    return intro + "".join(sections)


def _dataset_section(
    dataset: str, exps: Sequence[Mapping[str, Any]], *, running: str | None, project: str | None, number: int
) -> str:
    metrics = list(dict.fromkeys(m for x in exps for m in _metrics_of(x)))
    head = "".join(f'<th class="num">{e(m)}</th>' for m in metrics)
    states = [experiment_state(x, alive=True if x["id"] == running else None) for x in exps]
    # Offer the last two that finished.
    pick = [i for i, s in enumerate(states) if s.key == "finished"]
    pick = [*pick, *(i for i in range(len(exps)) if i not in pick)][:2]
    rows = []
    for x, state in zip(exps, states, strict=True):
        repeats = (x.get("metadata") or {}).get("repeats") or 1
        each = f", {repeats} runs per case" if repeats > 1 else ""
        scores = "".join(
            f'<td class="num">{format(x["means"][m], ".2f") if m in x["means"] else ""}</td>' for m in metrics
        )
        rows.append(
            f'<tr class="link"><td><a href="{href("/experiments/" + quote(x["id"]))}"><strong>{e(x["name"])}</strong></a>'
            f'{version_tag(x.get("agent_version"))}<div class="ev-sub">{e(fmt_ts(x["started_at"]))}{each}</div></td>'
            f"<td>{_state_cell(x, state)}</td>{scores}</tr>"
        )

    def options(chosen: int) -> str:
        return "".join(
            f'<option value="{e(x["id"])}"{" selected" if i == chosen else ""}>{e(x["name"])}, '
            f'{e(fmt_ts(x["started_at"]))}</option>'
            for i, x in enumerate(exps)
        )

    compare = (
        f'<form class="filters ev-compare" method="get" action="/experiments/compare">'
        f'<label for="b-{number}">Compare</label><select id="b-{number}" name="b">{options(min(pick))}</select>'
        f'<label for="a-{number}">with</label><select id="a-{number}" name="a">{options(max(pick))}</select>'
        f'<button class="btn" type="submit">Compare</button></form>'
        if len(exps) > 1
        else ""
    )
    return (
        f'<section class="panel" aria-label="{e(dataset)}"><div class="panel-head"><h2>{e(dataset)}</h2>'
        f'<span class="soft ev-small">{plural(len(exps), "experiment")}{", " + e(project) if project else ""}</span></div>'
        f'<div class="scroll"><table class="ev-list"><thead><tr><th>Experiment</th><th>Result</th>{head}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>{compare}</section>'
    )


# ---------------------------------------------------------------------------
# One experiment
# ---------------------------------------------------------------------------


def summary_line(counts: Mapping[Outcome, int], repeats: int) -> str:
    """How the cases did, in words."""
    total = sum(counts.values())
    if not total:
        return "No case has finished yet."
    many = repeats > 1
    parts = [f"{counts['passed']} of {plural(total, 'case')} passed{' every time' if many else ''}"]
    if counts["sometimes"]:
        parts.append(f"{counts['sometimes']} passed some of the time")
    if counts["failed"]:
        parts.append(f"{counts['failed']} {'never passed' if many else 'failed'}")
    if counts["errored"]:
        parts.append(f"{counts['errored']} errored")
    if counts["unscored"]:
        parts.append(f"{counts['unscored']} {'was' if counts['unscored'] == 1 else 'were'} not scored")
    return ", ".join(parts) + "."


SHOWN: dict[str, tuple[Outcome, ...]] = {
    "all": OUTCOMES,
    "problems": ("errored", "failed", "sometimes"),
    "errored": ("errored",),
    "sometimes": ("sometimes",),
}


def _status(exp: Mapping[str, Any], state: State, *, token: str | None, cancellable: bool, refreshing: bool) -> str:
    unit = "runs" if ((exp.get("metadata") or {}).get("repeats") or 1) > 1 else "cases"
    if state.key == "running":
        cancel = (
            f'<form class="inline" method="post" action="/experiments/{e(quote(exp["id"]))}/cancel">'
            f'{_token_field(token)}<button class="btn small" type="submit">Cancel</button></form>'
            if cancellable and token
            else ""
        )
        again = "This page refreshes itself." if refreshing else "Reload the page to see more."
        return (f'<div class="notice ok ev-running" role="status"><span>Running: {state.done} of {state.total} {unit} '
                f'done. {again}</span><progress max="{state.total or 1}" value="{state.done}" aria-hidden="true">'
                f"</progress>{cancel}</div>")
    if state.key == "stopped":
        left = state.total - state.done
        missing = f" {left} of {state.total} {unit} didn't run." if left > 0 else ""
        return f'<div class="notice" role="status">Stopped: {e(state.reason)}.{missing}</div>'
    if state.key == "failed":
        return f'<div class="notice" role="status"><strong>The eval failed.</strong> {e(state.reason)}.</div>'
    return ""


_NO_EXPECTED = "None, so only a judge can score it."


def _case_row(case: Mapping[str, Any], *, edit: str | None, open_: bool) -> str:
    """A case: one line to scan, and everything about it when opened."""
    outcome = case_outcome(case)
    expected, output = case.get("expected"), case.get("output")
    runs = case_runs(case)
    # What went wrong, readable without opening it.
    if outcome.kind == "errored":
        error = next(r["error"] for r in runs if r.get("error"))
        sub = f'<span class="ev-error">{e(first_line(error, 220))}</span>'
    elif outcome.kind == "passed":
        sub = f"<span>{e(first_line(output, 170))}</span>"
    else:
        wrong = next((r for r in runs if run_outcome(r) != "passed"), runs[0])
        answer = first_line(wrong.get("output"), 150)
        sub = (f'<span>Expected <q>{e(first_line(expected, 80))}</q></span> ' if expected else "") + (
            f"<span>Got <q>{e(answer)}</q></span>" if answer else "<span>Gave no answer</span>")
    scores = []
    for name, value in (case.get("scores") or {}).items():
        spread = score_range(case, name)
        steady = spread is None or spread[1] - spread[0] < 1e-9
        between = "" if steady or spread is None else (
            f' <span class="faint">({_num(round(spread[0], 2))} to {_num(round(spread[1], 2))})</span>')
        scores.append(f"<span>{e(name)} <strong>{e(_num(round(value, 2)))}</strong>{between}</span>")

    several = len(runs) > 1
    hint = ""
    if is_long_expected(expected) and any(
        (case.get("scores") or {}).get(m) is not None and case["scores"][m] < 1 for m in TEXT_METRICS
    ):
        hint = (f'<p class="ev-hint">{e(_long_reason(len((expected or "").strip())))} Shorten it to the few words the '
                "answer must have, or score with the LLM judge.</p>")
    answer = (
        f'<div class="ev-block"><h3>{len(runs)} runs</h3>{trial_list(case)}</div>'
        if several
        else (f'<div class="ev-block"><h3>Error</h3><p class="ev-error">{e(runs[0]["error"])}</p></div>'
              if runs[0].get("error") else "")
        + (text_block("Answer", output, empty="It gave no answer.") if output or not case.get("error") else "")
    )
    foot = " ".join(x for x in (
        "" if several else run_link(case),
        f'<a href="{edit}">Edit this case</a>' if edit else "",
        f'<span class="soft">{e(cost_and_time(case))}{" per run" if several else ""}</span>' if cost_and_time(case) else "",
    ) if x)
    return (
        f'<details class="ev-case" id="case-{case["position"] + 1}"{" open" if open_ else ""}><summary>'
        f'<span class="ev-verdict">{outcome_tag(outcome.kind, outcome.passed, outcome.runs)}</span>'
        f'<span class="ev-main"><span class="ev-input">{e(first_line(case.get("input"), 200)) or "(empty input)"}</span>'
        f'<span class="ev-sub">{sub}</span></span><span class="ev-scores">{"".join(scores)}</span></summary>'
        f'<div class="ev-body"><div class="ev-sides">{text_block("Input", case.get("input"))}'
        f'{text_block("Expected answer", expected, empty=_NO_EXPECTED)}</div>'
        f'{hint}{answer}<div class="ev-foot">{foot}</div></div></details>'
    )


def _long_reason(length: int) -> str:
    return (f"The expected answer is {fmt_int(length)} characters long. The text metrics look for exactly that text, "
            "so an answer that says the same in other words scores 0.")


def experiment_page(
    exp: Mapping[str, Any],
    *,
    token: str | None = None,
    cancellable: bool = False,
    alive: bool | None = None,
    previous: Mapping[str, Any] | None = None,
    refresh: int | None = None,
    show: str = "all",
    page: int = 0,
    dataset: Mapping[str, Any] | None = None,
    run_again: str | None = None,
) -> str:
    """An experiment: how it did in a line, then its cases, worst first.

    ``alive`` says whether this app is running it (``None``: it started
    elsewhere); ``cancellable`` shows a Cancel button. ``previous`` is
    the experiment to compare it with, ``dataset`` the Studio dataset it
    ran on, if there is one, and ``run_again`` the form to run it again.
    ``refresh`` reloads the page every that many seconds."""
    state = experiment_state(exp, alive=alive)
    counts, means = exp["outcomes"], exp["means"]
    repeats = int((exp.get("metadata") or {}).get("repeats") or 1)
    cases = sorted(exp["cases"], key=lambda c: (OUTCOMES.index(case_outcome(c).kind), c["position"]))
    base = "/experiments/" + quote(exp["id"])
    finished = state.key != "running"

    actions = ""
    if finished and previous:
        actions += (f'<a class="btn" href="{href("/experiments/compare", a=previous["id"], b=exp["id"])}">'
                    f'Compare with {e(previous["name"])}</a>')
    if finished and run_again:
        actions += f'<a class="btn" href="{run_again}">Run again</a>'
    if finished and token:
        actions += f'<a class="btn" href="{href(base + "/delete")}">Delete</a>'

    facts = [(m, format(means[m], ".2f")) for m in _metrics_of(exp)]
    runs = [r for c in cases for r in case_runs(c)]
    # What the harness reported includes the judge's calls; the traces don't.
    cost = (exp.get("summary") or {}).get("cost_usd") or sum(r.get("cost_usd") or 0 for r in runs)
    times = [r["duration_ms"] for r in runs if r.get("duration_ms") is not None]
    if cost:
        facts.append(("cost", fmt_cost(cost)))
    if times:
        facts.append(("typical time per run", fmt_ms(statistics.median(times))))
    metrics = "".join(f"<div><dt>{e(k)}</dt><dd><strong>{e(v)}</strong></dd></div>" for k, v in facts)

    shown = [c for c in cases if case_outcome(c).kind in SHOWN.get(show, OUTCOMES)]
    problems = sum(counts[k] for k in SHOWN["problems"])
    chips = [("all", f"All {len(cases)}")]
    if problems and problems < len(cases) or show == "problems":
        chips.append(("problems", f"Didn't pass {problems}"))
    if counts["errored"] and counts["errored"] < problems or show == "errored":
        chips.append(("errored", f"Errored {counts['errored']}"))
    if counts["sometimes"] and counts["sometimes"] < problems or show == "sometimes":
        chips.append(("sometimes", f"Passed sometimes {counts['sometimes']}"))
    tabs = "".join(
        f'<a class="chip" href="{href(base, show=key if key != "all" else None)}"{current(key == show)}>{e(label)}</a>'
        for key, label in chips
    ) if len(chips) > 1 else ""

    in_dataset = {c["id"] for c in (dataset or {}).get("cases") or []}

    def edit(case: Mapping[str, Any]) -> str | None:
        if dataset is None or not token or case["case_key"] not in in_dataset:
            return None
        return href(f"/datasets/{quote(dataset['id'])}", edit=case["case_key"]) + "#editing"

    start = min(page, max(len(shown) - 1, 0) // CASES_PER_PAGE) * CASES_PER_PAGE
    rows = "".join(
        _case_row(c, edit=edit(c), open_=len(cases) == 1) for c in shown[start:start + CASES_PER_PAGE]
    ) or f'<p class="ev-none">{"No cases to show." if finished else "The first case is still running."}</p>'
    pages = pager(start // CASES_PER_PAGE, len(shown),
                  lambda n: href(base, show=show if show != "all" else None, page=n))
    name = f'<a href="{href("/datasets/" + quote(dataset["id"]))}">{e(exp["dataset"])}</a>' if dataset else e(exp["dataset"])
    about = [f"Dataset {name}", *([f"{repeats} runs per case"] if repeats > 1 else []),
             f"started {e(fmt_ts(exp['started_at']))}"]
    so_far = "So far: " if not finished and sum(counts.values()) else ""
    return f"""<div class="crumbs"><a href="{href("/experiments", project=exp["project"])}">Experiments</a>
<span aria-hidden="true">/</span><span>{e(exp["dataset"])}</span></div>
{live_marker(refresh)}
<div class="head"><div class="ev-title"><h1>{e(exp["name"])}{version_tag(exp.get("agent_version"))}</h1>
<p class="lede">{", ".join(about)}.</p></div>
<div class="row-gap">{actions}</div></div>
{_status(exp, state, token=token, cancellable=cancellable, refreshing=refresh is not None)}
<div class="ev-summary"><p class="ev-line">{_tally(counts)}<strong>{so_far}{e(summary_line(counts, repeats))}</strong></p>
{f'<dl class="meta">{metrics}</dl>' if metrics else ""}
<p class="ev-small soft">A {"run" if repeats > 1 else "case"} passes when each of its scores is {PASS_MARK} or more.
{"Scores are the means over each case's runs, with the lowest and highest beside them." if repeats > 1 else ""}</p></div>
<div class="head"><h2>Cases</h2><div class="row-gap">{tabs}</div></div>
<div class="panel ev-cases">{rows}{pages}</div>"""


def live_marker(refresh: int | None) -> str:
    """What keeps a running eval's page up to date: the page's script
    reads the marker and swaps the page's content in place, so opened
    cases stay open; without scripts the browser reloads the page."""
    if refresh is None:
        return ""
    return (f'<div id="live-eval" data-every="{refresh}" hidden></div>'
            f'<noscript><meta http-equiv="refresh" content="{refresh}"></noscript>')


def starting_page(run: Mapping[str, Any]) -> str:
    return (f'{live_marker(2)}<div class="head"><h1>{e(run["name"])}</h1></div><div class="notice ok" role="status">'
            f'Starting the eval of {e(run["agent"])} on {e(run["dataset"])}. This page refreshes itself.</div>')


def confirm_page(
    *, crumb: tuple[str, str], title: str, text: Sequence[str], action: str, button: str, back: str, token: str
) -> str:
    """Asks before something is deleted. ``text`` is plain text."""
    return f"""<div class="crumbs"><a href="{e(crumb[0])}">{e(crumb[1])}</a>
<span aria-hidden="true">/</span><span>Delete</span></div>
<div class="head"><h1>{e(title)}</h1></div>
<form class="panel pad ev-confirm" method="post" action="{e(action)}">{_token_field(token)}
{"".join(f"<p>{e(t)}</p>" for t in text)}
<div class="row-gap"><button class="btn danger" type="submit">{e(button)}</button><a class="btn" href="{e(back)}">Keep it</a>
</div></form>"""


def delete_experiment_page(exp: Mapping[str, Any], *, token: str) -> str:
    back = f"/experiments/{quote(exp['id'])}"
    return confirm_page(
        crumb=(back, exp["name"]), title=f"Delete {exp['name']}?",
        text=[f"This deletes the experiment, its {plural(len(exp['cases']), 'result')} and the "
              f"{plural(exp['runs_done'], 'recorded run')} behind {'them' if len(exp['cases']) != 1 else 'it'}. "
              "It can't be undone.", "The dataset stays."],
        action=back + "/delete", button="Delete experiment", back=back, token=token,
    )


# ---------------------------------------------------------------------------
# Running evals
# ---------------------------------------------------------------------------

_CHECKS = {
    "runs": "runs without asking",
    "asks": "asks your approval handler first",
    "refused": "refused by the agent's permissions",
    "policy": "your own permission policy decides",
}


def abilities_html(name: str, found: Any) -> str:
    """Which tools an eval of the agent may call (``found`` is the
    :class:`~loomflow.studio._evals.Abilities`)."""
    if not found.tools and not found.problems:
        return f"<p>{e(name)} has no tools, so an eval only calls its model.</p>"
    several = len(found.agents) > 1
    total = plural(len(found.tools), "tool")
    lines = [f'<p>{e(name)} has {total}{" with the agents under it" if several else ""}. An eval calls them '
             "for real: Studio doesn't imitate them.</p>"]
    for agent in found.agents:
        if not agent.tools and not agent.problem:
            continue
        plain = [t for t in agent.tools if not t.destructive]
        items = [
            f'<li><span class="mono">{e(t.name)}</span> <span class="worse">marked destructive</span>'
            f'<span class="soft">, {e(_CHECKS[t.check])}</span></li>'
            for t in agent.tools if t.destructive
        ]
        if plain:
            names = ", ".join(f'<span class="mono">{e(t.name)}</span>' for t in plain)
            items.append(f"<li>{names}<span class=\"soft\">, not marked destructive</span></li>")
        if agent.problem:
            items.append(f'<li><span class="worse">Some tools may be missing here:</span> {e(agent.problem)}.</li>')
        lines.append((f"<h3>{e(agent.agent)}</h3>" if several else "") + f'<ul class="ev-tools">{"".join(items)}</ul>')
    return "".join(lines)


def estimate(cases: int, repeats: int, cost: float | None) -> str:
    """How much an eval will run and cost, in words. The page's script
    says the same when the form changes (``_script._EVALS``)."""
    runs = cases * repeats
    count = f"{plural(cases, 'case')} × {plural(repeats, 'run')} each = " if repeats > 1 else ""
    price = (
        f", about {fmt_cost(cost * runs)} at {fmt_cost(cost)} a run"
        if cost
        else ". No recorded run of this agent has a cost to estimate from"
    )
    return f"{count}{plural(runs, 'run')}{price}."


def eval_form(
    targets: Sequence[Mapping[str, Any]],
    datasets: Sequence[Mapping[str, Any]],
    *,
    token: str,
    dataset_id: str | None,
    agent_key: str | None,
    metrics: Mapping[str, str],
    busy: Mapping[str, Any] | None,
    repeats: int = 1,
) -> str:
    """The form that starts an eval. ``targets`` carry ``key``,
    ``name``, ``spec``, ``abilities`` and ``cost`` (an average run's, or
    ``None``); ``datasets`` their ``long_expected`` count."""
    intro = ('<div class="crumbs"><a href="/experiments">Experiments</a><span aria-hidden="true">/</span>'
             '<span>Run an eval</span></div><div class="head"><div class="ev-title"><h1>Run an eval</h1>'
             '<p class="lede">Asks an agent every question in a dataset and scores the answers.</p></div></div>')
    if busy is not None:
        intro += (f'<div class="notice" role="status">An eval is running: <a href="/experiments/{e(quote(busy["id"]))}">'
                  f'{e(busy["name"])}</a>. Wait for it to finish, or cancel it, to start another.</div>')
    usable = [d for d in datasets if d.get("cases")]
    if not usable:
        return intro + ('<div class="panel empty"><h2>First, some questions to ask</h2><p>A dataset is a list of '
                        "questions, each with the answer it should get. Three or four are enough to start.</p>"
                        '<p><a class="btn primary" href="/datasets/new">Make a dataset</a></p>'
                        '<p class="soft">Or open a run whose answer you want to check in future, and use '
                        "<strong>Add to dataset</strong>.</p></div>")

    target = next((t for t in targets if t["key"] == agent_key), targets[0])
    dataset = next((d for d in usable if d["id"] == dataset_id), usable[0])
    agent_options = "".join(
        f'<option value="{e(t["key"])}" data-cost="{t["cost"] or ""}"{" selected" if t is target else ""}>{e(t["name"])}'
        f'{" (" + e(t["spec"]) + ")" if t.get("spec") else ""}</option>'
        for t in targets
    )
    dataset_options = "".join(
        f'<option value="{e(d["id"])}" data-cases="{int(d["cases"])}"{" selected" if d is dataset else ""}>{e(d["name"])}, '
        f'{plural(d["cases"], "case")} ({e(d["project"])})</option>'
        for d in usable
    )
    checks = "".join(
        f'<label><input type="checkbox" name="metrics" value="{e(k)}"{" checked" if k == "contains" else ""}> '
        f"{e(label)}</label>"
        for k, label in metrics.items()
    )
    # Every agent's tools and every dataset's warning are here; the script
    # shows those of the agent and dataset picked.
    tools = "".join(
        f'<div class="ev-can" data-for-agent="{e(t["key"])}">{abilities_html(t["name"], t["abilities"])}</div>'
        for t in targets
    )
    warnings = "".join(
        f'<p class="ev-hint" data-for-dataset="{e(d["id"])}">{e(long_expected_warning(d["name"], d["long_expected"], d["cases"]))}</p>'
        for d in usable if d.get("long_expected")
    )
    at_once = "".join(f'<option{" selected" if n == 4 else ""}>{n}</option>' for n in (1, 2, 4, 8))
    return intro + f"""<form class="panel pad stack ev-form" id="eval-form" method="post" action="/evals">
{_token_field(token)}
<div class="pair">
<div><label for="e-agent">Agent</label><select id="e-agent" name="agent" required>{agent_options}</select></div>
<div><label for="e-dataset">Dataset</label><select id="e-dataset" name="dataset" required>{dataset_options}</select></div>
</div>
<fieldset><legend>Score each answer by</legend>
<div class="choices ev-choices">{checks}</div>
{warnings}
<div class="ev-judge"><label for="e-judge">Judge model</label>
<input id="e-judge" type="text" name="judge_model" maxlength="100" placeholder="gpt-5-mini" class="ev-short">
<span class="hint">A model that reads each answer and scores it from 0 to 1. Its calls cost extra.</span></div>
</fieldset>
<div class="pair">
<div><label for="e-repeats">Runs per case</label>
<input id="e-repeats" type="number" name="repeats" min="1" max="{MAX_REPEATS}" value="{repeats}" required>
<span class="hint">Answers vary from run to run. 5 shows which cases pass only sometimes.</span></div>
<div><label for="e-cap">Stop after spending (USD)</label><input id="e-cap" type="text" name="max_cost_usd"
 inputmode="decimal" value="1.00" maxlength="12"><span class="hint">Counts every run. Leave empty for no limit.</span></div>
<div><label for="e-name">Name</label><input id="e-name" type="text" name="name" maxlength="100"
 placeholder="What did you change?"><span class="hint">Leave empty for the agent's name and the time.</span></div>
<div><label for="e-concurrency">Runs at the same time</label>
<select id="e-concurrency" name="concurrency">{at_once}</select></div>
</div>
<div class="ev-block"><h3>What the eval may do</h3>{tools}</div>
<p class="ev-estimate" id="e-estimate"><strong>{e(estimate(dataset["cases"], repeats, target["cost"]))}</strong></p>
<div class="row-gap"><button class="btn primary" type="submit"{" disabled" if busy is not None else ""}>Start eval</button>
<span class="soft ev-small">It uses the agent's own model and keys. Each run is recorded.</span></div>
</form>"""


MAX_REPEATS = 50


def long_expected_warning(name: str, count: int, cases: int) -> str:
    which = "Its expected answer is" if cases == 1 else (
        f"{count} of the {cases} expected answers in {name} {'is' if count == 1 else 'are'}")
    return (f"{which} long. “Contains” and “Matches exactly” pass only if the reply has that very text, word for word. "
            f"Shorten {'it' if count == 1 else 'them'} to the few words an answer must have, or use the LLM judge.")


def check_page(
    *,
    target: Mapping[str, Any],
    dataset: Mapping[str, Any],
    fields: Sequence[tuple[str, str]],
    repeats: int,
    cap: float | None,
    warning: str | None,
    token: str,
    back: str,
    missed: bool,
) -> str:
    """Asked before an eval starts when its tools may do harm, or its
    scores won't mean much. ``fields`` are the form's, to post again;
    ``missed`` says the box wasn't ticked."""
    found = target["abilities"]
    dangerous = list(dict.fromkeys(t.name for t in found.dangerous))
    hidden = "".join(f'<input type="hidden" name="{e(k)}" value="{e(v)}">' for k, v in fields)
    runs = int(dataset["cases"]) * repeats
    tick = ""
    if dangerous:
        names = ", ".join(dangerous[:-1]) + (" and " if len(dangerous) > 1 else "") + dangerous[-1]
        what = (f"{names} may be called for real in {'the run' if runs == 1 else f'each of the {fmt_int(runs)} runs'}. "
                "Studio can't undo that.")
    else:
        what = "I know what this agent's tools do, and want to run them for real."
    if found.needs_ok:
        tick = (f'<label class="ev-tick"><input type="checkbox" name="tools_ok" value="1" required> <span>{e(what)}'
                "</span></label>")
    missing = '<div class="notice" role="alert">Tick the box to start the eval.</div>' if missed else ""
    limit = f" It stops after spending {fmt_cost(cap)}." if cap is not None else " It has no spending limit."
    advice = f'<p class="ev-hint">{e(warning)}</p>' if warning else ""
    return f"""<div class="crumbs"><a href="/experiments">Experiments</a><span aria-hidden="true">/</span>
<a href="{e(back)}">Run an eval</a><span aria-hidden="true">/</span><span>Check</span></div>
<div class="head"><h1>Check before you start</h1></div>{missing}
<form class="panel pad ev-form" method="post" action="/evals">{_token_field(token)}{hidden}
<input type="hidden" name="checked" value="1">
<p><strong>{e(target["name"])}</strong> on <strong>{e(dataset["name"])}</strong>:
{e(estimate(dataset["cases"], repeats, target["cost"]))}{e(limit)}</p>
{advice}<div class="ev-block"><h3>What the eval may do</h3>{abilities_html(target["name"], found)}</div>{tick}
<div class="row-gap"><button class="btn primary" type="submit">Start {plural(runs, "run")}</button>
<a class="btn" href="{e(back)}">Change something</a></div></form>"""
