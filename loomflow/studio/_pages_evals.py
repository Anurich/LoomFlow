"""Experiments, their comparison, datasets and the eval form."""

from __future__ import annotations

import json
import re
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
    trace_link,
    version_tag,
)

# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def _metric_means(exp: Mapping[str, Any]) -> dict[str, float]:
    metrics = (exp.get("summary") or {}).get("metrics") or {}
    means = {name: float(v["mean"]) for name, v in metrics.items() if isinstance(v, Mapping) and "mean" in v}
    if means or not exp.get("cases"):
        return means
    # Running, or stopped before the harness summed up: from the cases.
    totals: dict[str, list[float]] = defaultdict(list)
    for case in exp["cases"]:
        for name, value in (case.get("scores") or {}).items():
            if isinstance(value, int | float):
                totals[name].append(float(value))
    return {name: sum(v) / len(v) for name, v in sorted(totals.items())}


def experiments_page(
    experiments: Sequence[Mapping[str, Any]], *, project: str | None, can_run: bool = False
) -> str:
    run = f'<div class="row-gap"><a class="btn primary" href="{href("/evals/new")}">Run an eval</a></div>' if can_run else ""
    intro = ('<div class="head"><div class="row-gap" style="flex-direction:column;align-items:flex-start">'
             '<h1>Experiments</h1><p class="lede">Each <span class="mono">EvalHarness</span> run, grouped by '
             f"dataset. Compare two runs on the same dataset to see what improved and what regressed.</p></div>{run}</div>")
    if not experiments:
        first = ("No experiments yet. Use <strong>Run an eval</strong>, or run one in code with Studio on:"
                 if can_run else "No experiments yet. Run an eval with Studio on:")
        return intro + (f'<div class="panel empty"><p>{first}</p>'
                        '<pre class="code">loomflow.studio.enable()\nreport = await EvalHarness(agent, metrics).run(dataset)</pre>'
                        '<p class="soft">or <span class="mono">LOOMFLOW_STUDIO=1 loom eval cases.jsonl --agent app:agent</span></p></div>')
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for exp in experiments:
        groups[(exp["project"], exp["dataset"])].append(exp)
    sections = []
    for (proj, dataset), exps in groups.items():
        metric_names = sorted({m for exp in exps for m in _metric_means(exp)})
        head = "".join(f'<th class="num">{e(m)}</th>' for m in metric_names)
        rows = "".join(
            f'<tr class="link"><td><a href="{href("/experiments/" + quote(x["id"]))}"><strong>{e(x["name"])}</strong></a>'
            f'{version_tag(x.get("agent_version"))}</td>'
            f'<td class="soft">{e(fmt_ts(x["started_at"]))}</td><td class="num">{fmt_int(x.get("cases"))}</td>'
            + "".join(
                f'<td class="num">{e(f"{_metric_means(x)[m]:.2f}" if m in _metric_means(x) else "")}</td>'
                for m in metric_names
            )
            + "</tr>"
            for x in exps
        )
        options_a = "".join(
            f'<option value="{e(x["id"])}"{" selected" if i == 1 else ""}>{e(x["name"])}, {e(fmt_ts(x["started_at"]))}</option>'
            for i, x in enumerate(exps)
        )
        options_b = "".join(
            f'<option value="{e(x["id"])}"{" selected" if i == 0 else ""}>{e(x["name"])}, {e(fmt_ts(x["started_at"]))}</option>'
            for i, x in enumerate(exps)
        )
        compare = (
            f'<form class="filters" method="get" action="/experiments/compare" style="padding:14px 16px">'
            f'<label class="check" for="a-{e(dataset)}">Baseline</label><select id="a-{e(dataset)}" name="a">{options_a}</select>'
            f'<label class="check" for="b-{e(dataset)}">Against</label><select id="b-{e(dataset)}" name="b">{options_b}</select>'
            f'<button class="btn primary" type="submit">Compare</button></form>'
            if len(exps) > 1
            else ""
        )
        sections.append(
            f'<section class="panel scroll" aria-label="{e(dataset)}"><div class="panel-head">'
            f'<h2>Dataset {e(dataset)}</h2><span class="soft" style="font-size:13px">'
            f'{len(exps)} run{"s" if len(exps) != 1 else ""}{"" if project else ", " + e(proj)}</span></div>'
            f'<table><thead><tr><th>Experiment</th><th>Started</th><th class="num">Cases</th>{head}</tr></thead>'
            f"<tbody>{rows}</tbody></table>{compare}</section>"
        )
    return intro + "".join(sections)


def _case_scores(case: Mapping[str, Any]) -> str:
    if case.get("error"):
        return f'<span class="status error">error</span> <span class="soft">{e(case["error"])}</span>'
    return ", ".join(f"{e(k)} {e(_num(v))}" for k, v in (case.get("scores") or {}).items())


def experiment_page(
    exp: Mapping[str, Any],
    *,
    token: str | None = None,
    cancellable: bool = False,
    previous: Mapping[str, Any] | None = None,
    refreshing: bool = False,
) -> str:
    """An experiment's cases and scores. While it runs (no ``ended_at``)
    it shows its progress, and a Cancel button when ``cancellable``
    (this app started it); ``previous`` is the run to compare it with;
    ``refreshing`` says the page reloads itself."""
    means = _metric_means(exp)
    summary = exp.get("summary") or {}
    total = (exp.get("metadata") or {}).get("cases") or len(exp["cases"])
    done = len(exp["cases"])
    status = ""
    if exp.get("ended_at") is None:
        cancel = (
            f'<form class="inline" method="post" action="/experiments/{e(quote(exp["id"]))}/cancel">'
            f'{_token_field(token)}<button class="btn small" type="submit">Cancel</button></form>'
            if cancellable and token
            else ""
        )
        again = " This page refreshes itself." if refreshing else " Reload the page to see more."
        status = (f'<div class="notice ok row-gap" role="status" style="justify-content:space-between">'
                  f'<span>Running: {done} of {total} cases done.{again}</span>{cancel}</div>')
    elif summary.get("stopped"):
        skipped = f" {summary['skipped']} cases didn't run." if summary.get("skipped") else ""
        status = f'<div class="notice" role="status">Stopped: {e(summary["stopped"])}.{e(skipped)}</div>'
    compare = (
        f'<a class="btn" href="{href("/experiments/compare", a=previous["id"], b=exp["id"])}">'
        f'Compare with {e(previous["name"])}</a>'
        if previous and exp.get("ended_at") is not None
        else ""
    )
    metrics = "".join(f"<div><dt>{e(k)}</dt><dd><strong>{e(f'{v:.2f}')}</strong></dd></div>" for k, v in means.items())
    rows = "".join(
        f'<tr><td class="num faint">{e(c["position"] + 1)}</td><td>{e(first_line(c.get("input"), 160))}</td>'
        f'<td class="soft">{e(first_line(c.get("expected"), 120))}</td><td>{e(first_line(c.get("output"), 160))}</td>'
        f"<td>{_case_scores(c)}</td>"
        f'<td>{trace_link(c.get("trace_id"))}</td></tr>'
        for c in exp["cases"]
    )
    version = f' <span class="ver">v{e(exp["agent_version"])}</span>' if exp.get("agent_version") else ""
    return f"""<div class="crumbs"><a href="{href("/experiments", project=exp["project"])}">Experiments</a>
<span aria-hidden="true">/</span><span>{e(exp["dataset"])}</span></div>
<div class="head"><div class="row-gap" style="flex-direction:column;align-items:flex-start">
<h1>{e(exp["name"])}{version}</h1>
<p class="lede">Dataset {e(exp["dataset"])}, {len(exp["cases"])} cases, started {e(fmt_ts(exp["started_at"]))}.</p></div>
<div class="row-gap">{compare}</div></div>
{status}
{f'<dl class="meta">{metrics}</dl>' if metrics else ""}
<div class="panel scroll"><table><thead><tr><th class="num">#</th><th>Input</th><th>Expected</th><th>Output</th>
<th>Scores</th><th></th></tr></thead><tbody>{rows}</tbody></table></div>"""


def compare_page(a: Mapping[str, Any], b: Mapping[str, Any], *, show: str) -> str:
    means_a, means_b = _metric_means(a), _metric_means(b)
    order = list((a.get("metadata") or {}).get("metrics") or []) or sorted(set(means_a) | set(means_b))
    metric_names = [m for m in order if m in means_a or m in means_b]
    primary = metric_names[0] if metric_names else None

    def change(old: float | None, new: float | None, *, lower_better: bool = False, fmt: str = "{:+.2f}") -> str:
        if old is None or new is None:
            return '<span class="soft">n/a</span>'
        delta = new - old
        if abs(delta) < 1e-9:
            return '<span class="soft">no change</span>'
        good = delta < 0 if lower_better else delta > 0
        word = "better" if good else "worse"
        return f'<span class="{word}">{e(fmt.format(delta))} {word}</span>'

    def relative(old: float | None, new: float | None, *, floor: float) -> str:
        """Lower is better; under ``floor`` (absolute) or 5% it's noise."""
        if old is None or new is None:
            return '<span class="soft">n/a</span>'
        delta = new - old
        if abs(delta) < floor or (old and abs(delta) / old < 0.05):
            return '<span class="soft">no change</span>'
        word = "better" if delta < 0 else "worse"
        amount = f"{delta / old:+.0%}" if old else e(f"{delta:+g}")
        return f'<span class="{word}">{e(amount)} {word}</span>'

    metric_rows = "".join(
        f'<tr><td class="mono">{e(m)}</td><td class="num">{e(_num(means_a[m]) if m in means_a else "")}</td>'
        f'<td class="num"><strong>{e(_num(means_b[m]) if m in means_b else "")}</strong></td>'
        f"<td>{change(means_a.get(m), means_b.get(m))}</td></tr>"
        for m in metric_names
    )

    def mean_of(exp: Mapping[str, Any], key: str) -> float | None:
        values = [c[key] for c in exp["cases"] if c.get(key) is not None]
        return statistics.fmean(values) if values else None

    def p50(exp: Mapping[str, Any]) -> float | None:
        values = [c["duration_ms"] for c in exp["cases"] if c.get("duration_ms") is not None]
        return statistics.median(values) if values else None

    cost_a, cost_b = mean_of(a, "cost_usd"), mean_of(b, "cost_usd")
    if cost_a or cost_b:
        metric_rows += (
            f'<tr><td>cost per case</td><td class="num">{e(fmt_cost(cost_a))}</td>'
            f'<td class="num"><strong>{e(fmt_cost(cost_b))}</strong></td>'
            f'<td>{relative(cost_a, cost_b, floor=1e-7)}</td></tr>'
        )
    lat_a, lat_b = p50(a), p50(b)
    if lat_a is not None and lat_b is not None:
        metric_rows += (
            f'<tr><td>latency p50</td><td class="num">{e(fmt_ms(lat_a))}</td>'
            f'<td class="num"><strong>{e(fmt_ms(lat_b))}</strong></td>'
            f'<td>{relative(lat_a, lat_b, floor=50.0)}</td></tr>'
        )
    errors_a = sum(1 for c in a["cases"] if c.get("error"))
    errors_b = sum(1 for c in b["cases"] if c.get("error"))
    if errors_a or errors_b:
        metric_rows += (
            f'<tr><td>cases that errored</td><td class="num">{errors_a}</td><td class="num"><strong>{errors_b}</strong></td>'
            f'<td>{change(float(errors_a), float(errors_b), lower_better=True, fmt="{:+.0f}")}</td></tr>'
        )

    cases_a = {c["case_key"]: c for c in a["cases"]}
    joined: list[tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]] = [
        (cases_a.get(c["case_key"]), c) for c in b["cases"]
    ]
    in_b = {c["case_key"] for c in b["cases"]}
    joined += [(c, None) for c in a["cases"] if c["case_key"] not in in_b]

    def verdict(ca: Mapping[str, Any] | None, cb: Mapping[str, Any] | None) -> str:
        if ca is None:
            return "new"
        if cb is None:
            return "missing"
        if cb.get("error") and not ca.get("error"):
            return "regressed"
        if ca.get("error") and not cb.get("error"):
            return "improved"
        sa = (ca.get("scores") or {}).get(primary) if primary else None
        sb = (cb.get("scores") or {}).get(primary) if primary else None
        if sa is None or sb is None or abs(sb - sa) < 1e-9:
            return "same"
        return "improved" if sb > sa else "regressed"

    verdicts = [(ca, cb, verdict(ca, cb)) for ca, cb in joined]
    improved = sum(1 for *_, v in verdicts if v == "improved")
    regressed = sum(1 for *_, v in verdicts if v == "regressed")
    changed = sum(1 for *_, v in verdicts if v not in ("same",))
    shown = [x for x in verdicts if show == "all" or (show == "changed" and x[2] != "same")
             or (show == "regressed" and x[2] == "regressed")]

    def score_cell(case: Mapping[str, Any] | None) -> str:
        if case is None:
            return '<span class="soft">not run</span>'
        if case.get("error"):
            return '<span class="status error">error</span>'
        value = (case.get("scores") or {}).get(primary) if primary else None
        return e(_num(value)) if value is not None else ""

    labels = {"improved": '<span class="better">improved</span>',
              "regressed": '<span class="status error">regressed</span>',
              "same": '<span class="soft">same</span>', "new": '<span class="soft">new case</span>',
              "missing": '<span class="soft">not in this run</span>'}
    case_rows = "".join(
        f'<tr><td>{e(first_line((cb or ca or {}).get("input"), 150))}</td>'
        f'<td class="soft">{e(first_line((cb or ca or {}).get("expected"), 110))}</td>'
        f"<td>{score_cell(ca)}</td><td><strong>{score_cell(cb)}</strong></td><td>{labels[v]}</td>"
        f'<td>{trace_link(cb.get("trace_id") if cb else None)}</td></tr>'
        for ca, cb, v in shown
    ) or '<tr><td colspan="6" class="soft">No cases to show.</td></tr>'
    base = {"a": a["id"], "b": b["id"]}
    tabs = "".join(
        f'<a class="chip" href="{href("/experiments/compare", **base, show=key)}"'
        f'{current(key == show)}>{e(label)}</a>'
        for key, label in (("all", f"All {len(verdicts)}"), ("changed", f"Changed {changed}"),
                           ("regressed", f"Regressed {regressed}"))
    )

    def head(exp: Mapping[str, Any], role: str) -> str:
        version = f", agent v{exp['agent_version']}" if exp.get("agent_version") else ""
        return (f'<th class="num"><span style="display:flex;flex-direction:column;gap:2px;align-items:flex-end">'
                f'<span style="color:var(--ink);font-size:14px">{e(exp["name"])}</span>'
                f'<span class="faint" style="font-weight:400">{e(role + version)}, {e(fmt_ts(exp["started_at"]))}</span>'
                "</span></th>")

    note = "" if a["dataset"] == b["dataset"] else (
        f'<div class="notice">These runs used different datasets ({e(a["dataset"])} and {e(b["dataset"])}); '
        "only cases present in both are compared.</div>")
    return f"""<div class="crumbs"><a href="{href("/experiments", project=b["project"])}">Experiments</a>
<span aria-hidden="true">/</span><span>{e(b["dataset"])}</span></div>
<div class="head"><div class="row-gap" style="flex-direction:column;align-items:flex-start">
<h1>{e(a["name"])} against {e(b["name"])}</h1>
<p class="lede">Dataset {e(b["dataset"])}, {len(verdicts)} cases. {improved} improved, {regressed} regressed,
{len(verdicts) - changed} unchanged{f", judged on {primary}" if primary else ""}.</p></div></div>
{note}
<section class="panel scroll" aria-label="Metrics"><table><thead><tr><th>Metric</th>{head(a, "baseline")}{head(b, "this run")}
<th>Change</th></tr></thead><tbody>{metric_rows}</tbody></table></section>
<div class="head"><h2>Cases</h2><div class="row-gap">{tabs}</div></div>
<div class="panel scroll"><table><thead><tr><th>Input</th><th>Expected</th><th>Baseline</th><th>This run</th>
<th>Change</th><th></th></tr></thead><tbody>{case_rows}</tbody></table></div>"""


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


def datasets_page(datasets: Sequence[Mapping[str, Any]], *, project: str | None, writable: bool) -> str:
    how = ("Add a run to one from its trace page, with the answer it should have given."
           if writable else "This Studio is read-only, so cases can't be added here.")
    intro = ('<div class="head"><div class="row-gap" style="flex-direction:column;align-items:flex-start">'
             f'<h1>Datasets</h1><p class="lede">Cases collected from recorded runs, to run evals on. {e(how)}</p>'
             "</div></div>")
    if not datasets:
        return intro + ('<div class="panel empty"><p>No datasets yet.</p><p class="soft">Open a trace whose answer '
                        "you want to check in future, and use <strong>Add to a dataset</strong>.</p></div>")
    rows = "".join(
        f'<tr><td><a href="/datasets/{e(quote(d["id"]))}"><strong>{e(d["name"])}</strong></a></td>'
        f'{"" if project else "<td>" + e(d["project"]) + "</td>"}'
        f'<td class="num">{fmt_int(d["cases"])}</td><td class="soft">{e(fmt_ts(d.get("updated_at")))}</td></tr>'
        for d in datasets
    )
    project_head = "" if project else "<th>Project</th>"
    return intro + f"""<div class="panel scroll"><table><thead><tr><th>Dataset</th>{project_head}
<th class="num">Cases</th><th>Last added</th></tr></thead><tbody>{rows}</tbody></table></div>"""


def dataset_page(dataset: Mapping[str, Any], *, token: str | None, can_run: bool = False) -> str:
    cases = dataset.get("cases") or []
    base = f"/datasets/{quote(dataset['id'])}"
    rows = []
    for c in cases:
        source = trace_link(c["trace_id"], "run") if c.get("trace_id") and c.get("trace_exists") else (
            '<span class="faint">deleted</span>' if c.get("trace_id") else "")
        remove = (
            f'<form class="inline" method="post" action="{e(base)}/cases/{e(quote(c["id"]))}/delete">'
            f'{_token_field(token)}<button class="link-btn" type="submit">Remove</button></form>'
            if token
            else ""
        )
        rows.append(
            f'<tr><td>{e(first_line(c["input"], 140))}</td><td>{e(first_line(c.get("expected"), 140))}</td>'
            f'<td>{source}</td><td class="soft">{e(fmt_ts(c["created_at"]))}</td><td>{remove}</td></tr>'
        )
    table = "".join(rows) or '<tr><td colspan="5" class="soft">No cases. Add runs from their trace pages.</td></tr>'
    name = json.dumps(dataset["name"])
    usage = f"""import loomflow.studio
from loomflow.eval import Contains, EvalHarness

dataset = loomflow.studio.dataset({name})
await EvalHarness(agent, [Contains()]).run(dataset, experiment="my change")"""
    count = len(cases)
    run_button = (
        f'<a class="btn primary" href="{href("/evals/new", dataset=dataset["id"])}">Run eval</a>'
        if can_run and cases
        else ""
    )
    hint = (
        ""
        if can_run or not token
        else '<p class="soft">To run it from here, start Studio with the agents it may run: '
             '<span class="mono">loom studio --agent app.agents:billing</span>.</p>'
    )
    return f"""<div class="crumbs"><a href="{href("/datasets", project=dataset["project"])}">Datasets</a>
<span aria-hidden="true">/</span><span>{e(dataset["name"])}</span></div>
<div class="head"><div class="row-gap" style="flex-direction:column;align-items:flex-start"><h1>{e(dataset["name"])}</h1>
<p class="lede">{count} case{"" if count == 1 else "s"} in project {e(dataset["project"])}.</p></div>
<div class="row-gap">{run_button}<a class="btn" href="{e(base)}.jsonl">Download JSONL</a></div></div>
<div class="panel scroll"><table><thead><tr><th>Input</th><th>Expected</th><th>From</th><th>Added</th><th></th></tr>
</thead><tbody>{table}</tbody></table></div>
<section class="panel pad" aria-label="Run an eval on it"><h2>Run an eval on it</h2>
<pre class="code">{e(usage)}</pre>
{hint}
<p class="soft">Or download the JSONL file and run <span class="mono">loom eval {e(safe_name(dataset["name"]))}.jsonl --agent app:agent --studio</span>.
Each case keeps its id, so experiments on this dataset compare case by case.</p></section>"""


def dataset_jsonl(dataset: Mapping[str, Any]) -> str:
    """The dataset as JSONL that ``Dataset.from_jsonl`` reads."""
    lines = [
        json.dumps({
            "id": c["id"],
            "input": c["input"],
            "expected": c.get("expected"),
            "metadata": {"studio_trace": c["trace_id"]} if c.get("trace_id") else {},
        }, ensure_ascii=False)
        for c in dataset.get("cases") or []
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def safe_name(name: str) -> str:
    """``name`` as a file name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "dataset"


# ---------------------------------------------------------------------------
# Running evals
# ---------------------------------------------------------------------------


def eval_form(
    targets: Sequence[Mapping[str, Any]],
    datasets: Sequence[Mapping[str, Any]],
    *,
    token: str,
    dataset_id: str | None,
    agent_key: str | None,
    metrics: Mapping[str, str],
    busy: Mapping[str, Any] | None,
) -> str:
    """The form that starts an eval. ``targets`` carry ``key``,
    ``name``, ``spec`` and ``cost`` (an average run's, or ``None``)."""
    intro = ('<div class="crumbs"><a href="/experiments">Experiments</a><span aria-hidden="true">/</span>'
             '<span>Run an eval</span></div><div class="head"><div class="row-gap" style="flex-direction:column;'
             'align-items:flex-start"><h1>Run an eval</h1><p class="lede">Runs every case of a dataset through an '
             "agent and records it as an experiment, to compare with other runs on the same dataset.</p></div></div>")
    if busy is not None:
        intro += (f'<div class="notice" role="status">An eval is running: <a href="/experiments/{e(quote(busy["id"]))}">'
                  f'{e(busy["name"])}</a>. Wait for it to finish, or cancel it, to start another.</div>')
    usable = [d for d in datasets if d.get("cases")]
    if not usable:
        return intro + ('<div class="panel empty"><p>No dataset has cases yet.</p><p class="soft">Open a trace and use '
                        "<strong>Add to dataset…</strong> to collect cases from your runs.</p></div>")

    def cost(t: Mapping[str, Any]) -> str:
        return f", about {fmt_cost(t['cost'])} a run" if t.get("cost") else ""

    agent_options = "".join(
        f'<option value="{e(t["key"])}"{" selected" if t["key"] == agent_key else ""}>{e(t["name"])}'
        f'{" (" + e(t["spec"]) + ")" if t.get("spec") else ""}{e(cost(t))}</option>'
        for t in targets
    )
    dataset_options = "".join(
        f'<option value="{e(d["id"])}"{" selected" if d["id"] == dataset_id else ""}>{e(d["name"])}, '
        f'{fmt_int(d["cases"])} case{"" if d["cases"] == 1 else "s"} ({e(d["project"])})</option>'
        for d in usable
    )
    checks = "".join(
        f'<label><input type="checkbox" name="metrics" value="{e(k)}"{" checked" if k == "contains" else ""}> '
        f"{e(label)}</label>"
        for k, label in metrics.items()
    )
    return intro + f"""<form class="panel pad stack" method="post" action="/evals" style="max-width:820px">
{_token_field(token)}
<div class="pair">
<div><label for="e-agent">Agent</label><select id="e-agent" name="agent" required>{agent_options}</select></div>
<div><label for="e-dataset">Dataset</label><select id="e-dataset" name="dataset" required>{dataset_options}</select></div>
</div>
<label>Score each case by</label>
<div class="choices" style="flex-direction:column;align-items:flex-start">{checks}
<label for="e-judge" style="font-weight:400">Judge model, for the LLM judge</label>
<input id="e-judge" type="text" name="judge_model" maxlength="100" placeholder="gpt-5-mini" style="max-width:320px">
</div>
<div class="pair">
<div><label for="e-name">Name</label><input id="e-name" type="text" name="name" maxlength="100"
 placeholder="Default: the agent's name and the time"></div>
<div><label for="e-cap">Stop after spending (USD)</label><input id="e-cap" type="text" name="max_cost_usd"
 inputmode="decimal" value="1.00" maxlength="12"><span class="hint">Leave empty for no limit.</span></div>
</div>
<label for="e-concurrency">Cases at once</label>
<select id="e-concurrency" name="concurrency" style="max-width:120px">{"".join(f'<option{" selected" if n == 4 else ""}>{n}</option>' for n in (1, 2, 4, 8))}</select>
<p class="hint">Runs use your agent as Studio imported it, with its own model and keys, and cost what its runs
cost. Each case is recorded as a trace.</p>
<div><button class="btn primary" type="submit"{" disabled" if busy is not None else ""}>Start eval</button></div>
</form>"""


def starting_page(run: Mapping[str, Any]) -> str:
    return (f'<div class="head"><h1>{e(run["name"])}</h1></div><div class="notice ok" role="status">Starting the eval '
            f'of {e(run["agent"])} on {e(run["dataset"])}. This page refreshes itself.</div>')
