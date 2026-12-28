"""Datasets: the list, making one, and one dataset with its cases to
edit in place."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

from ._html import _options, _token_field, e, first_line, fmt_int, fmt_ts, href, trace_link
from ._outcomes import is_long_expected
from ._pages_evals import confirm_page, long_expected_warning, plural, text_block


def datasets_page(
    datasets: Sequence[Mapping[str, Any]], *, project: str | None, writable: bool, notice: str | None = None
) -> str:
    new = (f'<div class="row-gap"><a class="btn primary" href="{href("/datasets/new", project=project)}">New dataset</a>'
           "</div>") if writable else ""
    intro = ('<div class="head"><div class="ev-title"><h1>Datasets</h1><p class="lede">Questions for your agent, each '
             f"with the answer it should get. An eval asks them all and scores the answers.</p></div>{new}</div>")
    if notice:
        intro += f'<div class="notice ok" role="status">{e(notice)}</div>'
    if not datasets:
        steps = (
            '<ol class="ev-steps"><li>Open a run on the <a href="/traces">Traces</a> page and use <strong>Add to '
            "dataset</strong>. A run that went wrong makes the best case: write down what it should have said.</li>"
            '<li>Or <a href="/datasets/new">make one here</a> and type the cases in, or paste a JSONL file.</li></ol>'
            if writable
            else '<p class="soft">This Studio is read-only, so datasets can\'t be made here.</p>'
        )
        return intro + ('<div class="panel empty"><h2>No datasets yet</h2><p>Three or four cases are enough to start. '
                        f"Add one each time your agent gets something wrong, and it won't go wrong twice unseen.</p>{steps}</div>")
    rows = "".join(
        f'<tr class="link"><td><a href="/datasets/{e(quote(d["id"]))}"><strong>{e(d["name"])}</strong></a></td>'
        f'{"" if project else "<td>" + e(d["project"]) + "</td>"}'
        f'<td class="num">{fmt_int(d["cases"])}</td><td class="soft">{e(fmt_ts(d.get("updated_at"))) or "nothing yet"}</td></tr>'
        for d in datasets
    )
    project_head = "" if project else "<th>Project</th>"
    return intro + f"""<div class="panel scroll"><table><thead><tr><th>Dataset</th>{project_head}
<th class="num">Cases</th><th>Last added</th></tr></thead><tbody>{rows}</tbody></table></div>"""


_JSONL_HINT = ('One case a line, for example <span class="mono">{"input": "How long is the return window?", '
               '"expected": "30 days"}</span>. <span class="mono">id</span> is optional: a case whose id is already '
               "here is updated, not added again.")


def new_dataset_page(
    *, projects: Sequence[str], project: str | None, token: str, error: str | None = None,
    name: str = "", text: str = "",
) -> str:
    problem = f'<div class="notice" role="alert">{e(error)}</div>' if error else ""
    return f"""<div class="crumbs"><a href="/datasets">Datasets</a><span aria-hidden="true">/</span><span>New</span></div>
<div class="head"><h1>New dataset</h1></div>{problem}
<form class="panel pad stack ev-form" method="post" action="/datasets">{_token_field(token)}
<div class="pair"><div><label for="d-name">Name</label>
<input id="d-name" type="text" name="name" value="{e(name)}" maxlength="100" required placeholder="refund questions"></div>
<div><label for="d-project">Project</label>
<input id="d-project" type="text" name="project" value="{e(project or (projects[0] if projects else "default"))}" maxlength="100"
 required list="d-projects">{_options("d-projects", projects)}</div></div>
<label for="d-jsonl">Cases, as JSONL (optional)</label>
<textarea id="d-jsonl" name="jsonl" rows="7" spellcheck="false">{e(text)}</textarea>
<span class="hint">{_JSONL_HINT} You can also add cases one by one on the next page.</span>
<div class="row-gap"><button class="btn primary" type="submit">Make dataset</button><a class="btn" href="/datasets">Cancel</a></div>
</form>"""


_EXPECTED_HINT = ("For “Contains”, just the few words the answer must have, such as 30 days. "
                  "For the LLM judge, a full answer is fine.")


def _case_fields(prefix: str, case: Mapping[str, Any]) -> str:
    return (f'<label for="{prefix}-input">Input</label><textarea id="{prefix}-input" name="input" rows="4" required>'
            f'{_area(case.get("input"))}</textarea><label for="{prefix}-expected">Expected answer</label>'
            f'<textarea id="{prefix}-expected" name="expected" rows="3">{_area(case.get("expected"))}</textarea>'
            f'<span class="hint">{e(_EXPECTED_HINT)}</span>')


def _area(text: Any) -> str:
    # A browser drops a newline right after <textarea>.
    return ("\n" if str(text or "").startswith("\n") else "") + e(text)


def _dataset_case(case: Mapping[str, Any], base: str, *, token: str | None, open_: bool, number: int) -> str:
    source = ""
    if case.get("trace_id"):
        source = (f"from {trace_link(case['trace_id'], 'a run')}" if case.get("trace_exists") else "from a run since deleted")
    expected = first_line(case.get("expected"), 150)
    long = '<span class="ev-long">long</span>' if is_long_expected(case.get("expected")) else ""
    if token:
        body = (
            f'<form class="stack" method="post" action="{e(base)}/cases">{_token_field(token)}'
            f'<input type="hidden" name="case" value="{e(case["id"])}">{_case_fields(f"c{number}", case)}'
            '<div class="row-gap"><button class="btn primary small" type="submit">Save</button></div></form>'
            f'<div class="ev-foot"><form class="inline" method="post" action="{e(base)}/cases/delete">{_token_field(token)}'
            f'<input type="hidden" name="case" value="{e(case["id"])}"><button class="link-btn" type="submit">Remove from the '
            f'dataset</button></form><span class="soft">Added {e(fmt_ts(case["created_at"]))}{" " + source if source else ""}, '
            f'id <span class="mono">{e(case["id"])}</span></span></div>'
        )
    else:
        body = (text_block("Input", case["input"]) + text_block("Expected answer", case.get("expected"))
                + f'<div class="ev-foot soft">Added {e(fmt_ts(case["created_at"]))} {source}</div>')
    anchor = ' id="editing"' if open_ else ""
    return (
        f'<details class="ev-case plain"{anchor}{" open" if open_ else ""}><summary><span class="ev-main">'
        f'<span class="ev-input">{e(first_line(case["input"], 200)) or "(empty input)"}</span><span class="ev-sub">'
        + (f"<span>Expected <q>{e(expected)}</q></span>{long}" if expected else "No expected answer")
        + f'</span></span><span class="ev-scores"><span class="ev-edit">{"Edit" if token else "Open"}</span></span></summary>'
        f'<div class="ev-body">{body}</div></details>'
    )


def dataset_page(
    dataset: Mapping[str, Any],
    *,
    token: str | None,
    can_run: bool = False,
    editing: str | None = None,
    notice: str | None = None,
    error: str | None = None,
    pasted: str = "",
) -> str:
    """A dataset. ``editing`` is the case to show opened; ``error`` is
    what was wrong with ``pasted``, the JSONL text just posted."""
    cases = dataset.get("cases") or []
    base = f"/datasets/{quote(dataset['id'])}"
    count = len(cases)
    long = sum(1 for c in cases if is_long_expected(c.get("expected")))
    listed = "".join(
        _dataset_case(c, base, token=token, open_=c["id"] == editing, number=n) for n, c in enumerate(cases)
    )
    run = (f'<a class="btn primary" href="{href("/evals/new", dataset=dataset["id"])}">Run eval</a>'
           if can_run and cases else "")
    change = ('<a class="btn" href="#add-case">Add a case</a><a class="btn" href="#import-cases">Paste JSONL</a>'
              '<a class="btn" href="#rename">Rename</a>' if token else "")
    remove = f'<a class="btn" href="{e(base)}/delete">Delete</a>' if token else ""
    download = f'<a class="btn" href="{e(base)}.jsonl">Download JSONL</a>' if cases else ""
    notices = (f'<div class="notice ok" role="status">{e(notice)}</div>' if notice else "") + (
        f'<div class="notice" role="alert">{e(error)}</div>' if error else "")
    forms = ""
    if token:
        add = f"""<form class="panel pad stack{"" if not cases else " drawer"} ev-drawer" id="add-case" method="post" action="{e(base)}/cases">
{_token_field(token)}<h2>Add a case</h2>{_case_fields("new", {})}
<div class="row-gap"><button class="btn primary small" type="submit">Add case</button>{'<a href="#">Cancel</a>' if cases else ""}</div></form>"""
        forms = add + f"""<form class="panel pad stack drawer ev-drawer" id="import-cases" method="post" action="{e(base)}/import#import-cases">
{_token_field(token)}<h2>Paste a JSONL file</h2><label for="i-jsonl">Its text</label>
<textarea id="i-jsonl" name="jsonl" rows="9" required spellcheck="false">{_area(pasted)}</textarea>
<span class="hint">{_JSONL_HINT}</span>
<div class="row-gap"><button class="btn primary small" type="submit">Add these cases</button><a href="#">Cancel</a></div></form>
<form class="panel pad stack drawer ev-drawer" id="rename" method="post" action="{e(base)}/rename">
{_token_field(token)}<h2>Rename</h2><label for="r-name">Name</label>
<input id="r-name" type="text" name="name" value="{e(dataset["name"])}" maxlength="100" required class="ev-short">
<span class="hint">Its experiments move with it. Code that loads it by name needs the new one.</span>
<div class="row-gap"><button class="btn primary small" type="submit">Rename</button><a href="#">Cancel</a></div></form>"""
    warning = (f'<p class="ev-hint">{e(long_expected_warning(dataset["name"], long, count))}</p>' if long else "")
    table = (f'<div class="panel ev-cases">{listed}</div>' if cases else
             '<div class="panel empty"><h2>No cases yet</h2><p>Type the first one in above, paste a JSONL file, or open a '
             "run and use <strong>Add to dataset</strong>.</p></div>" if token else
             '<div class="panel empty"><p>No cases yet.</p></div>')
    usage = f"""import loomflow.studio
from loomflow.eval import Contains, EvalHarness

loomflow.studio.enable()
dataset = loomflow.studio.dataset({json.dumps(dataset["name"], ensure_ascii=False)})
await EvalHarness(agent, [Contains()]).run(dataset, experiment="my change")"""
    hint = (
        ""
        if can_run or not token
        else '<p class="soft">To run it from this page, start Studio with your agent: '
             '<span class="mono">loom studio --agent app.agents:billing</span>.</p>'
    )
    code = (f"""<details class="panel pad ev-code"{"" if can_run else " open"}><summary>Run it from code or the command line</summary>
<pre class="code">{e(usage)}</pre>
<p class="soft">Or download the JSONL file and run <span class="mono">loom eval {e(safe_name(dataset["name"]))}.jsonl
--agent app:agent --studio</span>. A case keeps its id when you edit it, so experiments still compare case by case.</p>
</details>{hint}""" if cases else "")
    return f"""<div class="crumbs"><a href="{href("/datasets", project=dataset["project"])}">Datasets</a>
<span aria-hidden="true">/</span><span>{e(dataset["name"])}</span></div>
<div class="head"><div class="ev-title"><h1>{e(dataset["name"])}</h1>
<p class="lede">{plural(count, "case")} in project {e(dataset["project"])}.</p></div>
<div class="row-gap">{run}{change}{download}{remove}</div></div>
{notices}{forms}{warning}{table}{code}"""


def delete_dataset_page(dataset: Mapping[str, Any], *, token: str) -> str:
    base = f"/datasets/{quote(dataset['id'])}"
    count = len(dataset.get("cases") or [])
    return confirm_page(
        crumb=(base, dataset["name"]), title=f"Delete {dataset['name']}?",
        text=[f"This deletes the dataset and its {plural(count, 'case')}. It can't be undone; download the JSONL file "
              "first if you may want it back." if count else "The dataset has no cases.",
              "Experiments already run on it stay, with their questions and answers."],
        action=base + "/delete", button="Delete dataset", back=base, token=token,
    )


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
