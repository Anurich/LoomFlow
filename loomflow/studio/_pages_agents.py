"""The agents page: versions, definitions and architecture."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

from ._diagram import render as render_diagram
from ._html import (
    _num,
    current,
    e,
    first_line,
    fmt_int,
    fmt_ts,
    href,
    plural,
    pretty,
)
from ._show import View, value_html

MAX_TABS = 8
"""Versions offered as tabs; the table links to all of them."""


def _scores(versions: Sequence[Mapping[str, Any]]) -> str:
    """Each version's mean scores, a table per dataset: a version scored
    0.9 on easy cases isn't better than one scored 0.5 on hard ones."""
    datasets = list(dict.fromkeys(d for v in versions for d in v["scores"]))
    # Evals first, in the order of their last use; scores on ordinary runs after them.
    datasets.sort(key=lambda d: d is None)
    tables = []
    for dataset in datasets:
        rows = [(v, v["scores"][dataset]) for v in versions if dataset in v["scores"]]
        keys = list(dict.fromkeys(k for _, scores in rows for k in scores))[:6]
        head = "".join(f'<th class="num">{e(k)}</th>' for k in keys)
        body = "".join(
            f'<tr><td>v{e(v["version"])}</td>'
            + "".join(f'<td class="num"><strong>{e(_num(scores[k]["mean"])) if k in scores else ""}</strong></td>'
                      for k in keys)
            + f'<td class="num soft">{fmt_int(max(s["n"] for s in scores.values()))}</td></tr>'
            for v, scores in rows
        )
        title = f"Dataset {e(dataset)}" if dataset is not None else "Runs outside evals"
        tables.append(f'<div class="score-set"><h3>{title}</h3><table><thead><tr><th>Version</th>{head}'
                      f'<th class="num">Scored</th></tr></thead><tbody>{body}</tbody></table></div>')
    if not tables:
        return ""
    note = ("Means. Compare versions inside one table: different datasets ask different things."
            if len(tables) > 1 else "Means over the runs that were scored.")
    return (f'<section class="panel pad" aria-label="Scores"><div class="row-gap" style="justify-content:space-between">'
            f'<h2>Scores by version</h2><span class="faint" style="font-size:13px">{note}</span></div>'
            f'<div class="score-sets">{"".join(tables)}</div></section>')


def _parameters(schema: Any) -> str:
    """A tool's parameters, from its JSON schema: name, type, whether
    it's needed, and what it's for."""
    if not isinstance(schema, Mapping) or not schema:
        return ""
    properties = schema.get("properties")
    if not isinstance(properties, Mapping):
        return f'<pre class="code">{e(pretty(schema))}</pre>'
    needed = schema.get("required") or []
    rows = []
    for name, spec in properties.items():
        spec = spec if isinstance(spec, Mapping) else {}
        options = spec.get("anyOf") or spec.get("oneOf") or []
        kind = spec.get("type") or " or ".join(str(o.get("type")) for o in options if isinstance(o, Mapping) and o.get("type"))
        kind = " or ".join(str(k) for k in kind) if isinstance(kind, list) else kind
        if spec.get("enum"):
            kind = "one of " + ", ".join(str(x) for x in spec["enum"])
        rows.append(f'<li><span class="mono">{e(name)}</span> <span class="soft">{e(kind or "any")}'
                    f'{"" if name in needed else ", optional"}</span>'
                    f'{" " + e(spec["description"]) if spec.get("description") else ""}</li>')
    return f'<ul class="plain-list">{"".join(rows)}</ul>' if rows else '<p class="faint">No parameters.</p>'


def _tools(tools: Sequence[Mapping[str, Any]]) -> str:
    """The tools a version had, with what the model is told about them
    (recorded since 0.29)."""
    if not any(t.get("description") or t.get("parameters") for t in tools):
        return ""
    def about(t: Mapping[str, Any]) -> str:
        return f'<div class="text">{e(t["description"])}</div>' if t.get("description") else ""

    items = "".join(
        f'<details class="fold-text"><summary><span class="mono">{e(t["name"])}</span>'
        f'{" (destructive)" if t.get("destructive") else ""} <span class="soft">{e(first_line(t.get("description"), 110))}</span></summary>'
        f'{about(t)}{_parameters(t.get("parameters"))}</details>'
        for t in tools
    )
    return f'<div class="part"><h3>Tools, as the model sees them</h3>{items}</div>'


def agents_page(
    agents: Sequence[Mapping[str, Any]],
    *,
    selected: Mapping[str, Any] | None,
    versions: Sequence[Mapping[str, Any]],
    project: str | None,
    shown_version: int | None = None,
    evaluable: bool = False,
) -> str:
    intro = ('<div class="head"><div class="row-gap" style="flex-direction:column;align-items:flex-start">'
             '<h1>Agents</h1><p class="lede">Every agent and workflow that has run, how it\'s put together, '
             "and its versions. A new version is recorded automatically whenever its instructions, model, "
             "tools, team or settings change.</p></div></div>")
    if not agents:
        return intro + '<div class="panel empty"><p>No agents have run yet.</p></div>'
    chosen = (selected["project"], selected["agent_key"]) if selected else None
    picks = "".join(
        f'<a class="agent-pick" href="{href("/agents/" + quote(a["agent_key"], safe=""), project=a["project"])}"'
        f'{current((a["project"], a["agent_key"]) == chosen)}>'
        f'<span style="display:flex;justify-content:space-between;gap:8px"><strong>{e(a["name"])}</strong>'
        f'<span class="ver">v{e(a.get("current"))}</span></span>'
        f'<span class="soft" style="font-size:13px">{e(a["kind"].capitalize())}, {plural(a.get("runs_week") or 0, "run")}'
        f' this week{"" if project else ", " + e(a["project"])}</span></a>'
        for a in agents
    )
    if selected is None or not versions:
        return intro + f'<div class="split"><section class="panel list" aria-label="Agent list">{picks}</section></div>'
    base = "/agents/" + quote(selected["agent_key"], safe="")
    # A version from "Change and run again" is in nobody's code.
    now = next((v for v in versions if not v.get("tried")), versions[0])
    row_parts: list[str] = []
    for v in versions:
        badge = (' <span class="status interrupted">current</span>' if v is now else
                 ' <span class="soft try-small">only tried in Studio</span>' if v.get("tried") else "")
        runs_link = href("/traces", project=selected["project"], agent=selected["agent_key"], version=v["version"])
        error_rate = f"{100 * v['errors'] / v['runs']:.1f}%" if v["runs"] else ""
        row_parts.append(
            f'<tr><td><a href="{href(base, project=selected["project"], version=v["version"])}"><strong>v{e(v["version"])}</strong></a>{badge}'
            f'<br><span class="ver" style="margin:0">{e(v["fingerprint"])}</span></td>'
            f'<td class="soft">{e(fmt_ts(v["first_seen"]))}</td>'
            f'<td class="num"><a href="{runs_link}">{fmt_int(v["runs"])}</a></td>'
            f'<td class="num">{e(error_rate)}</td>'
            f"<td>{e(v['changes'])}</td></tr>"
        )
    rows = "".join(row_parts)
    latest = next((v for v in versions if v["version"] == shown_version), now)
    definition = latest["definition"] or {}
    if definition.get("kind") == "workflow":
        pairs = [("Nodes", ", ".join(definition.get("nodes") or [])), ("Max steps", definition.get("max_steps"))]
        text = ""
    else:
        tools = ", ".join(
            t["name"] + (" (destructive)" if t.get("destructive") else "") for t in definition.get("tools") or []
        )
        pairs = [
            ("Model", definition.get("model")),
            ("Architecture", f"{definition.get('architecture')}, up to {definition.get('max_turns')} turns"),
            ("Tools", tools or "none"),
            ("Permissions", definition.get("permissions")),
            ("Guardrails", ", ".join(definition.get("guardrails") or []) or "none"),
            ("Memory", definition.get("memory")),
            ("Output schema", definition.get("output_schema")),
            ("Effort", definition.get("effort")),
        ]
        text = definition.get("instructions") or ""
    pairs_html = "".join(f"<div><dt>{e(k)}</dt><dd>{e(v)}</dd></div>" for k, v in pairs if v not in (None, ""))
    # The latest versions, and the one shown when it's older than those.
    shown = [v for i, v in enumerate(versions) if i < MAX_TABS or v is latest]
    tabs = "".join(
        f'<a class="chip" href="{href(base, project=selected["project"], version=v["version"])}"'
        f'{current(v["version"] == latest["version"])}>v{e(v["version"])}</a>'
        for v in shown
    )
    diagram = render_diagram(
        definition.get("structure"), uid=f"a{latest['version']}", title=f"{selected['name']} v{latest['version']}"
    )
    evaluate = (
        f'<div class="row-gap"><a class="btn small" href="{href("/try", agent=selected["agent_key"])}">Try it</a>'
        f'<a class="btn small" href="{href("/evals/new", agent=selected["agent_key"])}">Evaluate on a dataset</a></div>'
        if evaluable
        else ""
    )
    return intro + f"""<div class="split">
<section class="panel list" aria-label="Agent list">{picks}</section>
<div class="wide" style="display:flex;flex-direction:column;gap:20px">
<section class="panel pad" aria-label="Architecture">
<div class="row-gap" style="justify-content:space-between"><h2>Architecture of {e(selected["name"])} v{e(latest["version"])}</h2>
<div class="ver-tabs" aria-label="Versions">{tabs if len(versions) > 1 else ""}</div></div>
{diagram}
</section>
<section class="panel scroll" aria-label="Versions">
<div class="panel-head"><h2>{e(selected["name"])} versions</h2>{evaluate}</div>
<table><thead><tr><th>Version</th><th>First seen</th><th class="num">Runs</th><th class="num">Errors</th>
<th>What changed</th></tr></thead><tbody>{rows}</tbody></table>
</section>
{_scores(versions)}
<section class="panel pad" aria-label="Current definition">
<div class="row-gap" style="justify-content:space-between"><h2>Definition of v{e(latest["version"])}</h2>
<span class="faint" style="font-size:13px">Recorded from the running code</span></div>
<dl class="grid">{pairs_html}</dl>
{f'<div class="part"><h3>Instructions</h3>{value_html(text, View(plain=True))}</div>' if text else ""}
{_tools(definition.get("tools") or [])}
</section></div></div>"""
