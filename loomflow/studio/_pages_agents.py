"""The agents page: versions, definitions and architecture."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

from ._diagram import render as render_diagram
from ._html import (
    _block,
    _num,
    current,
    e,
    fmt_int,
    fmt_ts,
    href,
)

# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------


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
        f'<a class="agent-pick" href="{href("/agents/" + quote(a["agent_key"]), project=a["project"])}"'
        f'{current((a["project"], a["agent_key"]) == chosen)}>'
        f'<span style="display:flex;justify-content:space-between;gap:8px"><strong>{e(a["name"])}</strong>'
        f'<span class="ver">v{e(a.get("current"))}</span></span>'
        f'<span class="soft" style="font-size:13px">{e(a["kind"].capitalize())}, {fmt_int(a.get("runs_week") or 0)}'
        f' runs this week{"" if project else ", " + e(a["project"])}</span></a>'
        for a in agents
    )
    if selected is None or not versions:
        return intro + f'<div class="split"><section class="panel list" aria-label="Agent list">{picks}</section></div>'
    score_keys: list[str] = []
    for v in versions:
        for key in v["scores"]:
            if key not in score_keys:
                score_keys.append(key)
    main_score = score_keys[0] if score_keys else None
    row_parts: list[str] = []
    for i, v in enumerate(versions):
        badge = ' <span class="status interrupted">current</span>' if i == 0 else ""
        runs_link = href("/traces", project=selected["project"], agent=selected["agent_key"], version=v["version"])
        error_rate = f"{100 * v['errors'] / v['runs']:.1f}%" if v["runs"] else ""
        score = v["scores"].get(main_score) if main_score else None
        row_parts.append(
            f"<tr><td><strong>v{e(v['version'])}</strong>{badge}"
            f'<br><span class="ver" style="margin:0">{e(v["fingerprint"])}</span></td>'
            f'<td class="soft">{e(fmt_ts(v["first_seen"]))}</td>'
            f'<td class="num"><a href="{runs_link}">{fmt_int(v["runs"])}</a></td>'
            f'<td class="num">{e(error_rate)}</td>'
            f'<td class="num"><strong>{e(_num(score) if score is not None else "")}</strong></td>'
            f"<td>{e(v['changes'])}</td></tr>"
        )
    rows = "".join(row_parts)
    latest = next((v for v in versions if v["version"] == shown_version), versions[0])
    definition = latest["definition"] or {}
    if definition.get("kind") == "workflow":
        pairs = [("Nodes", ", ".join(definition.get("nodes") or [])), ("Max steps", definition.get("max_steps"))]
        text_title, text = "", ""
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
        text_title, text = "Instructions", definition.get("instructions") or ""
    pairs_html = "".join(f"<div><dt>{e(k)}</dt><dd>{e(v)}</dd></div>" for k, v in pairs if v not in (None, ""))
    base = "/agents/" + quote(selected["agent_key"])
    tabs = "".join(
        f'<a class="chip" href="{href(base, project=selected["project"], version=v["version"])}"'
        f'{current(v["version"] == latest["version"])}>v{e(v["version"])}</a>'
        for v in versions
    )
    diagram = render_diagram(
        definition.get("structure"), uid=f"a{latest['version']}", title=f"{selected['name']} v{latest['version']}"
    )
    evaluate = (
        f'<a class="btn small" href="{href("/evals/new", agent=selected["agent_key"])}">Evaluate on a dataset</a>'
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
<th class="num">{e(main_score or "Score")}</th><th>What changed</th></tr></thead><tbody>{rows}</tbody></table>
</section>
<section class="panel pad" aria-label="Current definition">
<div class="row-gap" style="justify-content:space-between"><h2>Definition of v{e(latest["version"])}</h2>
<span class="faint" style="font-size:13px">Recorded from the running code</span></div>
<dl class="grid">{pairs_html}</dl>
{_block(text_title, text) if text else ""}
</section></div></div>"""
