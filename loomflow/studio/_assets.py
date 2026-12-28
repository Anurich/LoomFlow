"""The web app's stylesheet. No web fonts: the page makes no
request beyond the app itself (Atkinson Hyperlegible is used when it's
installed locally)."""

from __future__ import annotations

_BASE = """
:root {
  --bg: #fcfcfe; --surface: #f3f4f9; --raised: #ffffff; --hover: #f3f4f9; --selected: #eef0f7;
  --ink: #1b1d33; --body: #2a2d47; --soft: #464a66; --faint: #62668a;
  --line: #e2e4ef; --line-strong: #c9ccdf; --hairline: #eef0f7;
  --indigo: #2f3173; --link: #383cab; --madder: #b0412e; --framework: #8f93b3; --pale: #c9ccdf;
  --control: #8186a8;
  --code-bg: #181b3b; --code-ink: #dfe2f6; --on-accent: #ffffff;
  --sans: "Atkinson Hyperlegible Next", "Atkinson Hyperlegible", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: "Atkinson Hyperlegible Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0e1024; --surface: #151834; --raised: #14173a; --hover: #1c2042; --selected: #232850;
    --ink: #e8e9f4; --body: #d5d7e8; --soft: #b3b6cf; --faint: #9a9ec0;
    --line: #252a4c; --line-strong: #363b66; --hairline: #1f2346;
    --indigo: #a7abff; --link: #a7abff; --madder: #f08b74; --framework: #8f93b3; --pale: #3d4270;
    --control: #7075a6;
    --code-bg: #0a0c1d; --code-ink: #dfe2f6; --on-accent: #0e1024;
    color-scheme: dark;
  }
}
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--ink); font-family: var(--sans); }
a { color: var(--link); }
a:hover { color: var(--indigo); }
:focus-visible { outline: 2px solid var(--link); outline-offset: 2px; }
.mono { font-family: var(--mono); }
.num { font-variant-numeric: tabular-nums; text-align: right; }
.faint { color: var(--faint); }
.soft { color: var(--soft); }
.skip { position: absolute; left: 12px; top: -60px; z-index: 20; padding: 10px 14px; border-radius: 8px;
  background: var(--indigo); color: var(--on-accent); }
.skip:focus { top: 12px; color: var(--on-accent); }
main:focus { outline: none; }
.shell { display: flex; min-height: 100vh; }
.nav { flex: 0 0 220px; min-width: 0; background: var(--surface); border-right: 1px solid var(--line);
  padding: 20px 14px; display: flex; flex-direction: column; gap: 22px; }
.brand { display: flex; align-items: center; gap: 10px; padding: 0 8px; font-weight: 700; font-size: 16px;
  color: var(--ink); text-decoration: none; }
.nav-group { display: flex; flex-direction: column; gap: 2px; }
.nav-label { font-size: 12px; color: var(--faint); padding: 0 10px 4px; }
.nav a.item { display: flex; align-items: center; min-height: 40px; padding: 0 10px; border-radius: 8px;
  color: var(--body); text-decoration: none; font-size: 15px; }
.nav a.item:hover { background: var(--hover); }
.nav a.item[aria-current="page"] { background: var(--raised); color: var(--ink); font-weight: 600;
  box-shadow: inset 3px 0 0 var(--indigo); }
/* Open whatever its state on a wide screen, a fold on a narrow one. */
.wide-open > summary { padding: 6px 10px; }
.nav-more { flex: 1; display: flex; flex-direction: column; gap: 22px; }
@supports selector(::details-content) {
  @media (min-width: 901px) {
    .wide-open::details-content { content-visibility: visible; }
    .wide-open > summary { display: none; }
    .nav-more::details-content { flex: 1; display: flex; flex-direction: column; gap: 22px; }
  }
}
.nav a.item { overflow-wrap: anywhere; }
.nav-foot { margin-top: auto; padding: 0 10px; display: flex; flex-direction: column; gap: 4px;
  font-size: 13px; color: var(--faint); overflow-wrap: anywhere; }
main { flex: 1 1 0; min-width: 0; padding: 26px 36px 56px; display: flex; flex-direction: column; gap: 20px; }
h1 { margin: 0; font-size: 26px; font-weight: 700; letter-spacing: -0.01em; overflow-wrap: anywhere; }
h2 { margin: 0; font-size: 17px; font-weight: 700; }
h3 { margin: 0; font-size: 13px; font-weight: 600; color: var(--soft); }
p { margin: 0; }
.lede { font-size: 15px; color: var(--soft); max-width: 760px; }
.head { display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 16px; }
.crumbs { display: flex; flex-wrap: wrap; gap: 8px; font-size: 14px; color: var(--soft); }
.row-gap { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.btn { display: inline-flex; align-items: center; min-height: 40px; padding: 0 14px; border: 1px solid var(--control);
  border-radius: 8px; background: var(--raised); color: var(--ink); font: inherit; font-size: 14px;
  text-decoration: none; cursor: pointer; }
.btn:hover { background: var(--hover); color: var(--ink); }
.btn.primary { background: var(--indigo); border-color: var(--indigo); color: var(--on-accent); font-weight: 600; }
.btn[disabled] { opacity: 0.5; cursor: not-allowed; }
.chip { display: inline-flex; align-items: center; min-height: 36px; padding: 0 14px; border: 1px solid var(--control);
  border-radius: 999px; background: var(--raised); color: var(--body); font-size: 14px; text-decoration: none; }
.chip[aria-current="true"] { background: var(--indigo); border-color: var(--indigo); color: var(--on-accent); font-weight: 600; }
.filters { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
.filters input[type="search"], .filters input[type="text"], .filters select { min-height: 40px; padding: 0 12px; border: 1px solid var(--control);
  border-radius: 8px; background: var(--raised); color: var(--ink); font: inherit; font-size: 14px; }
.filters input[type="search"] { flex: 1 1 300px; min-width: 0; }
.check { display: inline-flex; align-items: center; gap: 6px; font-size: 14px; color: var(--body); }
.panel { border: 1px solid var(--line); border-radius: 10px; background: var(--raised); }
.panel.pad { padding: 18px; display: flex; flex-direction: column; gap: 14px; }
.scroll { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th { text-align: left; font-size: 13px; font-weight: 600; color: var(--soft); padding: 11px 14px;
  border-bottom: 1px solid var(--line); white-space: nowrap; }
td { padding: 10px 14px; border-bottom: 1px solid var(--hairline); vertical-align: middle; }
tr.link:hover td { background: var(--hover); }
td a.cell { color: inherit; text-decoration: none; display: block; }
td.clip { max-width: 420px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 999px; background: var(--indigo); }
.status { display: inline-flex; align-items: center; gap: 6px; font-size: 13px; white-space: nowrap; }
.status.error, .status.denied { padding: 2px 9px; border-radius: 999px; background: var(--madder); color: var(--on-accent); font-weight: 600; }
.status.interrupted, .status.paused { padding: 1px 8px; border-radius: 999px; border: 1px solid var(--indigo); color: var(--indigo); font-weight: 600; }
.status.tools { padding: 1px 8px; border-radius: 999px; border: 1px solid var(--madder); color: var(--madder); font-weight: 600; }
.status.stopped { padding: 1px 8px; border-radius: 999px; border: 1px dashed var(--madder); color: var(--madder); font-weight: 600; }
.status.running { padding: 1px 8px; border-radius: 999px; border: 1px dashed var(--faint); color: var(--soft); }
.ver { font-family: var(--mono); font-size: 12px; color: var(--faint); margin-left: 6px; }
dl.meta { margin: 0; display: flex; flex-wrap: wrap; gap: 10px 28px; font-size: 14px; }
dl.meta div, dl.grid div { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
dl.meta dt, dl.grid dt { font-size: 12px; color: var(--faint); }
dl.meta dd, dl.grid dd { margin: 0; overflow-wrap: anywhere; }
dl.grid { margin: 0; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px 18px; font-size: 14px; }
.split { display: flex; flex-wrap: wrap; gap: 20px; align-items: flex-start; }
.split > .wide { flex: 3 1 600px; min-width: 0; }
.split > .side { flex: 2 1 380px; min-width: 0; display: flex; flex-direction: column; gap: 20px; }
.split > .list { flex: 1 1 250px; max-width: 340px; min-width: 0; }
@media (max-width: 760px) { .split > .list { flex-basis: 100%; max-width: none; } }
.panel-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  padding: 14px 16px; border-bottom: 1px solid var(--line); }
.legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; color: var(--soft); }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.swatch { display: inline-block; width: 18px; height: 4px; border-radius: 2px; }
.k-model { background: var(--indigo); } .k-tool { background: var(--madder); }
.k-agent, .k-workflow { background: var(--pale); } .k-turn, .k-step, .k-span, .k-event { background: var(--framework); }
.k-error { background: var(--madder); }
pre.code { margin: 0; padding: 12px; border-radius: 8px; background: var(--code-bg); color: var(--code-ink);
  font-family: var(--mono); font-size: 13px; line-height: 1.55; white-space: pre-wrap; overflow-wrap: anywhere; max-height: 520px; overflow: auto; }
details summary { cursor: pointer; font-size: 13px; color: var(--soft); }
.notice { padding: 12px 14px; border-radius: 8px; border: 1px solid var(--madder); color: var(--ink); font-size: 14px; overflow-wrap: anywhere; }
.notice.ok { border-color: var(--indigo); background: var(--selected); }
.stack { display: flex; flex-direction: column; gap: 8px; }
.stack label { font-size: 13px; font-weight: 600; color: var(--soft); }
.stack input[type="text"], .stack textarea, .stack select { width: 100%; min-height: 40px; padding: 8px 10px; border: 1px solid var(--control);
  border-radius: 8px; background: var(--raised); color: var(--ink); font: inherit; font-size: 14px; }
.stack textarea { font-family: var(--mono); font-size: 13px; line-height: 1.5; resize: vertical; }
.stack .hint { font-size: 13px; color: var(--faint); }
.choices { display: flex; flex-wrap: wrap; gap: 6px 16px; align-items: center; }
.choices label { font-weight: 400; color: var(--body); font-size: 14px; display: inline-flex; gap: 6px; align-items: center; }
.inline { display: inline; margin: 0; }
.review { padding: 10px 14px; display: flex; flex-direction: column; gap: 12px; }
.review-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; }
.review-label { font-weight: 700; font-size: 15px; }
.chips { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; flex: 1 1 260px; min-width: 0; font-size: 14px; }
.score-chip { display: inline-flex; align-items: center; gap: 6px; min-height: 30px; padding: 2px 4px 2px 10px;
  border: 1px solid var(--line-strong); border-radius: 999px; font-size: 13px; max-width: 100%; }
.score-chip .note { color: var(--faint); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 220px; }
.chip-x { border: 0; background: none; color: var(--faint); cursor: pointer; font: inherit; font-size: 16px; line-height: 1;
  min-width: 24px; min-height: 24px; border-radius: 999px; }
.chip-x:hover { background: var(--hover); color: var(--ink); }
.review-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.btn.small { min-height: 34px; padding: 0 12px; }
/* Opening a drawer keeps the page header and the bar in view. */
.drawer { border-top: 1px solid var(--hairline); padding-top: 12px; scroll-margin-top: 280px; }
.drawer:not(:target) { display: none; }
.pair { display: grid; gap: 12px; grid-template-columns: minmax(0, 1fr); }
.pair > div { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
@media (min-width: 900px) { .pair { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); } }
.link-btn { padding: 0; border: 0; background: none; color: var(--link); font: inherit; font-size: 13px; cursor: pointer; text-decoration: underline; }
.link-btn:hover { color: var(--indigo); }
.empty { padding: 28px; text-align: left; display: flex; flex-direction: column; gap: 10px; }
.score-row { display: grid; grid-template-columns: minmax(110px, 160px) 1fr auto; gap: 2px 14px; padding: 10px 0; border-top: 1px solid var(--hairline); font-size: 14px; }
.better { color: var(--indigo); font-weight: 600; white-space: nowrap; }
.worse { color: var(--madder); font-weight: 600; white-space: nowrap; }
.pager { display: flex; justify-content: space-between; gap: 12px; padding: 12px 14px; font-size: 14px; color: var(--soft); }
.agent-pick { display: flex; flex-direction: column; gap: 3px; padding: 12px 16px; border-bottom: 1px solid var(--hairline);
  color: var(--body); text-decoration: none; }
.agent-pick:hover { background: var(--hover); color: var(--body); }
.agent-pick[aria-current="true"] { background: var(--selected); box-shadow: inset 3px 0 0 var(--indigo); }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
.diagram-box { overflow: auto; padding: 4px 0; }
svg.diagram { display: block; max-width: none; font-family: var(--sans); }
.dg-node rect { fill: var(--raised); stroke: var(--line-strong); stroke-width: 1.2; }
.dg-agent rect { stroke: var(--indigo); stroke-width: 2; }
.dg-subagent rect { stroke: var(--indigo); }
.dg-workflow rect { stroke: var(--indigo); stroke-dasharray: 5 4; }
.dg-tool rect { stroke: var(--madder); }
.dg-step rect { stroke: var(--framework); }
.dg-memory rect, .dg-store rect, .dg-blackboard rect { fill: var(--surface); stroke: var(--framework); stroke-dasharray: 4 3; }
.dg-start rect, .dg-end rect { fill: var(--surface); stroke: var(--line-strong); }
.dg-node text { text-anchor: middle; fill: var(--ink); }
.dg-title { font-size: 13px; font-weight: 700; }
.dg-detail { font-size: 11px; fill: var(--soft) !important; }
.dg-tools { font-size: 11px; fill: var(--madder) !important; }
.dg-start text, .dg-end text { font-size: 12px; font-weight: 600; fill: var(--soft); }
.dg-edge { fill: none; stroke: var(--faint); stroke-width: 1.4; }
.dg-edge.dashed { stroke-dasharray: 5 4; }
.dg-edge.on { stroke: var(--indigo); stroke-width: 2.2; }
.dg-arrow { fill: var(--faint); }
.dg-label rect { fill: var(--bg); stroke: var(--line); }
.dg-label text { font-size: 11px; fill: var(--soft); text-anchor: middle; }
.dg-label.on text { fill: var(--indigo); font-weight: 600; }
.dg-group rect { fill: none; stroke: var(--line-strong); stroke-dasharray: 3 3; }
.dg-group text { font-size: 11px; fill: var(--faint); }
.dg-on rect { stroke: var(--indigo); stroke-width: 2.5; fill: var(--selected); }
.dg-off { opacity: 0.42; }
.diagram-text { font-size: 13px; color: var(--soft); }
.diagram-text ul { margin: 6px 0 0; padding-left: 18px; }
.ver-tabs { display: flex; flex-wrap: wrap; gap: 6px; }
@media (max-width: 1180px) { .nav { flex-basis: 190px; } main { padding: 24px 24px 48px; } }
@media (max-width: 900px) {
  .shell { display: block; }
  .nav { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 4px 12px; align-items: center; padding: 8px 16px;
    border-right: 0; border-bottom: 1px solid var(--line); }
  .nav-main { grid-column: 1 / -1; grid-row: 2; flex-direction: row; gap: 0; }
  .nav a.brand { padding: 0; }
  .nav-main a.item { padding: 0 10px; }
  .nav-main a.item[aria-current="page"] { box-shadow: inset 0 -3px 0 var(--indigo); }
  .nav-more { display: block; justify-self: end; min-width: 0; max-width: 100%; }
  .nav-more > summary { padding: 8px 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .nav-more[open] { grid-column: 1 / -1; justify-self: stretch; }
  .nav-foot { margin-top: 12px; }
  main { padding: 18px 16px 40px; gap: 16px; }
  h1 { font-size: 22px; }
}
@media (max-width: 720px) { dl.grid { grid-template-columns: minmax(0, 1fr); } }
"""

# The runs list, one run, conversations and comparing runs.
_RUNS = """
/* ---- the list ---- */
.head > div { min-width: 0; }
.head .lede { margin-top: 4px; }
.ranges { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--control); border-radius: 8px; overflow: hidden; background: var(--raised); }
.ranges a { padding: 7px 12px; font-size: 14px; color: var(--body); text-decoration: none; border-right: 1px solid var(--line-strong); }
.ranges a:last-child { border-right: 0; }
.ranges a:hover { background: var(--hover); color: var(--ink); }
.ranges a[aria-current="true"] { background: var(--indigo); color: var(--on-accent); font-weight: 600; }
.ranges a:focus-visible { outline-offset: -3px; }
.ranges a[aria-current="true"]:focus-visible { outline-color: var(--on-accent); }
.pick { display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; justify-content: space-between; line-height: 1.6; }
form.run-filters { display: flex; flex-direction: column; align-items: stretch; gap: 8px; }
.filter-search { display: flex; gap: 8px; }
.filter-row { display: flex; flex-wrap: wrap; gap: 8px 10px; align-items: center; }
.filters .filter-row select, .filters .filter-row input[type="text"] { min-height: 34px; padding: 0 8px; }
.filter-row select { width: auto; max-width: 166px; }
.filter-row input[type="text"] { width: 150px; }
.filter-row .clear { font-size: 14px; padding: 6px; }
.runs-panel { overflow: hidden; }
table.runs { table-layout: fixed; }
.runs th { padding: 9px 8px; } .runs th:first-child, .runs td:first-child { padding-left: 14px; }
.runs th a { color: inherit; text-decoration: none; }
.runs th a:hover { color: var(--link); text-decoration: underline; }
.runs th.num { text-align: right; }
.runs th a span { margin-left: 3px; }
.runs td { padding: 9px 8px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.runs tr:last-child td { border-bottom: 0; }
.runs td.c-input a { color: var(--ink); text-decoration: none; }
.runs tr.link:hover td.c-input a { text-decoration: underline; }
.runs td.c-input a:focus-visible { outline-offset: -2px; }
.runs tr.link:focus-within td { background: var(--selected); }
.js .runs tr.link, .js .runs tr.link a { cursor: pointer; }
.runs .c-status { width: 116px; } .runs .c-started { width: 104px; font-variant-numeric: tabular-nums; }
.runs .c-agent { width: 146px; } .runs .c-user { width: 88px; } .runs .c-model { width: 130px; font-size: 13px; }
.runs .c-tokens { width: 64px; } .runs .c-cost { width: 90px; } .runs .c-time { width: 76px; } .runs .c-score { width: 104px; }
.runs th.c-model { font-size: 13px; }
@media (max-width: 1320px) { .runs .c-model { display: none; } }
@media (max-width: 1180px) { .runs .c-user, .runs .c-tokens { display: none; } .runs .c-agent { width: 128px; } .runs .c-agent .ver { display: none; } .runs .c-score { width: 100px; } }
@media (max-width: 760px) {
  table.runs, .runs tbody { display: block; }
  .runs thead { display: none; }
  .runs tr { display: grid; grid-template-columns: minmax(0, 1fr) auto auto; gap: 2px 10px; padding: 10px 12px; border-bottom: 1px solid var(--hairline); }
  .runs tr:last-child { border-bottom: 0; }
  .runs tr.link:focus-within { background: var(--selected); }
  .runs td, .runs td.c-status { display: block; width: auto; padding: 0; border: 0; }
  .runs .c-user, .runs .c-model, .runs .c-tokens, .runs .c-score:empty { display: none; }
  .runs td.c-input { grid-column: 1 / -1; order: -1; font-weight: 600; }
  .runs td.c-agent { grid-column: 1; grid-row: 2; width: auto; font-size: 13px; }
  .runs td.c-agent strong { font-weight: 400; } .runs .c-agent .ver { display: inline; }
  .runs td.c-started { grid-column: 2 / -1; grid-row: 2; width: auto; font-size: 13px; text-align: right; }
  .runs td.c-status { grid-column: 1; grid-row: 3; }
  .runs td.c-cost { grid-column: 2; grid-row: 3; width: auto; font-size: 13px; }
  .runs td.c-time { grid-column: 3; grid-row: 3; width: auto; font-size: 13px; }
  .runs td.c-score { grid-column: 1 / -1; grid-row: 4; width: auto; font-size: 13px; }
}
.pager { padding: 0 2px; }
.pager span { flex: 1; } .pager span:nth-child(2) { text-align: center; flex: 2; } .pager span:last-child { text-align: right; }

@media (max-width: 480px) { .ranges .long { display: none; } .ranges a { padding: 7px 11px; } }

/* ---- trends ---- */
.trends section { border: 1px solid var(--line); border-radius: 10px; background: var(--raised); }
.trend-cols { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); }
.trend { padding: 12px 16px 8px; border-right: 1px solid var(--hairline); display: flex; flex-direction: column; min-width: 0; }
.trend:last-child { border-right: 0; }
.trend h2 { font-size: 13px; } .trend h2 a { color: var(--ink); }
.trend p { font-size: 13px; color: var(--soft); line-height: 1.45; min-height: 2.9em; }
.trend p strong { color: var(--ink); font-weight: 600; }
svg.bars { display: block; overflow: visible; margin-top: 4px; }
.bars .axis { stroke: var(--line-strong); stroke-width: 1; }
.bars .hit { fill: transparent; }
.bars .runs { fill: var(--indigo); } .bars .errors { fill: var(--madder); }
.bars .over { fill: var(--pale); } .bars .cap { fill: var(--framework); }
.bars a:hover .hit { fill: var(--selected); }
.ticks { display: flex; justify-content: space-between; font-size: 11px; color: var(--faint); padding-top: 2px; }
.trend-foot { display: flex; flex-wrap: wrap; gap: 4px 16px; justify-content: space-between; padding: 7px 16px 9px;
  border-top: 1px solid var(--hairline); font-size: 13px; color: var(--soft); }
.numbers[open] { flex-basis: 100%; }
.numbers table { margin-top: 6px; } .numbers .scroll { max-height: 320px; overflow: auto; }
.numbers th, .numbers td { padding: 5px 10px; font-size: 13px; }
@media (max-width: 1180px) { .trend { padding: 10px 12px 6px; } .trend p { min-height: 4.4em; } }
@media (max-width: 900px) {
  .trend-cols { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .trend:nth-child(2) { border-right: 0; } .trend:nth-child(-n+2) { border-bottom: 1px solid var(--hairline); }
  .trends > summary, .filter-more > summary { padding: 4px 0; }
  .filter-row { padding-top: 6px; }
  .filter-row select, .filter-row input[type="text"] { flex: 1 1 140px; max-width: none; width: auto; }
}

/* ---- one run ---- */
.place { margin-left: auto; display: inline-flex; flex-wrap: wrap; gap: 4px 14px; }
.keys { display: none; font-size: 13px; color: var(--faint); }
.js .keys { display: block; }
[data-part="state"]:empty { display: none; }
[data-part="state"] { display: flex; flex-direction: column; gap: 10px; }
.trace-split { display: grid; gap: 20px; grid-template-columns: minmax(0, 1fr); align-items: start; }
.trace-split > .col { display: flex; flex-direction: column; gap: 20px; min-width: 0; }
.trace-split > .detail { min-width: 0; }
.timeline { overflow: hidden; }
.tl-row { display: grid; grid-template-columns: minmax(150px, 5fr) minmax(60px, 4fr) 56px 62px 66px; gap: 0 10px; align-items: center;
  min-height: 34px; padding: 0 14px; border-bottom: 1px solid var(--hairline); color: var(--body); text-decoration: none; font-size: 14px;
  scroll-margin-top: 30vh; }
.tl-row:hover { background: var(--hover); color: var(--body); }
.tl-row:focus-visible { outline-offset: -2px; }
.tl-row[aria-current="true"] { background: var(--selected); box-shadow: inset 3px 0 0 var(--indigo); }
.tl-root .label { font-weight: 700; }
.tl-axis { font-size: 12px; color: var(--faint); min-height: 30px; }
.tl-axis:hover { background: none; color: var(--faint); }
.tl-axis .track span { position: absolute; top: 2px; }
.tl-name { display: flex; align-items: center; gap: 8px; min-width: 0; }
.tl-name .dot { flex: 0 0 8px; }
.tl-name .label { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.tl-row .num { font-size: 13px; white-space: nowrap; }
.track { position: relative; height: 20px; }
.bar { position: absolute; top: 8px; height: 4px; border-radius: 2px; min-width: 2px; }
.bar.root { top: 7px; height: 6px; }
.bar.going { opacity: 0.55; border-right: 2px solid var(--ink); border-radius: 2px 0 0 2px; }
.mark { position: absolute; top: 5px; width: 9px; height: 9px; transform: translateX(-4px) rotate(45deg); border-radius: 2px; }
.step-title { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; font-size: 13px; }
.step-title h2 { font-size: 18px; overflow-wrap: anywhere; }
.sheet-close { display: none; }
.detail dl.grid { grid-template-columns: repeat(auto-fill, minmax(130px, 1fr)); }
.part { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.text, .md { font-size: 14px; line-height: 1.55; overflow-wrap: anywhere; color: var(--ink); }
.text { white-space: pre-wrap; }
.md { display: flex; flex-direction: column; gap: 10px; }
.md h4, .md h5, .md h6 { margin: 4px 0 0; font-size: 15px; } .md h4 { font-size: 16px; }
.md ul, .md ol { margin: 0; padding-left: 22px; } .md li + li { margin-top: 3px; }
.md li > p { margin: 0; } .md hr { width: 100%; border: 0; border-top: 1px solid var(--line-strong); }
.md blockquote { margin: 0; padding-left: 12px; border-left: 3px solid var(--line-strong); color: var(--soft); }
.md code { font-family: var(--mono); font-size: 0.93em; padding: 1px 4px; border-radius: 4px; background: var(--selected); }
.md pre { margin: 0; padding: 10px 12px; border-radius: 8px; background: var(--surface); border: 1px solid var(--line);
  font-family: var(--mono); font-size: 13px; line-height: 1.5; white-space: pre-wrap; }
.md table { width: auto; } .md th, .md td { padding: 5px 10px; border: 1px solid var(--line); white-space: normal; }
.part > .text, .part > .md, .fold-text > .text, .fold-text > .md { padding: 10px 12px; border: 1px solid var(--line); border-radius: 8px; background: var(--bg); }
.msg { display: grid; grid-template-columns: 70px minmax(0, 1fr); gap: 4px 12px; padding: 10px 0; border-top: 1px solid var(--hairline); font-size: 14px; }
.msg .role { font-family: var(--mono); font-size: 12px; color: var(--faint); padding-top: 3px; }
.msg .body { display: flex; flex-direction: column; gap: 8px; min-width: 0; overflow-wrap: anywhere; line-height: 1.5; }
.omitted { padding: 8px 0; border-top: 1px solid var(--hairline); font-size: 13px; color: var(--soft); font-style: italic; }
.call { display: flex; flex-direction: column; gap: 6px; padding-left: 10px; border-left: 3px solid var(--madder); min-width: 0; }
.call + .call { margin-top: 10px; }
.call-line { font-size: 13px; overflow-wrap: anywhere; }
.answer { display: flex; flex-direction: column; gap: 4px; font-size: 13px; }
.bad { color: var(--madder); font-weight: 600; } a.bad:hover { color: var(--madder); }
.fold-text > summary { font-size: 14px; color: var(--body); padding: 3px 0; overflow-wrap: anywhere; }
.fold-text[open] > summary { margin-bottom: 6px; }
.check input { width: 16px; height: 16px; margin: 0; accent-color: var(--indigo); }
.review-quick { display: inline-flex; flex-wrap: wrap; gap: 8px; align-items: center; }
@media (min-width: 1180px) {
  .trace-split { grid-template-columns: minmax(0, 11fr) minmax(380px, 9fr); }
  /* The selected step stays in view while you scroll the timeline. */
  .trace-split > .detail { position: sticky; top: 16px; max-height: calc(100vh - 32px); overflow-y: auto; border-radius: 10px; }
  .trace-split > .detail pre.code { max-height: 420px; }
}
@media (max-width: 1179.98px) {
  /* The run's own reply comes before its steps; a step you pick opens
     over the bottom of the page, next to the row you picked. */
  .trace-split:not(.picked) > .detail { order: -1; }
  .picked > .detail { position: fixed; z-index: 10; left: 0; right: 0; bottom: 0; max-height: 58vh; overflow-y: auto; overscroll-behavior: contain;
    background: var(--raised); border-top: 2px solid var(--indigo); }
  .picked > .detail .panel { border: 0; border-radius: 0; }
  .picked > .detail .step-title { position: sticky; top: 0; z-index: 1; margin: -18px -18px 0; padding: 12px 18px; background: var(--raised); border-bottom: 1px solid var(--line); }
  .picked .sheet-close { display: inline-flex; }
  .picked > .col { padding-bottom: 58vh; }
  .tl-row { scroll-margin-top: 14vh; }
}
@media (max-width: 760px) {
  .tl-row { grid-template-columns: minmax(0, 1fr) 58px 62px; }
  .tl-row .track, .tl-row .tl-tokens { display: none; }
  .timeline .legend { display: none; }
  .msg { grid-template-columns: minmax(0, 1fr); }
  .place { margin-left: 0; flex-basis: 100%; }
}
/* Every step on one page: those out of view aren't laid out, but the
   browser's find still sees them. */
.step { content-visibility: auto; contain-intrinsic-size: auto 220px; padding: 12px 16px 14px calc(16px + var(--depth) * 14px);
  border-bottom: 1px solid var(--hairline); display: flex; flex-direction: column; gap: 10px; }
.step.bare { contain-intrinsic-size: auto 40px; padding-top: 8px; padding-bottom: 8px; }
.step:target { background: var(--selected); }
.step-head { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 10px; font-size: 13px; }
.step-head h3 { font-size: 15px; color: var(--ink); overflow-wrap: anywhere; } .step-head a { margin-left: auto; }
.switch { margin-bottom: 8px; }
.whole pre.code { max-height: none; }

/* ---- a conversation ---- */
.thread-id { font-size: 20px; }
.turns { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 14px; max-width: 980px; }
.turn { padding: 0 16px 6px; scroll-margin-top: 20px; }
.turn[aria-current="true"] { border-color: var(--indigo); box-shadow: inset 3px 0 0 var(--indigo); }
.turn-head { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 14px; padding: 9px 0; font-size: 13px; }
.turn-head > a { margin-left: auto; }
.turn-facts { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 4px 14px; color: var(--soft); }
.plain-list { margin: 0; padding-left: 18px; line-height: 1.7; font-size: 14px; }

/* ---- two runs ---- */
.cmp-facts td, .cmp-facts th { padding: 8px 14px; overflow-wrap: anywhere; } .cmp-facts tbody th { border-bottom: 1px solid var(--hairline); }
.cmp-steps { table-layout: fixed; min-width: 720px; } .cmp-steps td { vertical-align: top; overflow-wrap: anywhere; font-size: 13px; }
.cmp-steps th:last-child { width: 190px; }
.cmp-step { display: flex; align-items: baseline; gap: 8px; } .cmp-step a { color: var(--ink); min-width: 0; } .cmp-step .faint { margin-left: auto; white-space: nowrap; }
.cmp-steps .differs td { background: var(--surface); }
#first-difference td { background: var(--selected); border-top: 2px solid var(--indigo); } #first-difference { scroll-margin-top: 30vh; }
.first-diff { font-weight: 700; }
.absent { background: repeating-linear-gradient(135deg, transparent 0 6px, var(--hairline) 6px 7px); }
.pair .text { max-height: 60vh; overflow: auto; padding: 10px 12px; border: 1px solid var(--line); border-radius: 8px; background: var(--bg); }
.pair mark { background: var(--selected); color: var(--ink); box-shadow: inset 0 -2px 0 var(--indigo); border-radius: 2px; }
.pair > div:first-child mark { box-shadow: inset 0 -2px 0 var(--madder); }
.pair + .hint { margin-top: 8px; font-size: 13px; color: var(--soft); }
.cmp-lead { margin-top: -8px; display: flex; flex-direction: column; gap: 6px; } .cmp-lead p { font-size: 15px; }

/* ---- agents ---- */
.score-sets { display: flex; flex-wrap: wrap; gap: 18px 32px; } .score-set { min-width: min(260px, 100%); display: flex; flex-direction: column; gap: 4px; }
.score-set th, .score-set td { padding: 6px 10px; } .score-set th:first-child, .score-set td:first-child { padding-left: 0; }
.path { overflow-wrap: anywhere; }
"""

# Experiments, datasets and evals.
_EVALS = """
.ev-title { display: flex; flex-direction: column; gap: 8px; align-items: flex-start; min-width: 0; }
.ev-small { font-size: 13px; }
.ev-sub { font-size: 13px; color: var(--soft); font-weight: 400; }
.ev-none { padding: 18px 16px; color: var(--soft); font-size: 14px; }
.ev-note { font-size: 14px; color: var(--soft); white-space: nowrap; }
.ev-note.strong { color: var(--ink); }
.ev-list td:first-child { min-width: 180px; }
.ev-list td strong { overflow-wrap: anywhere; }
.ev-tally { display: inline-flex; gap: 1px; width: 72px; height: 6px; margin-right: 10px; border-radius: 3px; overflow: hidden;
  vertical-align: middle; flex: none; }
.ev-tally span { min-width: 3px; background: var(--indigo); }
.ev-tally .some { background: var(--framework); } .ev-tally .none { background: var(--line-strong); }
.ev-tally .bad { background: var(--madder); }
.ev-compare { padding: 12px 14px; font-size: 14px; color: var(--soft); }
.ev-compare select { max-width: min(100%, 340px); }
.ev-steps { margin: 0; padding-left: 20px; display: flex; flex-direction: column; gap: 8px; max-width: 720px; line-height: 1.5; }
.ev-steps li { padding-left: 4px; }
.ev-steps pre.code { margin-top: 8px; }
.ev-running { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 16px; }
.ev-running progress { flex: 1 1 160px; max-width: 320px; height: 6px; appearance: none; border: 0; border-radius: 3px;
  background: var(--line-strong); overflow: hidden; }
.ev-running progress::-webkit-progress-bar { background: var(--line-strong); }
.ev-running progress::-webkit-progress-value { background: var(--indigo); }
.ev-running progress::-moz-progress-bar { background: var(--indigo); }
.ev-summary { display: flex; flex-direction: column; gap: 10px; font-size: 15px; line-height: 1.5; max-width: 860px; }
.ev-line { font-size: 18px; line-height: 1.4; }
.ev-line .ev-tally { width: 96px; height: 8px; border-radius: 4px; }
.ev-some { font-weight: 600; font-size: 13px; white-space: nowrap; border-bottom: 2px dotted var(--madder); }
.ev-verdict .worse, .ev-verdict .better, .ev-verdict .soft { font-size: 13px; white-space: normal; }
/* A case is one line to scan; opening it shows all of it. */
.ev-cases { overflow: hidden; }
.ev-case { border-bottom: 1px solid var(--hairline); }
.ev-case:last-child { border-bottom: 0; }
.ev-case > summary { display: grid; grid-template-columns: 14px 104px minmax(0, 1fr) minmax(96px, auto); gap: 4px 12px;
  align-items: baseline; padding: 10px 16px; list-style: none; font-size: 14px; color: var(--body); }
.ev-case.plain > summary { grid-template-columns: 14px minmax(0, 1fr) auto; }
.ev-case > summary::-webkit-details-marker { display: none; }
.ev-case > summary::before { content: ""; width: 6px; height: 6px; border: solid var(--faint); border-width: 0 1.5px 1.5px 0;
  transform: translateY(-2px) rotate(-45deg); }
.ev-case[open] > summary::before { transform: translateY(-3px) rotate(45deg); }
.ev-case > summary:hover { background: var(--hover); }
.ev-case > summary:focus-visible { outline-offset: -2px; }
.ev-case[open] > summary { background: var(--surface); }
.ev-main { display: flex; flex-direction: column; gap: 3px; min-width: 0; }
.ev-input { color: var(--ink); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ev-case .ev-sub { display: flex; flex-wrap: wrap; gap: 2px 14px; line-height: 1.45; }
.ev-case .ev-sub > span { overflow-wrap: anywhere; }
.ev-case .ev-sub > .ev-own { flex: 0 0 100%; }
.ev-scores { display: flex; flex-direction: column; align-items: flex-end; gap: 2px; font-size: 13px; color: var(--soft); text-align: right; }
.ev-scores strong { color: var(--ink); font-variant-numeric: tabular-nums; }
.ev-edit { color: var(--link); text-decoration: underline; }
.ev-long { color: var(--madder); }
.ev-error { color: var(--madder); overflow-wrap: anywhere; font-size: 14px; line-height: 1.5; white-space: pre-wrap; }
.ev-sub .ev-error { font-size: 13px; }
.ev-body { padding: 14px 16px 18px 42px; display: flex; flex-direction: column; gap: 14px; }
.ev-block { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.ev-text { padding: 10px 12px; border: 1px solid var(--line); border-radius: 8px; background: var(--bg); font-size: 14px;
  line-height: 1.55; white-space: pre-wrap; overflow-wrap: anywhere; max-height: 420px; overflow-y: auto; }
.ev-text mark { background: var(--selected); color: var(--ink); box-shadow: inset 0 -2px 0 var(--indigo); border-radius: 2px; }
.ev-side:first-child .ev-text mark { box-shadow: inset 0 -2px 0 var(--madder); }
.ev-hint { font-size: 14px; line-height: 1.5; padding-left: 12px; border-left: 3px solid var(--madder); max-width: 780px; }
.ev-foot { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 14px; align-items: baseline; }
.ev-trials { margin: 0; padding: 0; list-style: none; display: flex; flex-direction: column; gap: 12px; }
.ev-trials > li { display: flex; flex-direction: column; gap: 6px; }
.ev-trial { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 12px; font-size: 14px; }
.ev-trial .worse { font-size: 13px; }
.ev-sides { display: grid; gap: 14px; grid-template-columns: minmax(0, 1fr); }
.ev-side { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.ev-trial a { font-size: 14px; }
.ev-side details { margin-top: 4px; }
.ev-side details .ev-trials { margin-top: 10px; }
.ev-side h3 { overflow-wrap: anywhere; }
@media (min-width: 900px) { .ev-sides { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); } }
.ev-scoretable { width: auto; min-width: min(100%, 460px); }
.ev-scoretable th, .ev-scoretable td { padding: 6px 14px 6px 0; }
.ev-scoretable th.num, .ev-scoretable td.num { padding-left: 14px; }
.ev-scoretable tr:last-child td { border-bottom: 0; }
.ev-avg th .ev-sub { white-space: nowrap; }
.ev-avg th a { font-size: 14px; }
.ev-form { max-width: 860px; }
.ev-form fieldset { border: 0; margin: 6px 0; padding: 0; display: flex; flex-direction: column; gap: 8px; min-width: 0; }
.ev-form legend { font-size: 13px; font-weight: 600; color: var(--soft); padding: 0 0 8px; }
.ev-choices { flex-direction: column; align-items: flex-start; }
.stack input.ev-short { max-width: 340px; }
.stack input[type="number"] { width: 100%; min-height: 40px; padding: 8px 10px; border: 1px solid var(--line-strong);
  border-radius: 8px; background: var(--raised); color: var(--ink); font: inherit; font-size: 14px; }
.ev-judge { display: flex; flex-direction: column; gap: 6px; }
.ev-form:not(:has(input[value="judge"]:checked)) .ev-judge { display: none; }
.ev-can { display: flex; flex-direction: column; gap: 6px; font-size: 14px; line-height: 1.5; }
.ev-can[hidden], .ev-hint[hidden] { display: none; }
.ev-tools { margin: 0; padding-left: 20px; font-size: 14px; line-height: 1.6; overflow-wrap: anywhere; }
.ev-tools .worse { white-space: normal; }
.ev-estimate { font-size: 15px; line-height: 1.5; padding: 6px 0 4px; }
.ev-tick { display: flex; gap: 10px; align-items: baseline; font-size: 15px; line-height: 1.5; padding: 12px 14px;
  border: 1px solid var(--madder); border-radius: 8px; cursor: pointer; }
.ev-tick input { flex: none; width: 16px; height: 16px; transform: translateY(2px); accent-color: var(--madder); }
.ev-confirm { max-width: 680px; font-size: 15px; line-height: 1.5; }
.btn.danger { background: var(--madder); border-color: var(--madder); color: var(--on-accent); font-weight: 600; }
.ev-drawer { max-width: 860px; border-top: 1px solid var(--line); padding-top: 18px; scroll-margin-top: 16px; }
.panel.ev-code { display: block; font-size: 14px; }
.ev-code > summary { font-size: 14px; }
.ev-code pre.code { margin: 12px 0; }
.ev-code p { line-height: 1.6; }
@media (max-width: 720px) {
  .ev-case > summary { grid-template-columns: 14px minmax(0, 1fr) auto; }
  .ev-case:not(.plain) .ev-main { grid-column: 2 / -1; grid-row: 2; }
  .ev-input { white-space: normal; display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 3; }
  .ev-body { padding-left: 16px; }
  .ev-list td:nth-child(2) .ev-note { white-space: normal; }
  /* Four columns fit a phone, so the change is never scrolled away. */
  .ev-avg, .ev-scoretable { width: 100%; min-width: 0; table-layout: fixed; }
  .ev-avg th, .ev-avg td, .ev-scoretable th, .ev-scoretable td, .ev-scoretable th.num, .ev-scoretable td.num {
    padding: 8px 6px; font-size: 13px; overflow-wrap: anywhere; vertical-align: top; white-space: normal; }
  .ev-avg th a, .ev-avg th .ev-sub { font-size: 12px; white-space: normal; }
  .ev-avg .better, .ev-avg .worse, .ev-scoretable .better, .ev-scoretable .worse { white-space: normal; }
}
"""

# Trying an agent from the page.
_TRY = """
.bar.waited { background: repeating-linear-gradient(90deg, var(--bg) 0 3px, var(--line-strong) 3px 5px); border: 0; }
.try-small { font-size: 13px; line-height: 1.6; }
.try-form { max-width: 860px; }
.stack .try-short { max-width: 340px; }
.try-how { margin-top: 18px; }
.try-can { display: flex; flex-direction: column; gap: 6px; font-size: 14px; line-height: 1.5; }
.stack > .try-can { margin: 8px 0 4px; padding: 12px 14px; border: 1px solid var(--line); border-radius: 8px; background: var(--surface); }
.try-can ul { margin: 0; }
.stack .hint strong { color: var(--ink); }
.stack label.choice { display: flex; gap: 8px; align-items: baseline; font-size: 14px; font-weight: 400; color: var(--body); padding: 6px 0; }
.stack label.choice input { flex: none; width: 16px; height: 16px; transform: translateY(2px); accent-color: var(--indigo); }
html:not(.js) .try-keys { display: none; }
.try-message { padding: 10px 12px; border: 1px solid var(--line); border-radius: 8px; background: var(--raised);
  max-height: 260px; overflow: auto; }
.try-notes { margin: 4px 0; padding: 0 0 0 16px; border-left: 3px solid var(--madder); list-style: none; display: flex;
  flex-direction: column; gap: 6px; font-size: 14px; line-height: 1.5; }
.try-change { margin: 6px 0; }
.try-change > summary { font-size: 14px; font-weight: 600; padding: 6px 0; }
.try-change > .stack { padding: 8px 0 10px; }
.try-toolbox { max-width: 980px; }
.turns.try-turns:empty, .try-asks:empty, .row-gap[data-part="next"]:empty { display: none; }
.try-turns .turn-head form { margin-left: auto; }
.try-turns .btn.small { min-height: 30px; }
.try-turns .notice { display: flex; flex-direction: column; gap: 4px; }
.try-turns .hint { font-size: 13px; color: var(--soft); }
.try-turns .answer pre.code, .try-turns .answer .text { max-height: 220px; overflow: auto; }
.try-answers { margin: 0; padding-left: 18px; font-size: 13px; line-height: 1.7; color: var(--soft); overflow-wrap: anywhere; }
.try-asks { display: flex; flex-direction: column; gap: 14px; max-width: 980px; }
.try-ask { border-color: var(--madder); box-shadow: inset 3px 0 0 var(--madder); }
.try-ask h2 { overflow-wrap: anywhere; }
.try-ask h2 strong { font-weight: inherit; }
.try-args { margin: 0; display: flex; flex-direction: column; gap: 10px; }
.try-args div { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
.try-args dt { font-size: 13px; color: var(--soft); }
.try-args .short { display: grid; grid-template-columns: minmax(90px, auto) minmax(0, 1fr); gap: 4px 16px; align-items: baseline; }
.try-args .short dd { font-size: 14px; overflow-wrap: anywhere; white-space: pre-wrap; }
.try-args dd { margin: 0; min-width: 0; }
.try-args pre.code { margin: 0; max-height: 320px; overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere; }
.try-answer { display: flex; flex-wrap: wrap; gap: 10px 28px; align-items: center; }
.try-answer input[type="text"] { min-height: 40px; width: min(300px, 100%); padding: 8px 10px; border: 1px solid var(--control);
  border-radius: 8px; background: var(--raised); color: var(--ink); font: inherit; font-size: 14px; }
.try-answer form:last-child { flex: 1 1 320px; }
.try-composer { display: flex; flex-direction: column; gap: 10px; max-width: 980px; }
.try-composer .hint { font-size: 13px; color: var(--faint); }
.stack textarea#try-say, .stack textarea#r-message { font-family: var(--sans); font-size: 15px; }
.try-loaded { max-width: 760px; }
.try-login { max-width: 460px; margin: 8vh auto; }
.try-login input[type="password"] { width: 100%; min-height: 40px; padding: 8px 10px; border: 1px solid var(--control);
  border-radius: 8px; background: var(--raised); color: var(--ink); font: inherit; }
@media (max-width: 720px) {
  .try-answer .btn { flex: 1 1 auto; justify-content: center; }
  .try-answer form, .try-answer input[type="text"] { width: 100%; }
}
"""

CSS = _BASE + _RUNS + _EVALS + _TRY
