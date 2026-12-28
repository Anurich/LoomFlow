"""The web app's stylesheet. The page makes no request beyond the app
itself, which serves the fonts too (:mod:`loomflow.studio._fonts`)."""

from __future__ import annotations

from . import _fonts

_BASE = """
/* Indigo, madder and weld are the three old loom dyes: indigo is the
   model (and what you can press), weld is a tool, and madder is only
   ever trouble. */
:root {
  --bg: #ffffff; --surface: #f5f6fa; --raised: #ffffff; --hover: #f5f6fa; --selected: #e9ebf6;
  --ink: #16182c; --body: #2a2d47; --soft: #4b4f6b; --faint: #646889;
  --line: #dfe1ec; --line-strong: #c3c6da; --hairline: #ebecf3;
  --indigo: #2f3173; --link: #383cab; --madder: #b0412e; --weld: #b58413; --weld-ink: #7a5706;
  --framework: #8f93b3; --pale: #c9ccdf; --control: #8186a8;
  --code-bg: #f5f6fa; --code-ink: #23263f; --on-accent: #ffffff; --top: 53px;
  --sans: "Atkinson Hyperlegible Next", "Atkinson Hyperlegible", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: "Atkinson Hyperlegible Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #10122a; --surface: #181b38; --raised: #181b38; --hover: #1c2042; --selected: #282d58;
    --ink: #eeeff8; --body: #d5d7e8; --soft: #b3b6cf; --faint: #9a9ec0;
    --line: #2a2f55; --line-strong: #41477a; --hairline: #20244a;
    --indigo: #a7abff; --link: #b4b7ff; --madder: #f08b74; --weld: #d9ab3c; --weld-ink: #e3bb58;
    --framework: #8f93b3; --pale: #3d4270; --control: #7075a6;
    --code-bg: #181b38; --code-ink: #dfe2f6; --on-accent: #0e1024;
    color-scheme: dark;
  }
}
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--ink); font-family: var(--sans); line-height: 1.45; }
a { color: var(--link); text-underline-offset: 2px; text-decoration-color: color-mix(in srgb, currentColor 40%, transparent); }
a:hover { color: var(--indigo); text-decoration-color: currentColor; }
:focus-visible { outline: 2px solid var(--link); outline-offset: 2px; }
.mono { font-family: var(--mono); font-size: 0.94em; }
.num { font-variant-numeric: tabular-nums; text-align: right; }
.faint { color: var(--faint); }
.soft { color: var(--soft); }
.cut { display: inline-block; max-width: 170px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; vertical-align: bottom; }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
.skip { position: absolute; left: 12px; top: -60px; z-index: 30; padding: 10px 14px; border-radius: 6px;
  background: var(--indigo); color: var(--on-accent); }
.skip:focus { top: 8px; color: var(--on-accent); }

/* ---- the bar at the top ---- */
.bar-top { position: sticky; top: 0; z-index: 20; display: flex; align-items: stretch; gap: 0 28px; height: var(--top); padding: 0 28px;
  background: var(--bg); border-bottom: 1px solid var(--line); font-size: 15px; }
.brand { display: flex; align-items: center; gap: 9px; font-weight: 700; color: var(--ink); text-decoration: none; white-space: nowrap; }
.sections { display: flex; gap: 4px; }
.sections a.item { display: flex; align-items: center; padding: 0 11px; color: var(--soft); text-decoration: none; }
.sections a.item:hover { color: var(--ink); }
.sections a.item:focus-visible { outline-offset: -4px; }
.sections a.item[aria-current="page"] { color: var(--ink); font-weight: 600; box-shadow: inset 0 -2px 0 var(--indigo); }
.try-link { align-self: center; margin-left: auto; }
.menu { position: relative; align-self: center; font-size: 14px; }
.sections + .menu { margin-left: auto; }
.menu > summary { display: flex; align-items: center; min-height: 34px; padding: 0 10px; border-radius: 6px; list-style: none;
  color: var(--body); font-size: 14px; cursor: pointer; max-width: 260px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.menu > summary::-webkit-details-marker { display: none; }
.menu > summary::after { content: ""; flex: none; width: 6px; height: 6px; margin: -3px 0 0 8px; border: solid currentColor; border-width: 0 1.5px 1.5px 0;
  transform: rotate(45deg); }
.menu > summary:hover, .menu[open] > summary { background: var(--hover); }
.menu-box { position: absolute; right: 0; top: calc(100% + 6px); width: 280px; max-height: 70vh; overflow-y: auto; border: 1px solid var(--line-strong);
  border-radius: 6px; background: var(--raised); box-shadow: 0 6px 18px -8px rgb(22 24 44 / 0.35); }
.menu-group { padding: 10px 6px; display: flex; flex-direction: column; }
.menu-group h2 { padding: 0 10px 4px; font-size: 13px; font-weight: 400; color: var(--faint); }
.menu-group + .menu-group { border-top: 1px solid var(--line); }
.menu-group a.item { padding: 7px 10px; border-radius: 4px; color: var(--body); text-decoration: none; overflow-wrap: anywhere; }
.menu-group a.item:hover { background: var(--hover); }
.menu-group a.item[aria-current="page"] { font-weight: 600; color: var(--ink); background: var(--selected); }
.about span { padding: 0 10px; font-size: 13px; overflow-wrap: anywhere; line-height: 1.5; }

/* ---- the page ---- */
main { max-width: 1720px; margin: 0 auto; padding: 22px 28px 64px; display: flex; flex-direction: column; gap: 18px; }
main:focus { outline: none; }
h1 { margin: 0; font-size: 24px; line-height: 1.25; font-weight: 600; letter-spacing: -0.005em; overflow-wrap: anywhere; }
h2 { margin: 0; font-size: 16px; font-weight: 600; }
h3 { margin: 0; font-size: 13px; font-weight: 600; color: var(--soft); }
p { margin: 0; }
.lede { font-size: 15px; color: var(--soft); max-width: 76ch; }
.head { display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between; gap: 12px 24px; }
.head > h1 { flex: 1 1 420px; }
.crumbs { display: flex; flex-wrap: wrap; gap: 8px; font-size: 14px; color: var(--soft); margin-bottom: -10px; }
.row-gap { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
/* Open whatever its state on a wide screen, a fold on a narrow one. */
@supports selector(::details-content) {
  @media (min-width: 901px) {
    .wide-open::details-content { content-visibility: visible; }
    .wide-open > summary { display: none; }
  }
}
/* A page to read, with what you may want to look up beside it. */
.with-aside { display: grid; grid-template-columns: minmax(0, 940px) minmax(240px, 320px); grid-template-rows: auto 1fr; gap: 18px 48px; align-items: start; }
.with-aside > .main { grid-column: 1; grid-row: 1; display: flex; flex-direction: column; gap: 16px; min-width: 0; }
.with-aside > .main.stack { gap: 8px; }
.with-aside > aside { grid-column: 2; grid-row: 1 / span 2; min-width: 0; padding-left: 24px; border-left: 1px solid var(--line);
  position: sticky; top: calc(var(--top) + 18px); max-height: calc(100vh - var(--top) - 36px); overflow-y: auto; }
.with-aside > .then { grid-column: 1; }
.with-aside aside details h3 { margin: 18px 0 6px; }
dl.facts { margin: 0; display: flex; flex-direction: column; gap: 10px; font-size: 14px; }
dl.facts div { display: grid; grid-template-columns: 104px minmax(0, 1fr); gap: 10px; }
dl.facts dt { color: var(--faint); } dl.facts dd { margin: 0; overflow-wrap: anywhere; }

/* ---- what you press ---- */
.btn { display: inline-flex; align-items: center; min-height: 38px; padding: 0 14px; border: 1px solid var(--line-strong);
  border-radius: 6px; background: var(--raised); color: var(--ink); font: inherit; font-size: 14px;
  text-decoration: none; white-space: nowrap; cursor: pointer; }
.btn:hover { background: var(--hover); border-color: var(--control); color: var(--ink); }
.btn.small { min-height: 32px; padding: 0 11px; }
.btn.primary { background: var(--indigo); border-color: var(--indigo); color: var(--on-accent); font-weight: 600; }
.btn.primary:hover { background: color-mix(in srgb, var(--indigo) 86%, var(--link)); color: var(--on-accent); }
.btn[disabled] { opacity: 0.5; cursor: not-allowed; }
.chip { display: inline-flex; align-items: center; min-height: 32px; padding: 0 12px; border: 1px solid var(--line-strong);
  border-radius: 6px; background: var(--raised); color: var(--body); font-size: 14px; text-decoration: none; }
.chip:hover { background: var(--hover); }
.chip[aria-current="true"] { background: var(--selected); border-color: var(--indigo); color: var(--ink); font-weight: 600; }
.ranges { display: inline-flex; flex-wrap: wrap; padding: 2px; border-radius: 7px; background: var(--surface); }
.ranges a { padding: 5px 11px; border-radius: 5px; font-size: 14px; color: var(--soft); text-decoration: none; }
.ranges a:hover { color: var(--ink); }
.ranges a[aria-current="true"] { background: var(--raised); color: var(--ink); font-weight: 600; box-shadow: 0 0 0 1px var(--line-strong); }
.link-btn { padding: 0; border: 0; background: none; color: var(--link); font: inherit; font-size: 13px; cursor: pointer; text-decoration: underline; }
.link-btn:hover { color: var(--indigo); }
.filters { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.filters input[type="search"], .filters input[type="text"], .filters select { min-height: 36px; padding: 0 10px; border: 1px solid var(--control);
  border-radius: 6px; background: var(--raised); color: var(--ink); font: inherit; font-size: 14px; }
.filters input[type="search"] { flex: 1 1 260px; min-width: 0; }
.check { display: inline-flex; align-items: center; gap: 6px; font-size: 14px; color: var(--body); white-space: nowrap; }
.check input { width: 16px; height: 16px; margin: 0; accent-color: var(--indigo); }
.stack { display: flex; flex-direction: column; gap: 8px; }
.stack label { font-size: 14px; font-weight: 600; color: var(--body); margin-top: 6px; }
.stack input[type="text"], .stack textarea, .stack select { width: 100%; min-height: 38px; padding: 8px 10px; border: 1px solid var(--control);
  border-radius: 6px; background: var(--raised); color: var(--ink); font: inherit; font-size: 14px; }
.stack textarea { font-family: var(--mono); font-size: 13px; line-height: 1.55; resize: vertical; }
.stack .hint { font-size: 13px; color: var(--faint); }
.choices { display: flex; flex-wrap: wrap; gap: 6px 16px; align-items: center; }
.choices label { font-weight: 400; color: var(--body); font-size: 14px; display: inline-flex; gap: 6px; align-items: center; margin: 0; }
.inline { display: inline; margin: 0; }
details summary { cursor: pointer; font-size: 13px; color: var(--soft); }
details summary:hover { color: var(--ink); }

/* ---- what holds things ---- */
.panel { border: 1px solid var(--line); border-radius: 6px; background: var(--raised); }
.panel.pad { padding: 16px 18px; display: flex; flex-direction: column; gap: 12px; }
.panel-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  padding: 12px 16px; border-bottom: 1px solid var(--line); }
.scroll { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th { text-align: left; font-size: 13px; font-weight: 400; color: var(--faint); padding: 9px 14px;
  border-bottom: 1px solid var(--line); white-space: nowrap; }
td { padding: 9px 14px; border-bottom: 1px solid var(--hairline); vertical-align: middle; }
tbody tr:last-child > * { border-bottom: 0; }
tr.link:hover td { background: var(--hover); }
td a.cell { color: inherit; text-decoration: none; display: block; }
td.clip { max-width: 420px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.empty { padding: 24px; display: flex; flex-direction: column; gap: 10px; max-width: 860px; }
.split { display: flex; flex-wrap: wrap; gap: 28px; align-items: flex-start; }
.split > .wide { flex: 3 1 600px; min-width: 0; }
.split > .side { flex: 2 1 380px; min-width: 0; display: flex; flex-direction: column; gap: 20px; }
.split > .list { flex: 1 1 250px; max-width: 300px; min-width: 0; overflow: hidden; }
@media (max-width: 760px) { .split > .list { flex-basis: 100%; max-width: none; } }
.notice { padding: 10px 14px; border-radius: 6px; background: color-mix(in srgb, var(--madder) 9%, var(--bg)); color: var(--ink);
  font-size: 14px; overflow-wrap: anywhere; }
.notice.ok { background: var(--selected); }
pre.code { margin: 0; padding: 11px 13px; border-radius: 6px; background: var(--code-bg); color: var(--code-ink);
  font-family: var(--mono); font-size: 13px; line-height: 1.55; white-space: pre-wrap; overflow-wrap: anywhere; max-height: 520px; overflow: auto; }

/* ---- how it went ---- */
.dot { display: inline-block; width: 7px; height: 7px; border-radius: 99px; background: var(--indigo); }
.status { display: inline-flex; align-items: center; gap: 6px; font-size: 13px; white-space: nowrap; }
.status.error, .status.denied, .status.tools, .status.stopped, .status.interrupted, .status.paused, .status.running {
  padding: 1px 7px; border-radius: 4px; font-weight: 600; }
.status.error, .status.denied { background: var(--madder); color: var(--on-accent); }
.status.tools, .status.stopped { background: color-mix(in srgb, var(--madder) 14%, var(--bg)); color: var(--madder); }
.status.interrupted, .status.paused { background: var(--selected); color: var(--indigo); }
.status.running { background: var(--surface); color: var(--soft); }
.ver { font-size: 13px; color: var(--faint); margin-left: 3px; }
.better { color: var(--indigo); font-weight: 600; white-space: nowrap; }
.worse { color: var(--madder); font-weight: 600; white-space: nowrap; }
.bad { color: var(--madder); font-weight: 600; } a.bad:hover { color: var(--madder); }
dl.meta { margin: 0; display: flex; flex-wrap: wrap; gap: 8px 26px; font-size: 14px; }
dl.meta div, dl.grid div { display: flex; flex-direction: column; gap: 1px; min-width: 0; }
dl.meta dt, dl.grid dt { font-size: 13px; color: var(--faint); }
dl.meta dd, dl.grid dd { margin: 0; overflow-wrap: anywhere; }
dl.grid { margin: 0; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px 18px; font-size: 14px; }
.score-chip { display: inline-flex; align-items: center; gap: 6px; min-height: 28px; padding: 1px 4px 1px 9px;
  border-radius: 4px; background: var(--selected); font-size: 13px; max-width: 100%; }
.score-chip .note { color: var(--faint); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 220px; }
.chip-x { border: 0; background: none; color: var(--faint); cursor: pointer; font: inherit; font-size: 16px; line-height: 1;
  min-width: 24px; min-height: 24px; border-radius: 4px; }
.chip-x:hover { background: var(--hover); color: var(--ink); }
.score-row { display: grid; grid-template-columns: minmax(110px, 160px) 1fr auto; gap: 2px 14px; padding: 10px 0; border-top: 1px solid var(--hairline); font-size: 14px; }
.pager { display: flex; justify-content: space-between; gap: 12px; font-size: 14px; color: var(--soft); }
.pager span { flex: 1; } .pager span:nth-child(2) { text-align: center; flex: 2; } .pager span:last-child { text-align: right; }
.pair { display: grid; gap: 12px 24px; grid-template-columns: minmax(0, 1fr); }
.pair > div { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
@media (min-width: 900px) { .pair { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); } }
.agent-pick { display: flex; flex-direction: column; gap: 2px; padding: 10px 14px; border-bottom: 1px solid var(--hairline);
  color: var(--body); text-decoration: none; }
.agent-pick:last-child { border-bottom: 0; }
.agent-pick:hover { background: var(--hover); color: var(--body); }
.agent-pick[aria-current="true"] { background: var(--selected); }
.ver-tabs { display: flex; flex-wrap: wrap; gap: 6px; }

/* ---- the weave ---- */
.k-model { --dye: var(--indigo); } .k-tool { --dye: var(--weld); } .k-error { --dye: var(--madder); }
.k-turn, .k-step, .k-span, .k-event { --dye: var(--framework); } .k-agent, .k-workflow { --dye: var(--framework); }
.knot { display: inline-block; flex: none; width: 9px; height: 9px; border-radius: 1px; background: var(--dye); }
.knot.k-event { width: 5px; height: 5px; margin: 0 2px; border-radius: 9px; }
.knot.k-agent, .knot.k-workflow { background: none; border: 1.5px solid var(--dye); }
.weave { display: grid; grid-template-columns: fit-content(190px) minmax(0, 1fr); gap: 0 18px; padding: 12px 20px 11px 18px; border-radius: 6px;
  background: var(--surface); font-size: 14px; }
.names { display: flex; flex-direction: column; min-width: 0; }
.names > span { display: flex; align-items: center; min-width: 0; }
.names a { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--body); text-decoration: none; }
.names a:hover, .names a.on { color: var(--ink); text-decoration: underline; }
.cloth { position: relative; }
.cloth > * { position: absolute; }
.cloth .tick { top: 0; bottom: 0; width: 1px; background: var(--line); }
.cloth .thread { height: 1px; background: var(--control); }
.cloth .cross { width: 1px; margin-left: -0.5px; background: var(--control); }
.cloth a { height: 10px; min-width: 4px; border-radius: 1px; background: var(--dye); box-shadow: 0 0 0 1px var(--surface); overflow: hidden; }
.cloth a:hover { filter: brightness(1.25); }
.cloth a.held { height: 4px; margin-top: 3px; opacity: 0.55; }
.cloth a.on { box-shadow: 0 0 0 2px var(--surface), 0 0 0 4px var(--ink); opacity: 1; z-index: 1; overflow: visible; }
.cloth a.going { background: repeating-linear-gradient(90deg, var(--dye) 0 4px, transparent 4px 6px); }
.cloth .bar.waited { display: block; height: 100%; }
.waited { background: repeating-linear-gradient(90deg, var(--surface) 0 3px, var(--weld) 3px 5px); }
.scale { grid-column: 2; position: relative; height: 18px; font-size: 12px; color: var(--faint); font-variant-numeric: tabular-nums; }
.scale span { position: absolute; top: 2px; transform: translateX(-50%); white-space: nowrap; } .scale span:first-child { transform: none; }
.legend { grid-column: 2; display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 13px; color: var(--soft); padding-top: 4px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.shape { display: block; overflow: visible; }
.shape rect { fill: var(--dye); } .shape .thread { fill: var(--pale); }

/* ---- the architecture diagram ---- */
.built { display: flex; flex-direction: column; gap: 8px; padding-top: 16px; border-top: 1px solid var(--line); }
.built-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 4px 16px; font-size: 13px; }
.diagram-box { overflow: auto; padding: 4px 0; }
svg.diagram { display: block; max-width: none; font-family: var(--sans); }
.dg-node rect { fill: var(--raised); stroke: var(--line-strong); stroke-width: 1.2; }
.dg-agent rect { stroke: var(--indigo); stroke-width: 2; }
.dg-subagent rect { stroke: var(--indigo); }
.dg-workflow rect { stroke: var(--indigo); stroke-dasharray: 5 4; }
.dg-tool rect { stroke: var(--weld); }
.dg-step rect { stroke: var(--framework); }
.dg-memory rect, .dg-store rect, .dg-blackboard rect { fill: var(--surface); stroke: var(--framework); stroke-dasharray: 4 3; }
.dg-start rect, .dg-end rect { fill: var(--surface); stroke: var(--line-strong); }
.dg-node text { text-anchor: middle; fill: var(--ink); }
.dg-title { font-size: 13px; font-weight: 600; }
.dg-detail { font-size: 11px; fill: var(--soft) !important; }
.dg-tools { font-size: 11px; fill: var(--weld-ink) !important; }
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
.dg-on rect { stroke: var(--indigo); stroke-width: 2; fill: var(--selected); }
.dg-off { opacity: 0.42; }
.diagram-text { font-size: 13px; color: var(--soft); }
.diagram-text ul { margin: 6px 0 0; padding-left: 18px; }

@media (max-width: 1080px) {
  .with-aside { grid-template-columns: minmax(0, 1fr); }
  .with-aside > .main, .with-aside > aside, .with-aside > .then { grid-column: 1; grid-row: auto; }
  .with-aside > aside { padding: 0; border: 0; position: static; max-height: none; overflow: visible; }
  .with-aside > aside > dl.facts { flex-flow: row wrap; gap: 8px 24px; } .with-aside > aside > dl.facts div { display: block; }
  .with-aside aside.stack { padding-top: 14px; border-top: 1px solid var(--line); }
}
@media (max-width: 900px) {
  :root { --top: 88px; }
  .bar-top { flex-wrap: wrap; gap: 0 10px; padding: 0 16px; }
  .brand { height: 46px; font-size: 15px; } .bar-top .menu { height: 34px; }
  .sections { order: 1; flex: 1 0 100%; height: 41px; margin: 0 -11px; } .sections a.item { padding: 0 10px; font-size: 14px; }
  .bar-top > .menu, .sections + .menu { margin-left: auto; } .try-link { margin-left: auto; } .try-link + .menu { margin-left: 0; }
  .menu > summary { max-width: 130px; }
  main { padding: 16px 16px 40px; gap: 14px; }
  h1 { font-size: 21px; }
  .wide-open > summary { padding: 4px 0; }
  .with-aside aside details h3 { display: none; }
}
@media (max-width: 480px) { .brand span { display: none; } }
@media (max-width: 720px) { dl.grid { grid-template-columns: minmax(0, 1fr); } }
"""

# The runs list, one run, conversations and comparing runs.
_RUNS = """
/* ---- the list ---- */
.head > div { min-width: 0; }
.head .lede { margin-top: 2px; }
.pick { display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; justify-content: space-between; line-height: 1.6; }
.filter-more { min-width: 0; }
.filter-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.filters .filter-row select { width: auto; max-width: 150px; } .filters .filter-row input[type="text"] { width: 120px; }
.filter-row .check { margin-left: 4px; }
.filter-row .clear { font-size: 14px; padding: 6px; }
.js .filter-row .apply { display: none; }
.runs-panel { border: 0; background: none; border-radius: 0; }
table.runs { table-layout: fixed; }
.runs thead th { position: sticky; top: var(--top); z-index: 1; background: var(--bg); padding: 7px 10px; }
.runs th a { color: inherit; text-decoration: none; }
.runs th a:hover { color: var(--link); text-decoration: underline; }
.runs th.num { text-align: right; }
.runs th a span { margin-left: 3px; }
.runs .day th { padding: 16px 10px 5px; font-weight: 600; color: var(--ink); border: 0; }
.runs td { height: 38px; padding: 0 10px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.runs tr > :first-child { padding-left: 8px; } .runs tr > :last-child { padding-right: 8px; }
.runs td.c-input { font-size: 15px; }
.runs td.c-input a { color: var(--ink); text-decoration: none; }
.runs td.c-input .status { margin-right: 8px; vertical-align: 1px; }
.runs tr.link:hover td.c-input a { text-decoration: underline; }
.runs td.c-input a:focus-visible { outline-offset: -2px; }
.runs tr.link:focus-within td { background: var(--selected); }
.js .runs tr.link, .js .runs tr.link a { cursor: pointer; }
.runs .c-started { width: 84px; font-variant-numeric: tabular-nums; } .runs .c-shape { width: 144px; }
.runs:not(:has(.day)) .c-started { width: 112px; }
.runs .c-agent { width: 156px; } .runs .c-user { width: 96px; }
.runs .c-tokens { width: 74px; } .runs .c-cost { width: 100px; } .runs .c-time { width: 84px; } .runs .c-score { width: 116px; }
@media (max-width: 1180px) { .runs .c-user, .runs .c-tokens { display: none; } .runs .c-agent { width: 130px; } .runs .c-score { width: 100px; } }
@media (max-width: 760px) {
  table.runs, .runs tbody { display: block; }
  .runs thead { display: none; }
  .runs tr { display: grid; grid-template-columns: minmax(0, 1fr) auto auto; gap: 3px 12px; padding: 10px 0; border-bottom: 1px solid var(--hairline); }
  .runs tr.day { padding: 14px 0 4px; } .runs .day th { display: block; grid-column: 1 / -1; padding: 0; border: 0; }
  .runs tr.link:focus-within { background: var(--selected); }
  .runs td, .runs td.c-started, .runs tr > :first-child { display: block; width: auto; height: auto; padding: 0; border: 0; }
  .runs .c-user, .runs .c-tokens, .runs .c-score:empty { display: none; }
  .runs td.c-input { grid-column: 1 / -1; order: -1; }
  .runs td.c-agent { grid-column: 1; grid-row: 2; font-size: 13px; color: var(--soft); }
  .runs td.c-started { grid-column: 2 / -1; grid-row: 2; width: auto !important; font-size: 13px; text-align: right; }
  .runs td.c-shape { grid-column: 1; grid-row: 3; align-self: center; }
  .runs td.c-cost { grid-column: 2; grid-row: 3; font-size: 13px; }
  .runs td.c-time { grid-column: 3; grid-row: 3; font-size: 13px; }
  .runs td.c-score { grid-column: 1 / -1; grid-row: 4; font-size: 13px; }
}
@media (max-width: 480px) { .ranges .long { display: none; } }

/* ---- trends ---- */
.trend-cols { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0 28px; padding: 12px 18px 8px; border-radius: 6px; background: var(--surface); }
.trend { display: grid; grid-template-columns: minmax(86px, max-content) minmax(0, 1fr); gap: 0 16px; min-width: 0; }
.trend h2 { font-size: 13px; font-weight: 400; } .trend h2 a { color: var(--soft); }
.trend p { font-size: 13px; color: var(--soft); line-height: 1.4; max-width: 150px; }
.trend p strong { color: var(--ink); font-weight: 600; font-size: 17px; line-height: 1.3; }
.trend p br ~ strong { font-size: inherit; font-weight: 400; color: inherit; }
svg.bars { display: block; overflow: visible; }
.bars .axis { stroke: var(--line-strong); stroke-width: 1; }
.bars .hit { fill: transparent; }
.bars .runs { fill: var(--indigo); } .bars .errors { fill: var(--madder); }
.bars .over { fill: var(--pale); } .bars .cap { fill: var(--framework); }
.bars a:hover .hit { fill: var(--selected); }
.ticks { display: flex; justify-content: space-between; font-size: 12px; color: var(--faint); }
.trend-foot { display: flex; flex-wrap: wrap; gap: 4px 16px; justify-content: space-between; padding: 6px 0 0; font-size: 13px; color: var(--faint); }
.numbers[open] { flex-basis: 100%; }
.numbers table { margin-top: 6px; } .numbers .scroll { max-height: 320px; overflow: auto; }
.numbers th, .numbers td { padding: 5px 10px; font-size: 13px; }
@media (max-width: 1320px) { .trend-cols { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px 28px; } }
@media (max-width: 640px) { .trend { grid-template-columns: minmax(0, 1fr); } .trend-cols { gap: 12px 18px; padding: 12px; } }
@media (max-width: 900px) {
  .filters input[type="search"] { flex-basis: 100%; } .filter-more { flex-basis: 100%; }
  .filter-row { padding-top: 6px; }
  .filters .filter-row select, .filters .filter-row input[type="text"] { flex: 1 1 140px; max-width: none; width: auto; }
}

/* ---- one run ---- */
.place { margin-left: auto; display: inline-flex; flex-wrap: wrap; gap: 4px 14px; }
.keys { display: none; font-size: 13px; color: var(--faint); }
.js .keys { display: block; }
[data-part="state"]:empty { display: none; }
[data-part="state"] { display: flex; flex-direction: column; gap: 10px; }
.review { display: flex; flex-direction: column; gap: 10px; }
.review-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; }
.review-label { font-size: 14px; color: var(--faint); }
.chips { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; min-width: 0; font-size: 14px; }
.review-actions, .review-quick { display: inline-flex; flex-wrap: wrap; gap: 6px; align-items: center; }
/* Opening a drawer keeps the page header and the bar in view. */
.drawer { padding: 14px 18px 18px; border-radius: 6px; background: var(--surface); scroll-margin-top: 280px; max-width: 940px; }
.drawer:not(:target) { display: none; }
.steps-bar { display: flex; align-items: center; gap: 14px; margin: 6px 0 -8px; }
.trace-split { display: grid; gap: 24px 36px; grid-template-columns: minmax(0, 1fr); align-items: start; }
.trace-split > .col { display: flex; flex-direction: column; gap: 24px; min-width: 0; }
.trace-split > .detail { min-width: 0; }
.tl-row { display: grid; grid-template-columns: minmax(0, 1fr) 50px 64px 60px; gap: 0 10px; align-items: center;
  min-height: 36px; padding: 0 8px; border-bottom: 1px solid var(--hairline); color: var(--body); text-decoration: none; font-size: 14px;
  scroll-margin-top: 30vh; }
.tl-row:hover { background: var(--hover); color: var(--body); }
.tl-row:focus-visible { outline-offset: -2px; }
.tl-row[aria-current="true"] { background: var(--selected); color: var(--ink); }
.tl-root .label { font-weight: 600; }
.tl-axis { font-size: 13px; min-height: 30px; border-color: var(--line); } .tl-axis, .tl-axis:hover { background: none; color: var(--faint); }
.tl-name { display: flex; align-items: center; gap: 9px; min-width: 0; }
.tl-name > .label { flex: 0 1 auto; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.tl-name > .said { flex: 1 1 0; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--faint); }
.tl-name > :not(.label):not(.said) { flex: none; }
.tl-row[aria-current="true"] .said { color: var(--soft); }
.tl-row .num { font-size: 13px; white-space: nowrap; }
.reader { display: flex; flex-direction: column; gap: 16px; }
.step-title { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; font-size: 13px; }
.step-title h2 { font-size: 18px; line-height: 1.35; overflow-wrap: anywhere; }
.sheet-close { display: none; }
.detail dl.grid { grid-template-columns: repeat(auto-fill, minmax(130px, 1fr)); }
.part { display: flex; flex-direction: column; gap: 5px; min-width: 0; }
.text, .md { font-size: 15px; line-height: 1.6; overflow-wrap: anywhere; color: var(--ink); max-width: 78ch; }
.text { white-space: pre-wrap; }
.md { display: flex; flex-direction: column; gap: 10px; }
.md h4, .md h5, .md h6 { margin: 4px 0 0; font-size: 15px; } .md h4 { font-size: 16px; }
.md ul, .md ol { margin: 0; padding-left: 22px; } .md li + li { margin-top: 3px; }
.md li > p { margin: 0; } .md hr { width: 100%; border: 0; border-top: 1px solid var(--line-strong); }
.md blockquote { margin: 0; padding-left: 12px; border-left: 3px solid var(--line-strong); color: var(--soft); }
.md code { font-family: var(--mono); font-size: 0.93em; padding: 1px 4px; border-radius: 3px; background: var(--selected); }
.md pre { margin: 0; padding: 10px 12px; border-radius: 6px; background: var(--surface);
  font-family: var(--mono); font-size: 13px; line-height: 1.5; white-space: pre-wrap; }
.md table { width: auto; font-size: 14px; } .md th, .md td { padding: 5px 16px 5px 0; white-space: normal; } .md th { color: var(--soft); font-weight: 600; }
.msg { display: grid; grid-template-columns: 64px minmax(0, 1fr); gap: 4px 14px; padding: 10px 0; font-size: 14px; }
.part .msg + .msg { border-top: 1px solid var(--hairline); }
.msg .role { font-size: 13px; color: var(--faint); padding-top: 3px; }
.msg .body { display: flex; flex-direction: column; gap: 8px; min-width: 0; overflow-wrap: anywhere; line-height: 1.5; }
.omitted { padding: 8px 0; font-size: 13px; color: var(--soft); }
.call { display: flex; flex-direction: column; gap: 6px; padding-left: 12px; border-left: 2px solid var(--weld); min-width: 0; }
.call + .call { margin-top: 12px; }
.call-line { font-size: 13.5px; overflow-wrap: anywhere; color: var(--ink); }
.answer { display: flex; flex-direction: column; gap: 4px; font-size: 13px; }
.fold-text > summary { font-size: 14px; color: var(--body); padding: 3px 0; overflow-wrap: anywhere; }
.fold-text > summary strong { font-weight: 600; }
.fold-text[open] > summary { margin-bottom: 6px; }
@media (min-width: 1100px) {
  .trace-split { grid-template-columns: minmax(0, 1fr) minmax(400px, 1fr); }
  /* The selected step stays in view while you scroll the others. */
  .trace-split > .detail { position: sticky; top: calc(var(--top) + 16px); max-height: calc(100vh - var(--top) - 32px); overflow-y: auto;
    padding-left: 32px; border-left: 1px solid var(--line); }
  .trace-split > .detail pre.code { max-height: 420px; }
}
@media (max-width: 1099.98px) {
  /* The run's own reply comes before its steps; a step you pick opens
     over the bottom of the page, next to the row you picked. */
  .trace-split:not(.picked) > .detail { order: -1; }
  .picked > .detail { position: fixed; z-index: 25; left: 0; right: 0; bottom: 0; max-height: 58vh; overflow-y: auto; overscroll-behavior: contain;
    background: var(--raised); border-top: 1px solid var(--line-strong); box-shadow: 0 -8px 24px -12px rgb(22 24 44 / 0.4); }
  .picked > .detail .reader { padding: 0 18px 18px; }
  .picked > .detail .step-title { position: sticky; top: 0; z-index: 1; margin: 0 -18px; padding: 12px 18px; background: var(--raised); border-bottom: 1px solid var(--line); }
  .picked .sheet-close { display: inline-flex; }
  .picked > .col { padding-bottom: 58vh; }
  .tl-row { scroll-margin-top: 14vh; }
}
@media (max-width: 760px) {
  .tl-row { grid-template-columns: minmax(0, 1fr) 58px 58px; padding: 0 4px; }
  .tl-row .tl-tokens, .tl-name > .said { display: none; }
  .weave { grid-template-columns: fit-content(92px) minmax(0, 1fr); gap: 0 10px; padding: 10px 14px 9px 12px; font-size: 13px; }
  .msg { grid-template-columns: minmax(0, 1fr); }
  .place { margin-left: 0; flex-basis: 100%; }
}
/* Every step on one page: those out of view aren't laid out, but the
   browser's find still sees them. */
.whole { border: 0; background: none; }
.step { content-visibility: auto; contain-intrinsic-size: auto 220px; padding: 14px 0 16px calc(var(--depth) * 18px);
  border-top: 1px solid var(--hairline); display: flex; flex-direction: column; gap: 10px; scroll-margin-top: var(--top); }
.step.bare { contain-intrinsic-size: auto 40px; padding-top: 8px; padding-bottom: 8px; }
.step:target { background: var(--selected); }
.step-head { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 10px; font-size: 13px; }
.step-head h3 { font-size: 15px; color: var(--ink); overflow-wrap: anywhere; } .step-head a { margin-left: auto; }
.switch { margin-bottom: 8px; }
.whole pre.code { max-height: none; }

/* ---- a conversation ---- */
.thread-id { font-size: 21px; }
.turns { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; }
.turn { padding: 14px 0 12px; border: 0; border-radius: 0; background: none; scroll-margin-top: calc(var(--top) + 8px); }
.turn + .turn, .turns:not(:empty) + .turns .turn { border-top: 1px solid var(--line); }
.turn[aria-current="true"] .turn-no { background: var(--indigo); color: var(--on-accent); }
.turn-head { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 14px; padding: 0 0 4px; font-size: 13px; }
.turn-no { min-width: 22px; padding: 1px 6px; border-radius: 4px; background: var(--surface); color: var(--soft); text-align: center; font-variant-numeric: tabular-nums; }
.turn-head > a { margin-left: auto; }
.turn-facts { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 4px 14px; color: var(--soft); }
.turn .msg { padding: 6px 0; }
.turn .said .text { font-weight: 600; }
.plain-list { margin: 0; padding-left: 18px; line-height: 1.7; font-size: 14px; }

/* ---- two runs ---- */
.cmp-facts { max-width: 1000px; } .cmp-facts td, .cmp-facts th { padding: 8px 14px 8px 0; overflow-wrap: anywhere; } .cmp-facts tbody th { font-size: 14px; }
.cmp-facts thead td { border-bottom: 1px solid var(--line); } .cmp-facts tr > * { border-bottom: 1px solid var(--hairline); }
.cmp-text { display: flex; flex-direction: column; gap: 10px; padding-top: 16px; border-top: 1px solid var(--line); }
.panel:has(> .cmp-facts) { border: 0; background: none; }
.cmp-facts tbody:empty { display: none; }
.cmp-same { display: flex; flex-direction: column; gap: 6px; } .cmp-same h2 { font-size: 14px; font-weight: 400; color: var(--soft); }
.cmp-steps { table-layout: fixed; min-width: 720px; } .cmp-steps td { vertical-align: top; overflow-wrap: anywhere; font-size: 13px; }
.cmp-steps th:first-child, .cmp-steps td:first-child { padding-left: 0; } .cmp-steps th:last-child { width: 190px; }
.cmp-step { display: flex; align-items: baseline; gap: 8px; } .cmp-step a { color: var(--ink); min-width: 0; } .cmp-step .faint { margin-left: auto; white-space: nowrap; }
.cmp-steps .differs td { background: var(--surface); }
#first-difference td { background: var(--selected); } #first-difference { scroll-margin-top: 30vh; }
.first-diff { font-weight: 600; }
.absent { background: repeating-linear-gradient(135deg, transparent 0 6px, var(--hairline) 6px 7px); }
.pair .text { max-height: 60vh; overflow: auto; }
.pair mark { background: var(--selected); color: var(--ink); box-shadow: inset 0 -2px 0 var(--indigo); border-radius: 2px; }
.pair > div:first-child mark { background: color-mix(in srgb, var(--madder) 12%, var(--bg)); box-shadow: inset 0 -2px 0 var(--madder); }
.pair + .hint { margin-top: 8px; font-size: 13px; color: var(--soft); }
.cmp-lead { margin-top: -10px; display: flex; flex-direction: column; gap: 4px; } .cmp-lead p { font-size: 15px; color: var(--soft); }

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
.ev-tally { display: inline-flex; gap: 1px; width: 84px; height: 9px; margin-right: 10px; border-radius: 0; overflow: hidden;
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
.ev-line { font-size: 20px; line-height: 1.4; }
.ev-line .ev-tally { width: 132px; height: 12px; border-radius: 0; }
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
.ev-text { font-size: 15px;
  line-height: 1.55; white-space: pre-wrap; overflow-wrap: anywhere; max-height: 420px; overflow-y: auto; }
.ev-text mark { background: var(--selected); color: var(--ink); box-shadow: inset 0 -2px 0 var(--indigo); border-radius: 2px; }
.ev-side:first-child .ev-text mark { background: color-mix(in srgb, var(--madder) 12%, var(--bg)); box-shadow: inset 0 -2px 0 var(--madder); }
.ev-hint { font-size: 14px; line-height: 1.5; padding-left: 12px; border-left: 2px solid var(--madder); max-width: 780px; }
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
.stack input[type="number"] { width: 100%; min-height: 38px; padding: 8px 10px; border: 1px solid var(--control);
  border-radius: 6px; background: var(--raised); color: var(--ink); font: inherit; font-size: 14px; }
.ev-judge { display: flex; flex-direction: column; gap: 6px; }
.ev-form:not(:has(input[value="judge"]:checked)) .ev-judge { display: none; }
.ev-can { display: flex; flex-direction: column; gap: 6px; font-size: 14px; line-height: 1.5; }
.ev-can[hidden], .ev-hint[hidden] { display: none; }
.ev-tools { margin: 0; padding-left: 20px; font-size: 14px; line-height: 1.6; overflow-wrap: anywhere; }
.ev-tools .worse { white-space: normal; }
.ev-estimate { font-size: 15px; line-height: 1.5; padding: 6px 0 4px; }
.ev-tick { display: flex; gap: 10px; align-items: baseline; font-size: 15px; line-height: 1.5; padding: 12px 14px;
  border: 1px solid var(--madder); border-radius: 6px; cursor: pointer; }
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
.try-small { font-size: 13px; line-height: 1.6; }
.stack .try-short { max-width: 340px; }
.try-can { display: flex; flex-direction: column; gap: 6px; font-size: 14px; line-height: 1.5; }
.try-can ul { margin: 0; }
.stack .hint strong { color: var(--ink); }
.stack label.choice { display: flex; gap: 8px; align-items: baseline; font-size: 14px; font-weight: 400; color: var(--body); padding: 6px 0; }
.stack label.choice input { flex: none; width: 16px; height: 16px; transform: translateY(2px); accent-color: var(--indigo); }
html:not(.js) .try-keys { display: none; }
.try-message { max-height: 260px; overflow: auto; }
.try-notes { margin: 4px 0; padding: 0 0 0 12px; border-left: 2px solid var(--weld); list-style: none; display: flex;
  flex-direction: column; gap: 6px; font-size: 14px; line-height: 1.5; }
.try-change { margin: 6px 0; }
.try-change > summary { font-size: 14px; font-weight: 600; padding: 6px 0; }
.try-change > .stack { padding: 8px 0 10px; }
.turns.try-turns:empty, .try-asks:empty, .row-gap[data-part="next"]:empty { display: none; }
.try-turns .turn-head form { margin-left: auto; }
.try-turns .btn.small { min-height: 30px; }
.try-turns .notice { display: flex; flex-direction: column; gap: 4px; }
.try-turns .hint { font-size: 13px; color: var(--soft); }
.try-turns .answer pre.code, .try-turns .answer .text { max-height: 220px; overflow: auto; }
.try-answers { margin: 0; padding-left: 18px; font-size: 13px; line-height: 1.7; color: var(--soft); overflow-wrap: anywhere; }
.try-asks { display: flex; flex-direction: column; gap: 14px; }
.try-ask { border: 1.5px solid var(--indigo); scroll-margin-top: calc(var(--top) + 12px); }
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
.try-answer input[type="text"] { min-height: 38px; width: min(300px, 100%); padding: 8px 10px; border: 1px solid var(--control);
  border-radius: 6px; background: var(--raised); color: var(--ink); font: inherit; font-size: 14px; }
.try-answer form:last-child { flex: 1 1 320px; }
.try-composer { display: flex; flex-direction: column; gap: 10px; }
.try-composer .hint { font-size: 13px; color: var(--faint); }
.stack textarea#try-say, .stack textarea#r-message { font-family: var(--sans); font-size: 15px; }
.try-loaded { max-width: 760px; }
.try-login { max-width: 460px; margin: 8vh auto; }
.try-login input[type="password"] { width: 100%; min-height: 40px; padding: 8px 10px; border: 1px solid var(--control);
  border-radius: 6px; background: var(--raised); color: var(--ink); font: inherit; }
@media (max-width: 720px) {
  .try-answer .btn { flex: 1 1 auto; justify-content: center; }
  .try-answer form, .try-answer input[type="text"] { width: 100%; }
}
"""

CSS = _fonts.CSS + _BASE + _RUNS + _EVALS + _TRY
