"""What every Studio page is built from: escaping, formatting, the
page around a body, and form fields."""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any
from urllib.parse import quote, urlencode

from . import _fonts

# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def e(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def href(path: str, **params: Any) -> str:
    clean = {k: v for k, v in params.items() if v not in (None, "", False)}
    return e(path + ("?" + urlencode(clean) if clean else ""))


def fmt_ts(ts: float | None) -> str:
    if ts is None:
        return ""
    moment = datetime.fromtimestamp(ts)
    now = datetime.now()
    if moment.date() == now.date():
        return moment.strftime("%H:%M:%S")
    if moment.year == now.year:
        return moment.strftime("%b %d %H:%M")
    return moment.strftime("%Y-%m-%d %H:%M")


def fmt_ms(ms: float | None) -> str:
    if ms is None:
        return ""
    if ms < 10:
        return f"{ms:.1f} ms"
    if ms < 1000:
        return f"{ms:.0f} ms"
    seconds = ms / 1000
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes} m {rest} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} m" if hours < 48 else f"{hours // 24} days"


def fmt_elapsed(seconds: float) -> str:
    """Time that is still passing: whole seconds, ``12 s``."""
    return f"{int(seconds)} s" if 0 <= seconds < 60 else fmt_ms(max(seconds, 0.0) * 1000)


def fmt_day(ts: float) -> str:
    """A local date, with the year when it isn't this one."""
    moment = datetime.fromtimestamp(ts)
    return f"{moment:%b} {moment.day}" + ("" if moment.year == datetime.now().year else f", {moment.year}")


def plural(count: int, noun: str) -> str:
    """``1 run``, ``2 runs``."""
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


def fmt_cost(cost: float | None) -> str:
    if not cost:
        return "$0"
    if cost >= 1:
        return f"${cost:,.2f}"
    if cost >= 0.01:
        return f"${cost:.3f}"
    return f"${cost:.4f}" if cost >= 0.0001 else f"${cost:.6f}"


def fmt_int(n: Any) -> str:
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return ""


def fmt_count(n: int) -> str:
    """A large count in few characters: ``8,240``, ``98k``, ``1.2M``."""
    if n < 10_000:
        return f"{n:,}"
    return f"{n / 1000:.0f}k" if n < 999_500 else f"{n / 1_000_000:.1f}M"


def fmt_score(score: Mapping[str, Any]) -> str:
    if score.get("value") is not None:
        return str(score["value"])
    value = score.get("score")
    if value is None:
        return ""
    return f"{value:.2f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)


def status_html(status: str | None) -> str:
    """A run's or step's status: a word, so it never rests on colour.
    ``stopped`` is a run whose process went quiet before it ended."""
    status = status or "ok"
    if status == "ok":
        return '<span class="status"><span class="dot" aria-hidden="true"></span>ok</span>'
    return f'<span class="status {e(status)}">{e(status)}</span>'


def pretty(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def current(flag: bool, value: str = "true") -> str:
    """An ``aria-current`` attribute when ``flag`` is set."""
    return f' aria-current="{value}"' if flag else ""


def version_tag(version: Any) -> str:
    return f' <span class="ver">v{e(version)}</span>' if version else ""


def trace_link(trace_id: str | None, text: str = "trace") -> str:
    return f'<a href="{href("/traces/" + quote(trace_id))}">{e(text)}</a>' if trace_id else ""


def first_line(text: Any, limit: int = 120) -> str:
    raw = "" if text is None else str(text)
    line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
    return line if len(line) <= limit else line[: limit - 1].rstrip() + "…"


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

_MARK = (
    '<svg width="22" height="22" viewBox="0 0 28 28" fill="none" aria-hidden="true">'
    '<line x1="9" y1="3" x2="9" y2="25" stroke="var(--line-strong)" stroke-width="1.5"/>'
    '<line x1="19" y1="3" x2="19" y2="25" stroke="var(--line-strong)" stroke-width="1.5"/>'
    '<line x1="3" y1="14" x2="25" y2="14" stroke="var(--madder)" stroke-width="1.5"/>'
    '<rect x="6.6" y="11.6" width="4.8" height="4.8" fill="var(--bg)" stroke="var(--indigo)" stroke-width="1.5"/>'
    '<rect x="16.6" y="11.6" width="4.8" height="4.8" fill="var(--indigo)"/></svg>'
)


def layout(
    *,
    title: str,
    active: str,
    body: str,
    project: str | None,
    projects: Sequence[str],
    db_path: str,
    version: str,
    live: int | None = None,
    reload: bool = True,
    can_try: bool = False,
) -> str:
    """The page around ``body``. ``can_try``: Studio has agents to talk
    to. ``live``: what it shows is still changing. The page's script fetches it again every that many
    seconds; without scripts the browser reloads it, unless ``reload``
    is off (someone may be typing)."""
    def item(path: str, label: str, key: str) -> str:
        current = ' aria-current="page"' if key == active else ""
        return f'<a class="item" href="{href(path, project=project)}"{current}>{e(label)}</a>'

    # Picking a project stays on the section you're reading.
    section = "/" + active if active in ("traces", "agents", "experiments", "datasets") else "/traces"
    project_links = "".join(
        f'<a class="item" href="{href(section, project=p)}"'
        f'{current(p == project, "page")}>{e(p)}</a>'
        for p in projects
    )
    all_link = (
        f'<a class="item" href="{section}"{current(not project, "page")}>'
        "All projects</a>"
        if len(projects) > 1
        else ""
    )
    projects_html = f'<div class="menu-group"><h2>Projects</h2>{all_link}{project_links}</div>' if projects else ""
    chosen = project or ("All projects" if len(projects) > 1 else projects[0] if projects else "About this file")
    trying = f'<a class="btn small try-link" href="/try"{current(active == "try", "page")}>Try an agent</a>' if can_try else ""
    refresh = f'<noscript><meta http-equiv="refresh" content="{max(int(live), 5)}"></noscript>' if live and reload else ""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)} · Loomflow Studio</title>{refresh}
<link rel="stylesheet" href="/static/studio.css">
<link rel="preload" href="/static/fonts/{_fonts.FIRST}" as="font" type="font/woff2" crossorigin>
<script src="/static/studio.js" defer></script>
</head>
<body>
<a class="skip" href="#main">Skip to the page</a>
<header class="bar-top">
<a class="brand" href="{href("/traces", project=project)}">{_MARK}<span>Loomflow Studio</span></a>
<nav class="sections" aria-label="Studio">
{item("/traces", "Traces", "traces")}
{item("/agents", "Agents", "agents")}
{item("/experiments", "Experiments", "experiments")}
{item("/datasets", "Datasets", "datasets")}
</nav>
{trying}
<details class="menu"><summary><span class="sr">Project: </span>{e(chosen)}</summary>
<div class="menu-box">{projects_html}
<div class="menu-group about"><h2>Reading</h2><span class="mono">{e(db_path)}</span><span class="faint">loomflow {e(version)}</span></div></div>
</details>
</header>
<main id="main" tabindex="-1"{f' data-live="{int(live)}"' if live else ""}>
{body}
</main>
</body>
</html>"""


def empty_db(db_path: str, *, exists: bool = False) -> str:
    """The page when there is nothing to show: no file at ``db_path``, or
    one with no runs in it."""
    what = (f'<p><span class="mono path">{e(db_path)}</span> has no runs in it yet.</p>' if exists else
            f'<p>There is no file at <span class="mono path">{e(db_path)}</span>.</p>'
            '<p>If you expected runs here, check the path: start <span class="mono">loom studio</span> from the '
            'folder your app runs in, or pass <span class="mono">--db</span> with the full path of its file.</p>')
    return f"""<div class="head"><h1>No runs recorded yet</h1></div>
<div class="panel empty">
  {what}
  <p>To record runs, turn recording on in the app you want to watch, then run it:</p>
  <pre class="code">export LOOMFLOW_STUDIO=1          # or, in code:
import loomflow.studio
loomflow.studio.enable()</pre>
  <p class="soft">Runs show up here as they happen. Reload this page to look again.</p>
</div>"""


def bad_db(db_path: str, reason: str) -> str:
    """The page when the file can't be read as a Studio file."""
    return f"""<div class="head"><h1>Studio can't read this file</h1></div>
<div class="panel empty">
  <p><span class="mono path">{e(db_path)}</span> isn't a file Studio recorded, or it is damaged
  ({e(reason)}).</p>
  <p>Pass <span class="mono">--db</span> with the path of the file your app records to
  (<span class="mono">.loomflow/studio.db</span> in its folder, unless you chose another).</p>
</div>"""


def not_found(what: str) -> str:
    return f'<div class="head"><h1>{e(what)} not found</h1></div><p><a href="/traces">Back to traces</a></p>'


def form_error(message: str, back: str) -> str:
    """A whole page for a form that couldn't be saved."""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Not saved · Loomflow Studio</title><link rel="stylesheet" href="/static/studio.css"></head>
<body><main><div class="head"><h1>Not saved</h1></div>
<div class="notice">{e(message)}</div><p><a href="{e(back)}">Go back</a></p></main></body></html>"""


def _token_field(token: str) -> str:
    return f'<input type="hidden" name="token" value="{e(token)}">'


def _options(list_id: str, values: Sequence[str]) -> str:
    return f'<datalist id="{e(list_id)}">' + "".join(f'<option value="{e(v)}">' for v in values) + "</datalist>"


def _num(value: Any) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)


def _block(title: str, text: str) -> str:
    heading = f"<h3>{e(title)}</h3>" if title else ""
    return f'<div class="part">{heading}<pre class="code">{e(text)}</pre></div>'
