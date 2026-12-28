"""The pages that run an agent: the chat, "Run again" and "Change and
run again". What an agent or a person wrote is escaped here."""

from __future__ import annotations

import json
import time
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

from ._html import (
    _token_field,
    e,
    first_line,
    fmt_cost,
    fmt_elapsed,
    fmt_int,
    fmt_ms,
    href,
    plural,
    status_html,
)
from ._live import Approval, Conversation, Step, Turn
from ._outcomes import word_diff
from ._pages_compare import _marked
from ._show import View, call_text, value_html

_STATUS = {"ok": "ok", "stopped": "stopped", "failed": "error", "cut": "interrupted"}


def names_html(names: Sequence[str]) -> str:
    return ", ".join(f'<span class="mono">{e(n)}</span>' for n in names)


# ---------------------------------------------------------------------------
# Before a run
# ---------------------------------------------------------------------------


def tools_html(name: str, found: Any, *, own_handler: bool) -> str:
    """What the agent's tools do in a run from the page (``found`` is
    the :class:`~loomflow.studio._evals.Abilities`)."""
    if not found.tools and not found.problems:
        return f"<p>{e(name)} has no tools, so a run only calls its model.</p>"
    several = len(found.agents) > 1
    asks: list[str] = []
    free: list[str] = []
    refused: list[str] = []
    unknown: list[str] = []
    for tool in found.tools:
        kind = (asks if tool.destructive and tool.check != "refused" or tool.asked else
                refused if tool.check == "refused" else unknown if tool.check == "policy" else free)
        if tool.name not in kind:
            kind.append(tool.name)
    lines = [f'<p>{e(name)} has {plural(len(found.tools), "tool")}{" with the agents under it" if several else ""}. '
             "They run for real: Studio doesn't imitate them.</p>"]
    items = []
    if asks:
        items.append(f"Waits for your OK each time: {names_html(asks)}")
    if free:
        items.append(f"Runs without asking, unless you choose to be asked before every tool: {names_html(free)}")
    if unknown:
        items.append(f"The agent's own permissions decide: {names_html(unknown)}")
    if refused:
        items.append(f"Always refused by the agent's permissions: {names_html(refused)}")
    for agent in found.problems:
        items.append(f'<span class="worse">Some tools of {e(agent.agent)} may be missing here:</span> {e(agent.problem)}')
    if own_handler:
        items.append("The agent has an approval handler of its own. It is asked first, wherever it asks "
                     "(your terminal, for example)")
    return "".join(lines) + f'<ul class="ev-tools">{"".join(f"<li>{i}.</li>" for i in items)}</ul>'


def _settings(values: Mapping[str, Any]) -> str:
    checked = " checked" if values.get("ask_all") else ""
    return f"""<label class="choice"><input type="checkbox" name="ask_all" value="1"{checked}>
<span>Ask me before every tool call, not only the ones marked destructive</span></label>
<label for="t-limit">Stop after spending, in US dollars</label>
<input id="t-limit" class="try-short" type="text" inputmode="decimal" name="limit" value="{e(values.get("limit"))}" aria-describedby="t-limit-hint">
<p class="hint" id="t-limit-hint">For each message, the agents under it included. The model call that passes it still finishes.
A model Studio knows no price for counts as $0.</p>"""


def _problem(error: str | None) -> str:
    return f'<div class="notice" role="alert">{e(error)}</div>' if error else ""


def start_page(
    target: Mapping[str, Any], *, others: Sequence[Mapping[str, Any]], values: Mapping[str, Any], token: str,
    error: str | None = None,
) -> str:
    """The first message to an agent, and how the run goes."""
    pick = ""
    if others:
        links = "".join(f'<a class="chip" href="{href("/try", agent=o["key"])}">{e(o["name"])}</a>' for o in others)
        pick = f'<div class="row-gap"><span class="soft try-small">Or try</span>{links}</div>'
    return f"""<div class="crumbs"><a href="/agents">Agents</a><span aria-hidden="true">/</span><span>Try it</span></div>
<div class="head"><h1>Try {e(target["name"])}</h1>{pick}</div>
{_problem(error)}
<form class="with-aside" id="try-form" method="post" action="/try"><div class="main stack">{_token_field(token)}
<input type="hidden" name="agent" value="{e(target["key"])}">
<label for="try-say">Your message</label>
<textarea id="try-say" name="message" rows="4" required autofocus>
{e(values.get("message"))}</textarea>
<div class="row-gap"><button class="btn primary" type="submit">Send</button><span class="hint try-keys">Enter sends, Shift+Enter starts a new line.</span></div>
</div>
<aside class="stack" aria-label="How it runs"><h2>How it runs</h2>
<div class="try-can">{target["tools"]}</div>
<label for="t-user">User ID</label>
<input id="t-user" class="try-short" type="text" name="user" value="{e(values.get("user"))}" maxlength="200" autocomplete="off"
 placeholder="a throwaway user" aria-describedby="t-user-hint">
<p class="hint" id="t-user-hint">Leave it empty to talk as a throwaway user, erased from the agent's memory afterwards.
With a real user's ID the agent reads what it remembers of them, and <strong>this conversation is really written to
their memory</strong>. Studio never erases it.</p>
{_settings(values)}</aside>
</form>"""


def rerun_page(
    trace: Mapping[str, Any], target: Mapping[str, Any], *, values: Mapping[str, Any], notes: Sequence[str],
    editable: bool, change: bool, named: bool, sections: bool, token: str, error: str | None = None,
) -> str:
    """Asks how to run a recorded run again. ``editable``: the recorded
    message isn't the whole one, so it can be put right."""
    url = "/traces/" + quote(trace["trace_id"])
    if editable:
        message = (f'<label for="r-message">The message</label><textarea id="r-message" name="message" rows="8" required>\n'
                   f'{e(values.get("message"))}</textarea>')
    else:
        message = (f'<h3>The message</h3><div class="text try-message" tabindex="0">{e(values.get("message"))}</div>')
    noted = f'<ul class="try-notes">{"".join(f"<li>{e(n)}</li>" for n in notes)}</ul>' if notes else ""
    if named:
        added = ('<p class="hint">Loomflow adds sections of its own after these (skills, workspace, plan). They stay.</p>'
                 if sections else "")
        changing = f"""<label for="r-instructions">Instructions</label>
<textarea id="r-instructions" name="instructions" rows="12" spellcheck="false">
{e(values.get("instructions"))}</textarea>{added}
<label for="r-model">Model</label>
<input id="r-model" class="try-short" type="text" name="model" value="{e(values.get("model"))}" autocomplete="off" spellcheck="false">
<p class="hint">Only this run uses what you change here. The agent Studio loaded, and your code, stay as they are.</p>"""
    else:
        changing = """<p>Studio needs the agent to have a name to change it: without one, a new first line of the instructions
makes it a different agent, and there is nothing to compare. Give it one with <span class="mono">Agent(name="...")</span>,
then start Studio again.</p>"""
    return f"""<div class="crumbs"><a href="/traces">Traces</a><span aria-hidden="true">/</span>
<a class="mono" href="{e(url)}">{e(trace["trace_id"][:12])}</a><span aria-hidden="true">/</span><span>Run again</span></div>
<div class="head"><h1>Run it again with {e(target["name"])}</h1></div>
{_problem(error)}
<form class="with-aside" method="post" action="{e(url)}/rerun"><div class="main stack">{_token_field(token)}
{message}
{noted}
<details class="try-change"{" open" if change else ""}><summary>Change the instructions or the model first</summary>
<div class="stack">{changing}</div></details></div>
<aside class="stack" aria-label="How it runs"><h2>How it runs</h2><div class="try-can">{target["tools"]}</div>
{_settings(values)}</aside>
<div class="row-gap then"><button class="btn primary" type="submit">Run it again</button><a class="btn" href="{e(url)}">Back to the run</a></div>
</form>"""


def cannot_run_page(title: str, why: str) -> str:
    """``why`` is HTML."""
    return f'<div class="head"><h1>{e(title)}</h1></div><div class="panel empty"><p>{why}</p></div>'


def loaded_html(targets: Sequence[Mapping[str, Any]]) -> str:
    """The agents Studio can run that have no recorded run yet."""
    if not targets:
        return ""
    rows = "".join(f'<li><strong>{e(t["name"])}</strong> <a href="{href("/try", agent=t["key"])}">Try it</a></li>'
                   for t in targets)
    return (f'<section class="panel pad try-loaded" aria-label="Loaded agents"><h2>Loaded, and not run yet</h2>'
            f'<ul class="plain-list">{rows}</ul></section>')


# ---------------------------------------------------------------------------
# The conversation
# ---------------------------------------------------------------------------


def conversation_page(
    c: Conversation, *, token: str, tools: str, said: str = "", error: str | None = None, versions: Mapping[str, str] | None = None,
) -> str:
    """The page of a conversation. Its ``data-part`` elements are
    swapped in while a run goes; the text box is outside them all."""
    last = c.last
    now = last if last is not None and last.running else None
    done = [t for t in c.turns if t is not now]
    asking = now.waiting if now is not None and not now.stopping else []
    who = ('a throwaway user' if c.throwaway else f'<strong>{e(c.user_id)}</strong>, whose memory is really written')
    spent = sum(t.cost_usd for t in c.turns)
    facts = [
        ("Talking as", who),
        ("Asks you before", "every tool" if c.ask_all else "destructive tools"),
        ("Limit for a message", e(fmt_cost(c.limit)) if c.limit else "none"),
    ]
    base = f"/try/{c.id}"
    title = f"Run again: {first_line(c.turns[0].message, 90)}" if c.rerun_of and c.turns else f"Try {c.target.name}"
    rerun = _rerun_part(c, token=token, versions=versions) if c.rerun_of else ""
    crumbs = (f'<a href="{href("/traces/" + quote(c.rerun_of))}">The recorded run</a>' if c.rerun_of else
              f'<a href="{href("/agents/" + quote(c.target.key))}">Agents</a>')
    fresh = "" if c.rerun_of else (
        f'<form method="post" action="{base}/end">{_token_field(token)}'
        f'<button class="btn small" type="submit">New conversation</button></form>')
    # Without the script the page reloads while a run goes, which would
    # empty the text box: it comes back when the run is over.
    hide = '<noscript><style>.try-composer{display:none}</style></noscript>' if now is not None else ""
    if asking:
        hide += ('<noscript><p class="soft">This page doesn\'t reload while it waits for you. '
                 f'<a href="{base}">Look again</a></p></noscript>')
    composer = "" if c.rerun_of else f"""{hide}<div class="try-composer">{_problem(error)}
<form class="stack" id="try-form" method="post" action="{base}/messages">{_token_field(token)}
<label for="try-say">Your message</label>
<textarea id="try-say" name="message" rows="3" required{" autofocus" if now is None else ""}>
{e(said)}</textarea></form>
<div class="row-gap" data-part="send"><input type="hidden" name="turn" value="{len(c.turns)}" form="try-form">
<button class="btn primary" type="submit" form="try-form"{" disabled" if now is not None else ""}>Send</button>
<span class="hint try-keys">{"You can write the next message while it works." if now is not None else "Enter sends, Shift+Enter starts a new line."}</span></div>
</div>"""
    return f"""<div class="crumbs">{crumbs}<span aria-hidden="true">/</span><span>{"Run again" if c.rerun_of else "Try it"}</span></div>
<div class="head"><h1>{e(title)}</h1><div class="row-gap">{fresh}</div></div>
<div class="with-aside"><aside aria-label="How it runs"><dl class="facts">{"".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in facts)}
<div data-part="spent"><dt>Spent</dt><dd>{e(fmt_cost(spent))}</dd></div></dl>
<details class="fold-text try-toolbox wide-open"><summary>What its tools do here</summary><h3>What its tools do here</h3>
<div class="try-can">{tools}</div></details></aside>
<div class="main"><ol class="turns try-turns" data-part="turns">{"".join(_turn(t) for t in done)}</ol>
<ol class="turns try-turns" data-part="now" start="{len(done) + 1}">{_turn(now, stop=_stop(base, now, token)) if now is not None else ""}</ol>
<div class="try-asks" data-part="asks" aria-live="assertive">{"".join(_ask(base, a, token) for a in asking)}</div>
{rerun}{composer}</div></div>"""


def _stop(base: str, turn: Turn, token: str) -> str:
    if turn.stopping:
        return '<span class="soft">Stopping…</span>'
    return (f'<form method="post" action="{base}/stop">{_token_field(token)}<input type="hidden" name="turn" value="{turn.number}">'
            f'<button class="btn small" type="submit">Stop</button></form>')


def _turn(t: Turn, *, stop: str = "") -> str:
    working = t.running
    took = (t.ended_at or time.time()) - t.started_at
    if working:
        state = '<span class="status running">waiting for you</span>' if t.waiting else status_html("running")
        facts = [state, f"{e(fmt_elapsed(took))} so far"]
        reply = (f'<div class="text">{e(t.partial)}</div>' if t.partial else
                 f'<p class="faint">{"Waiting for your answer below." if t.waiting else "Working on it."}</p>')
    else:
        facts = [status_html(_STATUS[t.status]) if t.status != "running" else "", e(fmt_ms(took * 1000))]
        reply = value_html(t.output, View(), markdown=True) if t.output else ""
        if not reply and t.status == "ok":
            reply = '<p class="faint">The reply is empty.</p>'
    if t.cost_usd:
        facts.append(e(fmt_cost(t.cost_usd)))
    if t.problem:
        reply += f'<div class="notice"><p>{e(t.problem)}</p>{f"<p class=soft>{e(t.hint)}</p>" if t.hint else ""}</div>'
    if t.metadata.missing and not working:
        reply += (f'<p class="hint">The agent\'s code looked for metadata this run doesn\'t have: '
                  f"{names_html(list(t.metadata.missing))}. Your app passes it with run(metadata=...); Studio can't, so a tool "
                  "that needs it may have failed or behaved differently.</p>")
    link = ""
    if t.trace_id and (not working or took > 3):  # the first steps are on disk by then
        link = f'<a href="{href("/traces/" + quote(t.trace_id))}">Open run<span class="sr"> {t.number}</span></a>'
    return f"""<li class="turn panel" id="t-{t.number}">
<div class="turn-head"><strong class="turn-no">{t.number}</strong><span class="turn-facts">{"".join(f"<span>{f}</span>" for f in facts if f)}</span>{link}{stop}</div>
<div class="msg said"><span class="role">You</span><div class="body"><div class="text">{e(t.message)}</div></div></div>
{_steps(t, open_=working)}
<div class="msg"><span class="role">Reply</span><div class="body">{reply}</div></div></li>"""


def _steps(t: Turn, *, open_: bool) -> str:
    steps = t.steps
    # A refused call says so itself.
    settled = [a for a in t.approvals if a.state not in ("waiting", "refused")]
    if not steps and not settled:
        return ""
    several = len({s.agent for s in steps}) > 1
    held = [(a.request.call.tool, dict(a.request.call.args)) for a in t.waiting]
    lines = "".join(_step(s, several, held=s.status == "running" and (s.name, s.args) in held) for s in steps[-200:])
    answers = "".join(f"<li>{_settled(a)}</li>" for a in settled)
    body = f'{lines}{f"""<ul class="try-answers">{answers}</ul>""" if answers else ""}'
    if not open_:
        counts = Counter(s.name for s in steps)
        names = ", ".join(f"{n} ×{c}" if c > 1 else n for n, c in counts.items()) or "none ran"
        bad = sum(1 for s in steps if s.status in ("failed", "denied"))
        trouble = f' <span class="bad">{fmt_int(bad)} didn\'t work</span>' if bad else ""
        body = (f'<details class="fold-text" id="tools-{t.number}"><summary><span class="mono">{e(names)}</span>{trouble}</summary>'
                f"{body}</details>")
    return f'<div class="msg"><span class="role">Tools</span><div class="body">{body}</div></div>'


def _step(s: Step, several: bool, *, held: bool) -> str:
    word = "waiting for your answer" if held else {"running": "running", "ok": "answered", "failed": "failed", "denied": "refused", "cut": "cut off"}[s.status]
    took = (f" in {fmt_ms(max(s.duration_ms - s.waited_ms, 0.0))}" if s.duration_ms is not None and s.status in ("ok", "failed")
            else "")
    if took and s.waited_ms >= 100:
        took += f", after waiting {fmt_ms(s.waited_ms)} for an answer"
    by = f"{e(s.agent)}: " if several and s.agent else ""
    result = value_html(s.result, View(left=2_000)) if s.result not in (None, "") else ""
    return (f'<div class="call"><div class="call-line"><span class="soft">{by}</span><span class="mono">{e(visible(s.name if held else call_text(s.name, s.args)))}</span></div>'
            f'<div class="answer"><span class="{"bad" if s.status in ("failed", "denied") else "faint"}">{word}{e(took)}</span>'
            f"{result}</div></div>")


def _settled(a: Approval) -> str:
    call = f'<span class="mono">{e(visible(call_text(a.request.call.tool, a.request.call.args)))}</span>'
    if a.state == "approved":
        return f"You approved {call}"
    if a.state == "expired":
        return f"Nobody answered about {call}, so it was refused"
    return f"Stopped before you answered about {call}. It didn't run"


# ---------------------------------------------------------------------------
# Asking about a tool
# ---------------------------------------------------------------------------


def visible(text: str) -> str:
    """``text`` with the characters that don't show, or that change how
    their neighbours show, written out: what you approve is what runs."""
    return "".join(
        c if c in "\n\t" or unicodedata.category(c) not in ("Cc", "Cf", "Zl", "Zp", "Co", "Cs")
        else f"\\u{ord(c):04x}" if ord(c) < 0x10000 else f"\\U{ord(c):08x}"
        for c in text
    )


def _args(args: Mapping[str, Any]) -> str:
    """Every argument, whole."""
    if not args:
        return "<p>It has no arguments.</p>"
    rows = []
    for name, value in args.items():  # a short value beside its name, a long one under it
        text = value if isinstance(value, str) else json.dumps(value, indent=2, ensure_ascii=False, default=str)
        lines = text.count("\n") + 1
        size = f' <span class="faint">{fmt_int(len(text))} characters, {plural(lines, "line")}: scroll to see all of it</span>' if (
            len(text) > 1_200 or lines > 14) else ""
        shown = e(visible(text)) if text else '<span class="faint">(empty text)</span>'
        short = len(text) <= 90 and lines == 1
        rows.append(f'<div{" class=short" if short else ""}><dt><span class="mono">{e(visible(str(name)))}</span>{size}</dt>'
                    f'<dd>{f"<span class=mono>{shown}</span>" if short else f"""<pre class="code" tabindex="0">{shown}</pre>"""}</dd></div>')
    return f'<dl class="try-args">{"".join(rows)}</dl>'


def _ask(base: str, a: Approval, token: str) -> str:
    call, why = a.request.call, a.request.why
    asker = f"<strong>{e(a.agent)}</strong> wants" if a.agent else "The agent wants"
    reason = {
        "destructive": "The tool is marked destructive.",
        "policy": "The agent's permissions say to ask" + (f": {e(a.request.policy_reason)}" if a.request.policy_reason else "."),
        "every": "You asked to approve every tool call.",
    }[why]
    if call.destructive and why != "destructive":
        reason += " The tool is marked destructive."
    action = f"{base}/approvals/{a.id}"
    rest = ('<button class="btn" type="submit" name="decision" value="approve_rest">Approve, and ask only about '
            "destructive tools</button>") if why == "every" and not call.destructive else ""
    return f"""<section class="panel pad try-ask" aria-labelledby="ask-{a.id}">
<h2 id="ask-{a.id}">{asker} to run <span class="mono">{e(visible(call.tool))}</span></h2>
<p class="soft try-small">{reason} It waits until you answer.</p>
{_args(call.args)}
<div class="try-answer"><form class="row-gap" method="post" action="{action}">{_token_field(token)}
<button class="btn primary" type="submit" name="decision" value="approve">Approve</button>{rest}</form>
<form class="row-gap" method="post" action="{action}">{_token_field(token)}<input type="hidden" name="decision" value="refuse">
<label class="sr" for="why-{a.id}">Why not (the agent reads it)</label>
<input id="why-{a.id}" type="text" name="reason" maxlength="500" placeholder="Why not? The agent reads it" autocomplete="off">
<button class="btn" type="submit">Refuse</button></form></div></section>"""


# ---------------------------------------------------------------------------
# After "Run again"
# ---------------------------------------------------------------------------


def _rerun_part(c: Conversation, *, token: str, versions: Mapping[str, str] | None) -> str:
    """What to do with a finished second run, and what was changed."""
    turn = c.last
    ready = turn is not None and not turn.running and turn.trace_id
    buttons = ""
    if ready and turn is not None:
        original = "/traces/" + quote(str(c.rerun_of))
        buttons = (f'<a class="btn primary" href="{href("/compare", a=c.rerun_of, b=turn.trace_id)}">Compare the two runs</a>'
                   f'<a class="btn" href="{href(original + "/rerun", change=1, like=c.id)}">Change and run again</a>')
        if c.changed:
            buttons += (f'<form method="post" action="/try/{c.id}/evaluate">{_token_field(token)}'
                        f'<button class="btn" type="submit">Run this version on a dataset</button></form>')
    part = f'<div class="row-gap" data-part="next">{buttons}</div>'
    if not c.changed or versions is None:
        return part
    lines = []
    if "model" in c.changed:
        lines.append(f'<p>Model: <span class="mono">{e(versions["old_model"])}</span> to '
                     f'<span class="mono">{e(versions["new_model"])}</span></p>')
    if "instructions" in c.changed:
        old, new = versions["old"], versions["new"]
        diff = word_diff(old, new)
        note = {"all": "They have few words in common, so none are marked.",
                "long": "They are too long to mark what differs."}.get(diff.note, "Marked words are not in the other one.")
        lines.append(f"""<div class="pair"><div><h3>Instructions it was loaded with</h3><div class="text" tabindex="0">{_marked(diff.a) if old else "(none)"}</div></div>
<div><h3>Your version</h3><div class="text" tabindex="0">{_marked(diff.b) if new else "(none)"}</div></div></div><p class="hint">{note}</p>
<details class="fold-text"><summary>Copy your version</summary><div class="stack"><p class="hint">Nothing was saved to your code. To keep
this version, put it in <span class="mono">Agent(...)</span> yourself.</p>
<textarea id="try-copy" rows="10" readonly aria-label="Your version of the instructions">
{e(new)}</textarea><div><button class="btn small" type="button" data-copy="try-copy" hidden>Copy</button></div></div></details>""")
    return f'{part}<section class="panel pad" aria-label="What you changed"><h2>What you changed</h2>{"".join(lines)}</section>'
