"""Showing what a step recorded: text, Markdown, JSON, messages with
their tool calls, and what happened inside a model call. Everything
recorded is escaped here or by :mod:`loomflow.studio._markdown`."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._html import e, first_line, fmt_int, plural, pretty
from ._markdown import has_markdown, render

LONG = 1_500
"""Characters above which a message starts folded."""
LONG_SYSTEM = 300
"""The same for a system prompt, which every call repeats."""


@dataclass
class View:
    """How to show recorded text, and what that turned out to be."""

    plain: bool = False
    """Show Markdown as the text it is."""
    whole: bool = False
    """The whole-run page: nothing folded, so the browser's find sees it."""
    left: int | None = None
    """Characters this page may still spend on recorded text."""
    formatted: bool = False
    """Set once something had a formatted and a plain version."""
    shortened: bool = False
    """Set once ``left`` ran out and a text was cut."""

    def fit(self, text: str) -> str:
        if self.left is None:
            return text
        allowed = max(self.left, 400)
        self.left -= len(text)
        if len(text) <= allowed:
            return text
        self.shortened = True
        return f"{text[:allowed]}… [{fmt_int(len(text) - allowed)} more characters: open the step to read them]"


def as_json(value: Any) -> str | None:
    """``value`` laid out as JSON when it is a mapping or a list, or text
    that holds one; else ``None``."""
    if isinstance(value, Mapping | list | tuple):
        return pretty(value)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not (text[:1] == "{" and text[-1:] == "}") and not (text[:1] == "[" and text[-1:] == "]"):
        return None
    try:
        return pretty(json.loads(text))
    except (ValueError, RecursionError):
        return None


def size(text: str) -> str:
    lines = text.count("\n") + 1
    return f"{fmt_int(len(text))} characters" + (f", {fmt_int(lines)} lines" if lines > 3 else "")


def value_html(value: Any, view: View, *, markdown: bool = False) -> str:
    """One recorded value: JSON laid out, a reply's Markdown rendered
    (unless the page is in plain text), anything else as its text."""
    laid_out = as_json(value)
    if laid_out is not None:
        if isinstance(value, str):
            view.formatted = view.formatted or laid_out != value
            laid_out = value if view.plain else laid_out
        return f'<pre class="code" tabindex="0">{e(view.fit(laid_out))}</pre>'
    text = view.fit(value if isinstance(value, str) else pretty(value))
    if markdown and has_markdown(text):
        view.formatted = True
        if not view.plain:
            return f'<div class="md">{render(text)}</div>'
    return f'<div class="text">{e(text)}</div>'


def section(title: str, value: Any, view: View, *, markdown: bool = False, folded: bool = False,
            code: bool = False) -> str:
    """A titled value; ``folded`` starts closed, with its size."""
    body = (f'<pre class="code" tabindex="0">{e(view.fit(str(value)))}</pre>' if code
            else value_html(value, view, markdown=markdown))
    if folded and not view.whole:
        text = value if isinstance(value, str) else pretty(value)
        return (f'<details class="fold-text"><summary><strong>{e(title)}</strong> <span class="faint">'
                f"{size(text)}</span></summary>{body}</details>")
    return f'<div class="part"><h3>{e(title)}</h3>{body}</div>'


def call_text(tool: Any, args: Any, limit: int = 160) -> str:
    """``lookup(order_id="4471")``, shortened."""
    if isinstance(args, Mapping):
        inside = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False, default=str)}" for k, v in args.items())
    else:
        inside = "" if args is None else json.dumps(args, ensure_ascii=False, default=str)
    return first_line(f"{tool}({inside})", limit)


def _call_html(call: Mapping[str, Any], result: str, view: View) -> str:
    args = call.get("args")
    line = call_text(call.get("tool"), args)
    full = value_html(args, view) if line.endswith("…") and args else ""
    return f'<div class="call"><div class="call-line mono">{e(line)}</div>{full}{result}</div>'


def _folded_or_not(value: Any, view: View, limit: int, *, label: str = "", markdown: bool = False) -> str:
    text = value if isinstance(value, str) else pretty(value)
    body = value_html(value, view, markdown=markdown)
    if view.whole or len(text) <= limit:
        return body
    intro = e(label) if label else e(first_line(text, 90))
    return (f'<details class="fold-text"><summary>{intro} <span class="faint">{size(text)}</span></summary>'
            f"{body}</details>")


def _message_html(message: Mapping[str, Any], results: Sequence[Mapping[str, Any]], view: View) -> str:
    role = str(message.get("role") or "")
    calls = message.get("tool_calls") or []
    content = message.get("content")
    parts: list[str] = []
    if content:
        parts.append(_folded_or_not(content, view, LONG_SYSTEM if role == "system" else LONG,
                                    markdown=role == "assistant"))
    elif not calls:
        parts.append(f'<span class="faint">{"(not recorded)" if content is None else "(empty)"}</span>')
    if message.get("images"):
        count = message["images"]
        parts.append(f'<span class="faint">{e(count)} image{"" if count == 1 else "s"} (not kept)</span>')
    for i, call in enumerate(calls):
        result = ""
        if i < len(results):
            answer = results[i].get("content")
            result = ('<div class="answer"><span class="faint">answered</span>'
                      + (_folded_or_not(answer, view, 600) if answer else '<span class="faint">(nothing)</span>')
                      + "</div>")
        parts.append(_call_html(call, result, view))
    return f'<div class="msg"><span class="role">{e(role)}</span><div class="body">{"".join(parts)}</div></div>'


def _pair(messages: Sequence[Mapping[str, Any]]) -> list[tuple[Mapping[str, Any], list[Mapping[str, Any]]]]:
    """Each message with the tool results that answer its calls (by call
    id when both have one, else in order), taken out of the list."""
    out: list[tuple[Mapping[str, Any], list[Mapping[str, Any]]]] = []
    i = 0
    while i < len(messages):
        message = messages[i]
        i += 1
        calls = message.get("tool_calls") or []
        answers: list[Mapping[str, Any]] = []
        while len(answers) < len(calls) and i < len(messages) and messages[i].get("role") == "tool":
            answers.append(messages[i])
            i += 1
        ids = [c.get("id") for c in calls]
        if answers and all(ids):
            by_id = {a.get("tool_call_id"): a for a in answers}
            if set(by_id) <= set(ids):
                answers = [by_id.get(x, {"content": None}) for x in ids]
        out.append((message, answers))
    return out


def all_messages(content: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], int, list[Mapping[str, Any]]]:
    """A model call's messages: the first ones kept, how many after them
    weren't, and the latest."""
    kept = list(content.get("messages") or [])
    first = content.get("messages_head")
    split = first if isinstance(first, int) and not isinstance(first, bool) and first > 0 else 0
    omitted = content.get("messages_omitted")
    if not isinstance(omitted, int):
        omitted = max(int(content.get("messages_total") or 0) - len(kept), 0)
    head, latest = (kept[:split], kept[split:]) if omitted else ([], kept)
    return head, omitted, latest


def _seen(content: Mapping[str, Any], before: Mapping[str, Any]) -> tuple[int, int]:
    """How many of a call's latest messages the call ``before`` was sent
    too, and how many messages that is counted from the first."""
    head, omitted, latest = all_messages(content)
    old_head, old_omitted, old = all_messages(before)
    if not old:
        return 0, 0
    # A conversation that grew: what's new is at the end.
    had = len(old_head) + old_omitted + len(old)
    seen = len(latest) - (len(head) + omitted + len(latest) - had)
    if 0 < seen <= len(latest):
        same = min(seen, len(old))
        if latest[seen - same : seen] == old[-same:]:
            return seen, had
    if omitted or old_omitted:
        return 0, 0
    seen = 0  # one whose history was rewritten: what it still starts with
    while seen < min(len(old), len(latest)) and old[seen] == latest[seen]:
        seen += 1
    return seen, seen


def messages_html(content: Mapping[str, Any], view: View, *, before: Mapping[str, Any] | None = None) -> str:
    """The messages a model call was sent. ``before`` is what the same
    agent's previous call recorded: messages it already had are counted,
    not repeated."""
    head, omitted, latest = all_messages(content)
    total = len(head) + omitted + len(latest)
    if not total:
        return ""
    seen, had = _seen(content, before) if before else (0, 0)
    if seen:
        parts = [f'<p class="omitted">The {plural(had, "message")} the call before had'
                 f'{", then:" if latest[seen:] else "."}</p>']
    else:
        parts = [_message_html(m, answers, view) for m, answers in _pair(head)]
        if omitted:
            parts.append(f'<p class="omitted">{plural(omitted, "earlier message")} not kept</p>')
    parts += [_message_html(m, answers, view) for m, answers in _pair(latest[seen:])]
    return f'<div class="part"><h3>Messages sent ({fmt_int(total)})</h3><div>{"".join(parts)}</div></div>'


def calls_html(
    calls: Sequence[Mapping[str, Any]], answers: Sequence[tuple[str, Mapping[str, Any]] | None], view: View
) -> str:
    """The tools a reply asked for, each with its result. ``answers``
    are ``(link to the tool's step, what the step recorded)``."""
    parts = []
    for i, call in enumerate(calls):
        answer = answers[i] if i < len(answers) else None
        result = ""
        if answer is not None:
            link, content = answer
            failed = content.get("error")
            value = failed or content.get("result")
            word = "failed" if failed else "denied" if content.get("denied") else "answered"
            if content.get("denied") and content.get("reason"):
                value = content["reason"]
            tone = "bad" if failed or content.get("denied") else "faint"
            result = (f'<div class="answer"><a class="{tone}" href="{link}">{word}</a>'
                      + (_folded_or_not(value, view, 600) if value not in (None, "") else "") + "</div>")
        parts.append(_call_html(call, result, view))
    return f'<div class="part"><h3>Tools it called</h3>{"".join(parts)}</div>'

