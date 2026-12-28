"""A small Markdown renderer for recorded replies.

The text comes from models and tools, so nothing in it is trusted:
every character is HTML-escaped, only this module's own tags come out
(no attribute but a checked link's ``href``), links go to ``http`` and
``https`` only, and an image is shown as its description and address,
never loaded. It knows the subset models write: headings, paragraphs,
lists, tables, quotes, code, bold, italic, strikethrough, links.
Anything else stays as the text it was.
"""

from __future__ import annotations

import html
import re

MAX_CHARS = 200_000
"""Longer text isn't rendered: it is shown as it is."""
_MAX_DEPTH = 6
_MAX_COLUMNS = 40

_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})[^\S\n]*+([^`\s]{0,40})[^`]*$")
_HEADING = re.compile(r" {0,3}(#{1,6})(?:[ \t]+(.*))?$")
_RULE = re.compile(r" {0,3}(?:-[ \t]*){3,}$| {0,3}(?:\*[ \t]*){3,}$| {0,3}(?:_[ \t]*){3,}$")
_ITEM = re.compile(r"( *)([-*+]|\d{1,9}[.)])(?:[ \t]+(.*))?$")
_QUOTE = re.compile(r" {0,3}> ?(.*)$")
_DELIMITER = re.compile(r":?-+:?")
_URL = re.compile(r"https?://[^\s<>\"'`\\]{1,2000}", re.IGNORECASE)
_TARGET = re.compile(r" {0,3}<?https?://", re.IGNORECASE)
_MARKERS = re.compile(
    r"^ {0,3}(?:#{1,6} |```|~~~|> |[-*+] |\d{1,9}[.)] )|\*\*|__|`|\]\(|^\|.*\||https?://|(?<!\w)[*_]\w", re.MULTILINE)


def has_markdown(text: str) -> bool:
    """Whether rendering ``text`` could change how it looks."""
    return len(text) <= MAX_CHARS and _MARKERS.search(text) is not None


def render(text: str) -> str:
    """``text`` as HTML made of this module's tags and escaped text."""
    if len(text) > MAX_CHARS:
        return f"<pre>{_esc(text)}</pre>"
    return _blocks(text.replace("\r\n", "\n").replace("\r", "\n").expandtabs(4).split("\n"), 0)


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


# ---- blocks ----------------------------------------------------------------


def _blocks(lines: list[str], depth: int) -> str:
    out: list[str] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            out.append("<p>" + _inline("\n".join(paragraph)) + "</p>")
            paragraph.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            flush()
            i += 1
            continue
        if fence := _FENCE.match(line):
            flush()
            i, block = _code(lines, i, fence)
            out.append(block)
            continue
        if heading := _HEADING.match(line):
            flush()
            # h1 to h3 are the page's own; the reply's start below them.
            level = min(len(heading[1]) + 3, 6)
            title = (heading[2] or "").strip().rstrip("#").strip()
            out.append(f"<h{level}>{_inline(title)}</h{level}>")
            i += 1
            continue
        if _RULE.match(line):
            flush()
            out.append("<hr>")
            i += 1
            continue
        if depth < _MAX_DEPTH and _QUOTE.match(line):
            flush()
            quoted: list[str] = []
            while i < len(lines) and (match := _QUOTE.match(lines[i])):
                quoted.append(match[1])
                i += 1
            out.append("<blockquote>" + _blocks(quoted, depth + 1) + "</blockquote>")
            continue
        if depth < _MAX_DEPTH and (item := _ITEM.match(line)) and not (paragraph and len(item[1]) > 3):
            flush()
            i, block = _list(lines, i, depth)
            out.append(block)
            continue
        if "|" in line and i + 1 < len(lines) and (width := _delimiter_row(lines[i + 1])) and (
                len(_cells(line)) == width):
            flush()
            i, block = _table(lines, i, width)
            out.append(block)
            continue
        paragraph.append(line.strip())
        i += 1
    flush()
    return "".join(out)


def _code(lines: list[str], i: int, fence: re.Match[str]) -> tuple[int, str]:
    mark = fence[1]
    body: list[str] = []
    i += 1
    while i < len(lines):
        stripped = lines[i].strip()
        if len(stripped) >= len(mark) and set(stripped) == {mark[0]}:
            i += 1
            break
        body.append(lines[i])
        i += 1
    return i, "<pre>" + _esc("\n".join(body)) + "</pre>"


def _list(lines: list[str], i: int, depth: int) -> tuple[int, str]:
    first = _ITEM.match(lines[i])
    assert first is not None
    indent, ordered = len(first[1]), first[2][-1] in ".)"
    items: list[list[str]] = []
    inner = indent + 2
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            # A blank line ends the list unless it goes on right after.
            following = lines[i + 1] if i + 1 < len(lines) else ""
            match = _ITEM.match(following)
            same = match is not None and len(match[1]) >= indent and (match[2][-1] in ".)") == ordered
            if same or (following.strip() and len(following) - len(following.lstrip()) >= inner):
                items[-1].append("")
                i += 1
                continue
            break
        match = _ITEM.match(line)
        spaces = len(line) - len(line.lstrip())
        if match is not None and spaces < inner:
            if spaces < indent or (match[2][-1] in ".)") != ordered or _RULE.match(line):
                break
            inner = len(match[1]) + len(match[2]) + 1
            items.append([match[3] or ""])
        elif spaces >= inner:
            items[-1].append(line[inner:])
        elif items[-1][-1] and not (_HEADING.match(line) or _FENCE.match(line) or _QUOTE.match(line)):
            items[-1].append(line.strip())  # the paragraph goes on
        else:
            break
        i += 1
    start = first[2][:-1]
    tag, opening = ("ol", f'<ol start="{int(start)}">' if start != "1" else "<ol>") if ordered else ("ul", "<ul>")
    body = "".join(f"<li>{_tight(_blocks(item, depth + 1))}</li>" for item in items)
    return i, f"{opening}{body}</{tag}>"


def _tight(block: str) -> str:
    """A list item of one paragraph without the paragraph around it."""
    if block.startswith("<p>") and block.find("</p>") == block.rfind("</p>"):
        return block[3:].replace("</p>", "", 1)
    return block


def _cells(line: str) -> list[str]:
    row = line.strip().removeprefix("|")
    if row.endswith("|") and not row.endswith("\\|"):
        row = row[:-1]
    return [c.replace("\\|", "|").strip() for c in re.split(r"(?<!\\)\|", row)]


def _delimiter_row(line: str) -> int:
    """How many columns a table's second row has, or 0 if it isn't one."""
    if "-" not in line or "|" not in line:
        return 0
    cells = _cells(line)
    return len(cells) if len(cells) <= _MAX_COLUMNS and all(_DELIMITER.fullmatch(c) for c in cells) else 0


def _table(lines: list[str], i: int, width: int) -> tuple[int, str]:
    head = "".join(f"<th>{_inline(c)}</th>" for c in _cells(lines[i]))
    i += 2
    rows: list[str] = []
    while i < len(lines) and "|" in lines[i] and lines[i].strip():
        cells = (_cells(lines[i]) + [""] * width)[:width]
        rows.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in cells) + "</tr>")
        i += 1
    return i, f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


# ---- inline ----------------------------------------------------------------


def _inline(text: str, depth: int = 0) -> str:
    """Code spans, links, addresses and emphasis in ``text``. One pass:
    each marker looks for its end at most once per kind (a marker with
    no end is remembered), so odd input stays linear enough."""
    out: list[str] = []
    plain: list[str] = []
    missing: set[str] = set()

    def flush() -> None:
        if plain:
            out.append(_esc("".join(plain)).replace("\n", "<br>"))
            plain.clear()

    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\" and i + 1 < n and text[i + 1] in "\\`*_{}[]()#+-.!|~>":
            plain.append(text[i + 1])
            i += 2
            continue
        if c == "`":
            run = 1
            while i + run < n and text[i + run] == "`":
                run += 1
            mark = "`" * run
            end = -1 if mark in missing else _same_run(text, i + run, run)
            if end < 0:
                missing.add(mark)
                plain.append(mark)
                i += run
            else:
                flush()
                code = text[i + run:end].replace("\n", " ")
                if len(code) > 2 and code[0] == code[-1] == " ":
                    code = code[1:-1]
                out.append(f"<code>{_esc(code)}</code>")
                i = end + run
            continue
        if c in "![" and depth < _MAX_DEPTH and "](" not in missing:
            image = c == "!" and i + 1 < n and text[i + 1] == "["
            if c == "[" or image:
                link = _link(text, i + (2 if image else 1))
                if link is not None:
                    label, url, end = link
                    flush()
                    out.append(_image(label, url) if image else _anchor(_inline(label, _MAX_DEPTH), url))
                    i = end
                    continue
                if text.find("](", i) < 0:
                    missing.add("](")
        if c in "hH" and (match := _URL.match(text, i)) and (i == 0 or not text[i - 1].isalnum()):
            url = match[0].rstrip(".,;:!?*_~'")
            while url.endswith((")", "]")) and url.count(url[-1]) > url.count("(" if url[-1] == ")" else "["):
                url = url[:-1]
            flush()
            out.append(_anchor(_esc(url), url))
            i += len(url)
            continue
        if c in "*_~" and depth < _MAX_DEPTH:
            run = 1
            while i + run < n and text[i + run] == c and run < 3:
                run += 1
            mark = c * run
            end = -1
            if mark not in missing and (c != "~" or run == 2) and i + run < n and not text[i + run].isspace() and not (
                    c == "_" and i and text[i - 1].isalnum()):
                end = _closing(text, i + run, mark)
                if end < 0:
                    missing.add(mark)
            if end < 0:
                plain.append(mark)
                i += run
                continue
            flush()
            inner = _inline(text[i + run:end], depth + 1)
            tags = ["del"] if c == "~" else [["em"], ["strong"], ["strong", "em"]][run - 1]
            out.append("".join(f"<{t}>" for t in tags) + inner + "".join(f"</{t}>" for t in reversed(tags)))
            i = end + run
            continue
        plain.append(c)
        i += 1
    flush()
    return "".join(out)


def _same_run(text: str, start: int, run: int) -> int:
    """Where the next run of exactly ``run`` backticks starts."""
    at = text.find("`", start)
    while at >= 0:
        end = at
        while end < len(text) and text[end] == "`":
            end += 1
        if end - at == run:
            return at
        at = text.find("`", end)
    return -1


def _closing(text: str, start: int, mark: str) -> int:
    """Where the ``mark`` that ends an emphasis starts: after a letter,
    not part of a longer run, and for ``_`` not inside a word."""
    at = text.find(mark, start + 1)
    while at >= 0:
        end = at + len(mark)
        alone = text[at - 1] != mark[0] and text[end:end + 1] != mark[0]
        if alone and not text[at - 1].isspace() and not (mark[0] == "_" and text[end:end + 1].isalnum()):
            return at
        at = text.find(mark, end)
    return -1


def _link(text: str, start: int) -> tuple[str, str, int] | None:
    """``label](url)`` at ``start``: the label, a checked address, and
    where it ends. ``None`` for anything but http and https."""
    close = text.find("](", start, start + 1000)
    if close < 0 or "[" in text[start:close].replace("\\[", ""):
        return None
    if not _TARGET.match(text, close + 2):
        return None
    end, level = close + 2, 0
    while end < len(text) and end - close < 2100:
        c = text[end]
        if c == "(":
            level += 1
            if level > 10:
                return None
        elif c == ")":
            if level == 0:
                break
            level -= 1
        elif c == "\n":
            return None
        end += 1
    else:
        return None
    target = text[close + 2:end].strip().split(" ", 1)[0].removeprefix("<").removesuffix(">")
    if not _URL.fullmatch(target):
        return None
    return text[start:close], target, end + 1


def _anchor(label: str, url: str) -> str:
    return f'<a href="{_esc(url)}" target="_blank" rel="noopener noreferrer nofollow">{label or _esc(url)}</a>'


def _image(label: str, url: str) -> str:
    return f'[image: {_esc(label) or "no description"}, {_anchor(_esc(url), url)}]'
