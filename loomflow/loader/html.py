"""HTML loader → markdown.

Uses ``beautifulsoup4`` (lazy import) to walk the DOM and emit
markdown that preserves heading + paragraph + list + table structure,
however deeply the page nests them in ``<div>`` / ``<section>`` /
``<article>`` / ``<main>`` wrappers. Strips ``<script>`` / ``<style>``
content and comments. Drops most attributes; the goal is to keep the
textual structure, not pixel-perfect rendering.

* **Page furniture is left out** (``main_content=True``): when the
  page has one ``<main>`` (or ``role="main"``, or a single
  ``<article>``), only that is read; otherwise menus (``<nav>``),
  sidebars (``<aside>``), the page footer and cookie / consent
  banners are dropped.
* **Links** become ``[text](url)``, **images** with a description
  ``![alt](src)``.
* **``<pre>`` blocks** become fenced code, with the language when
  the page names it (``class="language-python"``).

Bold, italic and inline-code markup is dropped: the words are kept
as plain text, so a phrase reads (and matches a search) the same
whether or not part of it was emphasised.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .base import DEFAULT_ENCODING, Document, read_text_file

_BLOCK_TAGS_TO_HEADINGS: dict[str, int] = {
    "h1": 1,
    "h2": 2,
    "h3": 3,
    "h4": 4,
    "h5": 5,
    "h6": 6,
}

# Never rendered: code, styling, and the document head (the title is
# read separately).
_SKIP_TAGS = frozenset({"script", "style", "template", "head"})

# Elements that start a new block. A container holding any of these
# is walked child by child; one holding only inline content is a
# paragraph.
_BLOCK_TAGS = frozenset(
    {
        *_BLOCK_TAGS_TO_HEADINGS,
        "p",
        "div",
        "section",
        "article",
        "main",
        "header",
        "footer",
        "nav",
        "aside",
        "ul",
        "ol",
        "li",
        "table",
        "pre",
        "blockquote",
        "figure",
        "figcaption",
        "form",
        "dl",
        "dt",
        "dd",
        "details",
        "summary",
        "hr",
    }
)

# Text-node subclasses that are markup, not content.
_NON_CONTENT_NODES = frozenset(
    {"Comment", "Doctype", "Declaration", "ProcessingInstruction"}
)


def _is_content_text(node: object) -> bool:
    return type(node).__name__ not in _NON_CONTENT_NODES


_FURNITURE_TAGS = ("nav", "aside")
_FURNITURE_ROLES = frozenset(
    {"navigation", "banner", "contentinfo", "complementary", "search"}
)
# The id / class of a cookie or consent banner: "cookie-banner",
# "cookieConsent", "gdpr-notice", the common vendors. Deliberately
# not "cookies" or "gdpr" alone, which name real sections.
_BANNER_RE = re.compile(
    r"(?:cookie|consent|gdpr|privacy)s?[-_ ]?"
    r"(?:banner|bar|notice|consent|popup|pop-up|modal|dialog|overlay|wall|law|prompt)"
    r"|cookieconsent|onetrust|cc-window|cc-banner|truste",
    re.IGNORECASE,
)
_BANNER_TAGS = frozenset({"div", "section", "aside", "dialog", "form", "span", "p"})
_LANGUAGE_RE = re.compile(r"(?:language|lang)-([\w+#.-]+)")
_SPACE_RE = re.compile(r"[ \t\r\f\v]*\n[ \t\r\f\v]*|[ \t\r\f\v]+")


def _link_target(href: str | None) -> str:
    """``href`` when it is worth keeping: not empty, not an in-page
    anchor, not script."""
    href = (href or "").strip()
    if not href or href.startswith("#") or href.lower().startswith(("javascript:", "data:")):
        return ""
    return href.replace(" ", "%20").replace(")", "%29")


def _inline_pieces(node: Any, out: list[str]) -> None:
    name = getattr(node, "name", None)
    if name is None:
        if _is_content_text(node):
            out.append(re.sub(r"\s+", " ", str(node)))
        return
    if name in _SKIP_TAGS:
        return
    if name == "br":
        out.append("\n")
        return
    if name == "img":
        alt = (node.get("alt") or "").strip()
        if alt:
            src = _link_target(node.get("src"))
            out.append(f"![{alt}]({src})" if src else alt)
        return
    inner: list[str] = []
    for child in getattr(node, "children", []):
        _inline_pieces(child, inner)
    text = "".join(inner)
    core = text.strip()
    if not core:
        out.append(text)
        return
    lead = text[: len(text) - len(text.lstrip())]
    tail = text[len(text.rstrip()) :]
    if name in _BLOCK_TAGS or name in ("td", "th", "tr"):
        # Two blocks flattened onto one line are still two words.
        out.append(f" {text} ")
    elif name == "a":
        target = _link_target(node.get("href"))
        out.append(f"{lead}[{core}]({target}){tail}" if target else text)
    else:
        out.append(text)


def _inline_text(node: object) -> str:
    """The inline content of ``node`` as markdown: links and images
    with a description keep their targets; runs of whitespace
    collapse; ``<br>`` is a line break."""
    out: list[str] = []
    _inline_pieces(node, out)
    text = _SPACE_RE.sub(lambda m: "\n" if "\n" in m.group(0) else " ", "".join(out))
    return text.strip()


def _code_block(node: Any) -> str:
    """A ``<pre>`` as a fenced code block."""
    code = node.get_text()
    language = ""
    for element in (node, *node.find_all("code")):
        match = _LANGUAGE_RE.search(" ".join(element.get("class") or []))
        if match:
            language = match.group(1)
            break
    longest = max((len(run) for run in re.findall(r"`+", code)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"\n\n{fence}{language}\n{code.strip(chr(10))}\n{fence}\n"


def _remove_furniture(root: Any) -> None:
    """Drop menus, sidebars, page footers and cookie banners."""
    doomed = list(root.find_all(_FURNITURE_TAGS))
    doomed += [
        el for el in root.find_all(attrs={"role": True})
        if str(el.get("role")).lower() in _FURNITURE_ROLES
    ]
    doomed += [
        el for el in root.find_all("footer")
        if el.find_parent(["article", "main"]) is None
    ]
    for el in root.find_all(_BANNER_TAGS):
        marks = " ".join([str(el.get("id") or ""), *(el.get("class") or [])])
        if marks.strip() and _BANNER_RE.search(marks):
            doomed.append(el)
    for el in doomed:
        if not getattr(el, "decomposed", False):
            el.decompose()


def _content_root(soup: Any) -> Any:
    """The element holding the page's own content."""
    body = soup.find("body") or soup
    mains = body.find_all("main") + [
        el for el in body.find_all(attrs={"role": "main"}) if el.name != "main"
    ]
    if len(mains) == 1:
        return mains[0]
    articles = body.find_all("article")
    if len(articles) == 1:
        return articles[0]
    return body


def _has_block_descendant(node: object) -> bool:
    find = getattr(node, "find", None)
    return find is not None and find(list(_BLOCK_TAGS)) is not None


def _walk(node: object, parts: list[str]) -> None:
    """Recursively walk a BeautifulSoup node and append markdown
    fragments to ``parts``."""
    name = getattr(node, "name", None)

    # Text node
    if name is None:
        text = str(node).strip() if _is_content_text(node) else ""
        if text:
            parts.append(text)
        return

    if name in _SKIP_TAGS:
        return

    if name in _BLOCK_TAGS_TO_HEADINGS:
        level = _BLOCK_TAGS_TO_HEADINGS[name]
        text = _inline_text(node)
        if text:
            parts.append(f"\n\n{'#' * level} {text}\n")
        return

    if name == "p":
        text = _inline_text(node)
        if text:
            parts.append(f"\n\n{text}\n")
        return

    if name in ("ul", "ol"):
        parts.append("\n")  # a blank line before the list
        _walk_list(node, parts, depth=0)
        parts.append("\n")
        return

    if name in ("table",):
        rows: list[list[str]] = []
        for tr in node.find_all("tr"):  # type: ignore[attr-defined]
            if tr.find_parent("table") is not node:
                continue  # a nested table's row: read as part of its cell
            cells = [
                " ".join(_inline_text(td).split()).replace("|", "\\|")
                for td in tr.find_all(["th", "td"])
                if td.find_parent("table") is node
            ]
            if cells:
                rows.append(cells)
        if rows:
            # A header cell spanning columns leaves the first row short.
            header = rows[0] + [""] * (max(map(len, rows)) - len(rows[0]))
            parts.append(
                "\n\n| "
                + " | ".join(header)
                + " |\n| "
                + " | ".join("---" for _ in header)
                + " |\n"
            )
            for row in rows[1:]:
                padded = row + [""] * (len(header) - len(row))
                parts.append("| " + " | ".join(padded) + " |\n")
        return

    if name in ("br",):
        parts.append("\n")
        return

    if name == "pre":
        parts.append(_code_block(node))
        return

    if name == "img":
        text = _inline_text(node)
        if text:
            parts.append(f"\n\n{text}\n")
        return

    _walk_container(node, parts)


def _walk_container(node: object, parts: list[str]) -> None:
    """A ``<div>`` / ``<section>`` / ``<article>`` / ``<main>`` /
    ``<body>`` or any other wrapper.

    With only inline content it is one paragraph. Otherwise its
    children are walked in order, so the headings, lists and tables
    inside keep their structure (flattening the whole container to
    text used to lose them); inline content between blocks is
    gathered into paragraphs.
    """
    if not _has_block_descendant(node):
        text = _inline_text(node)
        if text:
            parts.append(f"\n\n{text}\n")
        return

    run: list[str] = []  # consecutive inline pieces → one paragraph

    def flush() -> None:
        if run:
            parts.append("\n\n" + " ".join(run) + "\n")
            run.clear()

    for child in getattr(node, "children", []):
        child_name = getattr(child, "name", None)
        if child_name is None:
            text = str(child).strip() if _is_content_text(child) else ""
            if text:
                run.append(text)
        elif child_name in _SKIP_TAGS or child_name == "br":
            continue
        elif child_name in _BLOCK_TAGS or _has_block_descendant(child):
            flush()
            _walk(child, parts)
        else:  # inline element (<a>, <span>, <b>, …)
            text = _inline_text(child)
            if text:
                run.append(text)
    flush()


def _walk_list(node: object, parts: list[str], depth: int) -> None:
    """Emit a ``<ul>`` / ``<ol>`` as markdown items; nested lists
    become indented sub-items instead of being folded into their
    parent's text."""
    ordered = getattr(node, "name", None) == "ol"
    indent = "  " * depth
    i = 0
    for li in node.children:  # type: ignore[attr-defined]
        li_name = getattr(li, "name", None)
        if li_name in ("ul", "ol"):  # invalid but common: a list right in a list
            _walk_list(li, parts, depth + 1)
            continue
        if li_name != "li":  # stray content between the items: keep it
            text = _inline_text(li) if li_name not in _SKIP_TAGS else ""
            if text:
                parts.append(f"{indent}- {text}\n")
            continue
        i += 1
        own: list[str] = []
        nested: list[object] = []
        code: list[str] = []
        for child in li.children:
            child_name = getattr(child, "name", None)
            if child_name in ("ul", "ol"):
                nested.append(child)
            elif child_name == "pre":
                code.append(_code_block(child))
            elif child_name is None:
                text = str(child).strip() if _is_content_text(child) else ""
                if text:
                    own.append(text)
            elif child_name not in _SKIP_TAGS:
                text = _inline_text(child)
                if text:
                    own.append(text)
        text = " ".join(own)
        if text:
            marker = f"{i}." if ordered else "-"
            parts.append(f"{indent}{marker} {text}\n")
        parts.extend(code)
        for sub in nested:
            _walk_list(sub, parts, depth + 1)


def load_html(
    path: str | Path,
    *,
    encoding: str = DEFAULT_ENCODING,
    errors: str = "replace",
    main_content: bool = True,
) -> Document:
    """Load an HTML file → markdown.

    ``main_content=True`` (the default) reads the page's own content
    and leaves out menus, sidebars, the footer and cookie banners;
    pass ``False`` to keep everything in ``<body>``.

    ``encoding`` defaults to UTF-8 (byte-order mark stripped) and
    undecodable bytes are replaced rather than raising (``errors=``),
    as before.

    Requires ``beautifulsoup4``:
    ``pip install 'loomflow[loader-html]'``.
    """
    try:
        from bs4 import BeautifulSoup  # type: ignore[import-not-found, import-untyped]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "beautifulsoup4 is not installed. "
            "Install with: pip install 'loomflow[loader-html]'."
        ) from exc

    p = Path(path)
    raw = read_text_file(p, encoding=encoding, errors=errors)
    soup = BeautifulSoup(raw, "html.parser")

    title_tag = soup.find("title")
    title = (
        title_tag.get_text(strip=True) if title_tag else p.stem
    )

    # Scripts and styles are never content, wherever they sit.
    for tag in soup(["script", "style", "template"]):
        tag.decompose()

    if main_content:
        body = _content_root(soup)
        _remove_furniture(body)
        if not body.get_text(strip=True):  # nothing left: don't return an empty page
            soup = BeautifulSoup(raw, "html.parser")
            for tag in soup(["script", "style", "template"]):
                tag.decompose()
            body = soup.find("body") or soup
    else:
        body = soup.find("body") or soup
    parts: list[str] = [f"# {title}\n"]
    try:
        _walk(body, parts)
    except RecursionError:
        # Nested too deep to walk: keep the text, without its structure.
        parts = [f"# {title}\n\n", body.get_text("\n", strip=True)]

    # Collapse runs of blank lines and strip trailing whitespace.
    text = "".join(parts)
    out_lines = []
    prev_blank = False
    fence = ""  # inside a code block, lines are kept as they are
    for line in text.splitlines():
        marker = re.match(r"`{3,}", line)
        if fence:
            out_lines.append(line)
            if marker and line.strip() == fence:
                fence = ""
            continue
        if marker:
            fence = marker.group(0)
        is_blank = not line.strip()
        if is_blank and prev_blank:
            continue
        out_lines.append(line)
        prev_blank = is_blank
    content = "\n".join(out_lines).strip() + "\n"

    return Document(
        content=content,
        metadata={
            "source": str(p),
            "format": "html",
            "title": title,
        },
    )
