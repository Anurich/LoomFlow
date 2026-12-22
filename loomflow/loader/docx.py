"""DOCX loader → markdown.

Uses ``python-docx`` (lazy import). Walks the document body in order
and emits markdown:

* The ``Title`` paragraph → ``#``; ``Heading 1`` / ``Heading 2`` / …
  → ``##``, ``###``, … below it (one level deeper than in Word, so
  the document has a single top-level heading).
* Bulleted lists → ``-`` items, numbered lists → ``1.`` items, both
  indented by their level.
* Hyperlinks → ``[text](url)``. Bold and italic are dropped: the
  words are kept as plain text, so a phrase reads (and matches a
  search) the same whether or not part of it was emphasised.
* Tables → markdown tables. A merged cell's text appears once, in
  its first cell; a table inside a cell is read into that cell.
* Tracked changes read as if accepted: insertions are kept, deletions
  are not. Content controls and fields read as the text they show.

Headers, footers, footnotes, comments, text boxes and images are not
read.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .base import Document

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
# Wrappers around runs or blocks whose content is part of the text.
_WRAPPERS = frozenset(
    _W + name for name in ("ins", "moveTo", "sdt", "sdtContent", "smartTag", "customXml", "fldSimple")
)
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def _heading_level(style_name: str) -> int | None:
    """Return the heading level (1-6) for a Word style name, or None
    if it isn't a heading. ``Title`` is level 0."""
    if not style_name:
        return None
    name = style_name.lower()
    if name == "title":
        return 0
    if name.startswith("heading "):
        try:
            level = int(name[len("heading ") :])
        except ValueError:
            return None
        return max(1, min(level, 6))
    return None


def _style_name(paragraph: Any) -> str:
    style = getattr(paragraph, "style", None)
    return (getattr(style, "name", "") or "") if style is not None else ""


def _number_format(paragraph: Any, num_id: str, level: int) -> str | None:
    """The numbering format (``"bullet"``, ``"decimal"`` …) Word's
    numbering part gives this list level, when it can be found."""
    try:
        numbering = paragraph.part.numbering_part.element
    except Exception:  # noqa: BLE001 — no numbering part
        return None
    for num in numbering.iter(f"{_W}num"):
        if num.get(f"{_W}numId") != num_id:
            continue
        abstract = num.find(f"{_W}abstractNumId")
        if abstract is None:
            return None
        abstract_id = abstract.get(f"{_W}val")
        for definition in numbering.iter(f"{_W}abstractNum"):
            if definition.get(f"{_W}abstractNumId") != abstract_id:
                continue
            for lvl in definition.iter(f"{_W}lvl"):
                if lvl.get(f"{_W}ilvl") == str(level):
                    fmt = lvl.find(f"{_W}numFmt")
                    return fmt.get(f"{_W}val") if fmt is not None else None
    return None


def _list_info(paragraph: Any) -> tuple[bool, int] | None:
    """``(ordered, level)`` for a list paragraph, else ``None``."""
    name = _style_name(paragraph).lower()
    num_pr = paragraph._p.find(f"{_W}pPr/{_W}numPr")  # noqa: SLF001
    level = 0
    fmt: str | None = None
    if num_pr is not None:
        ilvl = num_pr.find(f"{_W}ilvl")
        num = num_pr.find(f"{_W}numId")
        if ilvl is not None:
            level = int(ilvl.get(f"{_W}val") or 0)
        if num is not None:
            if num.get(f"{_W}val") == "0":  # numbering switched off
                return None
            fmt = _number_format(paragraph, num.get(f"{_W}val") or "", level)
    elif "list" not in name and "bullet" not in name:
        return None
    trailing = re.search(r"(\d+)\s*$", name)
    if num_pr is None and trailing:  # "List Bullet 2" is the second level
        level = max(0, int(trailing.group(1)) - 1)
    if fmt is not None:
        ordered = fmt != "bullet"
    else:
        ordered = "number" in name
    return ordered, level


def _run_text(run: Any) -> str:
    parts: list[str] = []
    # Direct children only: a text box or a drawing anchored in the
    # run holds its own paragraphs (twice, as a shape and a fallback).
    for node in run:
        if node.tag == f"{_W}t":
            parts.append(node.text or "")
        elif node.tag in (f"{_W}tab",):
            parts.append(" ")
        elif node.tag in (f"{_W}br", f"{_W}cr"):
            parts.append(" ")
    return "".join(parts)


def _unwrapped(parent: Any) -> Iterator[Any]:
    """The children of ``parent``, those in content controls, tracked
    insertions and fields included."""
    for child in parent:
        if child.tag in _WRAPPERS:
            yield from _unwrapped(child)
        else:
            yield child


def _paragraph_markdown(paragraph: Any) -> str:
    """A paragraph's text, with hyperlinks as ``[text](url)``."""
    out: list[str] = []
    for child in _unwrapped(paragraph._p):  # noqa: SLF001
        if child.tag == f"{_W}r":
            out.append(_run_text(child))
        elif child.tag == f"{_W}hyperlink":
            label = "".join(_run_text(run) for run in child.iter(f"{_W}r")).strip()
            url = ""
            rel_id = child.get(f"{_R}id")
            if rel_id:
                try:
                    url = paragraph.part.rels[rel_id].target_ref
                except Exception:  # noqa: BLE001 — dangling relationship
                    url = ""
            anchor = child.get(f"{_W}anchor")
            if label and url:
                out.append(f"[{label}]({url}{'#' + anchor if anchor else ''})")
            else:
                out.append(label)
    return "".join(out).strip()


def _cell_text(cell: Any) -> str:
    """A table cell on one line: its paragraphs and, in place, the
    cells of any table inside it."""
    element = getattr(cell, "_tc", None)
    if element is None:
        return (getattr(cell, "text", "") or "").replace("\n", " ").strip()
    from docx.text.paragraph import Paragraph  # type: ignore[import-not-found, import-untyped]

    parts: list[str] = []

    def read(parent: Any) -> None:
        for child in _unwrapped(parent):
            if child.tag == f"{_W}p":
                parts.append(_plain_text(Paragraph(child, cell)))
            elif child.tag in (f"{_W}tbl", f"{_W}tr", f"{_W}tc"):
                read(child)

    read(element)
    return " ".join(part for part in parts if part)


def _plain_text(paragraph: Any) -> str:
    """A paragraph's text without link targets."""
    out: list[str] = []
    for child in _unwrapped(paragraph._p):  # noqa: SLF001
        runs = [child] if child.tag == f"{_W}r" else []
        if child.tag == f"{_W}hyperlink":
            runs = list(child.iter(f"{_W}r"))
        out += [_run_text(run) for run in runs]
    return "".join(out).strip()


def _table_to_markdown(table: Any) -> str:
    """Convert a ``docx.table.Table`` to a markdown table. A merged
    cell is reported once per cell it covers; its text is kept in the
    first and the rest are left empty."""
    rows: list[list[str]] = []
    # Keyed by identity; the elements are kept so an id is never reused.
    seen: dict[int, Any] = {}
    for row in getattr(table, "rows", []):
        cells: list[str] = []
        for cell in getattr(row, "cells", []):
            element = getattr(cell, "_tc", cell)
            if id(element) in seen:
                cells.append("")
                continue
            seen[id(element)] = element
            cells.append(_cell_text(cell).replace("|", "\\|"))
        rows.append(cells)
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    header = rows[0] + [""] * (width - len(rows[0]))
    out = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in rows[1:]:
        padded = row + [""] * (len(header) - len(row))
        out.append("| " + " | ".join(padded) + " |")
    return "\n".join(out)


def load_docx(path: str | Path) -> Document:
    """Load a ``.docx`` file → markdown.

    Requires ``python-docx``:
    ``pip install 'loomflow[loader-docx]'``.
    """
    try:
        import docx  # type: ignore[import-not-found, import-untyped]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "python-docx is not installed. "
            "Install with: pip install 'loomflow[loader-docx]'."
        ) from exc

    p = Path(path)
    document = docx.Document(str(p))

    # Walk the body in order, interleaving paragraphs and tables, those
    # inside content controls included.
    from docx.table import Table  # type: ignore[import-not-found, import-untyped]
    from docx.text.paragraph import Paragraph  # type: ignore[import-not-found, import-untyped]

    body = list(_unwrapped(document.element.body))
    paragraphs = {id(el): Paragraph(el, document._body) for el in body if el.tag == f"{_W}p"}  # noqa: SLF001
    tables = {id(el): Table(el, document._body) for el in body if el.tag == f"{_W}tbl"}  # noqa: SLF001

    core_props = document.core_properties
    title = (core_props.title or "").strip() if core_props else ""
    if not title and p.stem:
        title = p.stem
    has_title_paragraph = any(
        _heading_level(_style_name(para)) == 0 and (para.text or "").strip()
        for para in paragraphs.values()
    )

    blocks: list[str] = []  # blank-line separated
    items: list[str] = []  # the list being collected
    counters: dict[int, tuple[bool, int]] = {}  # level → (ordered, last number)

    def end_list() -> None:
        if items:
            blocks.append("\n".join(items))
            items.clear()
        counters.clear()

    for child in body:
        tag = child.tag.split("}", 1)[-1]
        if tag == "p":
            para = paragraphs.get(id(child))
            if para is None:
                continue
            level = _heading_level(_style_name(para))
            text = _paragraph_markdown(para)
            if not text:
                continue
            if level is not None:
                end_list()
                # One top-level heading: the title. Word's "Heading 1"
                # sits one level below it.
                blocks.append(f"{'#' * min(level + 1, 6)} {text}")
                continue
            listing = _list_info(para)
            if listing is not None:
                ordered, depth = listing
                for deeper in [d for d in counters if d > depth]:
                    del counters[deeper]
                was_ordered, last = counters.get(depth, (ordered, 0))
                number = last + 1 if was_ordered == ordered else 1  # a new list
                counters[depth] = (ordered, number)
                marker = f"{number}." if ordered else "-"
                items.append(f"{'  ' * depth}{marker} {text}")
                continue
            end_list()
            blocks.append(text)
        elif tag == "tbl":
            table = tables.get(id(child))
            if table is None:
                continue
            end_list()
            md = _table_to_markdown(table)
            if md:
                blocks.append(md)
    end_list()

    content = "\n\n".join(blocks).strip() + "\n"
    if not has_title_paragraph:
        content = f"# {title}\n\n{content}"

    return Document(
        content=content,
        metadata={
            "source": str(p),
            "format": "docx",
            "title": title,
            "paragraph_count": len(paragraphs),
            "table_count": len(tables),
        },
    )
