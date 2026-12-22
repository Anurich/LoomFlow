"""PowerPoint (.pptx) loader → markdown.

Uses ``python-pptx`` (lazy import). Each slide becomes a
``## Slide N: <title>`` section holding its text (bullets keep their
indent level), its tables as markdown tables and, under ``Notes:``,
its speaker notes. Pictures and charts are not read.

``metadata["page_offsets"]`` records where each slide starts, so
:func:`~loomflow.loader.chunk_document` puts the slide number on
every chunk as ``page``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import Document


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _table(table: Any) -> str:
    rows = [[_cell(cell.text) for cell in row.cells] for row in table.rows]
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    header = rows[0] + [""] * (width - len(rows[0]))
    out = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    out += ["| " + " | ".join(row + [""] * (width - len(row))) + " |" for row in rows[1:]]
    return "\n".join(out)


def _paragraph_text(paragraph: Any) -> str:
    """Runs, line breaks (as a space) and fields, in order."""
    parts: list[str] = []
    for node in paragraph._p:  # noqa: SLF001
        kind = node.tag.rsplit("}", 1)[-1]
        if kind == "br":
            parts.append(" ")
        elif kind in ("r", "fld"):
            parts += [t.text or "" for t in node if t.tag.endswith("}t")]
    return " ".join("".join(parts).split())


def _shape_blocks(shape: Any, title_shape: Any, blocks: list[str]) -> None:
    # python-pptx hands out a new wrapper each time, so compare ids.
    if title_shape is not None and shape.shape_id == title_shape.shape_id:
        return
    if getattr(shape, "shape_type", None) == 6:  # a group: its members, in order
        for member in shape.shapes:
            _shape_blocks(member, title_shape, blocks)
        return
    if getattr(shape, "has_table", False):
        table = _table(shape.table)
        if table:
            blocks.append(table)
        return
    if not getattr(shape, "has_text_frame", False):
        return
    paragraphs = [
        (paragraph.level or 0, _paragraph_text(paragraph))
        for paragraph in shape.text_frame.paragraphs
    ]
    paragraphs = [(level, text) for level, text in paragraphs if text]
    if not paragraphs:
        return
    if len(paragraphs) == 1:
        blocks.append(paragraphs[0][1])
    else:
        blocks.append("\n".join(f"{'  ' * level}- {text}" for level, text in paragraphs))


def load_pptx(path: str | Path, *, notes: bool = True) -> Document:
    """Load a ``.pptx`` presentation → markdown, one section per slide.

    ``notes=False`` leaves the speaker notes out.

    Requires ``python-pptx``:
    ``pip install 'loomflow[loader-pptx]'``.
    """
    try:
        from pptx import Presentation  # type: ignore[import-not-found, import-untyped]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "python-pptx is not installed. "
            "Install with: pip install 'loomflow[loader-pptx]'."
        ) from exc

    p = Path(path)
    presentation = Presentation(str(p))
    title = (presentation.core_properties.title or "").strip() or p.stem
    content = f"# {title}\n\n"
    offsets: list[int] = []
    for number, slide in enumerate(presentation.slides, start=1):
        offsets.append(len(content))
        title_shape = slide.shapes.title
        slide_title = " ".join((title_shape.text if title_shape is not None else "").split())
        blocks: list[str] = [f"## Slide {number}" + (f": {slide_title}" if slide_title else "")]
        for shape in slide.shapes:
            _shape_blocks(shape, title_shape, blocks)
        if notes and slide.has_notes_slide:
            text = " ".join(slide.notes_slide.notes_text_frame.text.split())
            if text:
                blocks.append(f"Notes: {text}")
        content += "\n\n".join(blocks) + "\n\n"
    return Document(
        content=content.rstrip("\n") + "\n",
        metadata={
            "source": str(p),
            "format": "pptx",
            "title": title,
            "slide_count": len(offsets),
            "page_offsets": offsets,
        },
    )
