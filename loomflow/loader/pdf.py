"""PDF loader → markdown.

Three backends, picked with ``backend=``:

* ``backend="pdfminer"`` (default) — reads the PDF's text layer with
  ``pdfminer.six`` (MIT, pure Python, one small dependency). Follows
  the reading order of multi-column pages, turns larger type into
  headings, bullets into list items and simple grids of short cells
  into markdown tables. Tables with merged or wrapped cells are
  beyond it, and it cannot read a scanned page; it warns when it
  meets one.
* ``backend="docling"`` — ``docling`` (IBM Research, MIT). A layout
  model plus a table model plus OCR: tables come out as markdown
  tables, scanned pages are read, page furniture is removed. The
  one to use when the PDFs have tables or scans. Heavy install
  (PyTorch), and it downloads its models on first use.
* ``backend="unstructured"`` — ``unstructured`` (Apache 2.0), with
  ``strategy="fast"`` (text layer), ``"hi_res"`` (layout model,
  tables as HTML) or ``"ocr_only"`` (Tesseract). Heavy install too.

Output (the same shape from every backend):

* ``content`` — markdown starting with ``# <title>``, then the
  pages' content in order, with the document's own headings.
  ``page_headings=True`` adds a ``## Page N`` heading before each
  page (the layout up to 0.24).
* ``metadata`` — ``source``, ``format="pdf"``, ``page_count``,
  ``title``, ``backend``, ``strategy`` and ``page_offsets``: where
  each page starts in ``content``, which is how
  :func:`~loomflow.loader.chunk_document` puts a ``page`` on every
  chunk.

Lines that repeat at the top or bottom of the pages (running
headers, footers, page numbers) are removed unless
``strip_repeated=False``.

A file that can't be parsed gives a warning and an empty document
(``metadata["extraction_error"]``) rather than an exception, so one
bad file doesn't stop a batch.
"""

from __future__ import annotations

import logging
import re
import statistics
import warnings
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .base import Document

_log = logging.getLogger("loomflow.loader.pdf")

_BACKENDS = ("pdfminer", "unstructured", "docling")

# Docling escapes markdown special chars in body text (so an
# identifier like ``PAGE_ONE`` ends up as ``PAGE\_ONE`` in its
# markdown output). That's technically correct markdown but bad
# for RAG: embeddings degrade on backslash-escaped tokens, and
# substring-search retrieval misses identifiers entirely. We strip
# the escapes back out — body text doesn't need markdown emphasis
# markers preserved, just plain content.
_MD_ESCAPE_RE = re.compile(r"\\([_*#<>\[\]()!`~|\\])")

# A bullet at the start of a line: a bullet character, or the
# ``(cid:N)`` pdfminer prints for a glyph it can't map (very often
# the bullet of a symbol font).
_BULLET_RE = re.compile(r"^\s*(?:[•‣◦▪▫●○■□·∙➢➤►▶–—]|\(cid:\d+\))\s+")
_CID_RE = re.compile(r"\(cid:\d+\)")
# A whole number on its own, not part of a price, a date or a code.
_PAGE_NUMBER_RE = re.compile(r"(?<![\w.,:/$€£#-])\d{1,5}(?![\w:%-]|[.,/]\d)")


def _unescape_markdown(text: str) -> str:
    """Reverse markdown-special-char backslash-escaping in text.
    Used to clean Docling's overcautious output before chunking."""
    return _MD_ESCAPE_RE.sub(r"\1", text)


def load_pdf(
    path: str | Path,
    *,
    backend: str = "pdfminer",
    strategy: str = "fast",
    languages: list[str] | None = None,
    page_headings: bool = False,
    strip_repeated: bool = True,
) -> Document:
    """Load a PDF and convert it to clean markdown.

    Parameters
    ----------
    path
        Filesystem path to the PDF.
    backend
        ``"pdfminer"`` (default), ``"docling"`` or ``"unstructured"``.
        See the module docstring: the default reads the text layer
        and is light; use ``"docling"`` for PDFs with tables or
        scanned pages.
    strategy
        Only for ``backend="unstructured"``: ``"fast"`` (default),
        ``"hi_res"``, or ``"ocr_only"``.
    languages
        Language codes (``["eng", "fra"]``) for OCR. Only used by
        ``backend="unstructured"``. Defaults to English.
    page_headings
        ``True`` puts a ``## Page N`` heading before each page. Off
        by default: a section that runs over a page break then stays
        one section, and the page is in ``metadata["page_offsets"]``
        anyway.
    strip_repeated
        Drop lines that repeat at the top or bottom of the pages
        (running headers, footers, page numbers). On by default.

    Returns
    -------
    Document
        ``content`` is the markdown rendering; ``metadata`` carries
        ``source``, ``format="pdf"``, ``page_count``, ``title``,
        ``backend``, ``strategy`` and ``page_offsets``.
    """
    if backend not in _BACKENDS:
        raise ValueError(
            f"unknown backend {backend!r}; "
            f"expected one of: {', '.join(_BACKENDS)}"
        )

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"PDF not found: {p}")

    extra: dict[str, Any] = {}
    try:
        if backend == "pdfminer":
            strategy = "text"
            title, pages, extra = _pages_via_pdfminer(p, page_headings)
        elif backend == "unstructured":
            title, pages = _pages_via_unstructured(p, strategy, languages, page_headings)
        else:
            strategy = "default"
            title, pages = _pages_via_docling(p)
    except ImportError:
        raise
    except Exception as exc:  # noqa: BLE001 — surface to caller w/ context
        return _failed_doc(p, backend, strategy, exc)

    if strip_repeated and backend != "docling":  # docling drops furniture itself
        pages = _strip_repeated(pages)
    title = title or p.stem
    content, offsets = _assemble(title, pages, page_headings)
    return Document(
        content=content,
        metadata={
            "source": str(p),
            "format": "pdf",
            "page_count": len(pages),
            "title": title,
            "backend": backend,
            "strategy": strategy,
            "page_offsets": offsets,
            **extra,
        },
    )


# ---------------------------------------------------------------------------
# Shared: pages of markdown blocks → one document
# ---------------------------------------------------------------------------


def _assemble(
    title: str, pages: list[list[str]], page_headings: bool
) -> tuple[str, list[int]]:
    """Join the pages' blocks into the document and note where each
    page starts."""
    parts: list[str] = [f"# {title}\n\n"]
    length = len(parts[0])
    offsets: list[int] = []
    title_line = f"{title}".strip()
    for number, blocks in enumerate(pages, start=1):
        offsets.append(length)
        if number == 1:
            # The title is already the document's heading: drop it
            # where it opens the page (a running header may sit above).
            for at, block in enumerate(blocks[:3]):
                if block.lstrip("# ").strip() == title_line:
                    blocks = blocks[:at] + blocks[at + 1 :]
                    break
        body = "\n\n".join(block.strip("\n") for block in blocks if block.strip())
        if page_headings:
            piece = f"## Page {number}\n\n{body or '(no extractable text)'}\n\n"
        else:
            piece = f"{body}\n\n" if body else ""
        parts.append(piece)
        length += len(piece)
    content = "".join(parts).rstrip("\n") + "\n"
    return content, [min(offset, len(content)) for offset in offsets]


def _strip_repeated(pages: list[list[str]]) -> list[list[str]]:
    """Remove blocks that repeat at the top or bottom of the pages:
    running headers, footers, page numbers ("Page 3 of 9" and
    "Page 4 of 9" count as the same line, because the number that
    differs counts the pages).

    Cautious on purpose: it needs three pages to tell furniture from
    content, the line must sit at the edge of most of them, and a
    heading, a table, a list or a line whose numbers differ in any
    other way ("Total due: $120.50") is never removed.
    """
    if len(pages) < 3:
        return pages

    def furniture(block: str) -> bool:
        return len(block) <= 100 and not block.lstrip().startswith(("#", "|", "- ", "<"))

    def keys(block: str, page: int) -> set[str]:
        """The line as it is, and with each number that could be the
        page's own replaced by its distance from the page index."""
        line = " ".join(block.split()).lower()
        found = {line}
        for number in list(_PAGE_NUMBER_RE.finditer(line))[:4]:
            offset = int(number.group()) - page
            found.add(f"{line[: number.start()]}#{offset}#{line[number.end() :]}")
        return found

    def edges(blocks: list[str]) -> set[int]:
        return set(range(min(2, len(blocks)))) | set(range(max(0, len(blocks) - 2), len(blocks)))

    seen: Counter[str] = Counter()
    for page, blocks in enumerate(pages):
        seen.update(
            {k for i in edges(blocks) if furniture(blocks[i]) for k in keys(blocks[i], page)}
        )
    needed = max(2, -(-len(pages) * 3 // 5))  # at least 60% of the pages
    repeated = {k for k, n in seen.items() if n >= needed and k}
    if not repeated:
        return pages
    return [
        [
            b
            for i, b in enumerate(blocks)
            if not (i in edges(blocks) and furniture(b) and keys(b, page) & repeated)
        ]
        for page, blocks in enumerate(pages)
    ]


def _bullets(text: str) -> str | None:
    """``text`` as markdown list items when every line is a bullet."""
    lines = [line for line in text.split("\n") if line.strip()]
    if not lines or not all(_BULLET_RE.match(line) for line in lines):
        return None
    return "\n".join("- " + _BULLET_RE.sub("", line).strip() for line in lines)


# ---------------------------------------------------------------------------
# pdfminer backend (default)
# ---------------------------------------------------------------------------


def _pages_via_pdfminer(
    p: Path, page_headings: bool
) -> tuple[str, list[list[str]], dict[str, Any]]:
    try:
        from pdfminer.high_level import (  # type: ignore[import-not-found, import-untyped]
            extract_pages,
        )
        from pdfminer.layout import (  # type: ignore[import-not-found, import-untyped]
            LAParams,
            LTChar,
            LTFigure,
            LTImage,
            LTTextContainer,
            LTTextLine,
        )
    except ImportError as exc:  # pragma: no cover — depends on user env
        raise ImportError(
            "pdfminer.six is not installed. "
            "Install with: pip install 'loomflow[loader-pdf]'. "
            "For PDFs with tables or scanned pages use "
            "backend='docling' (pip install 'loomflow[loader-pdf-docling]')."
        ) from exc

    # Per page, the text boxes in reading order; per box, its lines as
    # (text, type size, bold, x0, y0, y1, x1).
    raw: list[list[list[_Line]]] = []
    without_text: list[int] = []
    sizes: Counter[float] = Counter()
    for number, layout in enumerate(extract_pages(str(p), laparams=LAParams()), start=1):
        placed: list[tuple[_Box, list[_Line]]] = []
        picture_area = 0.0
        for element in layout:
            if isinstance(element, LTFigure | LTImage):
                picture_area += max(element.width, 0.0) * max(element.height, 0.0)
            if not isinstance(element, LTTextContainer):
                continue
            lines: list[_Line] = []
            for line in element:
                if not isinstance(line, LTTextLine):
                    continue
                text = line.get_text().strip()
                chars = [
                    c for c in line if isinstance(c, LTChar) and not c.get_text().isspace()
                ]
                if not text or not chars:
                    continue
                size = statistics.median(round(c.size, 1) for c in chars)
                bold = sum("bold" in c.fontname.lower() for c in chars) > len(chars) / 2
                sizes.update({size: len(chars)})
                lines.append((text, size, bold, line.x0, line.y0, line.y1, line.x1))
            if lines:
                placed.append(((element.x0, element.y0, element.x1, element.y1), lines))
        # A page that is mostly picture with next to no text is a scan.
        page_area = max(layout.width * layout.height, 1.0)
        text_length = sum(len(line[0]) for _, lines in placed for line in lines)
        if picture_area >= 0.15 * page_area and text_length < 300:
            without_text.append(number)
        raw.append([lines for _, lines in _reading_order(placed)])

    body_size = sizes.most_common(1)[0][0] if sizes else 0.0

    # Larger type than the body, on a short run of lines, is a heading;
    # the distinct sizes rank the levels.
    def is_heading(text: str, size: float, bold: bool) -> bool:
        if len(text) > 200 or text.count("\n") > 2:
            return False
        return size >= body_size * 1.15 or (bold and size >= body_size * 1.05)

    # A box becomes runs of lines in the same type: a heading set
    # right above its paragraph is one box to pdfminer.
    pages_runs: list[list[tuple[str, float, bool] | str]] = []
    for boxes in raw:
        tables = _find_tables(boxes)
        runs: list[tuple[str, float, bool] | str] = []
        for lines in boxes:
            run: list[_Line] = []
            for line in [*lines, None]:
                table = tables.get(id(line)) if line is not None else None
                same = (
                    line is not None
                    and table is None
                    and bool(run)
                    and (line[1], line[2]) == (run[0][1], run[0][2])
                )
                if run and not same:
                    runs.append(("\n".join(item[0] for item in run), run[0][1], run[0][2]))
                    run = []
                if table:  # the table's first line carries its markdown
                    runs.append(table)
                elif line is not None and table is None:
                    run.append(line)
        pages_runs.append(runs)

    heading_sizes = sorted(
        {
            run[1]
            for runs in pages_runs
            for run in runs
            if not isinstance(run, str) and is_heading(*run)
        },
        reverse=True,
    )
    title = _pdf_title(p)
    first_page = [run for run in (pages_runs[0] if pages_runs else []) if not isinstance(run, str)]
    largest = heading_sizes[0] if heading_sizes else None
    if not title and largest is not None:
        title = next(
            (" ".join(text.split()) for text, size, _ in first_page if size == largest), ""
        )
    title_size = largest if largest is not None and any(
        size == largest and " ".join(text.split()) == title for text, size, _ in first_page
    ) else None
    # Heading levels come from the sizes of the headings other than
    # the title (a first-level heading may be set as large as it).
    levels = sorted(
        {
            run[1]
            for runs in pages_runs
            for run in runs
            if not isinstance(run, str)
            and is_heading(*run)
            and not (run[1] == title_size and " ".join(run[0].split()) == title)
        },
        reverse=True,
    )
    base = 3 if page_headings else 2

    pages: list[list[str]] = []
    for runs in pages_runs:
        blocks: list[str] = []
        for item in runs:
            if isinstance(item, str):
                blocks.append(item)
                continue
            text, size, bold = item
            flat = " ".join(text.split())
            if size == title_size and flat == title:
                blocks.append(f"# {flat}")
            elif is_heading(text, size, bold):
                level = min(base + (levels.index(size) if size in levels else 0), 6)
                blocks.append(f"{'#' * level} {_CID_RE.sub('', flat).strip()}")
            else:
                bullets = _bullets(text)
                if bullets and blocks and blocks[-1].startswith("- "):
                    blocks[-1] += "\n" + bullets  # one list, not one per item
                else:
                    blocks.append(bullets or _paragraph(text))
        pages.append(blocks)

    extra: dict[str, Any] = {}
    if without_text:
        extra["pages_without_text"] = without_text
        warnings.warn(
            f"{p.name}: page(s) {', '.join(map(str, without_text))} have no text "
            "layer to speak of (scanned, or mostly a picture), so little or "
            "nothing was read from them. Use backend='docling', or "
            "backend='unstructured' with strategy='ocr_only'.",
            RuntimeWarning,
            stacklevel=4,
        )
    return title, pages, extra


_Line = tuple[str, float, bool, float, float, float, float]
_Box = tuple[float, float, float, float]  # x0, y0, x1, y1 (y grows upwards)
_GUTTER = 5.0  # points of clear space that separate two columns


def _reading_order(
    boxes: list[tuple[_Box, list[_Line]]], depth: int = 0
) -> list[tuple[_Box, list[_Line]]]:
    """Order a page's text boxes the way a person reads them.

    A recursive X-Y cut: where a clear vertical strip runs through
    the whole group it is a set of columns, read left to right;
    otherwise the group is cut at its clear horizontal strips and
    read top to bottom. Trying columns first is what keeps a
    full-width title above them (it covers the gutter, so the first
    cut there is horizontal) while two paragraph gaps that happen to
    line up across columns are not mistaken for a row.
    """
    if len(boxes) < 2:
        return boxes
    if depth > 100:  # a pathological layout: stop cutting
        return sorted(boxes, key=lambda item: (-item[0][3], item[0][0]))

    def cut(
        group: list[tuple[_Box, list[_Line]]], low: int, high: int, gap: float
    ) -> list[list[tuple[_Box, list[_Line]]]]:
        """Split ``group`` wherever no box covers a strip at least
        ``gap`` wide along one axis (``low`` / ``high`` index the
        box's extent on it)."""
        ordered = sorted(group, key=lambda item: item[0][low])
        parts: list[list[tuple[_Box, list[_Line]]]] = [[ordered[0]]]
        reach = ordered[0][0][high]
        for item in ordered[1:]:
            if item[0][low] - reach >= gap:
                parts.append([item])
            else:
                parts[-1].append(item)
            reach = max(reach, item[0][high])
        return parts

    columns = cut(boxes, 0, 2, _GUTTER)
    if len(columns) > 1:
        return [item for column in columns for item in _reading_order(column, depth + 1)]
    rows = cut(boxes, 1, 3, 0.5)
    if len(rows) > 1:  # sorted bottom-up; read top-down
        return [item for row in reversed(rows) for item in _reading_order(row, depth + 1)]
    return sorted(boxes, key=lambda item: (-item[0][3], item[0][0]))
_CELL_MAX = 40  # characters; longer than this is prose, not a table cell


def _find_tables(boxes: list[list[_Line]]) -> dict[int, str]:
    """Spot simple tables on a page: runs of rows that each hold the
    same number of short, side-by-side pieces of text.

    Returns ``id(line) -> markdown`` for every line that belongs to a
    table: the table's markdown for its first line (in reading
    order), ``""`` for the rest. Ruled or not makes no difference;
    cells that span rows or columns, or wrap onto two lines, are
    beyond it (use ``backend="docling"`` for those).
    """
    lines = [line for box in boxes for line in box]
    order = {id(line): n for n, line in enumerate(lines)}
    # Rows: lines whose vertical middles are within half a line height.
    rows: list[list[_Line]] = []
    for line in sorted(lines, key=lambda item: -(item[4] + item[5]) / 2):
        middle = (line[4] + line[5]) / 2
        height = max(line[5] - line[4], 1.0)
        if rows and abs((rows[-1][0][4] + rows[-1][0][5]) / 2 - middle) <= height / 2:
            rows[-1].append(line)
        else:
            rows.append([line])

    def cells(row: list[_Line]) -> int:
        """How many cells, or 0 when the row isn't table-like."""
        if len(row) < 2 or any(len(line[0]) > _CELL_MAX for line in row):
            return 0
        return len(row)

    def filled(table: list[list[_Line]]) -> float:
        """How much of its column the typical cell fills. Columns of
        running text fill theirs (lines run to the gutter); table
        cells mostly don't."""
        ratios = [
            (left[6] - left[3]) / max(right[3] - left[3], 1.0)
            for row in table
            for left, right in zip(row, row[1:], strict=False)
        ]
        return statistics.median(ratios) if ratios else 1.0

    found: dict[int, str] = {}
    start = 0
    while start < len(rows):
        width = cells(rows[start])
        stop = start + 1
        while width and stop < len(rows) and cells(rows[stop]) == width:
            stop += 1
        # Two columns of short text is common outside tables too, so
        # ask for more rows there.
        table = [sorted(row, key=lambda item: item[3]) for row in rows[start:stop]]
        if (
            width >= 3 and stop - start >= 2 or width == 2 and stop - start >= 3
        ) and filled(table) < 0.75:
            text = [[line[0].replace("|", "\\|") for line in row] for row in table]
            # The row above is the header when its words fill the same
            # columns: pdfminer joins header cells that sit close
            # together ("Q1 Q2") into one piece of text.
            # (One piece of text alone is a caption, not a header row.)
            if start > 0 and all(len(line[0]) <= _CELL_MAX for line in rows[start - 1]):
                above = sorted(rows[start - 1], key=lambda item: item[3])
                words = [w.replace("|", "\\|") for line in above for w in line[0].split()]
                if (
                    len(above) >= 2
                    and len(words) == width
                    and not any(id(line) in found for line in above)
                ):
                    table.insert(0, above)
                    text.insert(0, words)
            markdown = "\n".join(
                [
                    "| " + " | ".join(text[0]) + " |",
                    "| " + " | ".join("---" for _ in text[0]) + " |",
                    *("| " + " | ".join(row) + " |" for row in text[1:]),
                ]
            )
            members = [line for row in table for line in row]
            first = min(members, key=lambda item: order[id(item)])
            for line in members:
                found[id(line)] = markdown if line is first else ""
        start = stop if width else start + 1
    return found


def _paragraph(text: str) -> str:
    """A text box as one paragraph: its lines joined, words broken
    across a line with a hyphen put back together."""
    joined = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    return _CID_RE.sub("", " ".join(joined.split())).strip()


def _pdf_title(p: Path) -> str:
    """The title in the PDF's own metadata, if it has a real one."""
    try:
        from pdfminer.pdfdocument import (  # type: ignore[import-not-found, import-untyped]
            PDFDocument,
        )
        from pdfminer.pdfparser import (  # type: ignore[import-not-found, import-untyped]
            PDFParser,
        )

        with p.open("rb") as handle:
            info = PDFDocument(PDFParser(handle)).info
        raw = info[0].get("Title") if info else None
        if isinstance(raw, bytes):
            encoding = "utf-16" if raw.startswith((b"\xfe\xff", b"\xff\xfe")) else "latin-1"
            raw = raw.decode(encoding, "ignore")
        title = " ".join(str(raw or "").split())
    except Exception:  # noqa: BLE001 — metadata is optional
        return ""
    # Authoring tools leave placeholders here.
    if title.lower() in {"", "untitled", "(anonymous)", "none"} or title.lower().endswith(
        (".doc", ".docx", ".pdf", ".tex", ".indd")
    ):
        return ""
    return title


# ---------------------------------------------------------------------------
# Unstructured backend
# ---------------------------------------------------------------------------


def _pages_via_unstructured(
    p: Path, strategy: str, languages: list[str] | None, page_headings: bool
) -> tuple[str, list[list[str]]]:
    try:
        from unstructured.partition.pdf import (  # type: ignore[import-not-found, import-untyped]
            partition_pdf,
        )
    except ImportError as exc:  # pragma: no cover — depends on user env
        raise ImportError(
            "unstructured is not installed. "
            "Install with: pip install 'loomflow[loader-pdf-unstructured]'. "
            "If you want OCR / hi-res layout analysis, install "
            "with: pip install 'unstructured[pdf,ocr]'. Or use the default "
            "backend='pdfminer', or backend='docling'."
        ) from exc

    options: dict[str, Any] = {}
    if strategy == "hi_res":
        options["infer_table_structure"] = True  # tables as HTML
    elements = partition_pdf(
        filename=str(p),
        strategy=strategy,
        languages=languages or ["eng"],
        **options,
    )
    title = _extract_title_unstructured(elements)
    count = max((getattr(e.metadata, "page_number", None) or 0 for e in elements), default=0)
    by_page: dict[int, list[Any]] = {}
    for e in elements:
        by_page.setdefault(getattr(e.metadata, "page_number", None) or 1, []).append(e)
    level = "###" if page_headings else "##"
    pages = [
        _render_page_unstructured(by_page.get(number, []), doc_title=title, heading=level)
        for number in range(1, max(count, 1) + 1)
    ]
    return title, pages


def _extract_title_unstructured(elements: Iterable[Any]) -> str:
    """Best-effort document title from the first ``Title`` element on
    page 1; caller substitutes the filename stem if empty."""
    for e in elements:
        page = getattr(e.metadata, "page_number", None)
        if page is not None and page > 1:
            break
        if e.category == "Title":
            text = (e.text or "").strip()
            if text:
                return text
    return ""


def _render_page_unstructured(
    elements: list[Any], *, doc_title: str, heading: str = "###"
) -> list[str]:
    """One page's unstructured elements as markdown blocks, in
    arrival order."""
    blocks: list[str] = []
    items: list[str] = []

    def end_list() -> None:
        if items:
            blocks.append("\n".join(items))
            items.clear()

    for e in elements:
        category = e.category
        text = (e.text or "").strip()
        if not text or category in ("Image", "Header", "Footer", "PageBreak", "PageNumber"):
            continue
        if category == "Title" and text == doc_title:
            continue
        bullet = _BULLET_RE.match(text)
        if category == "ListItem" or (bullet and category != "Table"):
            items.append("- " + _CID_RE.sub("", _BULLET_RE.sub("", text)).strip())
            continue
        end_list()
        if category == "Title":
            blocks.append(f"{heading} {_CID_RE.sub('', text).strip()}")
        elif category == "Table":
            html = getattr(e.metadata, "text_as_html", None)
            blocks.append(html if html else text)
        else:
            blocks.append(text)
    end_list()
    return blocks


# ---------------------------------------------------------------------------
# Docling backend
# ---------------------------------------------------------------------------


def _pages_via_docling(p: Path) -> tuple[str, list[list[str]]]:
    try:
        from docling.document_converter import (  # type: ignore[import-not-found, import-untyped]
            DocumentConverter,
        )
    except ImportError as exc:  # pragma: no cover — depends on user env
        raise ImportError(
            "docling is not installed. "
            "Install with: pip install 'loomflow[loader-pdf-docling]' "
            "(adds docling and its layout-model deps). "
            "Or use the default backend='pdfminer'."
        ) from exc

    document = DocumentConverter().convert(str(p)).document
    title = _unescape_markdown(_extract_title_docling(document))
    page_count = _docling_page_count(document)
    if page_count > 1:
        pages = [
            [_unescape_markdown(_docling_page_markdown(document, number)).strip()]
            for number in range(1, page_count + 1)
        ]
    else:
        pages = [[_unescape_markdown(document.export_to_markdown()).strip()]]
    return title, [[block for block in blocks if block] for blocks in pages]


def _extract_title_docling(document: Any) -> str:
    """Pull a title from Docling's structured representation.

    Docling records section headers in ``document.texts`` with
    labels like ``title`` / ``section_header``. The first
    ``title``-labelled item is the doc title; if none, look for
    the first heading.
    """
    texts = getattr(document, "texts", None) or []
    for t in texts:
        label = getattr(t, "label", "") or ""
        if str(label).lower() == "title":
            content = (getattr(t, "text", "") or "").strip()
            if content:
                return content
    # Fallback: first section header.
    for t in texts:
        label = getattr(t, "label", "") or ""
        if "section_header" in str(label).lower():
            content = (getattr(t, "text", "") or "").strip()
            if content:
                return content
    return ""


def _docling_page_count(document: Any) -> int:
    """Best-effort page count from a ``DoclingDocument``.

    Docling exposes ``num_pages()`` on the canonical type but
    different versions / accessors land here, so we fall back to
    walking ``pages`` if the method is missing or returns 0.
    """
    fn = getattr(document, "num_pages", None)
    if callable(fn):
        try:
            n = fn()
            if isinstance(n, int) and n > 0:
                return n
        except Exception:  # noqa: BLE001
            pass
    pages = getattr(document, "pages", None)
    if isinstance(pages, dict) and pages:
        return len(pages)
    if isinstance(pages, list) and pages:
        return len(pages)
    return 1  # safe default — at least one page exists


def _docling_page_markdown(document: Any, page_no: int) -> str:
    """Export the markdown for one page of a ``DoclingDocument``.

    Newer docling versions accept ``page_no=`` on
    ``export_to_markdown``; older ones don't. We try the kwarg
    path first; on failure we fall back to filtering the texts
    manually.
    """
    fn = getattr(document, "export_to_markdown", None)
    if callable(fn):
        try:
            md = fn(page_no=page_no)
            if isinstance(md, str) and md.strip():
                return md
        except TypeError:
            # Older docling — no per-page kwarg. Fall through to
            # the text-walking fallback below.
            pass
        except Exception:  # noqa: BLE001 — defensive
            pass

    # Fallback: collect any text item whose first provenance entry
    # lands on the requested page.
    out: list[str] = []
    for t in getattr(document, "texts", None) or []:
        prov = getattr(t, "prov", None) or []
        if not prov:
            continue
        first = prov[0]
        if getattr(first, "page_no", None) == page_no:
            text = (getattr(t, "text", "") or "").strip()
            if text:
                out.append(text)
    return "\n\n".join(out)


# ---------------------------------------------------------------------------
# Shared error helper
# ---------------------------------------------------------------------------


def _failed_doc(
    p: Path, backend: str, strategy: str, exc: BaseException
) -> Document:
    """Emit a warning + log line and return a non-fatal empty
    Document so the loader pipeline keeps going on bad inputs."""
    warnings.warn(
        f"{backend} failed to parse {p.name!r} "
        f"(strategy={strategy!r}): "
        f"{exc.__class__.__name__}: {exc}. "
        "Returning an empty Document; fix the underlying issue or "
        "try a different backend / strategy.",
        RuntimeWarning,
        stacklevel=3,
    )
    _log.warning(
        "%s backend raised on %s: %r", backend, p.name, exc
    )
    return Document(
        content=f"# {p.stem}\n\n(no extractable content)\n",
        metadata={
            "source": str(p),
            "format": "pdf",
            "page_count": 0,
            "title": "",
            "backend": backend,
            "strategy": strategy,
            "page_offsets": [],
            "extraction_error": str(exc),
        },
    )
