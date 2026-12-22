"""CSV / TSV loaders → markdown table.

Uses the stdlib ``csv`` module. The first row is treated as the
header. Each row becomes a markdown table row. For very large CSVs
(hundreds of thousands of rows), prefer pandas + manual chunking;
this loader is intended for documents an LLM will read end-to-end.

Files are read as UTF-8 by default with a leading byte-order mark
dropped (Excel writes one, and it used to end up inside the first
header cell); pass ``encoding=`` / ``errors=`` for other encodings.

``load_csv`` works out the delimiter from the file — a comma, a
semicolon (what Excel writes in much of Europe), a tab or a pipe —
unless you pass ``delimiter=``.
"""

from __future__ import annotations

import csv as _stdlib_csv
import io
from pathlib import Path

from .base import DEFAULT_ENCODING, Document, read_text_file


def _escape_pipe(s: str) -> str:
    """Markdown tables can't contain unescaped ``|``."""
    return s.replace("|", "\\|").replace("\n", " ")


def _rows_to_markdown_table(rows: list[list[str]]) -> str:
    if not rows:
        return "(empty)"
    # A row longer than the header would break the table: widen the
    # header instead of dropping the extra cells.
    width = max(len(row) for row in rows)
    header = rows[0] + [""] * (width - len(rows[0]))
    body = rows[1:]
    out = [
        "| " + " | ".join(_escape_pipe(c) for c in header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in body:
        # Pad short rows so the table stays valid.
        padded = row + [""] * (len(header) - len(row))
        out.append(
            "| " + " | ".join(_escape_pipe(c) for c in padded) + " |"
        )
    return "\n".join(out)


_CANDIDATES = (",", ";", "\t", "|")


def _sniff_delimiter(raw: str) -> str:
    """The delimiter that splits the first rows into the most
    consistent number of columns (more than one); a comma when none
    does."""
    sample = "\n".join(raw.splitlines()[:50])
    best, best_score = ",", 0.0
    for candidate in _CANDIDATES:
        try:
            widths = [
                len(row)
                for row in _stdlib_csv.reader(io.StringIO(sample, newline=""), delimiter=candidate)
                if row
            ]
        except _stdlib_csv.Error:
            continue
        if not widths:
            continue
        common = max(set(widths), key=widths.count)
        if common < 2:
            continue
        score = widths.count(common) / len(widths) + common / 1000
        if score > best_score:
            best, best_score = candidate, score
    return best


def _load_delimited(
    path: Path,
    delimiter: str | None,
    format_name: str,
    *,
    encoding: str = DEFAULT_ENCODING,
    errors: str = "strict",
) -> Document:
    # Decode the bytes ourselves (no newline translation, as the csv
    # module wants) so a decode failure names the ``encoding=`` option.
    raw = read_text_file(
        path, encoding=encoding, errors=errors, universal_newlines=False
    )
    # The csv module refuses a field over 128 KB unless told otherwise
    # (a process-wide setting, so it is only ever raised).
    _stdlib_csv.field_size_limit(max(_stdlib_csv.field_size_limit(), len(raw) + 1))
    if delimiter is None:
        delimiter = _sniff_delimiter(raw)
    reader = _stdlib_csv.reader(io.StringIO(raw, newline=""), delimiter=delimiter)
    rows = list(reader)

    table = _rows_to_markdown_table(rows)
    content = f"# {path.name}\n\n{table}\n"
    return Document(
        content=content,
        metadata={
            "source": str(path),
            "format": format_name,
            "row_count": max(len(rows) - 1, 0),  # excluding header
            "column_count": max((len(r) for r in rows), default=0),
            "delimiter": delimiter,
        },
    )


def load_csv(
    path: str | Path,
    *,
    encoding: str = DEFAULT_ENCODING,
    errors: str = "strict",
    delimiter: str | None = None,
) -> Document:
    """Load a delimited text file → markdown table.

    ``delimiter`` is detected from the file (comma, semicolon, tab or
    pipe) when not given; the one used is in
    ``metadata["delimiter"]``. ``encoding`` defaults to
    ``"utf-8-sig"`` (UTF-8, BOM stripped); ``errors`` is the codec
    error handler.
    """
    return _load_delimited(
        Path(path),
        delimiter=delimiter,
        format_name="csv",
        encoding=encoding,
        errors=errors,
    )


def load_tsv(
    path: str | Path,
    *,
    encoding: str = DEFAULT_ENCODING,
    errors: str = "strict",
) -> Document:
    """Load a tab-separated file → markdown table.

    ``encoding`` / ``errors`` as for :func:`load_csv`.
    """
    return _load_delimited(
        Path(path),
        delimiter="\t",
        format_name="tsv",
        encoding=encoding,
        errors=errors,
    )
