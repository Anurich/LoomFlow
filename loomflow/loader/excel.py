"""Excel (.xlsx / .xlsm) loader → markdown.

Uses ``openpyxl`` (lazy import). Each sheet becomes a markdown
section with the sheet name as a ``##`` heading and the cell grid
as a markdown table. Empty rows / columns at the edges are
trimmed.

* **Hidden sheets** are skipped unless ``include_hidden=True``;
  their names are in ``metadata["hidden_sheets"]``.
* **Formulas** show the value Excel last saved for them. A workbook
  written by a program (never opened in Excel) has no saved values
  for any formula: its formula cells show the formula text
  (``=C2*2``) instead of coming out empty, and the loader warns once
  with the count. (When some formulas do have saved values, an empty
  one is a formula whose result is empty, and stays empty.)
* **Dates** without a time are written as ``2026-01-05``.

For very wide / tall sheets, the markdown output can balloon —
prefer pandas + tailored summarization for spreadsheets that
exceed an LLM's comfortable context. This loader is intended for
the common case (config sheets, lookup tables, structured records).
"""

from __future__ import annotations

import datetime as _dt
import warnings
from pathlib import Path
from typing import Any

from .base import Document


def _stringify(cell: Any) -> str:
    """Render a cell value as a markdown-table-safe string."""
    if cell is None:
        return ""
    if isinstance(cell, _dt.datetime):
        midnight = not (cell.hour or cell.minute or cell.second or cell.microsecond)
        s = cell.date().isoformat() if midnight else cell.isoformat(sep=" ")
    elif isinstance(cell, float):
        # 0.1 + 0.2 is stored as 0.30000000000000004: keep the 15
        # digits Excel does, whatever the size of the number.
        s = str(int(cell)) if cell.is_integer() and abs(cell) < 1e15 else repr(float(f"{cell:.15g}"))
    else:
        s = str(cell)
    return s.replace("|", "\\|").replace("\n", " ")


def _trim_empty_edges(
    rows: list[list[Any]],
) -> list[list[str]]:
    """Drop trailing all-empty rows and trailing empty columns."""
    string_rows = [
        [_stringify(c) for c in row] for row in rows
    ]
    # Trim trailing empty rows
    while string_rows and not any(
        c.strip() for c in string_rows[-1]
    ):
        string_rows.pop()
    if not string_rows:
        return []
    # Trim trailing empty columns
    max_meaningful = 0
    for row in string_rows:
        for i in range(len(row) - 1, -1, -1):
            if row[i].strip():
                max_meaningful = max(max_meaningful, i + 1)
                break
    if max_meaningful:
        string_rows = [row[:max_meaningful] for row in string_rows]
    else:
        string_rows = []
    return string_rows


def _rows_to_markdown_table(rows: list[list[str]]) -> str:
    if not rows:
        return "(empty)"
    width = max(len(row) for row in rows)
    header = rows[0] + [""] * (width - len(rows[0]))
    body = rows[1:]
    out = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in body:
        padded = row + [""] * (len(header) - len(row))
        out.append("| " + " | ".join(padded) + " |")
    return "\n".join(out)


def load_excel(
    path: str | Path,
    *,
    include_hidden: bool = False,
) -> Document:
    """Load an Excel workbook → markdown.

    Each visible sheet becomes ``## {sheet_name}`` with the cell grid
    as a markdown table. Formula cells show their saved values, or the
    formula text when the file holds none (see the module docstring).
    ``include_hidden=True`` also reads hidden sheets.

    Requires ``openpyxl``:
    ``pip install 'loomflow[loader-excel]'``.
    """
    try:
        import openpyxl  # type: ignore[import-not-found, import-untyped]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "openpyxl is not installed. "
            "Install with: pip install 'loomflow[loader-excel]'."
        ) from exc

    p = Path(path)
    wb = openpyxl.load_workbook(str(p), data_only=True, read_only=True)
    # The same cells as formulas, to tell "empty" from "formula whose
    # value was never saved".
    formulas = openpyxl.load_workbook(str(p), data_only=False, read_only=True)

    parts: list[str] = [f"# {p.stem}\n"]
    sheet_names: list[str] = []
    hidden: list[str] = []
    total_rows = 0
    unsaved = 0
    loaded: list[tuple[str, list[list[Any]], list[tuple[int, int, str]]]] = []
    computed = 0  # formula cells that do have a saved value
    for sheet in wb.worksheets:
        if sheet.sheet_state != "visible":
            hidden.append(sheet.title)
            if not include_hidden:
                continue
        sheet_names.append(sheet.title)
        rows = [list(r) for r in sheet.iter_rows(values_only=True)]
        formula_rows = formulas[sheet.title].iter_rows(values_only=True)
        empty: list[tuple[int, int, str]] = []
        for r, (row, formula_row) in enumerate(zip(rows, formula_rows, strict=False)):
            for i, (value, formula) in enumerate(zip(row, formula_row, strict=False)):
                if isinstance(formula, str) and formula.startswith("="):
                    if value is None:
                        empty.append((r, i, formula))
                    else:
                        computed += 1
        loaded.append((sheet.title, rows, empty))

    for title, rows, empty in loaded:
        if not computed:  # nothing was ever calculated: show the formulas
            for r, i, formula in empty:
                rows[r][i] = formula
                unsaved += 1
        trimmed = _trim_empty_edges(rows)
        total_rows += max(len(trimmed) - 1, 0)
        parts.append(f"## {title}\n")
        if not trimmed:
            parts.append("(empty)\n")
            continue
        parts.append(_rows_to_markdown_table(trimmed))
        parts.append("")

    wb.close()
    formulas.close()
    if unsaved:
        warnings.warn(
            f"{p}: {unsaved} formula cell(s) have no saved value, so the "
            "formula text is shown instead. Open and save the workbook in "
            "Excel (or LibreOffice) to store the computed values.",
            stacklevel=2,
        )
    return Document(
        content="\n".join(parts).rstrip() + "\n",
        metadata={
            "source": str(p),
            "format": "xlsx",
            "sheet_count": len(sheet_names),
            "sheet_names": sheet_names,
            "hidden_sheets": hidden,
            "row_count": total_rows,
        },
    )
