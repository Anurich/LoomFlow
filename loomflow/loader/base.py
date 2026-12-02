"""Core types for the loader: :class:`Document` and :class:`Chunk`.

Every loader normalizes its source format to a :class:`Document`
whose ``content`` is markdown text and whose ``metadata`` carries
provenance (source path, MIME type, page / sheet count, etc.).
The chunkers in :mod:`loomflow.loader.chunking` consume the
``content`` and produce :class:`Chunk` objects with their own
metadata pointing back at the source.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Document:
    """A loaded document, normalized to markdown.

    ``content``
        The full markdown text. Loaders produce reasonable
        markdown: PDF / DOCX preserve headings + paragraphs; Excel
        / CSV become markdown tables; HTML preserves heading +
        paragraph + list structure.

    ``metadata``
        Free-form dict with at least:

        * ``source`` — the source file path (str)
        * ``format`` — the source format (``"pdf"``, ``"docx"``,
            ``"xlsx"``, ``"csv"``, ``"tsv"``, ``"md"``, ``"txt"``,
            ``"html"``)

        Format-specific keys may be present (``"page_count"`` for
        PDFs, ``"sheet_names"`` for Excel, ``"row_count"`` for CSV,
        etc.).
    """

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.content)


@dataclass
class Chunk:
    """One piece of a chunked document.

    ``content`` is a substring of the source document's content
    (with possible cleanup — trimmed whitespace, etc.).
    ``metadata`` carries:

    * ``source`` — pass-through from the parent :class:`Document`
    * ``index`` — zero-based chunk index in the source
    * ``chunk_size`` — actual length of ``content`` (chars)
    * Strategy-specific keys (e.g. ``headers`` from
      :class:`MarkdownChunker`, ``token_count`` from
      :class:`TokenChunker`).
    """

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.content)


#: Default text encoding for the text-based loaders: UTF-8, with a
#: leading byte-order mark (as Excel and Notepad write) stripped.
DEFAULT_ENCODING = "utf-8-sig"


def _decode_auto(data: bytes, path: Path) -> str:
    """Decode ``data`` without being told its encoding.

    A byte-order mark decides; otherwise UTF-8 is tried first (text
    in another encoding is almost never valid UTF-8), then Windows-1252
    and finally Latin-1, which accepts any byte. A fallback is a guess,
    so it warns and names the encoding it used.
    """
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    import warnings

    for guess in ("cp1252", "latin-1"):
        try:
            text = data.decode(guess)
        except UnicodeDecodeError:
            continue
        warnings.warn(
            f"{path} is not UTF-8; read as {guess!r} (a guess). Pass "
            "encoding= with the file's real encoding to be sure.",
            stacklevel=4,
        )
        return text
    raise AssertionError("latin-1 decodes any byte")  # pragma: no cover


def read_text_file(
    path: Path,
    *,
    encoding: str = DEFAULT_ENCODING,
    errors: str = "strict",
    universal_newlines: bool = True,
) -> str:
    """Read a text file for a loader.

    The default ``utf-8-sig`` reads plain UTF-8 and drops a BOM if
    there is one. A file in another encoding raises
    :class:`UnicodeDecodeError` whose message names the way out:
    pass ``encoding=`` (``"latin-1"``, ``"cp1252"``, ``"utf-16"`` …),
    ``encoding="auto"`` to let the loader work it out (UTF-8, UTF-16
    by its byte-order mark, else Windows-1252 with a warning), or
    ``errors="replace"``.

    ``universal_newlines=False`` keeps CRLF / CR line endings as
    they are (the csv module does its own line handling).
    """
    data = path.read_bytes()
    if encoding == "auto":
        text = _decode_auto(data, path)
    else:
        try:
            text = data.decode(encoding, errors)
        except UnicodeDecodeError as exc:
            raise UnicodeDecodeError(
                exc.encoding,
                exc.object,
                exc.start,
                exc.end,
                f"{exc.reason} — {path} is not valid {encoding!r} text. Pass "
                "encoding= with the file's real encoding (e.g. "
                "encoding='latin-1' or 'cp1252'), encoding='auto' to let "
                "the loader guess, or errors='replace' to substitute the "
                "undecodable bytes",
            ) from exc
    # ``utf-8-sig`` strips the BOM itself; cover an explicit "utf-8".
    text = text.removeprefix("\ufeff")
    if universal_newlines:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text
