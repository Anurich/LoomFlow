"""Load by file extension, a whole folder, or a URL.

::

    from loomflow.loader import load, load_dir, load_url

    doc = load("report.pdf")                    # → load_pdf
    doc = load("data.xlsx")                     # → load_excel
    docs = load_dir("handbook/")                # every supported file under it
    doc = load_url("https://example.com/post")  # fetch, then load

``aload`` / ``aload_dir`` / ``aload_url`` are the same calls for async
code: parsing is CPU work, so they run it in a worker thread.
"""

from __future__ import annotations

import codecs
import fnmatch
import re
import tempfile
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .base import Document
from .code import CODE_LANGUAGES, load_code, load_json
from .csv import load_csv, load_tsv
from .docx import load_docx
from .excel import load_excel
from .html import load_html
from .pdf import load_pdf
from .pptx import load_pptx
from .text import load_markdown, load_text

_DISPATCH: dict[str, Callable[..., Document]] = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".pptx": load_pptx,
    ".xlsx": load_excel,
    ".xlsm": load_excel,
    ".csv": load_csv,
    ".tsv": load_tsv,
    ".md": load_markdown,
    ".markdown": load_markdown,
    ".mdx": load_markdown,
    ".txt": load_text,
    ".text": load_text,
    ".rst": load_text,
    ".log": load_text,
    ".ini": load_text,
    ".cfg": load_text,
    ".html": load_html,
    ".htm": load_html,
    ".json": load_json,
    ".jsonl": load_json,
    ".ndjson": load_json,
    **dict.fromkeys(CODE_LANGUAGES, load_code),
}

#: The extensions :func:`load` understands.
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(_DISPATCH)

# Loaders that decode text themselves and so take ``encoding=`` /
# ``errors=``.
_TEXT_LOADERS = frozenset(
    {load_csv, load_tsv, load_markdown, load_text, load_html, load_json, load_code}
)


def load(
    path: str | Path,
    *,
    encoding: str | None = None,
    errors: str | None = None,
    **options: Any,
) -> Document:
    """Load a document by auto-detecting its format from the file
    extension.

    Supported: PDF, Word (``.docx``), PowerPoint (``.pptx``), Excel
    (``.xlsx`` / ``.xlsm``), ``.csv`` / ``.tsv``, markdown, plain
    text (``.txt``, ``.rst``, ``.log`` …), HTML, JSON / JSON Lines,
    and source code (``.py``, ``.ts``, ``.go`` … plus YAML / TOML /
    XML). :data:`SUPPORTED_EXTENSIONS` has the full list.

    ``encoding`` / ``errors`` apply to the text formats, which default
    to UTF-8 with a byte-order mark stripped; pass e.g.
    ``encoding="latin-1"``, or ``encoding="auto"`` to let the loader
    work it out. They are ignored for binary formats.

    Any other keyword goes to the format's own loader, e.g.
    ``load("scan.pdf", backend="docling")`` or
    ``load("page.html", main_content=False)``.

    Raises :class:`ValueError` for unknown extensions.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    loader = _DISPATCH.get(suffix)
    if loader is None:
        supported = ", ".join(sorted(_DISPATCH))
        raise ValueError(
            f"unsupported extension {suffix!r}; supported: {supported}"
        )
    if loader in _TEXT_LOADERS:
        if encoding is not None:
            options["encoding"] = encoding
        if errors is not None:
            options["errors"] = errors
    return loader(p, **options)


# ---------------------------------------------------------------------------
# A folder
# ---------------------------------------------------------------------------


def iter_files(
    path: str | Path, *, glob: str = "**/*", exclude: Sequence[str] = ()
) -> Iterator[Path]:
    """The files under ``path`` that :func:`load` can read, sorted;
    hidden files and folders and ``exclude`` patterns left out."""
    root = Path(path)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    for file in sorted(root.glob(glob)):
        relative = file.relative_to(root)
        if not file.is_file() or any(part.startswith(".") for part in relative.parts):
            continue
        if file.suffix.lower() not in _DISPATCH:
            continue
        name = relative.as_posix()
        if any(fnmatch.fnmatch(name, pattern) for pattern in exclude):
            continue
        yield file


def iter_dir(
    path: str | Path,
    *,
    glob: str = "**/*",
    exclude: Sequence[str] = (),
    on_error: str = "warn",
    options: Mapping[str, Mapping[str, Any]] | None = None,
    encoding: str | None = None,
    errors: str | None = None,
) -> Iterator[Document]:
    """Load every supported file under ``path``, one at a time.

    A generator: each file is parsed when you ask for the next
    document, so a large folder never sits in memory at once. Files
    come in sorted order. Hidden files and folders (a name starting
    with ``.``) and extensions :func:`load` doesn't know are skipped.

    ``glob``
        Which files to consider, relative to ``path`` (default: all,
        recursively). ``"*.pdf"`` is the top level only;
        ``"**/*.pdf"`` every level.
    ``exclude``
        Patterns to leave out, matched against the path relative to
        ``path`` (``"drafts/*"``, ``"*.tmp.md"``).
    ``on_error``
        What a file that fails to load does: ``"warn"`` (default)
        warns and moves on, ``"skip"`` moves on silently, ``"raise"``
        stops with the exception.
    ``options``
        Loader keywords per extension:
        ``{".pdf": {"backend": "docling"}}``.
    ``encoding`` / ``errors``
        For the text formats, as in :func:`load`.

    Each document's ``metadata["source"]`` is the file's path.
    """
    if on_error not in ("warn", "skip", "raise"):
        raise ValueError("on_error must be 'warn', 'skip' or 'raise'")
    per_extension = {k.lower(): dict(v) for k, v in (options or {}).items()}
    for file in iter_files(path, glob=glob, exclude=exclude):
        try:
            yield load(
                file,
                encoding=encoding,
                errors=errors,
                **per_extension.get(file.suffix.lower(), {}),
            )
        except Exception as exc:  # noqa: BLE001 — one bad file must not stop a batch
            if on_error == "raise":
                raise
            if on_error == "warn":
                warnings.warn(
                    f"skipped {file}: {type(exc).__name__}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )


def load_dir(path: str | Path, **kwargs: Any) -> list[Document]:
    """Load every supported file under ``path`` into a list. Takes the
    same options as :func:`iter_dir`, which does it lazily."""
    return list(iter_dir(path, **kwargs))


# ---------------------------------------------------------------------------
# A URL
# ---------------------------------------------------------------------------

_CONTENT_TYPES = {
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    "application/pdf": ".pdf",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/csv": ".csv",
    "text/tab-separated-values": ".tsv",
    "application/json": ".json",
    "application/x-ndjson": ".jsonl",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
}


def load_url(
    url: str,
    *,
    timeout: float = 30.0,
    max_bytes: int = 50 * 1024 * 1024,
    headers: Mapping[str, str] | None = None,
    **options: Any,
) -> Document:
    """Fetch ``url`` and load what it serves.

    The format comes from the response's ``Content-Type`` (falling
    back to the extension in the URL), so a web page, a PDF and a CSV
    all work. ``metadata["source"]`` is the URL.

    Only ``http://`` and ``https://`` are fetched. The download stops
    with :class:`ValueError` past ``max_bytes`` (50 MB by default).
    ``headers`` are sent with the request; other keywords go to the
    loader, as in :func:`load`.

    This fetches whatever address it is given. Don't pass it a URL
    that came from a model or a user without checking the host first:
    it would happily read an internal address.
    """
    import urllib.parse
    import urllib.request

    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"load_url fetches http(s) URLs only, got {url!r}")
    request = urllib.request.Request(  # noqa: S310 — scheme checked above
        url, headers={"User-Agent": "loomflow-loader", **(headers or {})}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        content_type = response.headers.get_content_type()
        charset = response.headers.get_content_charset()
        data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"{url} is larger than max_bytes={max_bytes}")

    suffix = _CONTENT_TYPES.get(content_type) or ""
    from_url = Path(urllib.parse.unquote(parsed.path)).suffix.lower()
    if content_type in ("text/plain", "application/octet-stream", "") or not suffix:
        # A generic type says nothing: trust a known extension.
        if from_url in _DISPATCH:
            suffix = from_url
        elif not suffix and content_type.startswith("text/"):
            suffix = ".txt"
    if not suffix:
        raise ValueError(
            f"{url} serves {content_type or 'an unknown type'}, which no loader reads"
        )
    if charset and _DISPATCH[suffix] in _TEXT_LOADERS:
        try:
            codecs.lookup(charset)
        except LookupError:
            pass  # a charset Python doesn't know: let the loader's default try
        else:
            options.setdefault("encoding", charset)

    with tempfile.TemporaryDirectory() as folder:
        stem = Path(urllib.parse.unquote(parsed.path)).stem or parsed.netloc
        name = re.sub(r"[^\w.-]+", "_", stem)[:80].strip("._")
        file = Path(folder) / f"{name or 'download'}{suffix}"
        file.write_bytes(data)
        document = load(file, **options)
    document.metadata["source"] = url
    return document


# ---------------------------------------------------------------------------
# Async
# ---------------------------------------------------------------------------


async def aload(path: str | Path, **kwargs: Any) -> Document:
    """:func:`load` in a worker thread, for async code."""
    import anyio.to_thread

    return await anyio.to_thread.run_sync(lambda: load(path, **kwargs))


async def aload_dir(path: str | Path, **kwargs: Any) -> list[Document]:
    """:func:`load_dir` in a worker thread, for async code."""
    import anyio.to_thread

    return await anyio.to_thread.run_sync(lambda: load_dir(path, **kwargs))


async def aload_url(url: str, **kwargs: Any) -> Document:
    """:func:`load_url` in a worker thread, for async code."""
    import anyio.to_thread

    return await anyio.to_thread.run_sync(lambda: load_url(url, **kwargs))
