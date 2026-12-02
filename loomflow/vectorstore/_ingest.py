"""One-liner document ingest — load + chunk + add, in one call.

::

    from loomflow.vectorstore import index_document, index_directory, ChromaVectorStore

    store = ChromaVectorStore(embedder=..., persist_directory="./db")
    ids = await index_document("research.pdf", store)
    report = await index_directory("handbook/", store)

Unlike the ``from_texts`` / ``from_chunks`` *factories* (which build a
NEW store each call — a footgun if used in a loop), these ADD to the
store you pass, which is the right primitive for growing an index over
time.

**Indexing the same file again is safe.** A chunk's id is derived
from the file's absolute path and the chunk's position, so the second run
replaces the first instead of adding a copy. When the file has not
changed nothing is embedded at all; when it got shorter, the chunks
it no longer has are removed.

Free functions over the :class:`~loomflow.vectorstore.VectorStore`
Protocol rather than per-backend methods: they work against every
store unchanged, and the loader import — gated behind the optional
``loomflow[loader]`` extra — stays lazy (inside the call), so importing
this module never drags in the loader.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..loader.base import Chunk, Document
    from ..loader.chunking import Chunker
    from .base import VectorStore

_PROBE = 64  # ids per look-up when searching for leftover chunks


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _chunk_id(key: str, index: int) -> str:
    return f"doc_{_digest(key)[:20]}_{index:06d}"


def _document_key(document: Document) -> str:
    """What identifies a document across runs: its URL, or its file
    path made absolute (so ``doc.md`` and ``./doc.md`` are one file and
    ``doc.md`` in two folders are two). A document with no source is
    identified by its content."""
    source = str(document.metadata.get("source", ""))
    if not source:
        return "content:" + _digest(document.content)
    if "://" in source:
        return source
    try:
        return str(Path(source).resolve())
    except (OSError, ValueError):
        return source


async def index_chunks(
    document: Document,
    chunks: list[Chunk],
    store: VectorStore,
    *,
    skip_unchanged: bool = True,
) -> list[str]:
    """Add a document's ``chunks`` to ``store`` under stable ids.

    The building block of :func:`index_document`, for when you load
    and chunk yourself. Ids come from ``document.metadata["source"]``
    (a file path is made absolute first) and the chunk's position, so
    adding the same document again replaces its chunks; chunks left
    over from a longer earlier version are deleted. With
    ``skip_unchanged`` (the default) a document is not embedded again
    when every one of its chunks is already stored with the same
    content and metadata. Returns the document's chunk ids.

    ``chunks`` are not modified; the stored copies also carry
    ``document_hash`` and ``chunk_count``.
    """
    from ..loader.base import Chunk

    key = _document_key(document)
    ids = [_chunk_id(key, i) for i in range(len(chunks))]
    # One hash over everything that decides what gets stored.
    fingerprint = _digest(
        "\x1f".join(
            [
                document.content,
                *(
                    piece.content
                    + "\x1e"
                    + json.dumps(piece.metadata, sort_keys=True, default=str)
                    for piece in chunks
                ),
            ]
        )
    )
    stamped = [
        Chunk(
            content=piece.content,
            metadata={**piece.metadata, "document_hash": fingerprint, "chunk_count": len(chunks)},
        )
        for piece in chunks
    ]

    unchanged = False
    if skip_unchanged and ids:
        # Every chunk must be there (one deleted by hand is put back).
        unchanged = True
        for at in range(0, len(ids), _PROBE):
            batch = ids[at : at + _PROBE]
            stored = await store.get_by_ids(batch)
            if len(stored) != len(batch) or any(
                s.metadata.get("document_hash") != fingerprint for s in stored
            ):
                unchanged = False
                break
    if not unchanged and stamped:
        await store.add(stamped, ids=ids)

    # Chunks beyond the new end, from a longer earlier version.
    at = len(chunks)
    while True:
        probe = [_chunk_id(key, i) for i in range(at, at + _PROBE)]
        leftover = await store.get_by_ids(probe)
        if not leftover:
            break
        await store.delete(probe)
        at += _PROBE
    return ids


async def index_document(
    path: str | Path,
    store: VectorStore,
    *,
    chunker: Chunker | None = None,
    skip_unchanged: bool = True,
    **load_options: Any,
) -> list[str]:
    """Load ``path``, chunk it, and add the chunks to ``store``.

    Returns the document's chunk ids. ``path`` may also be an
    ``http(s)://`` URL. ``chunker`` defaults to
    :class:`~loomflow.loader.MarkdownChunker`, which fits the markdown
    every loader produces (tables and code blocks stay whole); pass
    ``RecursiveChunker`` / ``TokenChunker`` / ``SemanticChunker`` to
    override. Every chunk carries the document's metadata
    (``source``, ``format``, ``title`` …), its position in the text
    (``start_index`` / ``end_index``) and, for a PDF or a
    presentation, its ``page``.

    Indexing a file again replaces what the store holds for it, and
    an unchanged file is not embedded again (``skip_unchanged=False``
    forces it); see the module docstring. Other keywords go to the
    loader: ``index_document("scan.pdf", store, backend="docling")``.

    Raises :class:`ImportError` with an install hint when the loader
    extra isn't present.
    """
    try:
        from ..loader.chunking import achunk_document
        from ..loader.dispatch import aload, aload_url
    except ImportError as exc:  # pragma: no cover - extra not installed
        raise ImportError(
            "index_document needs the loader. "
            "Install with: pip install 'loomflow[loader]'."
        ) from exc

    # ``load`` (PDF / DOCX parsing) and ``chunker.split`` are
    # CPU-bound sync work — both run in a worker thread so the event
    # loop stays responsive during large-document ingest.
    is_url = isinstance(path, str) and str.startswith(path, ("http://", "https://"))
    if is_url:
        document = await aload_url(str(path), **load_options)
    else:
        document = await aload(path, **load_options)
    error = document.metadata.get("extraction_error")
    if error:  # the loader gave up on the file: don't index its placeholder
        raise ValueError(f"{path} could not be read: {error}")
    chunks = await achunk_document(document, chunker)
    return await index_chunks(document, chunks, store, skip_unchanged=skip_unchanged)


@dataclass
class IndexReport:
    """What :func:`index_directory` did."""

    #: source path → its chunk ids, for every file indexed.
    indexed: dict[str, list[str]] = field(default_factory=dict)
    #: source path → the error, for every file that could not be indexed.
    failed: dict[str, str] = field(default_factory=dict)

    @property
    def chunk_count(self) -> int:
        return sum(len(ids) for ids in self.indexed.values())


async def index_directory(
    path: str | Path,
    store: VectorStore,
    *,
    chunker: Chunker | None = None,
    skip_unchanged: bool = True,
    on_error: str = "warn",
    glob: str = "**/*",
    exclude: Sequence[str] = (),
    options: Mapping[str, Mapping[str, Any]] | None = None,
) -> IndexReport:
    """Index every supported file under ``path``.

    One file at a time: load, chunk, add. ``glob`` / ``exclude`` pick
    the files and ``options`` gives loader keywords per extension
    (``{".pdf": {"backend": "docling"}}``), as in
    :func:`~loomflow.loader.iter_dir`. A file that fails is recorded in
    the report's ``failed`` and, with ``on_error="warn"``, warned
    about; ``"skip"`` records it silently; ``"raise"`` stops at the
    first failure.

    Run it again after the folder changed: unchanged files are
    skipped, changed ones replaced. A file that was deleted keeps its
    chunks in the store; remove those with ``store.delete(ids)`` from
    an earlier report.
    """
    try:
        from ..loader.dispatch import iter_files
    except ImportError as exc:  # pragma: no cover - extra not installed
        raise ImportError(
            "index_directory needs the loader. "
            "Install with: pip install 'loomflow[loader]'."
        ) from exc
    import warnings

    if on_error not in ("warn", "skip", "raise"):
        raise ValueError("on_error must be 'warn', 'skip' or 'raise'")
    per_extension = {k.lower(): dict(v) for k, v in (options or {}).items()}
    report = IndexReport()
    for file in iter_files(path, glob=glob, exclude=exclude):
        try:
            report.indexed[str(file)] = await index_document(
                file,
                store,
                chunker=chunker,
                skip_unchanged=skip_unchanged,
                **per_extension.get(file.suffix.lower(), {}),
            )
        except Exception as exc:  # noqa: BLE001 — one bad file must not stop the batch
            if on_error == "raise":
                raise
            report.failed[str(file)] = f"{type(exc).__name__}: {exc}"
            if on_error == "warn":
                warnings.warn(
                    f"skipped {file}: {report.failed[str(file)]}", RuntimeWarning, stacklevel=2
                )
    return report
