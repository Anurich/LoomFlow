"""Local-disk :class:`Workspace` backend.

Layout per user_id partition (the anonymous bucket is ``_anon``; user
ids map to directory names injectively — path-safe ids are used
verbatim, anything else is percent-encoded, so two distinct ids never
share a partition)::

    <root>/<user_id>/
        WORKSPACE.md            ← auto-regenerated index
        seeds/                  ← read-only user-provided refs (optional)
        notes/<author>/<slug>.md
        .loom/audit.jsonl       ← reserved for future audit hook

Slugs are ``<NNN>-<slugified-title>`` where ``NNN`` is a per-author
zero-padded counter that survives across writes within the same run.
Counters live on disk (in the existing file count) so cross-run
reuse keeps numbering monotonic.

Write atomicity:

* Note files are written to a temp file in the same dir and
  ``Path.replace()``'d into place — atomic on POSIX, mostly atomic
  on Windows.
* ``WORKSPACE.md`` is regenerated after every write using the same
  temp-file + replace pattern.

Every change — picking a slug and creating its file, reading a note
and writing it back, regenerating the index — runs under an
``anyio.Lock`` plus a lock file in the partition
(``.loom/workspace.lock``), so several workspace objects or processes
can share one directory: they never pick the same slug, undo each
other's changes or drop each other's notes from the index. (Where the
filesystem has no file locks, only the ``anyio.Lock`` applies.)

A note file that can't be parsed (edited by hand, cut short) is left
out of listings and searches with a logged warning. Per-author
counters and parsed notes are cached in memory (keyed by
``(mtime_ns, size)``) so repeated reads / writes don't re-walk and
re-parse the whole tree.

Text encoding is FORCED to UTF-8 on every read and write. The
``Path.read_text`` / ``write_text`` defaults pick up the system
locale codec — on Windows that's ``cp1252`` ("charmap"), which
can't encode many of the Unicode characters models like to emit
(``≥``, em-dashes, smart quotes, ...). Forcing UTF-8 here means
the same notebook works identically across Windows, macOS, and
Linux hosts, and notebooks created on one platform are readable
on another.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sys
import uuid
import warnings
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import IO, TYPE_CHECKING

import anyio

from ._common import apply_relevance_boost as _apply_relevance_boost
from ._common import cosine_similarity as _cosine
from ._common import drain_citations as _drain_citations
from ._common import (
    extract_lede,
    note_from_frontmatter,
    one_line,
    parse_note_file,
    render_note_file,
    render_workspace_index,
    slugify_title,
    summary_from_note,
)
from ._common import log_citation as _log_citation
from ._common import rrf_fuse as _rrf_fuse
from ._common import score_bm25 as _score_bm25
from ._common import score_semantic as _score_semantic
from .types import (
    Note,
    NoteKind,
    NoteMatch,
    NoteSummary,
    NoteVersion,
    PruneResult,
    WorkspaceMembership,
)

if TYPE_CHECKING:
    # Only needed for type annotations. Imports are deferred under
    # TYPE_CHECKING because:
    #   1. ``from __future__ import annotations`` makes every annotation
    #      a string at runtime, so these don't need to be resolvable
    #      at import time.
    #   2. Importing ``Tool`` eagerly would pull in the ``tools``
    #      subpackage just to type one return annotation. Worth
    #      the deferred-import pattern.
    #   3. ``Embedder`` is used only when the optional ``embedder=``
    #      ctor param is wired; lazy-import keeps the workspace
    #      module light.
    from ..core.protocols import Embedder
    from ..tools.registry import Tool

_log = logging.getLogger(__name__)

INDEX_FILENAME = "WORKSPACE.md"
NOTES_DIR = "notes"
SEEDS_DIR = "seeds"
LOOM_META_DIR = ".loom"
LOCK_FILENAME = "workspace.lock"
# Directory for runs with no ``user_id``. Reserved: no user id can
# map to it (see ``_sanitise_user_id``).
ANON_BUCKET = "_anon"


def _read_utf8(path: Path) -> str:
    """Read a text file as UTF-8, regardless of system locale.

    Used inside ``anyio.to_thread.run_sync(...)`` because
    ``run_sync(func, *args)`` doesn't forward kwargs in all anyio
    versions — wrapping the kwarg in a positional helper keeps
    the callsites simple while forcing the codec.
    """
    return path.read_text(encoding="utf-8")


def _write_utf8(path: Path, content: str) -> None:
    """Write text as UTF-8, regardless of system locale.

    On Windows the default ``Path.write_text`` uses ``cp1252``
    ("charmap"), which can't encode many of the Unicode characters
    models routinely emit (``≥``, em-dashes, smart quotes,
    arrows, emoji). Forcing UTF-8 here means notebooks stay
    portable across Windows / macOS / Linux hosts.
    """
    path.write_text(content, encoding="utf-8")


def _replace_utf8(dest: Path, content: str) -> None:
    """Write ``dest`` as a whole: to a temp file of its own beside it,
    then renamed into place."""
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.tmp")
    try:
        _write_utf8(tmp, content)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _try_file_lock(fh: IO[bytes]) -> bool:
    """Take the exclusive lock on ``fh`` without waiting; ``False``
    when another holder has it. Closing ``fh`` releases it."""
    try:
        if sys.platform == "win32":
            import msvcrt

            # A byte past the content, which stays readable.
            fh.seek(1 << 20)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        # Held by another; any other error means this filesystem has no
        # file locks, and the change goes on without one.
        return not isinstance(
            exc, PermissionError if sys.platform == "win32" else BlockingIOError
        )
    return True


# Subdir name under each note's parent that holds revision history.
# Excluded from `_walk_note_files` so historical revisions never
# appear in `list_notes` / `search_notes` / index renders.
HISTORY_DIR = ".history"


class LocalDiskWorkspace:
    """File-backed :class:`Workspace` with a per-user partition.

    Construct via :meth:`__init__` with an absolute path, or via
    one of the classmethod sugar constructors:

    * :meth:`temp` — fresh temp directory; auto-cleaned on
      :meth:`aclose` when ``cleanup=True``.
    * :meth:`open` — open or create at a fixed path; never cleans
      up (the user owns the directory).
    """

    def __init__(
        self,
        root: str | Path,
        *,
        seed_paths: Iterable[str | Path] | None = None,
        cleanup_on_close: bool = False,
        embedder: Embedder | None = None,
    ) -> None:
        self._root = Path(root).expanduser().resolve()
        self._legacy_warned: set[str] = set()
        self._root.mkdir(parents=True, exist_ok=True)
        self._cleanup_on_close = cleanup_on_close
        # One lock for index regeneration AND for note writes /
        # history snapshots. Renaming the old ``_index_lock`` to
        # ``_write_lock`` would break subclasses; keep the old
        # name as the canonical write lock. Concurrent updates of
        # the same slug now correctly serialise behind this.
        self._index_lock = anyio.Lock()
        # What this object last wrote to each partition's lock file.
        # Other content means another object changed the partition since
        # and the index cache below is out of date.
        self._stamps: dict[Path, str] = {}
        self._unreadable: set[Path] = set()  # notes warned about
        # Parsed-note cache keyed by path → ((mtime_ns, size), Note).
        # read_note / list_notes / search_notes / index regeneration
        # all funnel through ``_load_note``; without this every call
        # re-read and re-parsed the entire tree. Entries self-
        # invalidate when the file's (mtime_ns, size) key changes.
        self._note_cache: dict[Path, tuple[tuple[int, int], Note]] = {}
        # Per-author next-slug counter cache (author root → highest
        # counter handed out). First write per author scans the disk
        # once; subsequent writes increment in memory. Counters are
        # monotonic, so the cache never needs invalidating on
        # deletes — a too-high counter is always safe.
        self._counter_cache: dict[Path, int] = {}
        # Per-partition index entries (user root → (author, slug) →
        # NoteSummary) so ``_regenerate_index`` patches one entry
        # per write instead of re-reading every note.
        self._index_cache: dict[
            Path, dict[tuple[str, str], NoteSummary]
        ] = {}
        # Optional embedder for semantic search. When set, every
        # write_note also computes + persists an embedding sidecar;
        # search_notes uses cosine similarity (or hybrid RRF) when
        # mode allows. Default ``None`` preserves BM25-only behavior.
        self._embedder = embedder
        if seed_paths is not None:
            self._copy_seeds(seed_paths)

    # ---- constructors ----------------------------------------------------

    @classmethod
    def temp(
        cls,
        *,
        prefix: str = "loom-workspace-",
        seed_paths: Iterable[str | Path] | None = None,
        cleanup: bool = True,
    ) -> LocalDiskWorkspace:
        """Build a fresh temp-directory workspace.

        ``cleanup=True`` (the default) wipes the directory on
        :meth:`aclose`. Pass ``cleanup=False`` to keep the
        directory for post-run inspection.
        """
        import tempfile

        path = Path(tempfile.mkdtemp(prefix=prefix))
        return cls(
            path,
            seed_paths=seed_paths,
            cleanup_on_close=cleanup,
        )

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        seed_paths: Iterable[str | Path] | None = None,
    ) -> LocalDiskWorkspace:
        """Open or create a workspace at ``path``. Never auto-cleans."""
        return cls(path, seed_paths=seed_paths, cleanup_on_close=False)

    # ---- properties ------------------------------------------------------

    @property
    def root(self) -> Path:
        """Absolute path to the workspace root."""
        return self._root

    # ---- internal layout helpers ----------------------------------------

    @asynccontextmanager
    async def _locked(self, user_id: str | None) -> AsyncIterator[IO[bytes]]:
        """Hold one partition for a change, against this object's other
        tasks and every other object or process using the directory.
        Yields the open lock file."""
        path = self._user_root(user_id) / LOOM_META_DIR / LOCK_FILENAME
        async with self._index_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a+b") as fh:
                # Polled, not waited for in a worker thread: waiting
                # threads could leave the holder none to finish with.
                while not _try_file_lock(fh):  # noqa: ASYNC110
                    await anyio.sleep(0.005)
                yield fh

    def _user_root(self, user_id: str | None) -> Path:
        # Anonymous bucket goes in ``_anon`` so paths are deterministic
        # and don't collide with named users.
        # ``_sanitise_user_id`` is injective, so two distinct ids can
        # never share a partition (and no id can name the anonymous
        # bucket or the shared ``seeds/`` dir).
        if not user_id:
            return self._root / ANON_BUCKET
        name = _sanitise_user_id(user_id)
        self._warn_legacy_partition(user_id, name)
        return self._root / name

    def _warn_legacy_partition(self, user_id: str, name: str) -> None:
        # Before 0.21 unsafe characters became ``_``, so
        # ``alice@example.com`` lived in ``alice_example.com``. That
        # folder may also hold another id's notes, so it's never
        # adopted automatically: say once how to move it.
        legacy = _PATH_UNSAFE.sub("_", user_id)
        if legacy == name or user_id in self._legacy_warned:
            return
        self._legacy_warned.add(user_id)
        if (self._root / legacy).is_dir() and not (self._root / name).exists():
            warnings.warn(
                f"workspace notes for user id {user_id!r} were stored in "
                f"{legacy!r} by older versions and now live in {name!r}. "
                f"If that folder belongs to this user only, rename it: "
                f"{self._root / legacy} -> {self._root / name}",
                UserWarning,
                stacklevel=3,
            )

    def _notes_dir(
        self,
        user_id: str | None,
        author: str,
        namespace: str | None = None,
    ) -> Path:
        """Per-author notes dir, optionally scoped to a namespace.

        Path shape:

        * ``namespace is None``: ``<root>/<user>/notes/<author>/`` —
          the v0.9 layout, preserved for back-compat.
        * ``namespace`` set: ``<root>/<user>/notes/<author>/<namespace>/``
          — files under a sub-bucket. Counter for slug numbering is
          still author-global (NOT reset per namespace) so a slug
          uniquely identifies a note within an author across
          namespaces.
        """
        base = self._user_root(user_id) / NOTES_DIR / _sanitise_author(author)
        if namespace:
            return base / _sanitise_author(namespace)
        return base

    def _index_path(self, user_id: str | None) -> Path:
        return self._user_root(user_id) / INDEX_FILENAME

    # ---- seeds -----------------------------------------------------------

    def _copy_seeds(self, seed_paths: Iterable[str | Path]) -> None:
        """Drop pre-existing reference docs into ``seeds/`` for
        agents to read. Copied at construction time; agents do NOT
        write to ``seeds/`` (it's read-only by convention)."""
        seeds_root = self._root / SEEDS_DIR
        seeds_root.mkdir(parents=True, exist_ok=True)
        for src in seed_paths:
            src_path = Path(src).expanduser().resolve()
            if not src_path.exists():
                continue
            dest = seeds_root / src_path.name
            if src_path.is_dir():
                shutil.copytree(src_path, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(src_path, dest)

    # ---- write paths -----------------------------------------------------

    async def write_note(
        self,
        *,
        author: str,
        title: str,
        body: str,
        kind: NoteKind = "finding",
        tags: list[str] | None = None,
        user_id: str | None = None,
        run_id: str | None = None,
        namespace: str | None = None,
        answered: bool | None = None,
        parent_slug: str | None = None,
    ) -> Note:
        # The author's slug counter is GLOBAL across namespaces —
        # walking the bare author dir (no namespace) gives the max
        # NNN seen anywhere under that author. This keeps slugs
        # globally unique within ``(user_id, author)``, simplifying
        # the in-memory dict key and any future "find by slug
        # without namespace hint" lookups.
        title = one_line(title)
        tags = [one_line(t) for t in tags or []]
        author_root = self._notes_dir(user_id, author, namespace=None)
        author_root.mkdir(parents=True, exist_ok=True)
        ns_dir = self._notes_dir(user_id, author, namespace=namespace)
        ns_dir.mkdir(parents=True, exist_ok=True)
        slug_frag = slugify_title(title)
        # Counter computation + file creation happen under the write
        # lock: without it, two concurrent writers could compute the
        # same counter and the second ``os.replace`` would silently
        # clobber the first note.
        async with self._locked(user_id):
            counter = self._next_counter_across_namespaces(author_root)
            slug = f"{counter:03d}-{slug_frag}"
            dest = ns_dir / f"{slug}.md"
            # Numbers are per author, but notes are read by slug alone:
            # skip one that any note of the partition already has,
            # whether another author's or written by another workspace
            # object since the counter was cached.
            while await anyio.to_thread.run_sync(
                self._slug_taken, user_id, slug
            ):
                counter += 1
                self._counter_cache[author_root] = counter
                slug = f"{counter:03d}-{slug_frag}"
                dest = ns_dir / f"{slug}.md"
            now = datetime.now(UTC)
            note = Note(
                slug=slug,
                author=author,
                title=title,
                body=body,
                kind=kind,
                tags=list(tags or []),
                created_at=now,
                updated_at=now,
                user_id=user_id,
                run_id=run_id,
                namespace=namespace,
                answered=answered,
                parent_slug=parent_slug,
            )
            await self._write_note_atomic(dest, note)
            await self._maybe_write_embedding(dest, note)
        await self._regenerate_index(user_id, changed=[note])
        return note

    async def update_note(
        self,
        *,
        author: str,
        slug: str,
        body: str,
        tags: list[str] | None = None,
        user_id: str | None = None,
        mark_answered: str | None = None,
    ) -> Note:
        # Read and written back under one lock, so a change made by
        # someone else in between is never undone.
        async with self._locked(user_id):
            updated = await self._update_note_locked(
                author=author,
                slug=slug,
                body=body,
                tags=tags,
                user_id=user_id,
                mark_answered=mark_answered,
            )
        await self._regenerate_index(user_id, changed=[updated])
        return updated

    async def _update_note_locked(
        self,
        *,
        author: str,
        slug: str,
        body: str,
        tags: list[str] | None,
        user_id: str | None,
        mark_answered: str | None,
    ) -> Note:
        note_path = self._find_note_path_any_author(user_id, author, slug)
        if note_path is None:
            raise FileNotFoundError(
                f"note {slug!r} not found under author {author!r}"
            )
        existing = await self._load_note(note_path)
        # The ``mark_answered`` cross-author carve-out: any agent
        # can flip ``answered=True`` + ``answered_by=<slug>`` on a
        # question they didn't author. This is the single
        # exception to the "author owns updates" rule and is
        # documented in the protocol. All OTHER fields stay the
        # asker's property.
        if mark_answered is not None and existing.author != author:
            # Cross-author mark — preserve original body + tags,
            # only update the answered flags. Write a history
            # snapshot anyway so the answered transition is
            # auditable.
            await self._snapshot_history(note_path, existing, user_id=user_id)
            updated = existing.model_copy(
                update={
                    "answered": True,
                    "answered_by": mark_answered,
                    "updated_at": datetime.now(UTC),
                }
            )
            await self._write_note_atomic(note_path, updated)
            await self._maybe_write_embedding(note_path, updated)
            return updated
        if existing.author != author:
            raise PermissionError(
                f"agent {author!r} cannot update note {slug!r} "
                f"owned by {existing.author!r}"
            )
        # Normal author update: snapshot prior body before
        # overwriting (under the lock, so concurrent updates get
        # distinct version numbers).
        await self._snapshot_history(note_path, existing, user_id=user_id)
        update_dict: dict[str, object] = {
            "body": body,
            "tags": (
                [one_line(t) for t in tags]
                if tags is not None
                else list(existing.tags)
            ),
            "updated_at": datetime.now(UTC),
        }
        if mark_answered is not None:
            update_dict["answered"] = True
            update_dict["answered_by"] = mark_answered
        updated = existing.model_copy(update=update_dict)
        await self._write_note_atomic(note_path, updated)
        await self._maybe_write_embedding(note_path, updated)
        return updated

    async def archive_note(
        self,
        *,
        author: str,
        slug: str,
        user_id: str | None = None,
    ) -> Note:
        async with self._locked(user_id):
            note_path = self._find_note_path_any_author(user_id, author, slug)
            if note_path is None:
                raise FileNotFoundError(
                    f"note {slug!r} not found under author {author!r}"
                )
            existing = await self._load_note(note_path)
            if existing.author != author:
                raise PermissionError(
                    f"agent {author!r} cannot archive note {slug!r} "
                    f"owned by {existing.author!r}"
                )
            archived = existing.model_copy(
                update={
                    "archived_at": datetime.now(UTC),
                    "updated_at": datetime.now(UTC),
                }
            )
            # No history snapshot for archive — archiving is metadata-
            # only, the body doesn't change.
            await self._write_note_atomic(note_path, archived)
        await self._regenerate_index(user_id, changed=[archived])
        return archived

    async def list_versions(
        self,
        slug: str,
        *,
        author: str,
        user_id: str | None = None,
    ) -> list[NoteVersion]:
        if not _is_safe_slug(slug):
            return []
        history_dir = self._history_dir(user_id, author, slug)
        if not history_dir.exists():
            return []
        out: list[NoteVersion] = []
        for path in sorted(history_dir.iterdir()):
            if not path.is_file() or path.suffix != ".md":
                continue
            try:
                version = int(path.stem)
            except ValueError:
                continue
            text = await anyio.to_thread.run_sync(_read_utf8, path)
            fm, body = parse_note_file(text)
            note = note_from_frontmatter(fm, body)
            out.append(
                NoteVersion(
                    slug=slug,
                    author=author,
                    version=version,
                    created_at=note.updated_at,
                    body_preview=extract_lede(note.body),
                )
            )
        return out

    async def read_version(
        self,
        slug: str,
        version: int,
        *,
        author: str,
        user_id: str | None = None,
    ) -> Note | None:
        if not _is_safe_slug(slug) or version < 0:
            return None
        history_dir = self._history_dir(user_id, author, slug)
        path = history_dir / f"{version:04d}.md"
        if not path.exists():
            return None
        text = await anyio.to_thread.run_sync(_read_utf8, path)
        fm, body = parse_note_file(text)
        note = note_from_frontmatter(fm, body)
        _log_citation(slug)
        return note

    async def attribute_outcome(
        self,
        *,
        success: bool,
        slugs: list[str] | None = None,
        user_id: str | None = None,
    ) -> int:
        # Explicit slugs (from RunResult.cited_slugs) win — that's
        # the reliable post-run path. Fall back to draining the
        # contextvar only when no slugs were passed (in-run case).
        cited = set(slugs) if slugs is not None else _drain_citations()
        if not cited:
            return 0
        now = datetime.now(UTC)
        updated = 0
        patched_notes: list[Note] = []
        # Citations don't carry author identity, so notes must be
        # found across authors. ONE walk of the notes tree builds a
        # slug -> path map reused for every cited slug — the old
        # per-slug ``rglob`` re-walked the whole tree N times.
        paths_by_slug: dict[str, Path] = {}
        for p in self._walk_note_files(user_id):
            paths_by_slug.setdefault(p.stem, p)
        cited_paths = [paths_by_slug[s] for s in cited if s in paths_by_slug]
        if not cited_paths:
            return 0
        async with self._locked(user_id):
            for path in cited_paths:
                existing = await self._try_load_note(path)
                if existing is None:
                    continue
                patched = existing.model_copy(
                    update={
                        "cited_count": existing.cited_count + 1,
                        "success_count": (
                            existing.success_count + 1 if success
                            else existing.success_count
                        ),
                        "last_cited_at": now,
                    }
                )
                # Write in-place — citation update is not a "user edit"
                # so we don't snapshot history.
                await self._write_note_atomic(path, patched)
                patched_notes.append(patched)
                updated += 1
        if updated:
            await self._regenerate_index(user_id, changed=patched_notes)
        return updated

    async def prune(
        self,
        *,
        older_than: timedelta | None = None,
        min_cited_count: int = 1,
        keep_kinds: list[NoteKind] | None = None,
        keep_last_versions: int | None = None,
        user_id: str | None = None,
    ) -> PruneResult:
        now = datetime.now(UTC)
        keep_kind_set = set(keep_kinds or [])
        notes_deleted = 0
        notes_kept = 0
        versions_deleted = 0
        async with self._locked(user_id):
            for path in self._walk_note_files(user_id):
                note = await self._try_load_note(path)
                if note is None:
                    continue
                if _should_prune(
                    note,
                    now=now,
                    older_than=older_than,
                    min_cited_count=min_cited_count,
                    keep_kind_set=keep_kind_set,
                ):
                    # Hard-delete the note file + its embedding
                    # sidecar + its entire history dir.
                    await anyio.to_thread.run_sync(path.unlink, True)
                    self._note_cache.pop(path, None)
                    sidecar = path.with_suffix(".embedding.json")
                    await anyio.to_thread.run_sync(sidecar.unlink, True)
                    hist = self._history_dir(
                        user_id, note.author, note.slug
                    )
                    if hist.exists():
                        await anyio.to_thread.run_sync(
                            shutil.rmtree, str(hist), True
                        )
                    notes_deleted += 1
                else:
                    notes_kept += 1
                    # Surviving note: optionally trim its history
                    # to the most recent N revisions.
                    if keep_last_versions is not None:
                        versions_deleted += await self._trim_history(
                            user_id, note.author, note.slug,
                            keep_last_versions,
                        )
        if notes_deleted:
            # Full rebuild (changed=None) — deletes are cheaper to
            # re-scan than to patch entry-by-entry.
            await self._regenerate_index(user_id)
        return PruneResult(
            notes_deleted=notes_deleted,
            versions_deleted=versions_deleted,
            notes_kept=notes_kept,
        )

    async def _trim_history(
        self,
        user_id: str | None,
        author: str,
        slug: str,
        keep_last: int,
    ) -> int:
        """Delete all but the most recent ``keep_last`` revision
        files for one note. Returns the count deleted."""
        history_dir = self._history_dir(user_id, author, slug)
        if not history_dir.exists():
            return 0
        versioned: list[tuple[int, Path]] = []
        for p in history_dir.iterdir():
            if not p.is_file() or p.suffix != ".md":
                continue
            try:
                versioned.append((int(p.stem), p))
            except ValueError:
                continue
        if len(versioned) <= keep_last:
            return 0
        versioned.sort(key=lambda t: t[0])
        to_delete = versioned[: len(versioned) - keep_last]
        for _, p in to_delete:
            await anyio.to_thread.run_sync(p.unlink, True)
        return len(to_delete)

    def _history_dir(
        self, user_id: str | None, author: str, slug: str
    ) -> Path:
        # History lives under the AUTHOR root (not namespaced) so
        # `read_version`/`list_versions` work regardless of which
        # namespace the live note is in. Single source of truth
        # per (user, author, slug).
        #
        # ``slug`` is model-controlled: refuse anything that isn't a
        # single plain path segment so it can't climb out of the
        # caller's partition.
        if not _is_safe_slug(slug):
            raise ValueError(f"invalid note slug {slug!r}")
        return (
            self._notes_dir(user_id, author, namespace=None)
            / HISTORY_DIR
            / slug
        )

    async def _snapshot_history(
        self,
        live_path: Path,
        note: Note,
        *,
        user_id: str | None = None,
    ) -> None:
        """Copy the live note body to the next version file in
        ``<author>/.history/<slug>/NNNN.md`` before overwriting.

        Counter is monotonic per-slug; zero-padded to 4 digits so
        agents on long-running tasks can hit 1000+ revisions
        without collision. Caller must hold the index lock.

        ``user_id`` is the CALLER's partition — never the value
        stored in the note's frontmatter, which is file content and
        must not steer where history is written.
        """
        history_dir = self._history_dir(user_id, note.author, note.slug)
        history_dir.mkdir(parents=True, exist_ok=True)
        # Find the highest existing version number; next = +1.
        existing_max = 0
        for p in history_dir.iterdir():
            if not p.is_file() or p.suffix != ".md":
                continue
            try:
                n = int(p.stem)
            except ValueError:
                continue
            existing_max = max(existing_max, n)
        next_version = existing_max + 1
        dest = history_dir / f"{next_version:04d}.md"
        # Copy the live file's CURRENT content to the version slot.
        # We can't render(note) here because the caller might have
        # already mutated `note` — copy the existing file bytes.
        content = await anyio.to_thread.run_sync(_read_utf8, live_path)
        await anyio.to_thread.run_sync(_write_utf8, dest, content)

    def _find_note_path(
        self, user_id: str | None, author: str, slug: str
    ) -> Path | None:
        """Locate a note's live .md file, regardless of namespace.

        Walks the author's notes dir (excluding ``.history`` /
        ``.embeddings``) looking for ``<slug>.md``. Returns the
        first match or None. Cheap because each author has a
        small subtree.

        ``slug`` is model-controlled, so it is never interpolated
        into a glob pattern or a path: slugs containing separators,
        ``..`` or glob metacharacters match nothing, candidates are
        compared by exact stem, and the match must resolve inside
        the caller's own tenant partition (defence in depth against
        symlinks planted in the tree).
        """
        if not _is_safe_slug(slug):
            return None
        author_root = self._notes_dir(user_id, author, namespace=None)
        if not author_root.exists():
            return None
        partition = self._user_root(user_id).resolve()
        for p in author_root.rglob("*.md"):
            if p.stem != slug or not p.is_file() or _is_in_meta_dir(p):
                continue
            if not p.resolve().is_relative_to(partition):
                continue
            return p
        return None

    def _find_note_path_any_author(
        self, user_id: str | None, author: str, slug: str
    ) -> Path | None:
        """The caller's own note with this slug, else another
        author's (the first match, as :meth:`read_note` finds it).

        ``update_note`` and ``archive_note`` need the note even when
        ``author`` doesn't own it: to apply the ``mark_answered``
        carve-out, or to refuse with ``PermissionError`` rather than
        report the note missing. Same safety checks as
        :meth:`_find_note_path`.
        """
        own = self._find_note_path(user_id, author, slug)
        if own is not None or not _is_safe_slug(slug):
            return own
        partition = self._user_root(user_id).resolve()
        for p in self._walk_note_files(user_id):
            if p.stem == slug and p.resolve().is_relative_to(partition):
                return p
        return None

    def _next_counter_across_namespaces(self, author_root: Path) -> int:
        """Highest ``NNN-`` prefix seen anywhere under the author
        root, across every namespace. +1. Excludes history dirs.

        The disk scan runs ONCE per author per workspace instance;
        after that the counter lives in ``_counter_cache`` and each
        call is a dict increment. Counters are monotonic, so the
        cache never goes stale on deletes (a skipped number is
        fine, a reused one is not). Caller must hold the write lock
        so two concurrent writers can't hand out the same value.
        """
        cached = self._counter_cache.get(author_root)
        if cached is not None:
            nxt = cached + 1
            self._counter_cache[author_root] = nxt
            return nxt
        counter = 0
        if author_root.exists():
            for p in author_root.rglob("*.md"):
                if not p.is_file() or _is_in_meta_dir(p):
                    continue
                m = re.match(r"^(\d{3,})-", p.stem)
                if m:
                    counter = max(counter, int(m.group(1)))
        nxt = counter + 1
        self._counter_cache[author_root] = nxt
        return nxt

    async def _write_note_atomic(self, dest: Path, note: Note) -> None:
        await anyio.to_thread.run_sync(
            _replace_utf8, dest, render_note_file(note)
        )
        # Drop any cached parse of the old contents; the next read
        # re-parses (the (mtime_ns, size) key would usually catch
        # this anyway — popping makes it unconditional).
        self._note_cache.pop(dest, None)

    async def _maybe_write_embedding(
        self, note_path: Path, note: Note
    ) -> None:
        """When an embedder is wired, persist the note's embedding
        as a JSON sidecar next to the .md file. The sidecar carries
        the embedder model name so swapping embedders silently
        invalidates stale vectors (cosine on different model spaces
        is meaningless).
        """
        if self._embedder is None:
            return
        try:
            text = f"{note.title}\n\n{note.body}"
            vector = await self._embedder.embed(text)
            if not vector:
                return
            import json
            model = getattr(self._embedder, "name", "unknown")
            sidecar = note_path.with_suffix(".embedding.json")
            payload = {
                "model": model,
                "dim": len(vector),
                "vector": list(vector),
            }
            await anyio.to_thread.run_sync(
                _write_utf8,
                sidecar,
                json.dumps(payload, ensure_ascii=False),
            )
        except anyio.get_cancelled_exc_class():
            raise
        except Exception:  # noqa: BLE001 — embedding is best-effort
            # An embedder failure should never break the note
            # write. Fall back to BM25 silently for this note.
            pass

    # ---- read paths ------------------------------------------------------

    async def read_note(
        self,
        slug_or_title: str,
        *,
        user_id: str | None = None,
    ) -> Note | None:
        result: Note | None = None
        # First, try slug match across every author dir under this user.
        for path in self._walk_note_files(user_id):
            if path.stem == slug_or_title:
                result = await self._try_load_note(path)
                break
        if result is None:
            # Then case-insensitive title substring match.
            needle = slug_or_title.lower()
            candidates: list[Note] = []
            for path in self._walk_note_files(user_id):
                note = await self._try_load_note(path)
                if note is not None and needle in note.title.lower():
                    candidates.append(note)
            if not candidates:
                return None
            candidates.sort(key=lambda n: n.updated_at, reverse=True)
            result = candidates[0]
        _log_citation(result.slug)
        return result

    async def list_notes(
        self,
        *,
        author: str | None = None,
        kind: NoteKind | None = None,
        user_id: str | None = None,
        namespace: str | None = None,
        include_archived: bool = False,
        limit: int = 50,
    ) -> list[NoteSummary]:
        notes: list[Note] = []
        for path in self._walk_note_files(user_id):
            note = await self._try_load_note(path)
            if note is None:
                continue
            if author is not None and note.author != author:
                continue
            if kind is not None and note.kind != kind:
                continue
            if namespace is not None and note.namespace != namespace:
                continue
            if not include_archived and note.archived_at is not None:
                continue
            notes.append(note)
        notes.sort(key=lambda n: n.updated_at, reverse=True)
        return [summary_from_note(n) for n in notes[:limit]]

    async def search_notes(
        self,
        query: str,
        *,
        user_id: str | None = None,
        namespace: str | None = None,
        include_archived: bool = False,
        mode: str = "auto",
        boost_relevance: bool = False,
        limit: int = 10,
    ) -> list[NoteMatch]:
        q = query.lower().strip()
        if not q:
            return []
        # Decide scoring mode. ``auto`` = hybrid when embedder is
        # wired, BM25 otherwise. ``semantic`` / ``hybrid`` fall back
        # to BM25 silently when no embedder is wired — preserves the
        # backward-compat default-no-embedder behavior.
        has_embedder = self._embedder is not None
        effective_mode = mode
        if effective_mode == "auto":
            effective_mode = "hybrid" if has_embedder else "bm25"
        if effective_mode in ("semantic", "hybrid") and not has_embedder:
            effective_mode = "bm25"
        candidates: list[Note] = []
        for path in self._walk_note_files(user_id):
            note = await self._try_load_note(path)
            if note is None:
                continue
            if namespace is not None and note.namespace != namespace:
                continue
            if not include_archived and note.archived_at is not None:
                continue
            candidates.append(note)
        if effective_mode == "bm25":
            results = _score_bm25(q, candidates, limit)
            return (
                _apply_relevance_boost(results, candidates, limit)
                if boost_relevance else results
            )
        # Semantic / hybrid: compute query embedding once.
        assert self._embedder is not None  # narrow for type-checker
        try:
            qvec = await self._embedder.embed(query)
        except anyio.get_cancelled_exc_class():
            raise
        except Exception:  # noqa: BLE001 — fall back to BM25 on embed failure
            results = _score_bm25(q, candidates, limit)
            return (
                _apply_relevance_boost(results, candidates, limit)
                if boost_relevance else results
            )
        if not qvec:
            results = _score_bm25(q, candidates, limit)
            return (
                _apply_relevance_boost(results, candidates, limit)
                if boost_relevance else results
            )
        sem_scores = await self._semantic_scores(qvec, candidates, user_id)
        if effective_mode == "semantic":
            results = _score_semantic(sem_scores, candidates, limit)
            return (
                _apply_relevance_boost(results, candidates, limit)
                if boost_relevance else results
            )
        # Hybrid: reciprocal rank fusion of BM25 + semantic rankings.
        bm25 = _score_bm25(q, candidates, limit=len(candidates))
        results = _rrf_fuse(bm25, sem_scores, candidates, limit)
        return (
            _apply_relevance_boost(results, candidates, limit)
            if boost_relevance else results
        )

    async def _semantic_scores(
        self,
        qvec: list[float],
        notes: list[Note],
        user_id: str | None,
    ) -> dict[str, float]:
        """Load each candidate's persisted embedding and cosine-
        score against ``qvec``. Notes without a sidecar (legacy or
        embed-failure) score zero and effectively fall back to
        BM25 ranking when hybrid mode fuses the results.

        ONE walk of the notes tree builds an ``(author, slug) ->
        path`` map reused for every candidate — the old per-
        candidate ``_find_note_path`` re-walked the author's
        subtree N times.
        """
        import json
        notes_root = self._user_root(user_id) / NOTES_DIR
        path_by_key: dict[tuple[str, str], Path] = {}
        for p in self._walk_note_files(user_id):
            rel_parts = p.relative_to(notes_root).parts
            if len(rel_parts) < 2:
                continue  # not under an author dir
            path_by_key.setdefault((rel_parts[0], p.stem), p)
        out: dict[str, float] = {}
        for note in notes:
            path = path_by_key.get(
                (_sanitise_author(note.author), note.slug)
            )
            if path is None:
                continue
            sidecar = path.with_suffix(".embedding.json")
            if not sidecar.exists():
                continue
            try:
                text = await anyio.to_thread.run_sync(_read_utf8, sidecar)
                payload = json.loads(text)
                stored_model = payload.get("model")
                this_model = getattr(self._embedder, "name", "unknown")
                if stored_model != this_model:
                    # Stale vector from a different embedder space.
                    continue
                vector = payload.get("vector") or []
                if len(vector) != len(qvec):
                    continue
                out[note.slug] = _cosine(qvec, vector)
            except Exception:  # noqa: BLE001
                continue
        return out

    def _slug_taken(self, user_id: str | None, slug: str) -> bool:
        """Whether any author of the partition has a note ``slug``."""
        filename = f"{slug}.md"
        for _, dirs, files in os.walk(self._user_root(user_id) / NOTES_DIR):
            if filename in files:
                return True
            dirs[:] = [d for d in dirs if d != HISTORY_DIR]
        return False

    def _walk_note_files(self, user_id: str | None) -> list[Path]:
        """Walk live note files, EXCLUDING ``.history`` revisions
        and any other meta dirs. Without this filter, every
        revision would appear in ``list_notes`` / ``search_notes``
        as if it were a separate live note — silently breaking
        every existing test that asserts on count.
        """
        notes_root = self._user_root(user_id) / NOTES_DIR
        if not notes_root.exists():
            return []
        return [
            p for p in notes_root.rglob("*.md")
            if p.is_file() and not _is_in_meta_dir(p)
        ]

    async def _load_note(self, path: Path) -> Note:
        """Load one note, going through the (mtime_ns, size) parse
        cache. Unchanged files cost a single ``stat`` instead of a
        read + frontmatter parse — list_notes / search_notes /
        read_note no longer re-parse the whole tree per call.
        """
        def _load() -> Note:
            # stat BEFORE read: if a writer swaps the file between
            # the two calls we cache the NEW content under the OLD
            # key, and the next stat sees a fresh key and re-reads
            # — self-healing rather than persistently stale.
            st = path.stat()
            key = (st.st_mtime_ns, st.st_size)
            cached = self._note_cache.get(path)
            if cached is not None and cached[0] == key:
                return cached[1]
            text = path.read_text(encoding="utf-8")
            fm, body = parse_note_file(text)
            note = note_from_frontmatter(fm, body)
            self._note_cache[path] = (key, note)
            return note

        return await anyio.to_thread.run_sync(_load)

    async def _try_load_note(self, path: Path) -> Note | None:
        """:meth:`_load_note`, or ``None`` for a file that is gone or
        isn't a readable note: one bad file must not hide the rest."""
        try:
            return await self._load_note(path)
        except FileNotFoundError:
            return None  # deleted since the directory was listed
        except (OSError, KeyError, ValueError) as exc:
            if path not in self._unreadable:
                self._unreadable.add(path)
                _log.warning(
                    "workspace: skipping unreadable note %s (%s: %s)",
                    path, type(exc).__name__, exc,
                )
            return None

    # ---- index regeneration ---------------------------------------------

    async def _regenerate_index(
        self,
        user_id: str | None,
        *,
        changed: list[Note] | None = None,
    ) -> None:
        """Atomically rewrite ``WORKSPACE.md`` for one partition.

        Incremental: the partition's index entries are kept in
        ``_index_cache`` after the first full build, and a write
        passes the note(s) it touched via ``changed`` so only those
        entries are patched — the old implementation re-read and
        re-parsed EVERY note on EVERY write. ``changed=None``
        forces a full rebuild (used by prune, and on the first
        write per partition per instance).

        Callers must NOT hold the partition's lock — it's taken here.
        """
        async with self._locked(user_id) as lock_file:
            user_root = self._user_root(user_id)
            entries = self._index_cache.get(user_root)
            lock_file.seek(0)
            stamp = lock_file.read(64).decode("ascii", "replace")
            if stamp != self._stamps.get(user_root):
                entries = None  # changed through another object since
            if entries is None or changed is None:
                summaries = await self.list_notes(
                    user_id=user_id, limit=10_000
                )
                entries = {(s.author, s.slug): s for s in summaries}
                self._index_cache[user_root] = entries
            else:
                for note in changed:
                    note_key = (note.author, note.slug)
                    if note.archived_at is not None:
                        # Archived notes drop out of the index,
                        # matching list_notes' default filter.
                        entries.pop(note_key, None)
                    else:
                        entries[note_key] = summary_from_note(note)
            ordered = sorted(
                entries.values(),
                key=lambda s: s.updated_at,
                reverse=True,
            )
            rendered = render_workspace_index(ordered)
            user_root.mkdir(parents=True, exist_ok=True)
            dest = user_root / INDEX_FILENAME
            await anyio.to_thread.run_sync(_replace_utf8, dest, rendered)
            stamp = uuid.uuid4().hex
            lock_file.truncate(0)
            lock_file.write(stamp.encode("ascii"))
            self._stamps[user_root] = stamp

    async def render_index(
        self,
        *,
        user_id: str | None = None,
    ) -> str:
        # Re-render from current state (don't trust the on-disk
        # cache); cheap because we already walked the tree in
        # ``list_notes``.
        summaries = await self.list_notes(user_id=user_id, limit=10_000)
        return render_workspace_index(summaries)

    # ---- lifecycle -------------------------------------------------------

    async def aclose(self) -> None:
        if self._cleanup_on_close and self._root.exists():
            await anyio.to_thread.run_sync(
                shutil.rmtree, str(self._root), True
            )

    async def __aenter__(self) -> LocalDiskWorkspace:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    def member(
        self,
        name: str | None = None,
        *,
        teammates: list[str] | None = None,
    ) -> WorkspaceMembership:
        return WorkspaceMembership(
            workspace=self,
            name=name,
            teammates=list(teammates) if teammates else None,
        )

    # ---- bridge to the builtin file tools --------------------------------

    def filesystem_tools(
        self,
        *,
        include_bash: bool = False,
        user_id: str | None = None,
    ) -> list[Tool]:
        """Return the framework's existing :func:`read_tool` /
        :func:`write_tool` / :func:`edit_tool` rooted at this
        workspace's directory.

        Use case: a power-user agent that wants raw file access
        (drop binaries, read pre-seeded reference docs, edit a
        large artifact) alongside the high-level notebook tools.

        ``include_bash=True`` also returns :func:`bash_tool` rooted
        at the workspace — useful when an agent needs to run
        scripts against its own artifacts. Off by default because
        bash is destructive-capable.

        ``user_id`` scopes the workdir to the per-user partition
        so raw file access respects the same multi-tenant isolation
        as the notebook tools. Pass the agent's ``RunContext.user_id``
        (or rely on :func:`get_run_context` from inside a run).
        """
        from ..tools.builtin import (
            bash_tool,
            edit_tool,
            read_tool,
            write_tool,
        )

        scope = self._user_root(user_id)
        scope.mkdir(parents=True, exist_ok=True)
        tools: list[Tool] = [
            read_tool(scope),
            write_tool(scope),
            edit_tool(scope),
        ]
        if include_bash:
            tools.append(bash_tool(scope))
        return tools


# ---------------------------------------------------------------------------
# Sanitisation — keep paths safe for any filesystem
# ---------------------------------------------------------------------------

_PATH_UNSAFE = re.compile(r"[^\w.\-]")


# Directory names directly under the workspace root that a user id
# must never be able to claim: the anonymous bucket and the shared
# read-only seeds dir.
_RESERVED_USER_DIRS = frozenset({ANON_BUCKET, SEEDS_DIR, ".", ".."})

# A slug is ONE plain path segment: word chars, dots and dashes.
# No separators, no glob metacharacters, no NUL.
_SAFE_SLUG = re.compile(r"[\w.\-]+")


def _percent_encode(text: str) -> str:
    return "".join(
        f"%{b:02X}" for b in text.encode("utf-8", "surrogatepass")
    )


def _sanitise_user_id(value: str) -> str:
    """Map a user id to its partition directory name — injectively.

    Characters that are safe in a path segment (word characters,
    ``.`` and ``-``) are kept verbatim, so every id that was already
    path-safe maps to the SAME folder as before. Everything else
    (including ``%`` itself) is percent-encoded byte-by-byte, so
    ``alice@example.com``, ``alice#example.com`` and
    ``alice_example.com`` get three distinct folders, and ``/`` or
    ``..`` can't escape the workspace root.

    Ids that would collide with a reserved directory (``_anon`` —
    the anonymous bucket, ``seeds``, ``.``, ``..``) get their first
    character percent-encoded. Since a literal ``%`` in an id is
    always written ``%25``, no other id can produce those names.

    The empty string is the anonymous bucket (callers normally
    route ``None`` / ``""`` there before reaching this function).

    Note: on case-insensitive filesystems (default macOS / Windows)
    ids differing only by letter case still share a folder — use
    case-normalised ids there.
    """
    if not value:
        return ANON_BUCKET
    if value in _RESERVED_USER_DIRS:
        return _percent_encode(value[0]) + value[1:]
    return _PATH_UNSAFE.sub(lambda m: _percent_encode(m.group()), value)


def _sanitise_author(value: str) -> str:
    """Path-safe directory name for an author / namespace.

    Raises :class:`ValueError` for ``.`` / ``..`` — those would
    resolve to the parent directory instead of naming a bucket.
    """
    cleaned = _PATH_UNSAFE.sub("_", value)
    if cleaned in (".", ".."):
        raise ValueError(
            f"invalid author / namespace name {value!r}: "
            "'.' and '..' are not allowed"
        )
    return cleaned or "agent"


def _is_safe_slug(slug: str) -> bool:
    """``True`` when ``slug`` is a single plain path segment that
    can't traverse (``..``, separators) or act as a glob pattern
    (``*``, ``?``, ``[``)."""
    return (
        isinstance(slug, str)
        and slug not in (".", "..")
        and _SAFE_SLUG.fullmatch(slug) is not None
    )


# ---------------------------------------------------------------------------
# Walk filters — exclude meta dirs
# ---------------------------------------------------------------------------


def _should_prune(
    note: Note,
    *,
    now: datetime,
    older_than: timedelta | None,
    min_cited_count: int,
    keep_kind_set: set[NoteKind],
) -> bool:
    """Decide whether a note is GC-eligible. A note is pruned only
    when ALL hold: not a protected kind, cited below the
    threshold, and (if ``older_than`` is set) idle longer than the
    window. Shared by both backends so prune semantics stay
    identical.
    """
    # Protected kind — never pruned.
    if note.kind in keep_kind_set:
        return False
    # Valuable — cited enough times.
    if note.cited_count >= min_cited_count:
        return False
    # Age filter. When ``older_than`` is None, age is not a factor
    # — every note is age-eligible (the caller opted into that).
    if older_than is not None:
        # The later of an edit and a citation, as the protocol says:
        # an edit after the last citation is activity too.
        last_activity = (
            max(note.updated_at, note.last_cited_at)
            if note.last_cited_at is not None
            else note.updated_at
        )
        if now - last_activity < older_than:
            return False
    return True


def _is_in_meta_dir(path: Path) -> bool:
    """``True`` when ``path`` is inside the ``.history`` revision
    store. Used to filter ``rglob("*.md")`` so historical
    revisions never surface as live notes in ``list_notes`` /
    ``search_notes`` / the index.

    NOTE: this checks specifically for the ``.history`` segment,
    NOT "any dot-prefixed part". An earlier version flagged every
    dot-dir — which silently broke any workspace rooted under a
    dot-directory (``.loom/notebook``, ``.claude/workspace``,
    ...), because then every note path contains a dotted segment
    and every note got filtered out of listings.
    """
    return HISTORY_DIR in path.parts


# Scoring helpers (BM25 / semantic cosine / RRF fusion / relevance
# boost) live in ``_common`` and are shared with the in-memory
# backend — see the aliased imports at the top of this module.
