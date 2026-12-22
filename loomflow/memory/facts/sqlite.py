"""SQLite-backed bi-temporal fact store.

Same shape as :class:`InMemoryFactStore` (supersession on append,
``valid_at`` queries, optional embedder) but durable across process
restarts. Sync sqlite3 calls dispatched through
:func:`anyio.to_thread.run_sync`.

Schema:

* ``facts(id, subject, predicate, object, confidence, valid_from,
  valid_until, recorded_at, sources, embedding)`` — timestamps stored
  as unix-epoch floats; ``sources`` as a JSON-encoded array;
  ``embedding`` as a float32 BLOB or NULL.
* Indexes on ``subject`` and ``(subject, predicate)`` for the common
  filter shapes.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio

from ...core.protocols import Embedder
from ...core.types import Fact, _normalize_predicate
from ...embeddings._vectors import cosine as _cosine
from ...embeddings._vectors import pack_float32, unpack_float32
from .base import (
    SingleValued,
    _tokenize,
    is_keyword_only,
    plan_supersession,
    rank_facts_by_words,
    resolve_single_valued,
    unique_facts,
)

_FACTS_DDL = """
CREATE TABLE IF NOT EXISTS facts (
    id          TEXT PRIMARY KEY,
    user_id     TEXT,
    subject     TEXT NOT NULL,
    predicate   TEXT NOT NULL,
    object      TEXT NOT NULL,
    confidence  REAL NOT NULL DEFAULT 1.0,
    valid_from  REAL NOT NULL,
    valid_until REAL,
    recorded_at REAL NOT NULL,
    sources     TEXT NOT NULL DEFAULT '[]',
    embedding   BLOB
)
"""

# Idempotent ALTER for upgrades from a pre-``user_id`` schema.
_FACTS_ADD_USER_ID = "ALTER TABLE facts ADD COLUMN user_id TEXT"

# Explicit column order for every SELECT: a database migrated from
# before ``user_id`` existed has that column last, so ``SELECT *``
# would hand ``_row_to_fact`` the columns shifted.
_COLUMNS = (
    "id, user_id, subject, predicate, object, confidence, "
    "valid_from, valid_until, recorded_at, sources, embedding"
)

_FACTS_SUBJECT_INDEX = (
    "CREATE INDEX IF NOT EXISTS facts_subject_idx ON facts (subject)"
)
_FACTS_USER_SUBJECT_PRED_INDEX = (
    "CREATE INDEX IF NOT EXISTS facts_user_subject_predicate_idx "
    "ON facts (user_id, subject, predicate)"
)


def open_target(path: str | Path) -> tuple[str | Path, bool, sqlite3.Connection | None]:
    """What to pass ``sqlite3.connect`` for ``path``: (target, uri, keepalive).

    The SQLite stores open a fresh connection per call, and every plain
    ``":memory:"`` connection is a new, empty database, so the schema
    built in ``__init__`` was gone by the first query ("no such table").
    ``":memory:"`` therefore becomes a uniquely named shared-cache
    in-memory database, held open by the returned keep-alive connection
    for as long as the store lives. Pass the returned target to another
    store to share the same in-memory database.
    """
    target = str(path)
    if target == ":memory:":
        target = f"file:loomflow-{uuid.uuid4().hex}?mode=memory&cache=shared"
    if target.startswith("file:") and "mode=memory" in target:
        keepalive = sqlite3.connect(target, uri=True, check_same_thread=False)
        return target, True, keepalive
    return Path(target), False, None


class SqliteFactStore:
    """Durable bi-temporal fact store rooted at a sqlite file."""

    def __init__(
        self,
        path: str | Path,
        *,
        embedder: Embedder | None = None,
        single_valued_predicates: SingleValued = None,
    ) -> None:
        self._path = Path(path)
        self._db, self._uri, self._keepalive = open_target(path)
        if not self._uri:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._embedder = embedder
        self._single_valued = resolve_single_valued(single_valued_predicates)
        self._init_schema()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def embedder(self) -> Embedder | None:
        return self._embedder

    # ---- connection management -------------------------------------------

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # New connection per call; SQLite connections aren't safe to
        # share across the worker threads we hop into.
        conn = sqlite3.connect(self._db, uri=self._uri)
        # Concurrency pragmas: WAL lets readers proceed during a
        # write (persisted in the DB file once set); synchronous
        # NORMAL is the recommended pairing; busy_timeout makes a
        # second writer wait up to 5s instead of failing immediately
        # with "database is locked". The latter two are
        # per-connection, hence set on every connect.
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        # Overwrite deleted content with zeros, so a forgotten user's
        # data doesn't linger in free pages of the file (the default
        # depends on how SQLite was compiled).
        conn.execute("PRAGMA secure_delete = ON")
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(_FACTS_DDL)
            # Best-effort upgrade: add the column if it doesn't exist.
            # ``ALTER TABLE ADD COLUMN`` raises if the column is already
            # present; suppress that case but let real errors propagate.
            try:
                conn.execute(_FACTS_ADD_USER_ID)
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc).lower():
                    raise
            conn.execute(_FACTS_SUBJECT_INDEX)
            conn.execute(_FACTS_USER_SUBJECT_PRED_INDEX)
            conn.commit()

    # ---- mutation --------------------------------------------------------

    async def append(self, fact: Fact) -> str:
        """Append a fact, invalidating any superseded predecessors.

        Same supersession rule as :class:`InMemoryFactStore` (see
        :func:`plan_supersession`).
        """
        embedding_blob: bytes | None = None
        if self._embedder is not None:
            triple = f"{fact.subject} {fact.predicate} {fact.object}"
            embedding = await self._embedder.embed(triple)
            embedding_blob = pack_float32(embedding)

        await anyio.to_thread.run_sync(
            self._append_sync, fact, embedding_blob
        )
        return fact.id

    def _append_sync(
        self,
        fact: Fact,
        embedding_blob: bytes | None,
    ) -> None:
        with self._connect() as conn:
            # Take the write lock before reading: two appends that both
            # read first would each miss the other's fact and leave two
            # current values.
            conn.execute("BEGIN IMMEDIATE")
            # Valid-time supersession (``plan_supersession``) over the
            # contradicting facts in this user's namespace. SQLite
            # uses ``IS`` to compare against NULL (since ``=`` returns
            # NULL when either side is NULL).
            rows = conn.execute(
                "SELECT " + _COLUMNS + " FROM facts WHERE user_id IS ? "
                "AND subject = ? AND predicate = ? AND object != ?",
                (fact.user_id, fact.subject, fact.predicate, fact.object),
            ).fetchall()
            closes, until = plan_supersession(
                fact, [_row_to_fact(r) for r in rows], self._single_valued
            )
            for existing_id, valid_until in closes.items():
                conn.execute(
                    "UPDATE facts SET valid_until = ? WHERE id = ?",
                    (_to_epoch(valid_until), existing_id),
                )
            fact = fact.model_copy(update={"valid_until": until})
            conn.execute(
                "INSERT OR REPLACE INTO facts "
                "(id, user_id, subject, predicate, object, confidence, "
                "valid_from, valid_until, recorded_at, sources, embedding) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    fact.id,
                    fact.user_id,
                    fact.subject,
                    fact.predicate,
                    fact.object,
                    fact.confidence,
                    _to_epoch(fact.valid_from),
                    _to_epoch(fact.valid_until)
                    if fact.valid_until is not None
                    else None,
                    _to_epoch(fact.recorded_at),
                    json.dumps(list(fact.sources)),
                    embedding_blob,
                ),
            )
            conn.commit()

    # ---- queries ---------------------------------------------------------

    async def query(
        self,
        *,
        subject: str | None = None,
        predicate: str | None = None,
        object_: str | None = None,
        valid_at: datetime | None = None,
        limit: int = 10,
        user_id: str | None = None,
    ) -> list[Fact]:
        rows = await anyio.to_thread.run_sync(
            self._query_sync,
            subject,
            predicate,
            object_,
            valid_at,
            limit,
            user_id,
        )
        return [_row_to_fact(r) for r in rows]

    def _query_sync(
        self,
        subject: str | None,
        predicate: str | None,
        object_: str | None,
        valid_at: datetime | None,
        limit: int,
        user_id: str | None,
    ) -> list[tuple[Any, ...]]:
        # Hard namespace partition by ``user_id`` (always in WHERE).
        sql_parts = ["SELECT " + _COLUMNS + " FROM facts WHERE user_id IS ?"]
        params: list[Any] = [user_id]
        if subject is not None:
            sql_parts.append("AND subject = ?")
            params.append(subject)
        if predicate is not None:
            sql_parts.append("AND predicate = ?")
            params.append(_normalize_predicate(predicate))
        if object_ is not None:
            sql_parts.append("AND object = ?")
            params.append(object_)
        if valid_at is not None:
            ts = _to_epoch(valid_at)
            sql_parts.append(
                "AND valid_from <= ? "
                "AND (valid_until IS NULL OR ? < valid_until)"
            )
            params.extend([ts, ts])
        sql_parts.append("ORDER BY recorded_at DESC LIMIT ?")
        params.append(limit)

        with self._connect() as conn:
            cursor = conn.execute(" ".join(sql_parts), params)
            return cursor.fetchall()

    async def recall_text(
        self,
        query: str,
        *,
        limit: int = 5,
        valid_at: datetime | None = None,
        user_id: str | None = None,
    ) -> list[Fact]:
        if is_keyword_only(self._embedder):
            rows = await anyio.to_thread.run_sync(
                self._scan_for_recall, valid_at, user_id
            )
            return rank_facts_by_words(query, map(_row_to_fact, rows), limit)
        if self._embedder is not None:
            return await self._recall_embedding(query, limit, valid_at, user_id)
        return await self._recall_tokens(query, limit, valid_at, user_id)

    async def _recall_embedding(
        self,
        query: str,
        limit: int,
        valid_at: datetime | None,
        user_id: str | None,
    ) -> list[Fact]:
        assert self._embedder is not None
        query_embedding = await self._embedder.embed(query)
        rows = await anyio.to_thread.run_sync(
            self._scan_for_recall, valid_at, user_id
        )
        scored: list[tuple[float, tuple[Any, ...]]] = []
        for row in rows:
            blob = row[10]  # embedding column (index shifted by user_id)
            if not blob:
                continue
            stored = unpack_float32(bytes(blob))
            scored.append((_cosine(query_embedding, stored), row))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return unique_facts((_row_to_fact(r) for _, r in scored), limit)

    async def _recall_tokens(
        self,
        query: str,
        limit: int,
        valid_at: datetime | None,
        user_id: str | None,
    ) -> list[Fact]:
        rows = await anyio.to_thread.run_sync(
            self._scan_for_recall, valid_at, user_id
        )
        query_tokens = _tokenize(query)
        if not query_tokens:
            # Recency fallback when query has no useful tokens.
            return unique_facts(map(_row_to_fact, rows), limit)

        scored: list[tuple[int, int, tuple[Any, ...]]] = []
        for row in rows:
            # Columns shifted by user_id at index 1: subject/predicate/
            # object are now indices 2/3/4.
            haystack = f"{row[2]} {row[3]} {row[4]}"
            haystack_tokens = _tokenize(haystack)
            overlap = sum(1 for t in query_tokens if t in haystack_tokens)
            if overlap > 0:
                scored.append((-overlap, len(haystack), row))
        scored.sort()
        return unique_facts((_row_to_fact(r) for _, _, r in scored), limit)

    def _scan_for_recall(
        self, valid_at: datetime | None, user_id: str | None
    ) -> list[tuple[Any, ...]]:
        with self._connect() as conn:
            if valid_at is None:
                cursor = conn.execute(
                    "SELECT " + _COLUMNS + " FROM facts WHERE user_id IS ? "
                    "ORDER BY recorded_at DESC",
                    (user_id,),
                )
            else:
                ts = _to_epoch(valid_at)
                cursor = conn.execute(
                    "SELECT " + _COLUMNS + " FROM facts "
                    "WHERE user_id IS ? "
                    "AND valid_from <= ? "
                    "AND (valid_until IS NULL OR ? < valid_until) "
                    "ORDER BY recorded_at DESC",
                    (user_id, ts, ts),
                )
            return cursor.fetchall()

    async def all_facts(self) -> list[Fact]:
        rows = await anyio.to_thread.run_sync(self._all_sync)
        return [_row_to_fact(r) for r in rows]

    def _all_sync(self) -> list[tuple[Any, ...]]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT " + _COLUMNS + " FROM facts ORDER BY recorded_at DESC"
            ).fetchall()

    async def reopen(self, fact_ids: Sequence[str]) -> None:
        """Make closed facts current again (see
        :func:`~loomflow.memory.facts.reopen_superseded_facts`)."""
        await anyio.to_thread.run_sync(self._reopen_sync, list(fact_ids))

    def _reopen_sync(self, fact_ids: list[str]) -> None:
        with self._connect() as conn:
            conn.executemany(
                "UPDATE facts SET valid_until = NULL WHERE id = ?", [(i,) for i in fact_ids]
            )
            conn.commit()

    # ---- GDPR surface ------------------------------------------------------

    async def delete(
        self,
        *,
        user_id: str | None = None,
        before: datetime | None = None,
    ) -> int:
        """Delete every fact in the ``user_id`` partition (optionally
        only those recorded before ``before``). Returns the number of
        rows removed."""
        return await anyio.to_thread.run_sync(
            self._delete_sync, user_id, before
        )

    def _delete_sync(
        self, user_id: str | None, before: datetime | None
    ) -> int:
        with self._connect() as conn:
            sql = "DELETE FROM facts WHERE user_id IS ?"
            params: list[Any] = [user_id]
            if before is not None:
                sql += " AND recorded_at < ?"
                params.append(_to_epoch(before))
            cursor = conn.execute(sql, params)
            conn.commit()
            return int(cursor.rowcount or 0)

    async def count(self, *, user_id: str | None = None) -> int:
        """``SELECT COUNT(*)`` over the ``user_id`` partition."""
        return await anyio.to_thread.run_sync(self._count_sync, user_id)

    def _count_sync(self, user_id: str | None) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM facts WHERE user_id IS ?",
                (user_id,),
            ).fetchone()
            return int(row[0]) if row else 0

    async def aclose(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_epoch(dt: datetime) -> float:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _from_epoch(ts: float | None) -> datetime | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=UTC)


def _row_to_fact(row: tuple[Any, ...]) -> Fact:
    # Column layout (after the user_id migration):
    # 0:id 1:user_id 2:subject 3:predicate 4:object 5:confidence
    # 6:valid_from 7:valid_until 8:recorded_at 9:sources 10:embedding
    sources: list[str] = []
    if row[9]:
        try:
            sources = list(json.loads(row[9]))
        except json.JSONDecodeError:
            sources = []
    valid_from = _from_epoch(row[6])
    assert valid_from is not None
    recorded_at = _from_epoch(row[8])
    assert recorded_at is not None
    return Fact(
        id=row[0],
        user_id=row[1],
        subject=row[2],
        predicate=row[3],
        object=row[4],
        confidence=row[5],
        valid_from=valid_from,
        valid_until=_from_epoch(row[7]),
        recorded_at=recorded_at,
        sources=sources,
    )
