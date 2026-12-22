"""Journal stores for the durable runtime.

A journal records the result of every side-effecting step in a run,
keyed by ``(session_id, step_name)`` — where ``step_name`` as written
by :class:`~loomflow.runtime.journaled.JournaledRuntime` already folds
in a fingerprint of the step's inputs. On replay, the runtime returns
the cached result instead of re-executing the step. This is the
mechanism that makes long-running agents resumable across crashes.

Today's stores:

* :class:`InMemoryJournalStore` — dict-backed; lost on process exit.
  Useful for tests and for runs where you want replay-within-a-run
  semantics but don't need durability across restarts.
* :class:`SqliteJournalStore` — sqlite3 file; survives process
  restarts. Sync sqlite3 calls dispatched through
  :func:`anyio.to_thread.run_sync` against one long-lived connection
  (WAL mode, ``busy_timeout=5000``) serialised by a thread lock.
* :class:`PostgresJournalStore` — asyncpg-pool-backed; multi-host.

Besides step results, all stores persist :class:`Checkpoint` records —
JSON-serialised transcript snapshots (messages + cumulative usage +
architecture cursor) written between turns so a crashed run can resume
without replaying billed model calls. Checkpoints are stored via
``model_dump_json`` (never pickle) and retention is bounded per
session by each store's ``max_checkpoints_per_session``.

All stores also keep **run keys** (:class:`IdempotencyStore`): one row
per ``Agent.run(idempotency_key=...)`` key, saying which session the
key's run uses, whether it finished (and its result), and which
process holds it for how long (a lease the holder renews while it
runs). Claiming a key is atomic, also across processes sharing a
SQLite file or a Postgres database, so two callers with one key never
both start a run.

All stores expose :meth:`~JournalStore.prune` so operators can purge
completed sessions (by ``session_id``) or old entries (by ``before``
timestamp) — nothing prunes automatically except the per-session
checkpoint retention cap applied on ``put_checkpoint``.

Step values are stored as tagged JSON (:mod:`loomflow.runtime._codec`):
JSON types, tuples, sets, bytes, datetimes, enums, Pydantic models and
dataclasses round-trip; decoding never imports a module or runs a
constructor. A value the codec can't store (an arbitrary object) is not
journaled — that step re-executes on resume — with a one-time warning.

.. warning:: **Pickle is opt-in.**

    ``serializer="pickle"`` stores (and reads) values with
    :mod:`pickle`, for steps that return arbitrary objects.
    ``pickle.loads`` executes code embedded in the payload: anyone who
    can WRITE to the journal store can then run code in every process
    that replays from it. Only use it for a store no untrusted party
    can write. With the default ``serializer="json"``, pickled values
    written by earlier releases are not loaded; those steps re-execute
    (a one-time warning says so).
"""

from __future__ import annotations

import logging
import pickle
import sqlite3
import threading
import time
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import anyio
from pydantic import BaseModel, ConfigDict, Field

from ..core.errors import RuntimeJournalError
from ..core.ids import new_id
from ..core.types import Message, Usage
from . import _codec

_log = logging.getLogger("loomflow.runtime")

#: How a durable store writes step values: tagged JSON (the default)
#: or pickle (opt-in; see the module docstring).
Serializer = Literal["json", "pickle"]

_warned: set[str] = set()


def _warn_once(key: str, message: str) -> None:
    if key in _warned:
        return
    _warned.add(key)
    warnings.warn(message, UserWarning, stacklevel=4)


def _check_serializer(serializer: str) -> Serializer:
    if serializer not in ("json", "pickle"):
        raise ValueError(f'serializer must be "json" or "pickle", not {serializer!r}')
    return serializer  # type: ignore[return-value]


def _dump_value(value: Any, serializer: Serializer) -> bytes | None:
    """``value`` as stored bytes, or ``None`` when it can't be stored."""
    if serializer == "pickle":
        return pickle.dumps(value)
    try:
        return _codec.dumps(value)
    except TypeError as exc:
        _warn_once(
            f"dump:{exc}",
            f"journal: {exc}; the step is not journaled and re-executes on "
            'resume. Return JSON-able values, Pydantic models or dataclasses, '
            'or (for a store no untrusted party can write) pass serializer="pickle".',
        )
        return None


def _load_value(blob: bytes, serializer: Serializer) -> tuple[bool, Any]:
    """``(True, value)``, or ``(False, None)`` for a value that won't be
    loaded (a pickle under the JSON serializer, an unknown class)."""
    blob = bytes(blob)
    if blob.startswith(_codec.MAGIC):
        try:
            return True, _codec.loads(blob)
        except _codec.UndecodableValue as exc:
            _warn_once(f"load:{exc}", f"journal: skipping a stored value ({exc}); the step re-executes.")
            return False, None
    if serializer == "pickle":
        return True, pickle.loads(blob)
    _warn_once(
        "pickle",
        "journal: skipping pickled values written by an earlier release (pickle "
        'is not loaded by default); those steps re-execute. Pass serializer="pickle" '
        "to read them, only if no untrusted party can write the store.",
    )
    return False, None


def _utcnow() -> datetime:
    return datetime.now(UTC)


def journal_scope(session_id: str, user_id: str | None) -> str:
    """The key a session's journal steps and checkpoints are stored under.

    A run without a ``user_id`` uses the bare ``session_id``, the layout
    earlier versions wrote. A run with one gets its own scope, so two
    users who reuse a session id never replay each other's steps or
    resume each other's checkpoints. The encoding is injective: no
    ``(session_id, user_id)`` pair maps onto another pair's key. To
    prune one user's entries, pass this key as ``session_id``.
    """
    if user_id is None:
        if session_id.startswith(("user:", "anon:")):
            return f"anon:{session_id}"
        return session_id
    user = str(user_id)
    return f"user:{len(user)}:{user}:{session_id}"


@dataclass(frozen=True)
class JournalEntry:
    """A single recorded step result with a creation timestamp."""

    value: Any
    created_at: float


class Checkpoint(BaseModel):
    """Durable transcript snapshot taken between turns (G4).

    Unlike journal step entries (step *results* keyed by input
    fingerprint), a checkpoint captures the whole conversational state
    an agent loop needs to resume after a crash: the message
    transcript, cumulative usage, and an architecture-local ``cursor``
    marking where to re-enter. Serialised as JSON via
    ``model_dump_json`` — never pickle — so payloads are inspectable
    and safe to load from an untrusted-writable store.
    """

    model_config = ConfigDict(frozen=True)

    session_id: str
    checkpoint_id: str = Field(default_factory=lambda: new_id("ckpt"))
    turn: int
    messages: list[Message] = Field(default_factory=list)
    cumulative_usage: Usage = Field(default_factory=Usage)
    cursor: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)


@dataclass(frozen=True)
class CheckpointMeta:
    """Cheap listing row for a checkpoint — no message payload."""

    checkpoint_id: str
    turn: int
    created_at: datetime


RunClaimOutcome = Literal["started", "resumed", "finished", "in_progress", "mismatch"]


@dataclass(frozen=True)
class RunClaim:
    """What :meth:`IdempotencyStore.claim_run` found for a key.

    * ``"started"`` — the key was new; the caller now holds it and runs
      under ``session_id`` (the one it passed in).
    * ``"resumed"`` — an earlier run with this key failed or its holder
      died (its lease ran out); the caller now holds the key and
      continues that run's ``session_id``.
    * ``"finished"`` — the key's run completed; ``result`` is the
      stored result (JSON text). Nothing should run.
    * ``"in_progress"`` — another caller holds the key and its lease is
      still live.
    * ``"mismatch"`` — the key was used for a different request
      (another fingerprint).
    """

    outcome: RunClaimOutcome
    session_id: str
    result: str | None = None


def _claim_outcome(
    stored_fingerprint: str,
    lease_until: float,
    result: str | None,
    fingerprint: str,
    now: float,
) -> RunClaimOutcome:
    """The rule every store applies to an existing run-key row."""
    if stored_fingerprint != fingerprint:
        return "mismatch"
    if result is not None:
        return "finished"
    if lease_until > now:
        return "in_progress"
    return "resumed"


@runtime_checkable
class IdempotencyStore(Protocol):
    """Run keys behind ``Agent.run(idempotency_key=...)``.

    ``key`` is already scoped to the user (see :func:`journal_scope`).
    ``owner`` is a random token per attempt: only the current holder
    can renew, finish or release a key, so a process that lost its
    lease can't overwrite the run that took over. ``now`` is a Unix
    timestamp (passed in so every check in one call uses one clock
    reading).
    """

    async def claim_run(
        self,
        key: str,
        *,
        fingerprint: str,
        session_id: str,
        owner: str,
        lease_s: float,
        now: float,
    ) -> RunClaim:
        """Atomically look the key up and, when it is new or free
        (``"started"`` / ``"resumed"``), take it for ``lease_s``
        seconds."""
        ...

    async def renew_run(self, key: str, *, owner: str, lease_s: float, now: float) -> bool:
        """Extend the lease. False when ``owner`` no longer holds the key."""
        ...

    async def finish_run(self, key: str, *, owner: str, result: str, now: float) -> bool:
        """Record the run's result. False when ``owner`` no longer
        holds the key (nothing is written then)."""
        ...

    async def release_run(self, key: str, *, owner: str, now: float) -> None:
        """Give the key up without a result (the run failed), so the
        next claim resumes the run straight away."""
        ...


@dataclass
class _RunKeyRow:
    session_id: str
    fingerprint: str
    owner: str
    lease_until: float
    result: str | None
    created_at: float


@runtime_checkable
class JournalStore(Protocol):
    """Storage surface for the durable runtime."""

    async def get_step(
        self, session_id: str, step_name: str
    ) -> JournalEntry | None: ...

    async def put_step(
        self, session_id: str, step_name: str, value: Any
    ) -> None: ...

    async def get_stream(
        self, session_id: str, step_name: str
    ) -> list[Any] | None: ...

    async def put_stream(
        self, session_id: str, step_name: str, chunks: list[Any]
    ) -> None: ...

    async def put_checkpoint(self, cp: Checkpoint) -> None:
        """Persist a checkpoint; prune the session's oldest beyond
        the store's retention limit."""
        ...

    async def get_checkpoint(
        self, session_id: str, checkpoint_id: str
    ) -> Checkpoint | None: ...

    async def get_latest_checkpoint(
        self, session_id: str
    ) -> Checkpoint | None: ...

    async def list_checkpoints(
        self, session_id: str, limit: int = 50
    ) -> list[CheckpointMeta]:
        """Newest-first checkpoint metadata (id/turn/created_at only)."""
        ...

    async def prune(
        self,
        before: datetime | None = None,
        session_id: str | None = None,
    ) -> None:
        """Delete journal entries AND checkpoints matching ALL filters.

        ``before`` drops entries created before that instant (naive
        datetimes are interpreted in local time, matching
        ``datetime.timestamp()``); ``session_id`` restricts the purge
        to one session. With no filters, the whole journal is purged.
        Run keys (``idempotency_key`` records) are purged too, by
        ``before`` only: a call with a ``session_id`` leaves them.
        """
        ...

    async def aclose(self) -> None: ...


# ---------------------------------------------------------------------------
# In-memory store
# ---------------------------------------------------------------------------


def _checkpoint_order(cp: Checkpoint) -> tuple[float, str]:
    # created_at first; checkpoint_id (prefixed ULID, time-sortable)
    # breaks ties deterministically.
    return (cp.created_at.timestamp(), cp.checkpoint_id)


class InMemoryJournalStore:
    """Dict-backed journal. Process-local; lost on exit.

    ``max_checkpoints_per_session`` bounds checkpoint retention: on
    every :meth:`put_checkpoint` the oldest checkpoints beyond the
    limit are dropped. Values < 1 disable pruning (unbounded).
    """

    def __init__(self, *, max_checkpoints_per_session: int = 20) -> None:
        self._steps: dict[tuple[str, str], JournalEntry] = {}
        self._streams: dict[tuple[str, str], list[Any]] = {}
        self._stream_times: dict[tuple[str, str], float] = {}
        self._checkpoints: dict[str, list[Checkpoint]] = {}
        self._run_keys: dict[str, _RunKeyRow] = {}
        self._max_checkpoints = max_checkpoints_per_session
        self._lock = anyio.Lock()

    async def get_step(
        self, session_id: str, step_name: str
    ) -> JournalEntry | None:
        async with self._lock:
            return self._steps.get((session_id, step_name))

    async def put_step(
        self, session_id: str, step_name: str, value: Any
    ) -> None:
        async with self._lock:
            self._steps[(session_id, step_name)] = JournalEntry(
                value=value, created_at=time.time()
            )

    async def get_stream(
        self, session_id: str, step_name: str
    ) -> list[Any] | None:
        async with self._lock:
            chunks = self._streams.get((session_id, step_name))
            return list(chunks) if chunks is not None else None

    async def put_stream(
        self, session_id: str, step_name: str, chunks: list[Any]
    ) -> None:
        async with self._lock:
            self._streams[(session_id, step_name)] = list(chunks)
            self._stream_times[(session_id, step_name)] = time.time()

    # ---- checkpoint ops ---------------------------------------------------

    async def put_checkpoint(self, cp: Checkpoint) -> None:
        async with self._lock:
            cps = self._checkpoints.setdefault(cp.session_id, [])
            cps.append(cp)
            cps.sort(key=_checkpoint_order)
            if self._max_checkpoints > 0:
                del cps[: -self._max_checkpoints]

    async def get_checkpoint(
        self, session_id: str, checkpoint_id: str
    ) -> Checkpoint | None:
        async with self._lock:
            for cp in self._checkpoints.get(session_id, []):
                if cp.checkpoint_id == checkpoint_id:
                    return cp
        return None

    async def get_latest_checkpoint(
        self, session_id: str
    ) -> Checkpoint | None:
        async with self._lock:
            cps = self._checkpoints.get(session_id)
            return cps[-1] if cps else None

    async def list_checkpoints(
        self, session_id: str, limit: int = 50
    ) -> list[CheckpointMeta]:
        async with self._lock:
            cps = list(reversed(self._checkpoints.get(session_id, [])))
        return [
            CheckpointMeta(
                checkpoint_id=cp.checkpoint_id,
                turn=cp.turn,
                created_at=cp.created_at,
            )
            for cp in cps[:limit]
        ]

    # ---- gc ----------------------------------------------------------------

    async def prune(
        self,
        before: datetime | None = None,
        session_id: str | None = None,
    ) -> None:
        cutoff = before.timestamp() if before is not None else None

        def _matches(key: tuple[str, str], created_at: float) -> bool:
            if session_id is not None and key[0] != session_id:
                return False
            return not (cutoff is not None and created_at >= cutoff)

        async with self._lock:
            self._steps = {
                k: v
                for k, v in self._steps.items()
                if not _matches(k, v.created_at)
            }
            kept_streams = {
                k: v
                for k, v in self._streams.items()
                if not _matches(k, self._stream_times.get(k, 0.0))
            }
            self._streams = kept_streams
            self._stream_times = {
                k: t
                for k, t in self._stream_times.items()
                if k in kept_streams
            }
            for sid in list(self._checkpoints):
                remaining = [
                    cp
                    for cp in self._checkpoints[sid]
                    if not _matches((sid, ""), cp.created_at.timestamp())
                ]
                if remaining:
                    self._checkpoints[sid] = remaining
                else:
                    del self._checkpoints[sid]
            if session_id is None:
                self._run_keys = {
                    k: row
                    for k, row in self._run_keys.items()
                    if cutoff is not None and row.created_at >= cutoff
                }

    # ---- run keys (idempotency) ----------------------------------------------

    async def claim_run(
        self,
        key: str,
        *,
        fingerprint: str,
        session_id: str,
        owner: str,
        lease_s: float,
        now: float,
    ) -> RunClaim:
        async with self._lock:
            row = self._run_keys.get(key)
            if row is None:
                self._run_keys[key] = _RunKeyRow(
                    session_id=session_id,
                    fingerprint=fingerprint,
                    owner=owner,
                    lease_until=now + lease_s,
                    result=None,
                    created_at=now,
                )
                return RunClaim("started", session_id)
            outcome = _claim_outcome(row.fingerprint, row.lease_until, row.result, fingerprint, now)
            if outcome == "resumed":
                row.owner = owner
                row.lease_until = now + lease_s
            return RunClaim(outcome, row.session_id, row.result if outcome == "finished" else None)

    async def renew_run(self, key: str, *, owner: str, lease_s: float, now: float) -> bool:
        async with self._lock:
            row = self._run_keys.get(key)
            if row is None or row.owner != owner or row.result is not None:
                return False
            row.lease_until = now + lease_s
            return True

    async def finish_run(self, key: str, *, owner: str, result: str, now: float) -> bool:
        async with self._lock:
            row = self._run_keys.get(key)
            if row is None or row.owner != owner or row.result is not None:
                return False
            row.result = result
            row.lease_until = 0.0
            return True

    async def release_run(self, key: str, *, owner: str, now: float) -> None:
        async with self._lock:
            row = self._run_keys.get(key)
            if row is not None and row.owner == owner and row.result is None:
                row.lease_until = 0.0

    async def aclose(self) -> None:
        return None

    # ---- introspection (test helpers) -----------------------------------

    def step_keys(self) -> list[tuple[str, str]]:
        return list(self._steps.keys())

    def stream_keys(self) -> list[tuple[str, str]]:
        return list(self._streams.keys())


# ---------------------------------------------------------------------------
# SQLite store
# ---------------------------------------------------------------------------


_STEP_DDL = """
CREATE TABLE IF NOT EXISTS journal_steps (
    session_id TEXT NOT NULL,
    step_name  TEXT NOT NULL,
    value      BLOB NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (session_id, step_name)
)
"""

_STREAM_DDL = """
CREATE TABLE IF NOT EXISTS journal_streams (
    session_id TEXT NOT NULL,
    step_name  TEXT NOT NULL,
    chunks     BLOB NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (session_id, step_name)
)
"""

_CHECKPOINT_DDL = """
CREATE TABLE IF NOT EXISTS checkpoints (
    session_id    TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL PRIMARY KEY,
    turn          INTEGER NOT NULL,
    created_at    REAL NOT NULL,
    payload       TEXT NOT NULL
)
"""

_CHECKPOINT_INDEX_DDL = """
CREATE INDEX IF NOT EXISTS checkpoints_session_created
    ON checkpoints (session_id, created_at DESC)
"""

_RUN_KEY_DDL = """
CREATE TABLE IF NOT EXISTS run_keys (
    run_key     TEXT NOT NULL PRIMARY KEY,
    session_id  TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    owner       TEXT NOT NULL,
    lease_until REAL NOT NULL,
    result      TEXT,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
)
"""

# Postgres-flavoured DDL for :class:`PostgresJournalStore` below.
# ``BYTEA`` instead of ``BLOB``; ``DOUBLE PRECISION`` instead of ``REAL``.
_PG_STEP_DDL = """
CREATE TABLE IF NOT EXISTS journal_steps (
    session_id TEXT NOT NULL,
    step_name  TEXT NOT NULL,
    value      BYTEA NOT NULL,
    created_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (session_id, step_name)
)
"""

_PG_STREAM_DDL = """
CREATE TABLE IF NOT EXISTS journal_streams (
    session_id TEXT NOT NULL,
    step_name  TEXT NOT NULL,
    chunks     BYTEA NOT NULL,
    created_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (session_id, step_name)
)
"""

_PG_CHECKPOINT_DDL = """
CREATE TABLE IF NOT EXISTS checkpoints (
    session_id    TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL PRIMARY KEY,
    turn          INTEGER NOT NULL,
    created_at    DOUBLE PRECISION NOT NULL,
    payload       JSONB NOT NULL
)
"""

_PG_CHECKPOINT_INDEX_DDL = """
CREATE INDEX IF NOT EXISTS checkpoints_session_created
    ON checkpoints (session_id, created_at DESC)
"""

_PG_RUN_KEY_DDL = """
CREATE TABLE IF NOT EXISTS run_keys (
    run_key     TEXT NOT NULL PRIMARY KEY,
    session_id  TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    owner       TEXT NOT NULL,
    lease_until DOUBLE PRECISION NOT NULL,
    result      TEXT,
    created_at  DOUBLE PRECISION NOT NULL,
    updated_at  DOUBLE PRECISION NOT NULL
)
"""

# An UPDATE that only the key's current holder, before it has a
# result, may apply. Shared by renew / finish / release.
_RUN_KEY_HELD = "run_key = {k} AND owner = {o} AND result IS NULL"

# Keep only the newest N checkpoints for a session. Placeholder style
# differs per backend, so each store formats its own copy.
_SQLITE_CHECKPOINT_RETENTION_SQL = (
    "DELETE FROM checkpoints WHERE session_id = ? "
    "AND checkpoint_id NOT IN ("
    "SELECT checkpoint_id FROM checkpoints WHERE session_id = ? "
    "ORDER BY created_at DESC, checkpoint_id DESC LIMIT ?)"
)

_PG_CHECKPOINT_RETENTION_SQL = (
    "DELETE FROM checkpoints WHERE session_id = $1 "
    "AND checkpoint_id NOT IN ("
    "SELECT checkpoint_id FROM checkpoints WHERE session_id = $1 "
    "ORDER BY created_at DESC, checkpoint_id DESC LIMIT $2)"
)


#: Opening a journal file larger than this logs a reminder to prune it.
_LARGE_JOURNAL_BYTES = 1_000_000_000


class SqliteJournalStore:
    """SQLite-backed journal. Durable across process restarts.

    Holds one long-lived connection opened with
    ``check_same_thread=False`` and configured with ``journal_mode=WAL``,
    ``synchronous=NORMAL`` and ``busy_timeout=5000`` so concurrent runs
    (and concurrent processes) sharing the file coordinate instead of
    failing fast with ``database is locked``. Async entry points hop to
    a worker thread via :func:`anyio.to_thread.run_sync`; a
    :class:`threading.Lock` serialises all use of the shared connection
    because those hops may land on different worker threads.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        max_checkpoints_per_session: int = 20,
        serializer: Serializer = "json",
    ) -> None:
        self._serializer = _check_serializer(serializer)
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._closed = False
        self._max_checkpoints = max_checkpoints_per_session
        if self._path.exists() and self._path.stat().st_size > _LARGE_JOURNAL_BYTES:
            _log.warning(
                "the journal %s is over %d MB. It keeps every run until you delete old "
                "ones: await runtime.store.prune(before=...)",
                self._path, _LARGE_JOURNAL_BYTES // 1_000_000,
            )
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            # Pruned steps (tool results, transcripts) are zeroed on
            # disk rather than left in free pages.
            self._conn.execute("PRAGMA secure_delete = ON")
            self._conn.execute(_STEP_DDL)
            self._conn.execute(_STREAM_DDL)
            self._conn.execute(_CHECKPOINT_DDL)
            self._conn.execute(_CHECKPOINT_INDEX_DDL)
            self._conn.execute(_RUN_KEY_DDL)
            self._conn.commit()

    @property
    def path(self) -> Path:
        return self._path

    # ---- run keys (idempotency) ----------------------------------------------

    async def claim_run(
        self,
        key: str,
        *,
        fingerprint: str,
        session_id: str,
        owner: str,
        lease_s: float,
        now: float,
    ) -> RunClaim:
        return await anyio.to_thread.run_sync(
            self._claim_run_sync, key, fingerprint, session_id, owner, lease_s, now
        )

    def _claim_run_sync(
        self,
        key: str,
        fingerprint: str,
        session_id: str,
        owner: str,
        lease_s: float,
        now: float,
    ) -> RunClaim:
        with self._lock:
            # BEGIN IMMEDIATE takes the database write lock up front, so
            # a claim from another process on the same file waits
            # (busy_timeout) instead of reading the same free row.
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT session_id, fingerprint, lease_until, result "
                    "FROM run_keys WHERE run_key = ?",
                    (key,),
                ).fetchone()
                if row is None:
                    self._conn.execute(
                        "INSERT INTO run_keys (run_key, session_id, fingerprint, owner, "
                        "lease_until, result, created_at, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, NULL, ?, ?)",
                        (key, session_id, fingerprint, owner, now + lease_s, now, now),
                    )
                    claim = RunClaim("started", session_id)
                else:
                    outcome = _claim_outcome(row[1], row[2], row[3], fingerprint, now)
                    if outcome == "resumed":
                        self._conn.execute(
                            "UPDATE run_keys SET owner = ?, lease_until = ?, updated_at = ? "
                            "WHERE run_key = ?",
                            (owner, now + lease_s, now, key),
                        )
                    claim = RunClaim(outcome, row[0], row[3] if outcome == "finished" else None)
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
        return claim

    def _update_held_sync(self, key: str, owner: str, set_sql: str, params: tuple[Any, ...]) -> bool:
        where = _RUN_KEY_HELD.format(k="?", o="?")
        with self._lock:
            cur = self._conn.execute(
                f"UPDATE run_keys SET {set_sql} WHERE {where}", (*params, key, owner)
            )
            self._conn.commit()
            return cur.rowcount == 1

    async def renew_run(self, key: str, *, owner: str, lease_s: float, now: float) -> bool:
        return await anyio.to_thread.run_sync(
            self._update_held_sync,
            key,
            owner,
            "lease_until = ?, updated_at = ?",
            (now + lease_s, now),
        )

    async def finish_run(self, key: str, *, owner: str, result: str, now: float) -> bool:
        return await anyio.to_thread.run_sync(
            self._update_held_sync,
            key,
            owner,
            "result = ?, lease_until = 0, updated_at = ?",
            (result, now),
        )

    async def release_run(self, key: str, *, owner: str, now: float) -> None:
        await anyio.to_thread.run_sync(
            self._update_held_sync, key, owner, "lease_until = 0, updated_at = ?", (now,)
        )

    # ---- step ops --------------------------------------------------------

    async def get_step(
        self, session_id: str, step_name: str
    ) -> JournalEntry | None:
        return await anyio.to_thread.run_sync(
            self._get_step_sync, session_id, step_name
        )

    def _get_step_sync(
        self, session_id: str, step_name: str
    ) -> JournalEntry | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value, created_at FROM journal_steps "
                "WHERE session_id = ? AND step_name = ?",
                (session_id, step_name),
            ).fetchone()
        if row is None:
            return None
        ok, value = _load_value(row[0], self._serializer)
        return JournalEntry(value=value, created_at=row[1]) if ok else None

    async def put_step(
        self, session_id: str, step_name: str, value: Any
    ) -> None:
        await anyio.to_thread.run_sync(
            self._put_step_sync, session_id, step_name, value
        )

    def _put_step_sync(
        self, session_id: str, step_name: str, value: Any
    ) -> None:
        blob = _dump_value(value, self._serializer)
        if blob is None:
            return
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO journal_steps "
                "(session_id, step_name, value, created_at) "
                "VALUES (?, ?, ?, ?)",
                (session_id, step_name, blob, time.time()),
            )
            self._conn.commit()

    # ---- stream ops ------------------------------------------------------

    async def get_stream(
        self, session_id: str, step_name: str
    ) -> list[Any] | None:
        return await anyio.to_thread.run_sync(
            self._get_stream_sync, session_id, step_name
        )

    def _get_stream_sync(
        self, session_id: str, step_name: str
    ) -> list[Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT chunks FROM journal_streams "
                "WHERE session_id = ? AND step_name = ?",
                (session_id, step_name),
            ).fetchone()
        if row is None:
            return None
        ok, loaded = _load_value(row[0], self._serializer)
        if not ok:
            return None
        return list(loaded) if loaded is not None else []

    async def put_stream(
        self, session_id: str, step_name: str, chunks: list[Any]
    ) -> None:
        await anyio.to_thread.run_sync(
            self._put_stream_sync, session_id, step_name, list(chunks)
        )

    def _put_stream_sync(
        self, session_id: str, step_name: str, chunks: list[Any]
    ) -> None:
        blob = _dump_value(chunks, self._serializer)
        if blob is None:
            return
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO journal_streams "
                "(session_id, step_name, chunks, created_at) "
                "VALUES (?, ?, ?, ?)",
                (session_id, step_name, blob, time.time()),
            )
            self._conn.commit()

    # ---- checkpoint ops ---------------------------------------------------

    async def put_checkpoint(self, cp: Checkpoint) -> None:
        await anyio.to_thread.run_sync(self._put_checkpoint_sync, cp)

    def _put_checkpoint_sync(self, cp: Checkpoint) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO checkpoints "
                "(session_id, checkpoint_id, turn, created_at, payload) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    cp.session_id,
                    cp.checkpoint_id,
                    cp.turn,
                    cp.created_at.timestamp(),
                    cp.model_dump_json(),
                ),
            )
            if self._max_checkpoints > 0:
                self._conn.execute(
                    _SQLITE_CHECKPOINT_RETENTION_SQL,
                    (cp.session_id, cp.session_id, self._max_checkpoints),
                )
            self._conn.commit()

    async def get_checkpoint(
        self, session_id: str, checkpoint_id: str
    ) -> Checkpoint | None:
        return await anyio.to_thread.run_sync(
            self._get_checkpoint_sync, session_id, checkpoint_id
        )

    def _get_checkpoint_sync(
        self, session_id: str, checkpoint_id: str
    ) -> Checkpoint | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM checkpoints "
                "WHERE session_id = ? AND checkpoint_id = ?",
                (session_id, checkpoint_id),
            ).fetchone()
        if row is None:
            return None
        return Checkpoint.model_validate_json(row[0])

    async def get_latest_checkpoint(
        self, session_id: str
    ) -> Checkpoint | None:
        return await anyio.to_thread.run_sync(
            self._get_latest_checkpoint_sync, session_id
        )

    def _get_latest_checkpoint_sync(
        self, session_id: str
    ) -> Checkpoint | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM checkpoints WHERE session_id = ? "
                "ORDER BY created_at DESC, checkpoint_id DESC LIMIT 1",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return Checkpoint.model_validate_json(row[0])

    async def list_checkpoints(
        self, session_id: str, limit: int = 50
    ) -> list[CheckpointMeta]:
        return await anyio.to_thread.run_sync(
            self._list_checkpoints_sync, session_id, limit
        )

    def _list_checkpoints_sync(
        self, session_id: str, limit: int
    ) -> list[CheckpointMeta]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT checkpoint_id, turn, created_at FROM checkpoints "
                "WHERE session_id = ? "
                "ORDER BY created_at DESC, checkpoint_id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [
            CheckpointMeta(
                checkpoint_id=r[0],
                turn=r[1],
                created_at=datetime.fromtimestamp(r[2], tz=UTC),
            )
            for r in rows
        ]

    # ---- gc ---------------------------------------------------------------

    async def prune(
        self,
        before: datetime | None = None,
        session_id: str | None = None,
    ) -> None:
        """Delete entries matching all given filters (see protocol)."""
        await anyio.to_thread.run_sync(self._prune_sync, before, session_id)

    def _prune_sync(
        self, before: datetime | None, session_id: str | None
    ) -> None:
        clauses: list[str] = []
        params: list[Any] = []
        if before is not None:
            clauses.append("created_at < ?")
            params.append(before.timestamp())
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            self._conn.execute(f"DELETE FROM journal_steps{where}", params)
            self._conn.execute(f"DELETE FROM journal_streams{where}", params)
            self._conn.execute(f"DELETE FROM checkpoints{where}", params)
            if session_id is None:
                self._conn.execute(f"DELETE FROM run_keys{where}", params)
            self._conn.commit()

    # ---- lifecycle -------------------------------------------------------

    async def aclose(self) -> None:
        await anyio.to_thread.run_sync(self._close_sync)

    def _close_sync(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True


# ---------------------------------------------------------------------------
# Postgres store (Phase 5 production durable runtime)
# ---------------------------------------------------------------------------


class PostgresJournalStore:
    """Postgres-backed journal. Production-grade durable replay.

    Same shape as :class:`SqliteJournalStore` but uses ``asyncpg`` and
    a Postgres database. Designed for users who already run a Postgres
    instance for the rest of their stack (memory, audit, app state)
    and want their durable-runtime journal to live there too.

    Why not a DBOS adapter?

        DBOS Python's workflow model requires ``@DBOS.workflow()`` and
        ``@DBOS.communicator()`` decorators at module-load time. Our
        ``Runtime.step(name, fn, *args)`` API takes arbitrary
        callables at runtime, which doesn't compose cleanly with
        DBOS's static-decoration model. ``PostgresJournalStore``
        gives the same durability guarantee through our existing
        :class:`JournaledRuntime` architecture, with no decorator
        intrusion on user code.
    """

    def __init__(
        self,
        pool: Any,
        *,
        max_checkpoints_per_session: int = 20,
        serializer: Serializer = "json",
    ) -> None:
        self._pool = pool
        self._max_checkpoints = max_checkpoints_per_session
        self._serializer = _check_serializer(serializer)

    @classmethod
    async def connect(
        cls,
        dsn: str,
        *,
        min_size: int = 1,
        max_size: int = 10,
        max_checkpoints_per_session: int = 20,
        serializer: Serializer = "json",
    ) -> PostgresJournalStore:
        """Open an asyncpg pool and return the store rooted at it."""
        try:
            import asyncpg  # type: ignore[import-not-found, import-untyped]
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "asyncpg is not installed. "
                "Install with: pip install 'loomflow[postgres]'"
            ) from exc
        pool = await asyncpg.create_pool(
            dsn=dsn,
            min_size=min_size,
            max_size=max_size,
        )
        return cls(
            pool,
            max_checkpoints_per_session=max_checkpoints_per_session,
            serializer=serializer,
        )

    async def aclose(self) -> None:
        if self._pool is not None and hasattr(self._pool, "close"):
            await self._pool.close()

    # ---- schema ---------------------------------------------------------

    @staticmethod
    def schema_sql() -> list[str]:
        """Return the DDL needed to bootstrap this store's schema.

        Idempotent; safe to run on every process start.
        """
        return [
            _PG_STEP_DDL.strip(),
            _PG_STREAM_DDL.strip(),
            _PG_CHECKPOINT_DDL.strip(),
            _PG_CHECKPOINT_INDEX_DDL.strip(),
            _PG_RUN_KEY_DDL.strip(),
        ]

    async def init_schema(self) -> None:
        async with self._pool.acquire() as conn:
            for stmt in self.schema_sql():
                await conn.execute(stmt)

    # ---- run keys (idempotency) ----------------------------------------------

    async def claim_run(
        self,
        key: str,
        *,
        fingerprint: str,
        session_id: str,
        owner: str,
        lease_s: float,
        now: float,
    ) -> RunClaim:
        async with self._pool.acquire() as conn, conn.transaction():
            # Two tries: a row deleted (pruned) between the conflicting
            # INSERT and the SELECT is simply inserted on the second.
            for _ in range(2):
                inserted = await conn.fetchval(
                    "INSERT INTO run_keys (run_key, session_id, fingerprint, owner, "
                    "lease_until, result, created_at, updated_at) "
                    "VALUES ($1, $2, $3, $4, $5, NULL, $6, $6) "
                    "ON CONFLICT (run_key) DO NOTHING RETURNING run_key",
                    key,
                    session_id,
                    fingerprint,
                    owner,
                    now + lease_s,
                    now,
                )
                if inserted is not None:
                    return RunClaim("started", session_id)
                # FOR UPDATE: a concurrent claim on this key waits here
                # until this transaction commits, then sees its result.
                row = await conn.fetchrow(
                    "SELECT session_id, fingerprint, lease_until, result "
                    "FROM run_keys WHERE run_key = $1 FOR UPDATE",
                    key,
                )
                if row is None:
                    continue
                outcome = _claim_outcome(
                    row["fingerprint"], row["lease_until"], row["result"], fingerprint, now
                )
                if outcome == "resumed":
                    await conn.execute(
                        "UPDATE run_keys SET owner = $2, lease_until = $3, updated_at = $4 "
                        "WHERE run_key = $1",
                        key,
                        owner,
                        now + lease_s,
                        now,
                    )
                return RunClaim(
                    outcome,
                    row["session_id"],
                    row["result"] if outcome == "finished" else None,
                )
        raise RuntimeJournalError(f"could not claim run key {key!r}: it kept disappearing")

    async def _update_held(self, key: str, owner: str, set_sql: str, *params: Any) -> bool:
        n = len(params)
        where = _RUN_KEY_HELD.format(k=f"${n + 1}", o=f"${n + 2}")
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                f"UPDATE run_keys SET {set_sql} WHERE {where}", *params, key, owner
            )
        # asyncpg returns the command tag, e.g. "UPDATE 1".
        return str(status).rsplit(" ", 1)[-1] == "1"

    async def renew_run(self, key: str, *, owner: str, lease_s: float, now: float) -> bool:
        return await self._update_held(
            key, owner, "lease_until = $1, updated_at = $2", now + lease_s, now
        )

    async def finish_run(self, key: str, *, owner: str, result: str, now: float) -> bool:
        return await self._update_held(
            key, owner, "result = $1, lease_until = 0, updated_at = $2", result, now
        )

    async def release_run(self, key: str, *, owner: str, now: float) -> None:
        await self._update_held(key, owner, "lease_until = 0, updated_at = $1", now)

    # ---- step ops --------------------------------------------------------

    async def get_step(
        self, session_id: str, step_name: str
    ) -> JournalEntry | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT value, created_at FROM journal_steps "
                "WHERE session_id = $1 AND step_name = $2",
                session_id,
                step_name,
            )
        if row is None:
            return None
        ok, value = _load_value(row["value"], self._serializer)
        if not ok:
            return None
        return JournalEntry(value=value, created_at=row["created_at"])

    async def put_step(
        self, session_id: str, step_name: str, value: Any
    ) -> None:
        blob = _dump_value(value, self._serializer)
        if blob is None:
            return
        async with self._pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO journal_steps "
                "(session_id, step_name, value, created_at) "
                "VALUES ($1, $2, $3, $4) "
                "ON CONFLICT (session_id, step_name) DO UPDATE "
                "SET value = EXCLUDED.value, "
                "    created_at = EXCLUDED.created_at",
                session_id,
                step_name,
                blob,
                time.time(),
            )

    # ---- stream ops -----------------------------------------------------

    async def get_stream(
        self, session_id: str, step_name: str
    ) -> list[Any] | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT chunks FROM journal_streams "
                "WHERE session_id = $1 AND step_name = $2",
                session_id,
                step_name,
            )
        if row is None:
            return None
        ok, loaded = _load_value(row["chunks"], self._serializer)
        if not ok:
            return None
        return list(loaded) if loaded is not None else []

    async def put_stream(
        self, session_id: str, step_name: str, chunks: list[Any]
    ) -> None:
        blob = _dump_value(list(chunks), self._serializer)
        if blob is None:
            return
        async with self._pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO journal_streams "
                "(session_id, step_name, chunks, created_at) "
                "VALUES ($1, $2, $3, $4) "
                "ON CONFLICT (session_id, step_name) DO UPDATE "
                "SET chunks = EXCLUDED.chunks, "
                "    created_at = EXCLUDED.created_at",
                session_id,
                step_name,
                blob,
                time.time(),
            )

    # ---- checkpoint ops ---------------------------------------------------

    async def put_checkpoint(self, cp: Checkpoint) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO checkpoints "
                "(session_id, checkpoint_id, turn, created_at, payload) "
                "VALUES ($1, $2, $3, $4, $5) "
                "ON CONFLICT (checkpoint_id) DO UPDATE "
                "SET turn = EXCLUDED.turn, "
                "    created_at = EXCLUDED.created_at, "
                "    payload = EXCLUDED.payload",
                cp.session_id,
                cp.checkpoint_id,
                cp.turn,
                cp.created_at.timestamp(),
                cp.model_dump_json(),
            )
            if self._max_checkpoints > 0:
                await conn.execute(
                    _PG_CHECKPOINT_RETENTION_SQL,
                    cp.session_id,
                    self._max_checkpoints,
                )

    async def get_checkpoint(
        self, session_id: str, checkpoint_id: str
    ) -> Checkpoint | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT payload FROM checkpoints "
                "WHERE session_id = $1 AND checkpoint_id = $2",
                session_id,
                checkpoint_id,
            )
        if row is None:
            return None
        return Checkpoint.model_validate_json(row["payload"])

    async def get_latest_checkpoint(
        self, session_id: str
    ) -> Checkpoint | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT payload FROM checkpoints WHERE session_id = $1 "
                "ORDER BY created_at DESC, checkpoint_id DESC LIMIT 1",
                session_id,
            )
        if row is None:
            return None
        return Checkpoint.model_validate_json(row["payload"])

    async def list_checkpoints(
        self, session_id: str, limit: int = 50
    ) -> list[CheckpointMeta]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT checkpoint_id, turn, created_at FROM checkpoints "
                "WHERE session_id = $1 "
                "ORDER BY created_at DESC, checkpoint_id DESC LIMIT $2",
                session_id,
                limit,
            )
        return [
            CheckpointMeta(
                checkpoint_id=r["checkpoint_id"],
                turn=r["turn"],
                created_at=datetime.fromtimestamp(r["created_at"], tz=UTC),
            )
            for r in rows
        ]

    # ---- gc ---------------------------------------------------------------

    async def prune(
        self,
        before: datetime | None = None,
        session_id: str | None = None,
    ) -> None:
        """Delete entries matching all given filters (see protocol)."""
        clauses: list[str] = []
        params: list[Any] = []
        if before is not None:
            params.append(before.timestamp())
            clauses.append(f"created_at < ${len(params)}")
        if session_id is not None:
            params.append(session_id)
            clauses.append(f"session_id = ${len(params)}")
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        async with self._pool.acquire() as conn:
            await conn.execute(f"DELETE FROM journal_steps{where}", *params)
            await conn.execute(
                f"DELETE FROM journal_streams{where}", *params
            )
            await conn.execute(f"DELETE FROM checkpoints{where}", *params)
            if session_id is None:
                await conn.execute(f"DELETE FROM run_keys{where}", *params)
