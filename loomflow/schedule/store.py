"""Where scheduled jobs live: in memory, in SQLite, or in Postgres.

A store keeps one row per job, keyed by ``(user_id, id)``, holding the
job as JSON, a version number (``rev``) and the time the job next needs
attention (``wake_at``, indexed). It knows nothing about schedules:
:meth:`ScheduleStore.replace` writes a job only if its ``rev`` is still
the one the caller read, and that one rule is what lets several
servers poll the same table without running a job twice.
"""

from __future__ import annotations

import builtins
import logging
import sqlite3
import threading
from collections.abc import Awaitable, Callable, Collection, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import anyio

from .jobs import ScheduledJob

__all__ = [
    "InMemoryScheduleStore",
    "PostgresScheduleStore",
    "ScheduleStore",
    "SqliteScheduleStore",
]


_log = logging.getLogger("loomflow.schedule")


def _user_key(user_id: str | None) -> str:
    return user_id or ""


def _ts(moment: datetime | None) -> float | None:
    return None if moment is None else moment.timestamp()


def _dump(job: ScheduledJob) -> str:
    return job.model_dump_json()


def _load(payload: str, rev: int) -> ScheduledJob:
    job = ScheduledJob.model_validate_json(payload)
    job.rev = rev
    return job


#: Payloads already reported as unreadable, so a poll every second
#: doesn't log each of them every second.
_reported: set[int] = set()


def _load_readable(rows: Iterable[tuple[str, int]]) -> builtins.list[ScheduledJob]:
    """The jobs in ``rows``, leaving out any that can't be read (a newer
    loomflow's format, a hand-edited row): one must not stop the rest."""
    jobs: builtins.list[ScheduledJob] = []
    for payload, rev in rows:
        try:
            jobs.append(_load(payload, rev))
        except ValueError as exc:
            mark = hash(payload)
            if mark not in _reported:
                if len(_reported) >= 10_000:
                    _reported.clear()
                _reported.add(mark)
                _log.error("skipping a scheduled job that can't be read: %s", exc)
    return jobs


async def _due_readable(
    fetch: Callable[[int], Awaitable[builtins.list[tuple[str, int]]]], limit: int
) -> builtins.list[ScheduledJob]:
    """Up to ``limit`` readable jobs. ``fetch(n)`` returns the first
    ``n`` due rows; unreadable ones stay due, so look past them."""
    count = limit
    while True:
        rows = await fetch(count)
        jobs = _load_readable(rows)
        if len(jobs) >= limit or len(rows) < count:
            return jobs[:limit]
        count *= 2


@runtime_checkable
class ScheduleStore(Protocol):
    """Storage for :class:`~loomflow.schedule.Scheduler`."""

    async def get(self, job_id: str, *, user_id: str | None) -> ScheduledJob | None:
        """The job, with its current ``rev``."""
        ...

    async def insert(self, job: ScheduledJob) -> bool:
        """Add a new job (``rev`` 1). False if ``(user_id, id)`` exists."""
        ...

    async def replace(self, job: ScheduledJob, *, rev: int) -> bool:
        """Write ``job`` (as ``rev + 1``) if the stored row is still at
        ``rev``. False when it changed or is gone."""
        ...

    async def delete(self, job_id: str, *, user_id: str | None) -> bool: ...

    async def list(
        self, *, user_id: str | None = None, all_users: bool = True, target: str | None = None
    ) -> builtins.list[ScheduledJob]:
        """Jobs, oldest first: every user's when ``all_users``, else
        ``user_id``'s only."""
        ...

    async def due(
        self, *, now: datetime, targets: Collection[str], limit: int
    ) -> builtins.list[ScheduledJob]:
        """Up to ``limit`` jobs for ``targets`` whose ``wake_at`` has
        come, earliest first."""
        ...

    async def aclose(self) -> None: ...


# ---------------------------------------------------------------------------
# In memory
# ---------------------------------------------------------------------------


class InMemoryScheduleStore:
    """Jobs in this process's memory: lost on exit, not shared with
    other processes. For tests and local development."""

    def __init__(self) -> None:
        # (user_key, id) -> (payload, rev, target, wake_at, created_at)
        self._rows: dict[tuple[str, str], tuple[str, int, str, float | None, float]] = {}
        self._lock = threading.Lock()

    async def get(self, job_id: str, *, user_id: str | None) -> ScheduledJob | None:
        row = self._rows.get((_user_key(user_id), job_id))
        return None if row is None else _load(row[0], row[1])

    async def insert(self, job: ScheduledJob) -> bool:
        key = (_user_key(job.user_id), job.id)
        with self._lock:
            if key in self._rows:
                return False
            self._rows[key] = (
                _dump(job), 1, job.target, _ts(job.wake_at), job.created_at.timestamp()
            )
        return True

    async def replace(self, job: ScheduledJob, *, rev: int) -> bool:
        key = (_user_key(job.user_id), job.id)
        with self._lock:
            row = self._rows.get(key)
            if row is None or row[1] != rev:
                return False
            self._rows[key] = (_dump(job), rev + 1, job.target, _ts(job.wake_at), row[4])
        return True

    async def delete(self, job_id: str, *, user_id: str | None) -> bool:
        with self._lock:
            return self._rows.pop((_user_key(user_id), job_id), None) is not None

    async def list(
        self, *, user_id: str | None = None, all_users: bool = True, target: str | None = None
    ) -> builtins.list[ScheduledJob]:
        rows = sorted(self._rows.items(), key=lambda kv: (kv[1][4], kv[0]))
        return _load_readable(
            (payload, rev)
            for (user_key, _), (payload, rev, row_target, _, _) in rows
            if (all_users or user_key == _user_key(user_id))
            and (target is None or row_target == target)
        )

    async def due(
        self, *, now: datetime, targets: Collection[str], limit: int
    ) -> builtins.list[ScheduledJob]:
        cutoff = now.timestamp()
        ready = sorted(
            (row for row in self._rows.values()
             if row[3] is not None and row[3] <= cutoff and row[2] in targets),
            key=lambda row: row[3] or 0.0,
        )
        return _load_readable((row[0], row[1]) for row in ready)[:limit]

    async def aclose(self) -> None:
        return None


# ---------------------------------------------------------------------------
# SQLite
# ---------------------------------------------------------------------------


_SQLITE_DDL = [
    """
    CREATE TABLE IF NOT EXISTS schedule_jobs (
        user_key   TEXT NOT NULL,
        job_id     TEXT NOT NULL,
        target     TEXT NOT NULL,
        wake_at    REAL,
        rev        INTEGER NOT NULL,
        payload    TEXT NOT NULL,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        PRIMARY KEY (user_key, job_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS schedule_jobs_wake ON schedule_jobs (wake_at)",
]


class SqliteScheduleStore:
    """Jobs in a SQLite file, shared by the processes on one machine.

    Can share the file of a :class:`~loomflow.runtime.SqliteRuntime`
    (its own table, ``schedule_jobs``). Same connection setup as the
    journal: WAL, ``busy_timeout=5000``, one connection behind a lock,
    calls run in a worker thread.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            for statement in _SQLITE_DDL:
                self._conn.execute(statement)
            self._conn.commit()

    @property
    def path(self) -> Path:
        return self._path

    def _query(self, sql: str, params: tuple[Any, ...]) -> builtins.list[tuple[Any, ...]]:
        with self._lock:
            return list(self._conn.execute(sql, params).fetchall())

    def _write(self, sql: str, params: tuple[Any, ...]) -> int:
        with self._lock:
            try:
                count = self._conn.execute(sql, params).rowcount
            except sqlite3.IntegrityError:
                self._conn.rollback()
                return 0
            self._conn.commit()
            return count

    async def get(self, job_id: str, *, user_id: str | None) -> ScheduledJob | None:
        rows = await anyio.to_thread.run_sync(
            self._query,
            "SELECT payload, rev FROM schedule_jobs WHERE user_key = ? AND job_id = ?",
            (_user_key(user_id), job_id),
        )
        return _load(rows[0][0], rows[0][1]) if rows else None

    async def insert(self, job: ScheduledJob) -> bool:
        now = datetime.now(UTC).timestamp()
        count = await anyio.to_thread.run_sync(
            self._write,
            "INSERT INTO schedule_jobs (user_key, job_id, target, wake_at, rev, payload, "
            "created_at, updated_at) VALUES (?, ?, ?, ?, 1, ?, ?, ?)",
            (
                _user_key(job.user_id), job.id, job.target, _ts(job.wake_at), _dump(job),
                job.created_at.timestamp(), now,
            ),
        )
        return count == 1

    async def replace(self, job: ScheduledJob, *, rev: int) -> bool:
        count = await anyio.to_thread.run_sync(
            self._write,
            "UPDATE schedule_jobs SET target = ?, wake_at = ?, rev = rev + 1, payload = ?, "
            "updated_at = ? WHERE user_key = ? AND job_id = ? AND rev = ?",
            (
                job.target, _ts(job.wake_at), _dump(job), datetime.now(UTC).timestamp(),
                _user_key(job.user_id), job.id, rev,
            ),
        )
        return count == 1

    async def delete(self, job_id: str, *, user_id: str | None) -> bool:
        count = await anyio.to_thread.run_sync(
            self._write,
            "DELETE FROM schedule_jobs WHERE user_key = ? AND job_id = ?",
            (_user_key(user_id), job_id),
        )
        return count == 1

    async def list(
        self, *, user_id: str | None = None, all_users: bool = True, target: str | None = None
    ) -> builtins.list[ScheduledJob]:
        where, params = [], []
        if not all_users:
            where.append("user_key = ?")
            params.append(_user_key(user_id))
        if target is not None:
            where.append("target = ?")
            params.append(target)
        clause = f" WHERE {' AND '.join(where)}" if where else ""
        rows = await anyio.to_thread.run_sync(
            self._query,
            f"SELECT payload, rev FROM schedule_jobs{clause} ORDER BY created_at, user_key, job_id",
            tuple(params),
        )
        return _load_readable((payload, rev) for payload, rev in rows)

    async def due(
        self, *, now: datetime, targets: Collection[str], limit: int
    ) -> builtins.list[ScheduledJob]:
        names = sorted(set(targets))
        if not names or limit < 1:
            return []
        marks = ", ".join("?" for _ in names)

        async def _fetch(count: int) -> builtins.list[tuple[str, int]]:
            rows = await anyio.to_thread.run_sync(
                self._query,
                "SELECT payload, rev FROM schedule_jobs WHERE wake_at IS NOT NULL AND wake_at <= ? "
                f"AND target IN ({marks}) ORDER BY wake_at LIMIT ?",
                (now.timestamp(), *names, count),
            )
            return [(payload, rev) for payload, rev in rows]

        return await _due_readable(_fetch, limit)

    async def aclose(self) -> None:
        with self._lock:
            self._conn.close()


# ---------------------------------------------------------------------------
# Postgres
# ---------------------------------------------------------------------------


_PG_DDL = [
    """
    CREATE TABLE IF NOT EXISTS schedule_jobs (
        user_key   TEXT NOT NULL,
        job_id     TEXT NOT NULL,
        target     TEXT NOT NULL,
        wake_at    DOUBLE PRECISION,
        rev        BIGINT NOT NULL,
        payload    TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        updated_at DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (user_key, job_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS schedule_jobs_wake ON schedule_jobs (wake_at)",
]


class PostgresScheduleStore:
    """Jobs in Postgres, shared by every server on the database.

    Takes an asyncpg pool, e.g. the one a
    :class:`~loomflow.runtime.PostgresRuntime` already holds (its own
    table, ``schedule_jobs``, created on first use). The pool is not
    closed by :meth:`aclose` unless the store opened it
    (:meth:`connect`).
    """

    def __init__(self, pool: Any, *, owns_pool: bool = False) -> None:
        self._pool = pool
        self._owns_pool = owns_pool
        self._ready = False

    @classmethod
    async def connect(cls, dsn: str, *, min_size: int = 1, max_size: int = 5) -> PostgresScheduleStore:
        try:
            import asyncpg  # type: ignore[import-not-found, import-untyped]
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "asyncpg is not installed. Install with: pip install 'loomflow[postgres]'"
            ) from exc
        pool = await asyncpg.create_pool(dsn=dsn, min_size=min_size, max_size=max_size)
        return cls(pool, owns_pool=True)

    @staticmethod
    def schema_sql() -> builtins.list[str]:
        """The DDL, for running it yourself. Idempotent."""
        return [statement.strip() for statement in _PG_DDL]

    async def init_schema(self) -> None:
        async with self._pool.acquire() as conn:
            for statement in self.schema_sql():
                await conn.execute(statement)
        self._ready = True

    async def _ensure(self) -> None:
        if not self._ready:
            await self.init_schema()

    async def get(self, job_id: str, *, user_id: str | None) -> ScheduledJob | None:
        await self._ensure()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT payload, rev FROM schedule_jobs WHERE user_key = $1 AND job_id = $2",
                _user_key(user_id), job_id,
            )
        return None if row is None else _load(row["payload"], row["rev"])

    async def insert(self, job: ScheduledJob) -> bool:
        await self._ensure()
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                "INSERT INTO schedule_jobs (user_key, job_id, target, wake_at, rev, payload, "
                "created_at, updated_at) VALUES ($1, $2, $3, $4, 1, $5, $6, $7) "
                "ON CONFLICT (user_key, job_id) DO NOTHING",
                _user_key(job.user_id), job.id, job.target, _ts(job.wake_at), _dump(job),
                job.created_at.timestamp(), datetime.now(UTC).timestamp(),
            )
        return bool(status == "INSERT 0 1")

    async def replace(self, job: ScheduledJob, *, rev: int) -> bool:
        await self._ensure()
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                "UPDATE schedule_jobs SET target = $1, wake_at = $2, rev = rev + 1, payload = $3, "
                "updated_at = $4 WHERE user_key = $5 AND job_id = $6 AND rev = $7",
                job.target, _ts(job.wake_at), _dump(job), datetime.now(UTC).timestamp(),
                _user_key(job.user_id), job.id, rev,
            )
        return bool(status == "UPDATE 1")

    async def delete(self, job_id: str, *, user_id: str | None) -> bool:
        await self._ensure()
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                "DELETE FROM schedule_jobs WHERE user_key = $1 AND job_id = $2",
                _user_key(user_id), job_id,
            )
        return bool(status == "DELETE 1")

    async def list(
        self, *, user_id: str | None = None, all_users: bool = True, target: str | None = None
    ) -> builtins.list[ScheduledJob]:
        await self._ensure()
        where: builtins.list[str] = []
        params: builtins.list[Any] = []
        if not all_users:
            params.append(_user_key(user_id))
            where.append(f"user_key = ${len(params)}")
        if target is not None:
            params.append(target)
            where.append(f"target = ${len(params)}")
        clause = f" WHERE {' AND '.join(where)}" if where else ""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT payload, rev FROM schedule_jobs{clause} "
                "ORDER BY created_at, user_key, job_id",
                *params,
            )
        return _load_readable((row["payload"], row["rev"]) for row in rows)

    async def due(
        self, *, now: datetime, targets: Collection[str], limit: int
    ) -> builtins.list[ScheduledJob]:
        names = sorted(set(targets))
        if not names or limit < 1:
            return []
        await self._ensure()

        async def _fetch(count: int) -> builtins.list[tuple[str, int]]:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT payload, rev FROM schedule_jobs WHERE wake_at IS NOT NULL "
                    "AND wake_at <= $1 AND target = ANY($2::text[]) ORDER BY wake_at LIMIT $3",
                    now.timestamp(), names, count,
                )
            return [(row["payload"], row["rev"]) for row in rows]

        return await _due_readable(_fetch, limit)

    async def aclose(self) -> None:
        if self._owns_pool and hasattr(self._pool, "close"):
            await self._pool.close()
