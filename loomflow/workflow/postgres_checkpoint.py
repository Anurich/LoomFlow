"""A :class:`~loomflow.workflow.WorkflowCheckpointer` on Postgres.

One row per unfinished workflow run, for services that run more than
one process and already have a Postgres::

    store = await PostgresCheckpointer.connect("postgresql://...")
    await store.init_schema()
    result = await workflow.run(order, session_id="order-17", checkpointer=store)

Needs ``asyncpg`` (``pip install 'loomflow[postgres]'``).
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["PostgresCheckpointer"]

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,62}")


class PostgresCheckpointer:
    """Workflow checkpoints in one Postgres table.

    Pass an ``asyncpg`` pool, or let :meth:`connect` open one. Call
    :meth:`init_schema` once (it is safe to call on every start). Each
    ``save`` is one ``INSERT ... ON CONFLICT DO UPDATE``, so a crash
    leaves either the previous checkpoint or the new one.
    """

    def __init__(self, pool: Any, *, table: str = "loomflow_workflow_checkpoints") -> None:
        if not _IDENTIFIER.fullmatch(table):
            raise ValueError(
                f"table must be a plain SQL identifier (letters, digits, underscore), got {table!r}"
            )
        self._pool = pool
        self._table = table

    @classmethod
    async def connect(
        cls,
        dsn: str,
        *,
        table: str = "loomflow_workflow_checkpoints",
        min_size: int = 1,
        max_size: int = 10,
    ) -> PostgresCheckpointer:
        """Open an asyncpg pool and return the store on it."""
        try:
            import asyncpg  # type: ignore[import-not-found, import-untyped, unused-ignore]
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "asyncpg is not installed. Install with: pip install 'loomflow[postgres]'"
            ) from exc
        store = cls(None, table=table)  # validate the name before connecting
        store._pool = await asyncpg.create_pool(dsn=dsn, min_size=min_size, max_size=max_size)
        return store

    def schema_sql(self) -> list[str]:
        """The DDL :meth:`init_schema` runs."""
        return [
            f"CREATE TABLE IF NOT EXISTS {self._table} ("
            "key TEXT PRIMARY KEY, state BYTEA NOT NULL, "
            "updated_at TIMESTAMPTZ NOT NULL DEFAULT now())"
        ]

    async def init_schema(self) -> None:
        async with self._pool.acquire() as conn:
            for statement in self.schema_sql():
                await conn.execute(statement)

    async def load(self, key: str) -> bytes | None:
        async with self._pool.acquire() as conn:
            state = await conn.fetchval(f"SELECT state FROM {self._table} WHERE key = $1", key)
        return bytes(state) if state is not None else None

    async def save(self, key: str, state: bytes) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                f"INSERT INTO {self._table} (key, state) VALUES ($1, $2) "
                "ON CONFLICT (key) DO UPDATE SET state = EXCLUDED.state, updated_at = now()",
                key,
                state,
            )

    async def delete(self, key: str) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(f"DELETE FROM {self._table} WHERE key = $1", key)

    async def keys(self) -> list[str]:
        """The keys with a saved checkpoint (unfinished runs)."""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(f"SELECT key FROM {self._table} ORDER BY key")
        return [row["key"] for row in rows]

    async def aclose(self) -> None:
        if self._pool is not None and hasattr(self._pool, "close"):
            await self._pool.close()
