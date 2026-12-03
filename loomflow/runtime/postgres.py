"""Convenience: ``JournaledRuntime`` rooted at a Postgres pool.

Usage::

    runtime = await PostgresRuntime.connect("postgres://localhost/jeeves")
    await runtime.init_schema()
    agent = Agent("...", model="claude-opus-4-7", runtime=runtime)

The journal lives in four Postgres tables (``journal_steps``,
``journal_streams``, ``checkpoints`` and ``run_keys`` for idempotency
keys) which :meth:`init_schema` creates idempotently. A database set
up by an older version needs :meth:`init_schema` again for
``run_keys``.
Same protocol as :class:`SqliteRuntime`; production-grade durability
when paired with a managed Postgres instance.
"""

from __future__ import annotations

from typing import Any

from .journal import PostgresJournalStore, Serializer
from .journaled import JournaledRuntime


class PostgresRuntime(JournaledRuntime):
    """:class:`JournaledRuntime` backed by Postgres for cross-host
    durable replay."""

    name = "postgres"

    def __init__(
        self,
        pool: Any,
        *,
        max_checkpoints_per_session: int = 20,
        serializer: Serializer = "json",
    ) -> None:
        store = PostgresJournalStore(
            pool,
            max_checkpoints_per_session=max_checkpoints_per_session,
            serializer=serializer,
        )
        super().__init__(store=store)
        self._pg_store = store

    @classmethod
    async def connect(
        cls,
        dsn: str,
        *,
        min_size: int = 1,
        max_size: int = 10,
        max_checkpoints_per_session: int = 20,
        serializer: Serializer = "json",
    ) -> PostgresRuntime:
        """Open a fresh asyncpg pool and return the runtime rooted at it."""
        store = await PostgresJournalStore.connect(
            dsn,
            min_size=min_size,
            max_size=max_size,
            max_checkpoints_per_session=max_checkpoints_per_session,
            serializer=serializer,
        )
        instance = cls.__new__(cls)
        # Bypass ``__init__`` (which creates a new store from a pool)
        # because we already have the connected store.
        JournaledRuntime.__init__(instance, store=store)
        instance._pg_store = store
        return instance

    @property
    def pool(self) -> Any:
        """The asyncpg pool, for other stores on the same database
        (``loomflow.schedule.Scheduler`` keeps its jobs here)."""
        return self._pg_store._pool

    async def init_schema(self) -> None:
        """Create the journal tables if they don't already exist."""
        await self._pg_store.init_schema()

    async def aclose(self) -> None:
        """Close the underlying connection pool."""
        await self._pg_store.aclose()
