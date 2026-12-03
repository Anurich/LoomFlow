"""pgvector setup for the Postgres memory and fact stores.

Two failures this guards against, both seen on real databases:

* A fresh database (no ``vector`` extension yet): ``connect()`` crashed
  with ``unknown type: public.vector`` before ``init_schema()`` could
  install the extension, and ``PostgresFactStore.connect()`` had no way
  around it at all.
* Supabase, which installs pgvector in an ``extensions`` schema: the
  codec was always registered for ``public.vector``, so every connect
  crashed, ``init_schema=True`` and ``memory="postgres://..."``
  included.

The offline tests drive ``connect()`` against a fake asyncpg. The live
tests (``JEEVES_TEST_PG_DSN``, a role that may create databases) each
make a throwaway database, so they start from a truly fresh state.
"""

from __future__ import annotations

import os
import secrets
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pytest

from loomflow.core.errors import ConfigError
from loomflow.core.types import Episode, Fact
from loomflow.memory.embedder import HashEmbedder
from loomflow.memory.postgres import PostgresMemory
from loomflow.memory.postgres_facts import PostgresFactStore
from loomflow.vectorstore._pgvector import (
    ensure_vector_extension,
    register_vector_codec,
)

pytestmark = pytest.mark.anyio

CREATE_SQL = "CREATE EXTENSION IF NOT EXISTS vector"


# ---------------------------------------------------------------------------
# Offline: a fake database the helpers and connect() talk to
# ---------------------------------------------------------------------------


class _ServerError(Exception):
    """Stands in for an asyncpg ``PostgresError`` (it has a sqlstate)."""

    def __init__(self, message: str, sqlstate: str) -> None:
        super().__init__(message)
        self.sqlstate = sqlstate


class _FakeDatabase:
    """Where the extension is installed, shared by every connection."""

    def __init__(
        self,
        installed_in: str | None = None,
        *,
        search_path: tuple[str, ...] = ("public",),
        create_error: Exception | None = None,
        installed_by_other_process: bool = False,
    ) -> None:
        self.installed_in = installed_in
        self.search_path = search_path
        self.create_error = create_error
        self.installed_by_other_process = installed_by_other_process
        self.executed: list[str] = []
        self.registered: list[str] = []
        self.events: list[str] = []


class _FakeConn:
    def __init__(self, db: _FakeDatabase) -> None:
        self.db = db
        self.closed = False

    async def fetchrow(self, sql: str) -> tuple[str, bool] | None:
        assert "pg_extension" in sql
        if self.db.installed_in is None:
            return None
        return self.db.installed_in, self.db.installed_in in self.db.search_path

    async def execute(self, sql: str) -> str:
        self.db.executed.append(sql)
        if self.db.create_error is not None:
            if self.db.installed_by_other_process:
                self.db.installed_in = "public"
            raise self.db.create_error
        self.db.installed_in = "public"
        return "CREATE EXTENSION"

    async def close(self) -> None:
        self.closed = True
        self.db.events.append("bootstrap closed")


@pytest.fixture
def fake_pg(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Patch asyncpg / pgvector so ``connect()`` talks to a fake database.

    Returns a function that installs a given :class:`_FakeDatabase`.
    The fake pool runs its ``init`` on one connection, as asyncpg does
    when it opens.
    """
    asyncpg = pytest.importorskip("asyncpg")
    pgvector_asyncpg = pytest.importorskip("pgvector.asyncpg")

    def install(db: _FakeDatabase) -> _FakeDatabase:
        async def fake_connect(dsn: str) -> _FakeConn:
            db.events.append("bootstrap opened")
            return _FakeConn(db)

        async def fake_create_pool(**kwargs: Any) -> Any:
            db.events.append("pool opened")
            await kwargs["init"](_FakeConn(db))

            class _Pool:
                async def close(self) -> None:
                    pass

            return _Pool()

        async def fake_register_vector(conn: Any, schema: str = "public") -> None:
            db.registered.append(schema)

        monkeypatch.setattr(asyncpg, "connect", fake_connect)
        monkeypatch.setattr(asyncpg, "create_pool", fake_create_pool)
        monkeypatch.setattr(pgvector_asyncpg, "register_vector", fake_register_vector)
        return db

    return install


CONNECTORS = {
    "memory": lambda: PostgresMemory.connect(
        "postgresql://fake/db", embedder=HashEmbedder()
    ),
    "facts": lambda: PostgresFactStore.connect(
        "postgresql://fake/db", embedder=HashEmbedder()
    ),
}


@pytest.mark.parametrize("store", sorted(CONNECTORS))
async def test_connect_installs_a_missing_extension_before_the_pool_opens(
    store: str, fake_pg: Any
) -> None:
    db = fake_pg(_FakeDatabase(installed_in=None))
    await CONNECTORS[store]()
    assert db.executed == [CREATE_SQL]
    assert db.events == ["bootstrap opened", "bootstrap closed", "pool opened"]
    assert db.registered == ["public"]


@pytest.mark.parametrize("store", sorted(CONNECTORS))
async def test_connect_runs_no_ddl_when_the_extension_is_there(
    store: str, fake_pg: Any
) -> None:
    db = fake_pg(_FakeDatabase(installed_in="public"))
    await CONNECTORS[store]()
    assert db.executed == []
    assert db.registered == ["public"]


@pytest.mark.parametrize("store", sorted(CONNECTORS))
async def test_codec_is_registered_in_the_schema_the_extension_lives_in(
    store: str, fake_pg: Any
) -> None:
    # Supabase: ``create extension vector with schema extensions``.
    db = fake_pg(
        _FakeDatabase(
            installed_in="extensions",
            search_path=("public", "extensions"),
        )
    )
    await CONNECTORS[store]()
    assert db.executed == []
    assert db.registered == ["extensions"]


@pytest.mark.parametrize("store", sorted(CONNECTORS))
async def test_a_role_that_cannot_install_it_gets_a_clear_error(
    store: str, fake_pg: Any
) -> None:
    fake_pg(
        _FakeDatabase(
            installed_in=None,
            create_error=_ServerError(
                'permission denied to create extension "vector"', "42501"
            ),
        )
    )
    with pytest.raises(ConfigError) as info:
        await CONNECTORS[store]()
    message = str(info.value)
    assert "permission denied" in message
    assert "CREATE EXTENSION vector;" in message


async def test_another_process_installing_it_first_is_fine(fake_pg: Any) -> None:
    # Two workers starting together on a fresh database: the loser's
    # CREATE EXTENSION can fail with a unique violation.
    db = fake_pg(
        _FakeDatabase(
            installed_in=None,
            create_error=_ServerError("duplicate key value", "23505"),
            installed_by_other_process=True,
        )
    )
    await PostgresMemory.connect("postgresql://fake/db", embedder=HashEmbedder())
    assert db.registered == ["public"]


async def test_a_network_error_is_not_relabelled() -> None:
    db = _FakeDatabase(installed_in=None, create_error=ConnectionResetError("gone"))
    with pytest.raises(ConnectionResetError):
        await ensure_vector_extension(_FakeConn(db))


async def test_extension_off_the_search_path_gets_a_clear_error() -> None:
    db = _FakeDatabase(installed_in="hidden", search_path=("public",))
    with pytest.raises(ConfigError) as info:
        await register_vector_codec(_FakeConn(db))
    assert "'hidden'" in str(info.value)
    assert "search_path" in str(info.value)


async def test_extension_missing_at_codec_time_gets_a_clear_error() -> None:
    with pytest.raises(ConfigError, match="CREATE EXTENSION vector;"):
        await register_vector_codec(_FakeConn(_FakeDatabase(installed_in=None)))


# ---------------------------------------------------------------------------
# Live: throwaway databases on a real server
# ---------------------------------------------------------------------------

live = pytest.mark.skipif(
    not os.environ.get("JEEVES_TEST_PG_DSN"),
    reason="JEEVES_TEST_PG_DSN env var not set",
)


def _with_database(dsn: str, database: str, *, user: str | None = None,
                   password: str | None = None) -> str:
    parts = urlsplit(dsn)
    netloc = parts.netloc
    if user is not None:
        host = parts.hostname or "localhost"
        port = f":{parts.port}" if parts.port else ""
        netloc = f"{user}:{password}@{host}{port}"
    return urlunsplit(parts._replace(netloc=netloc, path=f"/{database}"))


@asynccontextmanager
async def _throwaway_database(*setup: str) -> AsyncIterator[str]:
    """A new, empty database (``setup`` SQL run in it); dropped after."""
    asyncpg = pytest.importorskip("asyncpg")
    admin_dsn = os.environ["JEEVES_TEST_PG_DSN"]
    name = f"loomtest_{uuid.uuid4().hex[:10]}"
    admin = await asyncpg.connect(admin_dsn)
    try:
        await admin.execute(f"CREATE DATABASE {name}")
    except asyncpg.PostgresError as exc:
        await admin.close()
        pytest.skip(f"can't create a throwaway database: {exc}")
    dsn = _with_database(admin_dsn, name)
    try:
        if setup:
            conn = await asyncpg.connect(dsn)
            try:
                for sql in setup:
                    await conn.execute(sql)
            finally:
                await conn.close()
        yield dsn
    finally:
        await admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        await admin.close()


async def _extension_schema(dsn: str) -> str | None:
    import asyncpg  # type: ignore[import-not-found, import-untyped]

    conn = await asyncpg.connect(dsn)
    try:
        schema: str | None = await conn.fetchval(
            "SELECT n.nspname FROM pg_extension e JOIN pg_namespace n "
            "ON n.oid = e.extnamespace WHERE e.extname = 'vector'"
        )
        return schema
    finally:
        await conn.close()


async def _memory_round_trip(mem: PostgresMemory) -> None:
    await mem.init_schema()
    eid = await mem.remember(Episode(session_id="s", input="alpha", output="beta"))
    assert any(ep.id == eid for ep in await mem.recall("alpha", limit=1))


SUPABASE_LAYOUT = (
    "CREATE SCHEMA extensions",
    "CREATE EXTENSION vector WITH SCHEMA extensions",
    "ALTER ROLE CURRENT_USER IN DATABASE {db} "
    'SET search_path = "$user", public, extensions',
)


@asynccontextmanager
async def _supabase_like_database() -> AsyncIterator[str]:
    async with _throwaway_database() as dsn:
        import asyncpg

        conn = await asyncpg.connect(dsn)
        try:
            db = urlsplit(dsn).path.lstrip("/")
            for sql in SUPABASE_LAYOUT:
                await conn.execute(sql.format(db=db))
        finally:
            await conn.close()
        yield dsn


@live
async def test_live_memory_connect_then_init_schema_on_a_fresh_database() -> None:
    async with _throwaway_database() as dsn:
        assert await _extension_schema(dsn) is None
        mem = await PostgresMemory.connect(dsn, embedder=HashEmbedder())
        try:
            await _memory_round_trip(mem)
        finally:
            await mem.aclose()
        assert await _extension_schema(dsn) == "public"


@live
async def test_live_fact_store_connect_on_a_fresh_database() -> None:
    from datetime import UTC, datetime

    async with _throwaway_database() as dsn:
        store = await PostgresFactStore.connect(
            dsn, embedder=HashEmbedder(dimensions=16)
        )
        try:
            await store.init_schema()
            await store.append(
                Fact(
                    subject="alice",
                    predicate="lives_in",
                    object="Berlin",
                    valid_from=datetime(2026, 1, 1, tzinfo=UTC),
                    user_id="alice",
                )
            )
            facts = await store.query(subject="alice", user_id="alice")
            assert [f.object for f in facts] == ["Berlin"]
        finally:
            await store.aclose()


@live
async def test_live_supabase_layout_with_init_schema_and_facts() -> None:
    async with _supabase_like_database() as dsn:
        mem = await PostgresMemory.connect(
            dsn, embedder=HashEmbedder(), with_facts=True, init_schema=True
        )
        try:
            await _memory_round_trip(mem)
            assert mem.facts is not None
        finally:
            await mem.aclose()
        # Still only the one extension, where Supabase put it.
        assert await _extension_schema(dsn) == "extensions"


@live
async def test_live_supabase_layout_through_the_agent_memory_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from loomflow import Agent

    monkeypatch.setenv("LOOMFLOW_EMBEDDER", "hash")
    async with _supabase_like_database() as dsn:
        agent = Agent("You remember things.", model="echo", memory=dsn)
        try:
            await agent.run("My name is Alice.", user_id="alice", session_id="s1")
            recalled = await agent.memory.recall("Alice", user_id="alice", limit=5)
            assert any("Alice" in ep.input for ep in recalled)
        finally:
            await agent.aclose()


@live
async def test_live_extension_off_the_search_path_gets_a_clear_error() -> None:
    async with _throwaway_database(
        "CREATE SCHEMA hidden", "CREATE EXTENSION vector WITH SCHEMA hidden"
    ) as dsn:
        with pytest.raises(ConfigError, match="'hidden'.*search_path"):
            await PostgresMemory.connect(dsn, embedder=HashEmbedder())


@live
async def test_live_role_without_privilege_gets_a_clear_error() -> None:
    asyncpg = pytest.importorskip("asyncpg")
    role = f"loomtest_{uuid.uuid4().hex[:10]}"
    password = secrets.token_urlsafe(16)  # made up for this test only
    admin = await asyncpg.connect(os.environ["JEEVES_TEST_PG_DSN"])
    try:
        await admin.execute(f"CREATE ROLE {role} LOGIN PASSWORD '{password}'")
        async with _throwaway_database() as dsn:
            db = urlsplit(dsn).path.lstrip("/")
            await admin.execute(f"GRANT ALL ON DATABASE {db} TO {role}")
            role_dsn = _with_database(dsn, db, user=role, password=password)
            for connect in (
                lambda: PostgresMemory.connect(role_dsn, embedder=HashEmbedder()),
                lambda: PostgresFactStore.connect(role_dsn, embedder=HashEmbedder()),
            ):
                with pytest.raises(ConfigError) as info:
                    await connect()
                assert "CREATE EXTENSION vector;" in str(info.value)
            assert await _extension_schema(dsn) is None
    finally:
        await admin.execute(f"DROP ROLE IF EXISTS {role}")
        await admin.close()
