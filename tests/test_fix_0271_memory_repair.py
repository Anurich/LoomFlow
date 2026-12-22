"""0.27.1: facts an earlier version ended by mistake can be reopened,
and two processes writing one fact at the same time leave one current
value."""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from loomflow.core.types import Fact
from loomflow.embeddings import HashEmbedder
from loomflow.memory import InMemoryMemory
from loomflow.memory.facts import (
    ChromaFactStore,
    InMemoryFactStore,
    PostgresFactStore,
    RedisFactStore,
    SqliteFactStore,
    reopen_superseded_facts,
)

T0 = datetime(2026, 1, 1, tzinfo=UTC)
PG = os.environ.get("JEEVES_TEST_PG_DSN")
REDIS = os.environ.get("JEEVES_TEST_REDIS_URL")


@asynccontextmanager
async def _open(kind: str, tmp_path: Path, **kwargs: Any) -> AsyncIterator[Any]:
    unique = uuid.uuid4().hex[:8]
    store: Any
    if kind == "inmemory":
        store = InMemoryFactStore(**kwargs)
    elif kind == "sqlite":
        store = SqliteFactStore(tmp_path / "facts.db", **kwargs)
    elif kind == "chroma":
        pytest.importorskip("chromadb")
        store = ChromaFactStore.local(str(tmp_path / "chroma"), **kwargs)
    elif kind == "postgres":
        if not PG:
            pytest.skip("JEEVES_TEST_PG_DSN not set")
        import asyncpg
        from pgvector.asyncpg import register_vector

        first = await PostgresFactStore.connect(PG, embedder=HashEmbedder(dimensions=16))
        await first.init_schema()
        await first.aclose()
        pool = await asyncpg.create_pool(PG, min_size=8, max_size=8, init=register_vector)
        store = PostgresFactStore(
            pool,
            embedder=HashEmbedder(dimensions=16),
            table_prefix=f"t{unique}_",
            **kwargs,
        )
        await store.init_schema()
    else:
        if not REDIS:
            pytest.skip("JEEVES_TEST_REDIS_URL not set")
        from redis.asyncio import Redis

        store = RedisFactStore(Redis.from_url(REDIS), key_prefix=f"t{unique}:", **kwargs)
    try:
        yield store
    finally:
        await store.aclose()
        if kind == "postgres":
            await pool.close()


def _fact(predicate: str, obj: str, day: int, **extra: Any) -> Fact:
    return Fact(
        subject="user",
        predicate=predicate,
        object=obj,
        valid_from=T0 + timedelta(days=day),
        **{"user_id": "ann", **extra},
    )


async def _current(store: Any, predicate: str, user: str = "ann") -> set[str]:
    now = T0 + timedelta(days=99)
    facts = await store.query(predicate=predicate, valid_at=now, user_id=user)
    return {f.object for f in facts}


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["inmemory", "sqlite", "chroma", "postgres", "redis"])
async def test_reopening_wrongly_ended_facts(kind: str, tmp_path: Path) -> None:
    async with _open(kind, tmp_path) as store:
        # What 0.27.0 left behind: every predicate held one value.
        store._single_valued = None
        for fact in (
            _fact("allergic_to", "penicillin", 0),
            _fact("allergic_to", "nuts", 5),
            _fact("lives_in", "Paris", 0),
            _fact("lives_in", "Tokyo", 5),
            _fact("likes", "Slack", 0),
            _fact("likes", "Teams", 5),
            _fact("allergic_to", "dust", 0, valid_until=T0 + timedelta(days=2)),
            _fact("allergic_to", "milk", 0, user_id="bob"),
            _fact("allergic_to", "eggs", 5, user_id="bob"),
        ):
            await store.append(fact)
        assert await _current(store, "allergic_to") == {"nuts"}

        fresh = store
        fresh._single_valued = InMemoryFactStore()._single_valued
        listed = await reopen_superseded_facts(fresh)
        # Not the old city (one at a time), not the allergy that ended
        # on a day of its own.
        assert {(f.user_id, f.object) for f in listed} == {
            ("ann", "penicillin"), ("ann", "Slack"), ("bob", "milk"),
        }
        assert await _current(fresh, "allergic_to") == {"nuts"}  # listing changes nothing

        narrowed: dict[str, Any] = {"predicates": ["Allergic to"], "user_ids": ["ann"]}
        reopened = await reopen_superseded_facts(fresh, apply=True, **narrowed)
        assert [f.object for f in reopened] == ["penicillin"]
        assert await _current(fresh, "allergic_to") == {"nuts", "penicillin"}
        assert await _current(fresh, "allergic_to", "bob") == {"eggs"}
        assert await _current(fresh, "likes") == {"Teams"}
        assert await _current(fresh, "lives_in") == {"Tokyo"}
        assert await reopen_superseded_facts(fresh, apply=True, **narrowed) == []


@pytest.mark.anyio
async def test_reopening_takes_a_memory_and_skips_what_is_current(tmp_path: Path) -> None:
    store = InMemoryFactStore(single_valued_predicates="all")
    for obj, day in (("nuts", 0), ("milk", 1), ("nuts", 2)):
        await store.append(_fact("allergic_to", obj, day))
    assert await reopen_superseded_facts(store) == []  # "all": that is the rule here
    store._single_valued = InMemoryFactStore()._single_valued
    memory = InMemoryMemory(fact_store=store)
    # The first "nuts" is current again already.
    assert [f.object for f in await reopen_superseded_facts(memory)] == ["milk"]  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="fact store"):
        await reopen_superseded_facts(object())  # type: ignore[arg-type]


@pytest.mark.parametrize("kind", ["postgres", "redis"])
def test_concurrent_writers_leave_one_current_value(kind: str, tmp_path: Path) -> None:
    async def scenario() -> None:
        async with _open(kind, tmp_path) as store:
            other = _second_connection(store)
            for round_ in range(5):
                user = f"u{round_}"
                await asyncio.gather(
                    *(
                        (store if i % 2 else other).append(
                            _fact("lives_in", f"city{i}", i, user_id=user)
                        )
                        for i in range(8)
                    )
                )
                assert await _current(store, "lives_in", user) == {"city7"}

    asyncio.run(scenario())


def _second_connection(store: Any) -> Any:
    """Another store on the same data, as another process has it."""
    if isinstance(store, PostgresFactStore):
        return store  # each append takes its own connection of the pool
    return RedisFactStore(store._client, embedder=store._embedder, key_prefix=store._key_prefix)


def test_batches_in_opposite_order_do_not_deadlock(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with _open("postgres", tmp_path) as store:
            batch: Callable[[int], list[Fact]] = lambda n: [  # noqa: E731
                _fact(p, f"v{n}", n) for p in ("lives_in", "works_at", "name_is", "age")
            ]
            await asyncio.wait_for(
                asyncio.gather(
                    *(store.append_many(batch(n)[:: 1 if n % 2 else -1]) for n in range(12))
                ),
                20,
            )
            assert await _current(store, "works_at") == {"v11"}

    asyncio.run(scenario())
