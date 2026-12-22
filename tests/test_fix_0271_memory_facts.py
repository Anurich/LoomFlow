"""0.27.1: which facts a new fact ends, which ones the prompt shows,
and keeping facts apart by namespace."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from loomflow import Agent
from loomflow.core.types import Episode, Fact, ModelChunk
from loomflow.embeddings import HashEmbedder
from loomflow.memory import (
    ChromaFactStore,
    Consolidator,
    InMemoryFactStore,
    InMemoryMemory,
    PostgresFactStore,
    RedisFactStore,
    SqliteFactStore,
    resolve_memory,
)

pytestmark = pytest.mark.anyio

T0 = datetime(2026, 1, 1, tzinfo=UTC)
NOW = T0 + timedelta(days=300)


class _Redis:
    """The few hash commands the stores use, no RediSearch."""

    def __init__(self) -> None:
        self.data: dict[bytes, dict[bytes, Any]] = {}

    async def hset(self, key: Any, mapping: dict[Any, Any]) -> None:
        key = key if isinstance(key, bytes) else key.encode()
        self.data.setdefault(key, {}).update(mapping)

    async def scan(self, cursor: int = 0, match: bytes = b"*") -> tuple[int, list[bytes]]:
        return 0, [k for k in self.data if k.startswith(match.rstrip(b"*"))]

    async def hgetall(self, key: bytes) -> dict[bytes, Any]:
        return self.data[key]


STORES: dict[str, Callable[[Path], Any]] = {
    "inmemory": lambda _: InMemoryFactStore(),
    "inmemory-hash": lambda _: InMemoryFactStore(embedder=HashEmbedder(16)),
    "sqlite": lambda p: SqliteFactStore(p / "f.db"),
    "sqlite-hash": lambda p: SqliteFactStore(p / "f.db", embedder=HashEmbedder(16)),
    "chroma": lambda p: ChromaFactStore.local(str(p / "c")),
    "redis": lambda _: RedisFactStore(_Redis()),
}


@pytest.fixture(params=list(STORES))
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    if request.param == "chroma":
        pytest.importorskip("chromadb")
    return STORES[request.param](tmp_path)


def _fact(predicate: str, obj: str, day: int = 0, **kw: Any) -> Fact:
    return Fact(
        user_id="u",
        subject="user",
        predicate=predicate,
        object=obj,
        valid_from=T0 + timedelta(days=day),
        recorded_at=T0 + timedelta(days=day),
        **kw,
    )


async def _current(store: Any, predicate: str) -> set[str]:
    found = await store.query(user_id="u", predicate=predicate, valid_at=NOW, limit=50)
    return {f.object for f in found}


async def test_second_allergy_keeps_the_first_but_a_move_ends_the_old_city(store: Any) -> None:
    for day, name in enumerate(("penicillin", "nuts")):
        await store.append(_fact("allergic_to", name, day))
    for day, name in enumerate(("Paris", "Tokyo")):
        await store.append(_fact("lives_in", name, day))
    assert await _current(store, "allergic_to") == {"penicillin", "nuts"}
    assert await _current(store, "lives_in") == {"Tokyo"}


async def test_facts_of_one_episode_never_end_each_other(store: Any) -> None:
    for name in ("Paris", "Lyon"):
        await store.append(_fact("lives_in", name, sources=["ep1"]))
    assert await _current(store, "lives_in") == {"Paris", "Lyon"}


async def test_recall_shows_a_repeated_claim_once(store: Any) -> None:
    for day in range(12):
        await store.append(_fact("name_is", "Alice", day))
    await store.append(_fact("owns", "a dog with a rather long name", 20))
    found = await store.recall_text("what is the user name", user_id="u", limit=5, valid_at=NOW)
    assert [f.object for f in found].count("Alice") == 1
    assert len(found) == 2


async def test_fact_that_ended_before_1970_is_not_current(store: Any) -> None:
    await store.append(
        Fact(
            user_id="u", subject="user", predicate="lived_in", object="Bonn",
            valid_from=datetime(1950, 1, 1, tzinfo=UTC),
            valid_until=datetime(1960, 1, 1, tzinfo=UTC),
        )
    )
    (stored,) = await store.query(user_id="u")
    assert stored.valid_until == datetime(1960, 1, 1, tzinfo=UTC)
    assert await _current(store, "lived_in") == set()


async def test_single_valued_predicates_are_configurable() -> None:
    from loomflow.memory.facts import ReplacingFact

    everything = InMemoryFactStore(single_valued_predicates="all")
    custom = InMemoryFactStore(single_valued_predicates=["Favourite-Team"])
    for s in (everything, custom):
        for day, name in enumerate(("Ajax", "PSV")):
            await s.append(_fact("favourite_team", name, day))
        assert await _current(s, "favourite_team") == {"PSV"}
    replaced = InMemoryFactStore()
    await replaced.append(_fact("uses", "Slack"))
    await replaced.append(ReplacingFact(**_fact("uses", "Teams", 1).model_dump()))
    assert await _current(replaced, "uses") == {"Teams"}
    with pytest.raises(ValueError):
        InMemoryFactStore(single_valued_predicates="lives_in")  # type: ignore[arg-type]


class _Scripted:
    name = "scripted"

    def __init__(self, text: str) -> None:
        self.text = text
        self.seen: list[list[Any]] = []

    async def stream(self, messages: list[Any], **_: Any) -> AsyncIterator[ModelChunk]:
        self.seen.append(list(messages))
        yield ModelChunk(kind="text", text=self.text)
        yield ModelChunk(kind="finish", finish_reason="stop")


async def test_extractor_can_say_a_value_was_replaced() -> None:
    store = InMemoryFactStore()
    await store.append(_fact("uses", "Slack"))
    item = '{"subject": "user", "predicate": "uses", "object": "Teams", "replaces": true}'
    model = _Scripted(f"Here are the facts: [{item}] Done.")  # prose around the array
    episode = Episode(
        session_id="s", user_id="u", input="We switched to Teams", output="ok",
        occurred_at=T0 + timedelta(days=5),
    )
    await Consolidator(model=model).consolidate([episode], store=store)
    assert await _current(store, "uses") == {"Teams"}


async def test_prompt_holds_the_current_city_not_five_old_ones() -> None:
    memory = InMemoryMemory()
    cities = ["Paris", "Rome", "Oslo", "Lima", "Bern", "Delhi"]
    for day, city in enumerate(cities):
        await memory.facts.append(_fact("lives in", city, day))
    model = _Scripted("ok")
    await Agent("hi", model=model, memory=memory).run("where does the user lives in", user_id="u")
    prompt = "\n".join(m.content for m in model.seen[0][:-1])
    assert "Delhi" in prompt
    assert not any(city in prompt for city in cities[:-1])


async def test_sqlite_concurrent_moves_leave_one_current_city(tmp_path: Path) -> None:
    for attempt in range(8):
        store = SqliteFactStore(tmp_path / f"{attempt}.db")
        await asyncio.gather(*[store.append(_fact("lives_in", f"c{i}", i)) for i in range(8)])
        assert await _current(store, "lives_in") == {"c7"}


# ---- namespaces ------------------------------------------------------------


def _chroma(path: Path, **extra: Any) -> Any:
    pytest.importorskip("chromadb")
    return resolve_memory({"backend": "chroma", "path": str(path), "embedder": "hash", **extra})


async def test_chroma_namespaces_do_not_share_facts(tmp_path: Path) -> None:
    a, b = _chroma(tmp_path, namespace="app_a"), _chroma(tmp_path, namespace="app_b")
    await a.facts.append(_fact("salary", "100k"))
    assert await b.recall_facts("salary", user_id="u") == []
    await b.forget(user_id="u")
    assert await a.facts.count(user_id="u") == 1


async def test_chroma_default_namespace_keeps_its_existing_facts(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("chromadb")
    # What an earlier version left behind.
    await ChromaFactStore.local(str(tmp_path)).append(_fact("owns", "a boat"))
    assert len(await _chroma(tmp_path).recall_facts("boat", user_id="u")) == 1
    named = _chroma(tmp_path, namespace="app_a")
    assert "jeeves_facts" in caplog.text
    assert await named.recall_facts("boat", user_id="u") == []
    shared = _chroma(tmp_path, namespace="app_a", shared_facts=True)
    assert len(await shared.recall_facts("boat", user_id="u")) == 1


async def test_redis_namespace_has_its_own_index_and_fact_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from loomflow.memory.backends.redis import RedisMemory

    seen: list[dict[str, Any]] = []

    async def connect(url: str, **kw: Any) -> Any:
        seen.append(kw)
        return InMemoryMemory()

    monkeypatch.setattr(RedisMemory, "connect", connect)
    for extra in ({}, {"namespace": "a"}, {"namespace": "b"}):
        await resolve_memory({"backend": "redis", "embedder": "hash", **extra}).working()
    default, a, b = [(k.get("index_name"), k.get("fact_key_prefix")) for k in seen]
    assert default == ("jeeves_idx", "jeeves:fact:")
    assert len({*default, *a, *b}) == 6
    assert not any(str(prefix).startswith("jeeves:fact:") for _, prefix in (a, b))


class _Conn:
    def __init__(self, log: list[tuple[str, tuple[Any, ...]]]) -> None:
        self.log = log

    async def __aenter__(self) -> _Conn:
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None

    async def execute(self, sql: str, *args: Any) -> str:
        self.log.append((sql, args))
        return "DELETE 0"

    async def fetch(self, sql: str, *args: Any) -> list[Any]:
        self.log.append((sql, args))
        return []

    def transaction(self, **_: Any) -> _Conn:
        return self

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, int]:
        self.log.append((sql, args))
        return {"c": 0}


class _Pool:
    def __init__(self) -> None:
        self.log: list[tuple[str, tuple[Any, ...]]] = []

    def acquire(self) -> _Conn:
        return _Conn(self.log)


async def test_postgres_namespace_is_in_every_statement() -> None:
    pool = _Pool()
    store = PostgresFactStore(pool, namespace="app_a")
    await store.append(_fact("likes", "tea"))
    await store.query(user_id="u", valid_at=T0)
    await store.recall_text("tea", user_id="u")
    await store.count(user_id="u")
    await store.delete(user_id="u", before=T0)
    await store.all_facts()
    assert len(pool.log) == 7
    for sql, args in pool.log:
        assert "namespace" in sql and "app_a" in args
        # Every parameter is used, and none is missing.
        assert all(f"${n}" in sql for n in range(1, len(args) + 1))
        assert f"${len(args) + 1}" not in sql
    ddl = " ".join(store.schema_sql())
    assert "ADD COLUMN IF NOT EXISTS namespace TEXT NOT NULL DEFAULT 'default'" in ddl


@pytest.mark.parametrize("backend", ["sqlite", "inmemory"])
def test_backends_without_namespaces_say_so(backend: str) -> None:
    with pytest.warns(UserWarning, match="has no namespaces"):
        resolve_memory({"backend": backend, "namespace": "x", "embedder": "hash"})
