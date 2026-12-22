"""Redis-backed bi-temporal fact store.

Each fact lives in a Redis hash at ``{prefix}{id}`` (default prefix
``jeeves:fact:``). Fields:

* ``id`` / ``subject`` / ``predicate`` / ``object`` — strings
* ``confidence`` — string-encoded float
* ``valid_from_ts`` / ``recorded_at_ts`` — string-encoded floats
* ``valid_until_ts`` — string-encoded float (``"0"`` when still valid)
* ``currently_valid`` — ``b"1"`` / ``b"0"`` flag (mirror of
  ``valid_until_ts == 0``)
* ``sources`` — JSON-encoded list of episode ids
* ``embedding`` — float32 BLOB (only present when an embedder is
  configured)

Supersession is a brute-force scan: ``SCAN`` for all fact keys, find
those with matching subject + predicate that are currently valid and
have a different object, and ``HSET`` each to flip
``currently_valid=False`` + stamp ``valid_until_ts``. RediSearch with
HNSW + numeric/tag indexes is a follow-up.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sys
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from typing import Any

import anyio

from ...core.protocols import Embedder
from ...core.types import Fact, _normalize_predicate
from ...embeddings._vectors import cosine as _cosine
from ...embeddings._vectors import pack_float32, unpack_float32
from ...embeddings.hash import HashEmbedder
from .._user_key import decode_legacy_user_id, encode_user_id
from .base import (
    SingleValued,
    as_utc,
    can_supersede,
    is_keyword_only,
    plan_supersession,
    rank_facts_by_words,
    resolve_single_valued,
    unique_facts,
)

DEFAULT_KEY_PREFIX = "jeeves:fact:"


class RedisFactStore:
    """Bi-temporal fact store over plain Redis hashes."""

    def __init__(
        self,
        client: Any,
        *,
        embedder: Embedder | None = None,
        key_prefix: str = DEFAULT_KEY_PREFIX,
        single_valued_predicates: SingleValued = None,
    ) -> None:
        self._client = client
        self._embedder: Embedder = (
            embedder if embedder is not None else HashEmbedder()
        )
        self._key_prefix = key_prefix
        self._single_valued = resolve_single_valued(single_valued_predicates)
        self._lock = anyio.Lock()

    @classmethod
    async def connect(
        cls,
        url: str = "redis://localhost:6379/0",
        *,
        embedder: Embedder | None = None,
        key_prefix: str = DEFAULT_KEY_PREFIX,
    ) -> RedisFactStore:
        try:
            from redis.asyncio import (  # type: ignore[import-not-found, import-untyped]
                from_url,
            )
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "redis is not installed. "
                "Install with: pip install redis"
            ) from exc
        client = from_url(url, decode_responses=False)
        return cls(client, embedder=embedder, key_prefix=key_prefix)

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    async def aclose(self) -> None:
        if self._client is not None and hasattr(self._client, "aclose"):
            await self._client.aclose()

    # ---- mutation --------------------------------------------------------

    async def append(self, fact: Fact) -> str:
        triple = _triple_text(fact)
        embedding = await self._embedder.embed(triple)

        async with self._lock, self._topic_lock(fact):
            fact = await self._supersede(fact)
            await self._write_fact(fact, embedding)
        return fact.id

    def _topic_lock(self, fact: Fact) -> Any:
        """Holds off other processes writing about the same user,
        subject and predicate: two that both read first would each miss
        the other's fact and leave two current values."""
        lock = getattr(self._client, "lock", None)
        if lock is None or not can_supersede(fact, self._single_valued):
            return contextlib.nullcontext()
        topic = json.dumps([fact.user_id, fact.subject, fact.predicate])
        digest = hashlib.sha256(topic.encode("utf-8", "surrogatepass")).hexdigest()[:32]
        # Not under the key prefix, whose keys are all read as facts.
        # Expires on its own if the process holding it dies.
        return lock(f"loomflow:lock:{self._key_prefix}{digest}", timeout=30, blocking_timeout=60)

    async def _supersede(self, fact: Fact) -> Fact:
        """Valid-time supersession (``plan_supersession``); returns
        ``fact``, closed itself if it is the older claim."""
        keys: dict[str, Any] = {}
        candidates: list[Fact] = []
        async for key, data in self._scan_facts():
            # Namespace-scoped supersession: alice's facts never
            # invalidate bob's. Anonymous bucket (sentinel, or legacy
            # empty encoding) is its own namespace.
            other_user = decode_legacy_user_id(
                _decode_field(data.get(b"user_id", b""))
            )
            if other_user != fact.user_id:
                continue
            if _decode_field(data.get(b"subject", b"")) != fact.subject:
                continue
            if _decode_field(data.get(b"predicate", b"")) != fact.predicate:
                continue
            existing = _hash_to_fact(data)
            if existing is not None:
                keys[existing.id] = key
                candidates.append(existing)
        closes, until = plan_supersession(fact, candidates, self._single_valued)
        for existing_id, valid_until in closes.items():
            await self._client.hset(
                keys[existing_id],
                mapping={
                    b"currently_valid": b"0",
                    b"valid_until_ts": str(valid_until.timestamp()).encode("utf-8"),
                },
            )
        return fact.model_copy(update={"valid_until": until})

    async def reopen(self, fact_ids: Sequence[str]) -> None:
        """Make closed facts current again (see
        :func:`~loomflow.memory.facts.reopen_superseded_facts`)."""
        for fact_id in fact_ids:
            key = self._key_for(fact_id)
            if await self._client.hgetall(key):
                await self._client.hset(
                    key, mapping={b"currently_valid": b"1", b"valid_until_ts": b"0"}
                )

    async def _write_fact(
        self, fact: Fact, embedding: list[float]
    ) -> None:
        key = self._key_for(fact.id)
        valid_until_ts = (
            str(fact.valid_until.timestamp()).encode("utf-8")
            if fact.valid_until is not None
            else b"0"
        )
        mapping = {
            b"id": fact.id.encode("utf-8"),
            # Persist ``user_id`` so recall queries can filter by
            # namespace partition. The anonymous bucket uses the
            # shared sentinel (see ``memory._user_key``); legacy rows
            # encoded it as empty bytes and still decode correctly.
            b"user_id": encode_user_id(fact.user_id).encode("utf-8"),
            b"subject": fact.subject.encode("utf-8"),
            b"predicate": fact.predicate.encode("utf-8"),
            b"object": fact.object.encode("utf-8"),
            b"confidence": str(fact.confidence).encode("utf-8"),
            b"valid_from_ts": str(fact.valid_from.timestamp()).encode("utf-8"),
            b"valid_until_ts": valid_until_ts,
            b"currently_valid": b"1" if fact.valid_until is None else b"0",
            b"recorded_at_ts": str(fact.recorded_at.timestamp()).encode("utf-8"),
            b"sources": json.dumps(list(fact.sources)).encode("utf-8"),
            b"embedding": pack_float32(embedding),
        }
        await self._client.hset(key, mapping=mapping)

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
        valid_at_ts = as_utc(valid_at).timestamp() if valid_at is not None else None
        results: list[Fact] = []
        async for _key, data in self._scan_facts():
            fact = _hash_to_fact(data)
            if fact is None:
                continue
            # Hard namespace partition by ``user_id``.
            if fact.user_id != user_id:
                continue
            if subject is not None and fact.subject != subject:
                continue
            if predicate is not None and fact.predicate != _normalize_predicate(predicate):
                continue
            if object_ is not None and fact.object != object_:
                continue
            if valid_at_ts is not None and not _is_valid_at(fact, valid_at_ts):
                continue
            results.append(fact)
        results.sort(key=lambda f: f.recorded_at, reverse=True)
        return results[:limit]

    async def recall_text(
        self,
        query: str,
        *,
        limit: int = 5,
        valid_at: datetime | None = None,
        user_id: str | None = None,
    ) -> list[Fact]:
        if is_keyword_only(self._embedder):
            facts = await self.query(valid_at=valid_at, user_id=user_id, limit=sys.maxsize)
            return rank_facts_by_words(query, facts, limit)
        query_embedding = await self._embedder.embed(query)
        valid_at_ts = as_utc(valid_at).timestamp() if valid_at is not None else None

        scored: list[tuple[float, Fact]] = []
        async for _key, data in self._scan_facts():
            fact = _hash_to_fact(data)
            if fact is None:
                continue
            # Hard namespace partition by ``user_id``.
            if fact.user_id != user_id:
                continue
            if valid_at_ts is not None and not _is_valid_at(fact, valid_at_ts):
                continue
            blob = data.get(b"embedding")
            if not isinstance(blob, bytes | bytearray) or not blob:
                continue
            stored = unpack_float32(bytes(blob))
            scored.append((_cosine(query_embedding, stored), fact))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return unique_facts((f for _, f in scored), limit)

    async def all_facts(self) -> list[Fact]:
        out: list[Fact] = []
        async for _key, data in self._scan_facts():
            fact = _hash_to_fact(data)
            if fact is not None:
                out.append(fact)
        out.sort(key=lambda f: f.recorded_at, reverse=True)
        return out

    # ---- GDPR surface ------------------------------------------------------

    async def delete(
        self,
        *,
        user_id: str | None = None,
        before: datetime | None = None,
    ) -> int:
        """Delete every fact in the ``user_id`` partition (optionally
        only those recorded before ``before``). Keys are removed in
        one batched ``UNLINK`` (``DEL`` fallback). Returns the number
        of facts removed."""
        keys: list[bytes] = []
        async for key, data in self._scan_facts():
            fact = _hash_to_fact(data)
            if fact is None:
                continue
            if fact.user_id != user_id:
                continue
            if before is not None and fact.recorded_at >= as_utc(before):
                continue
            keys.append(key)
        if not keys:
            return 0
        unlink = getattr(self._client, "unlink", None)
        if unlink is not None:
            result = await unlink(*keys)
        else:
            result = await self._client.delete(*keys)
        try:
            return int(result)
        except (TypeError, ValueError):
            return len(keys)

    async def count(self, *, user_id: str | None = None) -> int:
        """Key-scan count of the ``user_id`` partition."""
        total = 0
        async for _key, data in self._scan_facts():
            fact = _hash_to_fact(data)
            if fact is not None and fact.user_id == user_id:
                total += 1
        return total

    # ---- scanning helpers ------------------------------------------------

    def _key_for(self, fact_id: str) -> bytes:
        return f"{self._key_prefix}{fact_id}".encode()

    async def _scan_facts(
        self,
    ) -> AsyncIterator[tuple[bytes, dict[bytes, Any]]]:
        cursor: int = 0
        match = f"{self._key_prefix}*".encode()
        while True:
            cursor, keys = await self._client.scan(
                cursor=cursor, match=match
            )
            # Pipeline the per-key HGETALLs — one round-trip per SCAN
            # page instead of one per key (mirrors
            # ``RedisMemory._scan_all_episodes``). Falls back to
            # sequential calls for clients (fakes) without pipeline
            # support.
            key_list = list(keys)
            for key, data in zip(
                key_list,
                await self._hgetall_many(key_list),
                strict=True,
            ):
                if data:
                    yield key, _normalize_keys(data)
            if cursor == 0:
                break

    async def _hgetall_many(self, keys: list[Any]) -> list[dict[Any, Any]]:
        if not keys:
            return []
        pipeline_factory = getattr(self._client, "pipeline", None)
        if pipeline_factory is None:
            return [await self._client.hgetall(key) for key in keys]
        async with pipeline_factory(transaction=False) as pipe:
            for key in keys:
                pipe.hgetall(key)
            results = await pipe.execute()
        return list(results)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _triple_text(fact: Fact) -> str:
    return f"{fact.subject} {fact.predicate} {fact.object}"


def _normalize_keys(data: dict[Any, Any]) -> dict[bytes, Any]:
    """Coerce all keys to ``bytes`` so we can index uniformly."""
    out: dict[bytes, Any] = {}
    for k, v in data.items():
        if isinstance(k, bytes):
            out[k] = v
        else:
            out[str(k).encode("utf-8")] = v
    return out


def _decode_field(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _hash_to_fact(data: dict[bytes, Any]) -> Fact | None:
    eid = _decode_field(data.get(b"id", b""))
    if not eid:
        return None
    sources_raw = _decode_field(data.get(b"sources", "[]"))
    try:
        sources = list(json.loads(sources_raw))
    except json.JSONDecodeError:
        sources = []
    try:
        valid_from_ts = float(_decode_field(data.get(b"valid_from_ts", "0")))
        recorded_at_ts = float(
            _decode_field(data.get(b"recorded_at_ts", "0"))
        )
        valid_until_ts = float(
            _decode_field(data.get(b"valid_until_ts", "0"))
        )
    except ValueError:
        return None
    # The flag decides: an end before 1970 is a negative timestamp.
    flag = _decode_field(data.get(b"currently_valid", b""))
    valid_until = (
        datetime.fromtimestamp(valid_until_ts, tz=UTC)
        if flag == "0" or (flag != "1" and valid_until_ts > 0)
        else None
    )
    try:
        confidence = float(_decode_field(data.get(b"confidence", "1.0")))
    except ValueError:
        confidence = 1.0
    user_id_val = decode_legacy_user_id(
        _decode_field(data.get(b"user_id", b""))
    )
    return Fact(
        id=eid,
        user_id=user_id_val,
        subject=_decode_field(data.get(b"subject", b"")),
        predicate=_decode_field(data.get(b"predicate", b"")),
        object=_decode_field(data.get(b"object", b"")),
        confidence=confidence,
        valid_from=datetime.fromtimestamp(valid_from_ts, tz=UTC),
        valid_until=valid_until,
        recorded_at=datetime.fromtimestamp(recorded_at_ts, tz=UTC),
        sources=sources,
    )


def _is_valid_at(fact: Fact, when_ts: float) -> bool:
    if when_ts < fact.valid_from.timestamp():
        return False
    if fact.valid_until is None:
        return True
    return when_ts < fact.valid_until.timestamp()
