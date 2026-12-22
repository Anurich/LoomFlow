"""Chroma-backed bi-temporal fact store.

Each fact lives in a Chroma collection as a (id, embedding, document,
metadata) tuple. The metadata carries the bi-temporal fields:

* ``subject`` / ``predicate`` / ``object`` — strings
* ``confidence`` — float
* ``valid_from_ts`` / ``recorded_at_ts`` — unix-epoch floats
* ``valid_until_ts`` — unix-epoch float; ``0.0`` when still valid
* ``currently_valid`` — bool, mirrors ``valid_until_ts == 0`` so we
  can use it directly in Chroma's ``where`` filters
* ``sources`` — JSON-encoded list of episode ids

Supersession is two round-trips: a ``coll.get`` to find the prior
currently-valid facts with matching subject + predicate + different
object, followed by a ``coll.update`` that flips their
``currently_valid`` to false and stamps ``valid_until_ts`` to the new
fact's ``valid_from``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import anyio

from ...core.protocols import Embedder
from ...core.types import Fact, _normalize_predicate
from ...embeddings.hash import HashEmbedder
from ...vectorstore.chroma import get_or_create_cosine_collection
from .._user_key import decode_legacy_user_id, encode_user_id, user_id_where_clause
from .base import (
    SingleValued,
    as_utc,
    fetch_unique,
    is_keyword_only,
    plan_supersession,
    rank_facts_by_words,
    resolve_single_valued,
)

DEFAULT_FACTS_COLLECTION = "jeeves_facts"


class ChromaFactStore:
    """Bi-temporal fact store backed by a Chroma collection."""

    def __init__(
        self,
        client: Any,
        *,
        embedder: Embedder | None = None,
        collection_name: str = DEFAULT_FACTS_COLLECTION,
        single_valued_predicates: SingleValued = None,
    ) -> None:
        self._client = client
        self._embedder: Embedder = (
            embedder if embedder is not None else HashEmbedder()
        )
        self._collection_name = collection_name
        self._single_valued = resolve_single_valued(single_valued_predicates)
        self._collection: Any | None = None
        self._lock = anyio.Lock()

    # ---- factories -------------------------------------------------------

    @classmethod
    def local(
        cls,
        persist_directory: str,
        *,
        embedder: Embedder | None = None,
        collection_name: str = DEFAULT_FACTS_COLLECTION,
    ) -> ChromaFactStore:
        client = _make_client(persist_directory=persist_directory)
        return cls(
            client,
            embedder=embedder,
            collection_name=collection_name,
        )

    @classmethod
    def ephemeral(
        cls,
        *,
        embedder: Embedder | None = None,
        collection_name: str = DEFAULT_FACTS_COLLECTION,
    ) -> ChromaFactStore:
        client = _make_client(persist_directory=None)
        return cls(
            client,
            embedder=embedder,
            collection_name=collection_name,
        )

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    # ---- collection lazy-init -------------------------------------------

    async def _get_collection(self) -> Any:
        if self._collection is not None:
            return self._collection
        coll = await anyio.to_thread.run_sync(
            lambda: get_or_create_cosine_collection(
                self._client, self._collection_name
            )
        )
        self._collection = coll
        return coll

    # ---- mutation --------------------------------------------------------

    async def append(self, fact: Fact) -> str:
        triple = _triple_text(fact)
        embedding = await self._embedder.embed(triple)

        coll = await self._get_collection()

        async with self._lock:
            # Valid-time supersession (``plan_supersession``) over the
            # facts in this user's partition with the same subject +
            # predicate.
            existing = await anyio.to_thread.run_sync(
                lambda: coll.get(
                    where={
                        "$and": [
                            user_id_where_clause(fact.user_id),
                            {"subject": fact.subject},
                            {"predicate": fact.predicate},
                        ]
                    },
                    include=["metadatas"],
                )
            )
            stored = {
                eid: dict(meta or {})
                for eid, meta in zip(
                    existing.get("ids") or [],
                    existing.get("metadatas") or [],
                    strict=False,
                )
            }
            closes, until = plan_supersession(
                fact, [_metadata_to_fact(eid, meta) for eid, meta in stored.items()],
                self._single_valued,
            )
            fact = fact.model_copy(update={"valid_until": until})
            ids_to_close: list[str] = []
            metas_to_close: list[dict[str, Any]] = []
            for eid, valid_until in closes.items():
                meta = stored[eid]
                meta["currently_valid"] = False
                meta["valid_until_ts"] = valid_until.timestamp()
                ids_to_close.append(eid)
                metas_to_close.append(meta)

            if ids_to_close:
                await anyio.to_thread.run_sync(
                    lambda: coll.update(
                        ids=ids_to_close,
                        metadatas=metas_to_close,
                    )
                )

            metadata = _fact_to_metadata(fact)
            await anyio.to_thread.run_sync(
                lambda: coll.upsert(
                    ids=[fact.id],
                    embeddings=[embedding],
                    documents=[triple],
                    metadatas=[metadata],
                )
            )
        return fact.id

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
        coll = await self._get_collection()
        where = _build_where(subject, predicate, object_, valid_at, user_id)

        # Chroma's ``get`` can't order its results, and with ``limit``
        # it returns the *first inserted* rows: fetch every match, sort
        # newest-first, then slice.
        result = await anyio.to_thread.run_sync(
            lambda: coll.get(where=where, include=["metadatas"])
        )
        facts = _decode_get(result)
        # Sort by recorded_at desc; tie-break by valid_from desc.
        facts.sort(
            key=lambda f: (f.recorded_at, f.valid_from),
            reverse=True,
        )
        return facts[:limit]

    async def recall_text(
        self,
        query: str,
        *,
        limit: int = 5,
        valid_at: datetime | None = None,
        user_id: str | None = None,
    ) -> list[Fact]:
        coll = await self._get_collection()
        where = _build_where(None, None, None, valid_at, user_id)
        if is_keyword_only(self._embedder):
            rows = await anyio.to_thread.run_sync(
                lambda: coll.get(where=where, include=["metadatas"])
            )
            return rank_facts_by_words(query, _decode_get(rows), limit)
        query_embedding = await self._embedder.embed(query)

        async def fetch(size: int) -> list[Fact]:
            result = await anyio.to_thread.run_sync(
                lambda: coll.query(
                    query_embeddings=[query_embedding],
                    n_results=size,
                    where=where,
                    include=["metadatas"],
                )
            )
            return _decode_query(result)

        return await fetch_unique(fetch, limit)

    async def all_facts(self) -> list[Fact]:
        coll = await self._get_collection()
        result = await anyio.to_thread.run_sync(
            lambda: coll.get(include=["metadatas"])
        )
        return _decode_get(result)

    async def reopen(self, fact_ids: Sequence[str]) -> None:
        """Make closed facts current again (see
        :func:`~loomflow.memory.facts.reopen_superseded_facts`)."""
        coll = await self._get_collection()
        async with self._lock:
            found = await anyio.to_thread.run_sync(
                lambda: coll.get(ids=list(fact_ids), include=["metadatas"])
            )
            ids = list(found.get("ids") or [])
            metas = [
                {**(meta or {}), "currently_valid": True, "valid_until_ts": 0.0}
                for meta in found.get("metadatas") or []
            ]
            if ids:
                await anyio.to_thread.run_sync(lambda: coll.update(ids=ids, metadatas=metas))

    # ---- GDPR surface ------------------------------------------------------

    async def delete(
        self,
        *,
        user_id: str | None = None,
        before: datetime | None = None,
    ) -> int:
        """Delete every fact in the ``user_id`` partition (optionally
        only those recorded before ``before``). Returns the number of
        facts removed."""
        coll = await self._get_collection()
        where = user_id_where_clause(user_id)
        result = await anyio.to_thread.run_sync(
            lambda: coll.get(where=where, include=["metadatas"])
        )
        ids = [str(i) for i in (result.get("ids") or [])]
        if before is not None:
            metas = list(result.get("metadatas") or [])
            before_ts = as_utc(before).timestamp()
            kept: list[str] = []
            for i, fid in enumerate(ids):
                meta = metas[i] if i < len(metas) and metas[i] else {}
                recorded = float(meta.get("recorded_at_ts", 0.0) or 0.0)
                if recorded < before_ts:
                    kept.append(fid)
            ids = kept
        if ids:
            await anyio.to_thread.run_sync(lambda: coll.delete(ids=ids))
        return len(ids)

    async def count(self, *, user_id: str | None = None) -> int:
        """Count facts in the ``user_id`` partition without decoding
        them into :class:`Fact` models — metadata-only ``get`` and a
        ``len`` over the returned ids."""
        coll = await self._get_collection()
        where = user_id_where_clause(user_id)
        result = await anyio.to_thread.run_sync(
            lambda: coll.get(where=where, include=["metadatas"])
        )
        return len(result.get("ids") or [])

    async def aclose(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_client(*, persist_directory: str | None) -> Any:
    try:
        import chromadb
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "chromadb is not installed. "
            "Install with: pip install chromadb"
        ) from exc
    if persist_directory is None:
        return chromadb.EphemeralClient()
    return chromadb.PersistentClient(path=persist_directory)


def _triple_text(fact: Fact) -> str:
    return f"{fact.subject} {fact.predicate} {fact.object}"


def _fact_to_metadata(fact: Fact) -> dict[str, Any]:
    return {
        # Chroma rejects None metadata values — the anonymous bucket
        # uses the shared sentinel (see ``memory._user_key``); legacy
        # rows used the empty string and still decode on read.
        "user_id": encode_user_id(fact.user_id),
        "subject": fact.subject,
        "predicate": fact.predicate,
        "object": fact.object,
        "confidence": fact.confidence,
        "valid_from_ts": fact.valid_from.timestamp(),
        "valid_until_ts": (
            fact.valid_until.timestamp()
            if fact.valid_until is not None
            else 0.0
        ),
        "currently_valid": fact.valid_until is None,
        "recorded_at_ts": fact.recorded_at.timestamp(),
        "sources": json.dumps(list(fact.sources)),
    }


def _metadata_to_fact(eid: str, meta: dict[str, Any]) -> Fact:
    raw_sources = meta.get("sources", "[]")
    sources: list[str] = []
    if isinstance(raw_sources, str):
        try:
            sources = list(json.loads(raw_sources))
        except json.JSONDecodeError:
            sources = []
    valid_until: datetime | None = None
    until_ts = meta.get("valid_until_ts", 0.0) or 0.0
    if not meta.get("currently_valid", True):
        valid_until = datetime.fromtimestamp(float(until_ts), tz=UTC)
    user_id_val = decode_legacy_user_id(str(meta.get("user_id", "")))
    return Fact(
        id=eid,
        user_id=user_id_val,
        subject=str(meta.get("subject", "")),
        predicate=str(meta.get("predicate", "")),
        object=str(meta.get("object", "")),
        confidence=float(meta.get("confidence", 1.0)),
        valid_from=datetime.fromtimestamp(
            float(meta.get("valid_from_ts", 0.0)), tz=UTC
        ),
        valid_until=valid_until,
        recorded_at=datetime.fromtimestamp(
            float(meta.get("recorded_at_ts", 0.0)), tz=UTC
        ),
        sources=sources,
    )


def _decode_get(result: dict[str, Any]) -> list[Fact]:
    ids = result.get("ids") or []
    metas = result.get("metadatas") or []
    facts: list[Fact] = []
    for i, eid in enumerate(ids):
        meta = metas[i] if i < len(metas) and metas[i] is not None else {}
        facts.append(_metadata_to_fact(str(eid), dict(meta)))
    return facts


def _decode_query(result: dict[str, Any]) -> list[Fact]:
    """``coll.query`` returns nested lists (one per query). We always
    pass a single query, so we look at the first row."""
    ids_lists = result.get("ids") or [[]]
    metas_lists = result.get("metadatas") or [[]]
    ids = ids_lists[0] if ids_lists else []
    metas = metas_lists[0] if metas_lists else []
    facts: list[Fact] = []
    for i, eid in enumerate(ids):
        meta = metas[i] if i < len(metas) and metas[i] is not None else {}
        facts.append(_metadata_to_fact(str(eid), dict(meta)))
    return facts


def _build_where(
    subject: str | None,
    predicate: str | None,
    object_: str | None,
    valid_at: datetime | None,
    user_id: str | None,
) -> dict[str, Any] | None:
    """Compose Chroma ``where`` from optional filters. Always pins
    ``user_id`` (sentinel or legacy empty string for the anonymous
    bucket) so recall is namespace-partitioned by default. Multiple
    filters fold into a single ``$and``."""
    clauses: list[dict[str, Any]] = [user_id_where_clause(user_id)]
    if subject is not None:
        clauses.append({"subject": subject})
    if predicate is not None:
        clauses.append({"predicate": _normalize_predicate(predicate)})
    if object_ is not None:
        clauses.append({"object": object_})
    if valid_at is not None:
        ts = as_utc(valid_at).timestamp()
        clauses.append({"valid_from_ts": {"$lte": ts}})
        clauses.append(
            {
                "$or": [
                    {"currently_valid": True},
                    {"valid_until_ts": {"$gt": ts}},
                ]
            }
        )

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}
