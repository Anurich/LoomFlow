"""Dict-backed bi-temporal fact store: :class:`InMemoryFactStore`."""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from datetime import datetime

import anyio

from ...core.protocols import Embedder
from ...core.types import Fact, _normalize_predicate
from ...embeddings._vectors import cosine as _cosine
from .base import (
    SingleValued,
    _is_valid_at,
    _tokenize,
    _triple_text,
    is_keyword_only,
    plan_supersession,
    rank_facts_by_words,
    resolve_single_valued,
    unique_facts,
)


class InMemoryFactStore:
    """Dict-backed bi-temporal fact store.

    All operations are coordinated by an :class:`anyio.Lock` so
    concurrent appends from the consolidator and reads from the agent
    loop don't tear the index.

    When an ``embedder`` is supplied, every appended fact's triple
    (``"subject predicate object"``) is embedded and stored alongside
    the fact, and :meth:`recall_text` ranks by cosine similarity
    against the query's embedding. When no embedder is given,
    :meth:`recall_text` falls back to token-overlap matching.

    ``single_valued_predicates`` picks the predicates whose new value
    ends the old one (see :mod:`loomflow.memory.facts.base`).
    """

    def __init__(
        self,
        *,
        embedder: Embedder | None = None,
        single_valued_predicates: SingleValued = None,
    ) -> None:
        self._facts: dict[str, Fact] = {}
        self._embeddings: dict[str, list[float]] = {}
        self._embedder = embedder
        self._single_valued = resolve_single_valued(single_valued_predicates)
        self._lock = anyio.Lock()

    @property
    def embedder(self) -> Embedder | None:
        return self._embedder

    # ---- mutation --------------------------------------------------------

    async def append(self, fact: Fact) -> str:
        """Append a fact, invalidating any superseded predecessors.

        Supersession follows valid time, not arrival order (see
        :func:`plan_supersession`): a contradicted earlier fact ends
        where the new one begins, and a backfilled older fact ends
        where the newer one begins.
        """
        # Embed outside the lock — embedders may make network calls.
        embedding: list[float] | None = None
        if self._embedder is not None:
            embedding = await self._embedder.embed(_triple_text(fact))

        async with self._lock:
            # Namespace-scoped (alice's facts never invalidate bob's)
            # valid-time supersession; see ``plan_supersession``.
            fact = self._supersede(fact)
            self._facts[fact.id] = fact
            if embedding is not None:
                self._embeddings[fact.id] = embedding
            return fact.id

    async def reopen(self, fact_ids: Sequence[str]) -> None:
        """Make closed facts current again (see
        :func:`~loomflow.memory.facts.reopen_superseded_facts`)."""
        async with self._lock:
            for fact_id in fact_ids:
                if fact_id in self._facts:
                    self._facts[fact_id] = self._facts[fact_id].model_copy(
                        update={"valid_until": None}
                    )

    def _supersede(self, fact: Fact) -> Fact:
        """Close the facts ``fact`` contradicts (call under the lock);
        returns ``fact``, closed itself if it is the older claim."""
        closes, until = plan_supersession(
            fact, self._facts.values(), self._single_valued
        )
        for existing_id, valid_until in closes.items():
            self._facts[existing_id] = self._facts[existing_id].model_copy(
                update={"valid_until": valid_until}
            )
        if until != fact.valid_until:
            fact = fact.model_copy(update={"valid_until": until})
        return fact

    async def append_many(self, facts: Iterable[Fact]) -> list[str]:
        """Append a batch of facts. Embedder calls are coalesced via
        :meth:`Embedder.embed_batch` when an embedder is configured —
        one network round-trip for the batch instead of N.
        """
        materialised = list(facts)
        if not materialised:
            return []

        # Single batch embedding for all triples up front.
        embeddings: list[list[float] | None]
        if self._embedder is not None:
            triples = [_triple_text(f) for f in materialised]
            embeddings = list(await self._embedder.embed_batch(triples))
        else:
            embeddings = [None] * len(materialised)

        ids: list[str] = []
        for fact, emb in zip(materialised, embeddings, strict=True):
            ids.append(await self._append_with_embedding(fact, emb))
        return ids

    async def _append_with_embedding(
        self,
        fact: Fact,
        embedding: list[float] | None,
    ) -> str:
        """Append using a pre-computed embedding (skip the per-fact
        ``embed()`` call). Same supersession rules as :meth:`append`.
        """
        async with self._lock:
            fact = self._supersede(fact)
            self._facts[fact.id] = fact
            if embedding is not None:
                self._embeddings[fact.id] = embedding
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
        async with self._lock:
            results = list(self._facts.values())

        # Hard namespace partition by ``user_id``.
        results = [f for f in results if f.user_id == user_id]
        if subject is not None:
            results = [f for f in results if f.subject == subject]
        if predicate is not None:
            # Match the canonical form stored on Fact.predicate so a
            # query for "Name_Is" finds facts stored as "name_is".
            canonical = _normalize_predicate(predicate)
            results = [f for f in results if f.predicate == canonical]
        if object_ is not None:
            results = [f for f in results if f.object == object_]
        if valid_at is not None:
            results = [f for f in results if _is_valid_at(f, valid_at)]

        # Most recently recorded first.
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
        """Rank facts against ``query``.

        With an embedder configured: cosine-similarity over the query's
        embedding vs each fact triple's stored embedding. Without one:
        token-overlap with a small stop-word list (longer overlaps
        win, ties break by shorter haystack = more specific match).

        ``user_id`` partitions the candidate set as a hard namespace
        boundary — see :class:`Fact` for semantics.
        """
        async with self._lock:
            facts = list(self._facts.values())
            embeddings = dict(self._embeddings)

        # Footgun protection — see ``InMemoryMemory.recall``.
        if user_id is None and any(f.user_id is not None for f in facts):
            from ...core.context import IsolationWarning
            warnings.warn(
                "FactStore.recall_text called without user_id, but the "
                "store contains facts for one or more named users. The "
                "anonymous bucket is partitioned from named-user "
                "buckets, so this query will only see anonymous facts. "
                "Did you forget to pass user_id=?",
                IsolationWarning,
                stacklevel=3,
            )

        # Hard namespace partition by ``user_id``.
        facts = [f for f in facts if f.user_id == user_id]
        if valid_at is not None:
            facts = [f for f in facts if _is_valid_at(f, valid_at)]

        if is_keyword_only(self._embedder):
            return rank_facts_by_words(query, facts, limit)
        if self._embedder is not None:
            return await self._recall_text_embedding(
                query, facts, embeddings, limit
            )
        return self._recall_text_tokens(query, facts, limit)

    async def _recall_text_embedding(
        self,
        query: str,
        facts: list[Fact],
        embeddings: dict[str, list[float]],
        limit: int,
    ) -> list[Fact]:
        if not facts:
            return []
        assert self._embedder is not None
        query_emb = await self._embedder.embed(query)
        scored: list[tuple[float, Fact]] = []
        for f in facts:
            emb = embeddings.get(f.id)
            if emb is None:
                continue
            scored.append((_cosine(query_emb, emb), f))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return unique_facts((f for _, f in scored), limit)

    def _recall_text_tokens(
        self,
        query: str,
        facts: list[Fact],
        limit: int,
    ) -> list[Fact]:
        query_tokens = _tokenize(query)
        if not query_tokens:
            facts.sort(key=lambda f: f.recorded_at, reverse=True)
            return unique_facts(facts, limit)

        scored: list[tuple[int, int, Fact]] = []
        for f in facts:
            haystack = f"{f.subject} {f.predicate} {f.object}"
            haystack_tokens = _tokenize(haystack)
            overlap = sum(1 for t in query_tokens if t in haystack_tokens)
            if overlap > 0:
                # Higher overlap first; shorter haystack second.
                scored.append((-overlap, len(haystack), f))
        # Key on the two numbers only: a tie must not compare Facts.
        scored.sort(key=lambda entry: entry[:2])
        return unique_facts((f for _, _, f in scored), limit)

    async def all_facts(self) -> list[Fact]:
        async with self._lock:
            return list(self._facts.values())

    async def delete(
        self,
        *,
        user_id: str | None = None,
        before: datetime | None = None,
    ) -> int:
        """Delete every fact in the ``user_id`` partition (optionally
        only those recorded before ``before``). Returns the number of
        facts actually removed. This is the GDPR-forget surface —
        memory backends delegate here instead of poking store
        internals."""
        async with self._lock:
            to_delete = [
                fid
                for fid, f in self._facts.items()
                if f.user_id == user_id
                and (before is None or f.recorded_at < before)
            ]
            for fid in to_delete:
                self._facts.pop(fid, None)
                self._embeddings.pop(fid, None)
            return len(to_delete)

    async def count(self, *, user_id: str | None = None) -> int:
        """Number of facts in the ``user_id`` partition."""
        async with self._lock:
            return sum(
                1 for f in self._facts.values() if f.user_id == user_id
            )

    async def aclose(self) -> None:
        return None

    # ---- introspection (test helper) ------------------------------------

    def snapshot(self) -> dict[str, Fact]:
        return dict(self._facts)
