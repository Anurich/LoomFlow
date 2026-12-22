"""In-memory :class:`Memory` with embedding-based semantic recall.

Episodes are stored in a dict keyed by id; on :meth:`remember` we
compute and attach an embedding (if the caller didn't already supply
one). :meth:`recall` embeds the query and ranks all episodes by cosine
similarity, with optional time-range filtering.

This backend doesn't scale past a few thousand episodes per user — a
recall is O(N) over that user's episodes (other users' are never
scanned). Past that, switch to :class:`PostgresMemory` (HNSW index) or
:class:`ChromaMemory`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import anyio

from ...core._eviction import BoundedDict
from ...core.protocols import Embedder
from ...core.types import (
    Episode,
    EpisodeMatch,
    Fact,
    MemoryBlock,
    MemoryExport,
    MemoryProfile,
    Message,
    Role,
)
from ...embeddings._vectors import cosine as _cosine
from ...embeddings.hash import HashEmbedder
from ..extraction import _tracking as _extractions
from ..extraction.consolidator import Consolidator, HeldFacts
from ..facts.base import (
    FactStore,
    as_utc,
    count_facts,
    delete_blocks,
    delete_facts,
    is_keyword_only,
)
from ..facts.inmemory import InMemoryFactStore
from ..hybrid import hybrid_rank_episodes, rank_episodes_by_words
from ._bounds import (
    DEFAULT_MAX_BLOCK_CHARS,
    EpisodeIndex,
    resolve_max_block_chars,
    trim_block,
    utc_range,
    validate_limit,
)
from .inmemory import _DEFAULT_MAX_USERS, _DEFAULT_USER_TTL_SECONDS


def _embedding_text(episode: Episode) -> str:
    parts = [episode.input, episode.output]
    return "\n".join(p for p in parts if p)


class VectorMemory:
    """Pure-Python embedding-backed :class:`Memory`.

    ``max_episodes`` caps the episodes kept **per user** (``None``,
    the default, keeps everything): when a user goes over, that
    user's oldest episode (by ``occurred_at``) is evicted. One
    tenant's writes never evict another tenant's episodes.

    ``append_block`` keeps the newest ``max_block_chars`` characters
    of a block (default 20,000; ``None`` for no limit).
    """

    def __init__(
        self,
        *,
        embedder: Embedder | None = None,
        max_episodes: int | None = None,
        consolidator: Consolidator | None = None,
        fact_store: FactStore | None = None,
        max_block_chars: int | None = DEFAULT_MAX_BLOCK_CHARS,
    ) -> None:
        self._embedder: Embedder = embedder if embedder is not None else HashEmbedder()
        self._max_episodes = max_episodes
        self._max_block_chars = resolve_max_block_chars(max_block_chars)
        # Working blocks are partitioned by ``user_id`` (outer key,
        # so eviction drops a user's blocks together); the container
        # is bounded (LRU + TTL) with the same defaults as
        # :class:`InMemoryMemory` so a runaway tenant explosion can't
        # grow the in-process dict without limit.
        self._blocks: BoundedDict[str | None, dict[str, MemoryBlock]] = (
            BoundedDict(
                max_keys=_DEFAULT_MAX_USERS,
                ttl_seconds=_DEFAULT_USER_TTL_SECONDS,
            )
        )
        # Per-user index with the per-user cap; ``_episodes`` is its
        # flat ``id -> Episode`` view.
        self._index = EpisodeIndex(max_episodes)
        self._episodes: dict[str, Episode] = self._index.episodes
        self._consolidator = consolidator
        # Default the fact store's embedder to ours, so the same
        # embedder powers both episode and fact recall.
        self.facts: FactStore = (
            fact_store
            if fact_store is not None
            else InMemoryFactStore(embedder=self._embedder)
        )
        self._consolidated_ids: set[str] = set()
        # One ``consolidate`` at a time, or both would extract the same
        # episodes; and ``forget`` never runs between its check that an
        # episode still exists and the write of that episode's facts.
        self._consolidating = anyio.Lock()
        self._writing_facts = anyio.Lock()
        self._lock = anyio.Lock()

    # ---- introspection (test helper) ------------------------------------

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    def snapshot(self) -> dict[str, Any]:
        return {
            "blocks": {
                f"{uid or ''}::{name}": v.model_dump()
                for uid, user_blocks in self._blocks.items()
                for name, v in user_blocks.items()
            },
            "episodes": {k: v.model_dump() for k, v in self._episodes.items()},
        }

    # ---- working blocks --------------------------------------------------

    async def working(
        self, *, user_id: str | None = None
    ) -> list[MemoryBlock]:
        async with self._lock:
            user_blocks = self._blocks.get(user_id, {})
            scoped = list(user_blocks.values())
        return sorted(scoped, key=lambda b: b.pinned_order)

    async def update_block(
        self, name: str, content: str, *, user_id: str | None = None
    ) -> None:
        async with self._lock:
            user_blocks = self._blocks.setdefault(user_id, {})
            existing = user_blocks.get(name)
            user_blocks[name] = MemoryBlock(
                name=name,
                content=content,
                pinned_order=(
                    existing.pinned_order
                    if existing is not None
                    else len(user_blocks)
                ),
            )

    async def append_block(
        self, name: str, content: str, *, user_id: str | None = None
    ) -> None:
        async with self._lock:
            user_blocks = self._blocks.setdefault(user_id, {})
            existing = user_blocks.get(name)
            if existing is None:
                user_blocks[name] = MemoryBlock(
                    name=name,
                    content=trim_block(content, self._max_block_chars),
                    pinned_order=len(user_blocks),
                )
            else:
                user_blocks[name] = MemoryBlock(
                    name=name,
                    content=trim_block(
                        existing.content + content, self._max_block_chars
                    ),
                    pinned_order=existing.pinned_order,
                )

    # ---- episodes --------------------------------------------------------

    async def remember(self, episode: Episode) -> str:
        if episode.embedding is None:
            text = _embedding_text(episode)
            embedding = await self._embedder.embed(text)
            episode = episode.model_copy(update={"embedding": embedding})

        async with self._lock:
            # Per-user FIFO eviction by recorded time (see the class
            # docstring): only this user's oldest episodes can go.
            for evicted in self._index.put(episode):
                self._consolidated_ids.discard(evicted)
        return episode.id

    async def recall(
        self,
        query: str,
        *,
        kind: str = "episodic",
        limit: int = 5,
        time_range: tuple[datetime, datetime] | None = None,
        user_id: str | None = None,
    ) -> list[Episode]:
        validate_limit(limit)
        time_range = utc_range(time_range)
        if not query.strip():
            return await self._recall_recent(limit, time_range, user_id)

        # Hard namespace partition by ``user_id``: the index hands
        # back this user's episodes only.
        async with self._lock:
            candidates = [
                e
                for e in self._index.for_user(user_id)
                if e.embedding is not None
            ]
        if time_range is not None:
            lo, hi = time_range
            candidates = [
                e for e in candidates if lo <= e.occurred_at <= hi
            ]

        if is_keyword_only(self._embedder):
            return rank_episodes_by_words(query, candidates, limit)
        query_embedding = await self._embedder.embed(query)
        scored: list[tuple[float, Episode]] = []
        for ep in candidates:
            assert ep.embedding is not None  # filtered above
            scored.append((_cosine(query_embedding, ep.embedding), ep))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [ep for _, ep in scored[:limit]]

    async def recall_scored(
        self,
        query: str,
        *,
        kind: str = "episodic",
        limit: int = 5,
        time_range: tuple[datetime, datetime] | None = None,
        user_id: str | None = None,
        alpha: float = 0.5,
    ) -> list[EpisodeMatch]:
        """Hybrid recall: cosine vector similarity + BM25 lexical
        scoring fused via Reciprocal Rank Fusion.

        ``alpha`` ∈ ``[0, 1]`` controls the lexical-vs-vector mix:

        * ``0.0`` — pure BM25 (best for exact-term queries:
          model names, error codes, person names)
        * ``1.0`` — pure vector cosine (best for semantic queries)
        * ``0.5`` (default) — balanced; matches the same default
          used by :meth:`InMemoryVectorStore.search_hybrid`

        Returns :class:`EpisodeMatch` carrying both component
        scores so downstream consumers (rerankers, MMR, score-
        threshold filters) can reason about *why* each result was
        chosen without re-running recall.

        Empty queries fall through to recency ordering with
        neutral scores.
        """
        validate_limit(limit)
        time_range = utc_range(time_range)
        if not query.strip():
            recent = await self._recall_recent(limit, time_range, user_id)
            return [EpisodeMatch(episode=e, score=1.0) for e in recent]

        async with self._lock:
            candidates = [
                e
                for e in self._index.for_user(user_id)
                if e.embedding is not None
            ]
        if time_range is not None:
            lo, hi = time_range
            candidates = [
                e for e in candidates if lo <= e.occurred_at <= hi
            ]
        if not candidates:
            return []

        query_embedding = await self._embedder.embed(query)
        return hybrid_rank_episodes(
            candidates,
            query=query,
            query_embedding=query_embedding,
            alpha=alpha,
            limit=limit,
            keyword_only=is_keyword_only(self._embedder),
        )

    async def _recall_recent(
        self,
        limit: int,
        time_range: tuple[datetime, datetime] | None,
        user_id: str | None,
    ) -> list[Episode]:
        async with self._lock:
            episodes = self._index.for_user(user_id)
        if time_range is not None:
            lo, hi = time_range
            episodes = [e for e in episodes if lo <= e.occurred_at <= hi]
        episodes.sort(key=lambda e: e.occurred_at, reverse=True)
        return episodes[:limit]

    async def recall_facts(
        self,
        query: str,
        *,
        limit: int = 5,
        valid_at: datetime | None = None,
        user_id: str | None = None,
    ) -> list[Fact]:
        return await self.facts.recall_text(
            query, limit=limit, valid_at=valid_at, user_id=user_id
        )

    async def session_messages(
        self,
        session_id: str,
        *,
        user_id: str | None = None,
        limit: int = 20,
    ) -> list[Message]:
        async with self._lock:
            episodes = self._index.for_user(user_id)
        episodes = [e for e in episodes if e.session_id == session_id]
        episodes.sort(key=lambda e: e.occurred_at)
        max_episodes = max(1, limit // 2)
        episodes = episodes[-max_episodes:]
        out: list[Message] = []
        for ep in episodes:
            if ep.input:
                out.append(Message(role=Role.USER, content=ep.input))
            # Splice tool transcript between USER and ASSISTANT
            # so a resumed worker sees its prior tool work.
            # ``None`` (default) preserves the legacy compact-pair
            # behavior for users without
            # ``persist_tool_transcripts=True``.
            if ep.tool_transcript:
                out.extend(ep.tool_transcript)
            if ep.output:
                out.append(Message(role=Role.ASSISTANT, content=ep.output))
        return out

    # ---- profile / forget / export (GDPR) -------------------------------

    async def profile(
        self, *, user_id: str | None = None
    ) -> MemoryProfile:
        async with self._lock:
            user_eps = self._index.for_user(user_id)
        sample_facts: list[Fact] = []
        fact_count = 0
        if self.facts is not None:
            sample_facts = list(
                await self.facts.query(user_id=user_id, limit=10)
            )
            fact_count = await count_facts(self.facts, user_id=user_id)

        seen: set[str] = set()
        recent_sessions: list[str] = []
        for e in sorted(user_eps, key=lambda x: x.occurred_at, reverse=True):
            if e.session_id in seen:
                continue
            seen.add(e.session_id)
            recent_sessions.append(e.session_id)
            if len(recent_sessions) >= 10:
                break

        last_seen: datetime | None = None
        if user_eps:
            last_seen = max(e.occurred_at for e in user_eps)

        return MemoryProfile(
            user_id=user_id,
            episode_count=len(user_eps),
            fact_count=fact_count,
            last_seen=last_seen,
            recent_sessions=recent_sessions,
            sample_facts=sample_facts,
        )

    async def forget(
        self,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        before: datetime | None = None,
    ) -> int:
        if before is not None:
            before = as_utc(before)
        # A background extraction of an erased episode would write
        # its facts back after this returns.
        await _extractions.stop_extractions(
            self, user_id=user_id, session_id=session_id, before=before
        )
        async with self._writing_facts:
            return await self._forget(user_id, session_id, before)

    async def _forget(
        self,
        user_id: str | None,
        session_id: str | None,
        before: datetime | None,
    ) -> int:
        deleted = 0
        async with self._lock:
            to_delete = []
            for ep in self._index.for_user(user_id):
                if session_id is not None and ep.session_id != session_id:
                    continue
                if before is not None and ep.occurred_at >= before:
                    continue
                to_delete.append(ep.id)
            for eid in to_delete:
                self._index.remove(eid)
                self._consolidated_ids.discard(eid)
            deleted += len(to_delete)
        # Facts: delegate to the FactStore's public ``delete`` so the
        # count reflects rows actually removed.
        if session_id is None and self.facts is not None:
            deleted += await delete_facts(
                self.facts, user_id=user_id, before=before
            )
        if session_id is None:
            # Working blocks are per user too (no session).
            async with self._lock:
                deleted += delete_blocks(
                    self._blocks, user_id=user_id, before=before
                )
        return deleted

    async def export(
        self, *, user_id: str | None = None
    ) -> MemoryExport:
        async with self._lock:
            episodes = self._index.for_user(user_id)
        facts: list[Fact] = []
        if self.facts is not None:
            facts = list(
                await self.facts.query(user_id=user_id, limit=100_000)
            )
        return MemoryExport(
            user_id=user_id,
            episodes=sorted(episodes, key=lambda e: e.occurred_at),
            facts=sorted(facts, key=lambda f: f.recorded_at),
            blocks=await self.working(user_id=user_id),
        )

    async def consolidate(self) -> None:
        """Process unconsolidated episodes through the configured
        :class:`Consolidator`, appending facts to ``self.facts``.

        No-op when no consolidator is configured.
        """
        if self._consolidator is None:
            return
        async with self._consolidating:
            async with self._lock:
                pending = [
                    ep
                    for ep in self._episodes.values()
                    if ep.id not in self._consolidated_ids
                ]
            if not pending:
                return
            held = HeldFacts(self.facts)
            await self._consolidator.consolidate(pending, store=held)
            async with self._writing_facts:
                async with self._lock:
                    kept = [ep for ep in pending if ep.id in self._episodes]
                await held.write(pending, kept)
                async with self._lock:
                    self._consolidated_ids.update(
                        ep.id for ep in kept if ep.id in self._episodes
                    )
