"""Hybrid recall for memory backends: BM25 + cosine, fused.

* :func:`default_recall_scored` — a no-op fallback that wraps each
  :class:`Episode` from a backend's :meth:`recall` in an
  :class:`EpisodeMatch` with a neutral ``score=1.0``. Used by
  backends that haven't implemented native hybrid scoring yet, so
  the ``Memory`` protocol stays coherent.

* :func:`rank_episodes_by_words` — BM25 alone, for the hash embedder,
  whose vectors carry no meaning.

* :func:`hybrid_rank_episodes` — ranks a backend's candidate episodes
  by BM25 and cosine and fuses the two with Reciprocal Rank Fusion
  (RRF), which scores by rank position only and so is robust when
  the rankings come from different scoring systems (cosine in
  [-1, 1] vs BM25 in [0, inf)).

The scoring itself is shared with the vector stores' ``search_hybrid``
(:mod:`loomflow.ranking`), so memory recall and RAG search rank alike.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from ..embeddings._vectors import cosine
from ..ranking.bm25 import BM25Index, tokenize
from ..ranking.fusion import fuse_weighted
from .facts.base import _STOP_WORDS

if TYPE_CHECKING:
    from ..core.types import Episode, EpisodeMatch


# ---------------------------------------------------------------------------
# Default fallback for backends without native hybrid recall
# ---------------------------------------------------------------------------


def default_recall_scored(
    episodes: Iterable[Episode],
    *,
    score: float = 1.0,
) -> list[EpisodeMatch]:
    """Wrap a list of :class:`Episode` rows as :class:`EpisodeMatch`
    with a neutral score.

    Backends that don't compute their own retrieval scores (e.g.
    pure-recency :class:`InMemoryMemory.recall`, or external stores
    where Loom doesn't see the score) call this in their
    ``recall_scored`` to satisfy the protocol without inventing
    scores they don't actually have. Returns one match per episode
    in input order.
    """
    from ..core.types import EpisodeMatch

    return [EpisodeMatch(episode=ep, score=score) for ep in episodes]


# ---------------------------------------------------------------------------
# Hybrid ranker — BM25 + cosine + RRF
# ---------------------------------------------------------------------------


def hybrid_rank(
    *,
    bm25_ranking: list[tuple[int, float]],
    vector_ranking: list[tuple[int, float]],
    alpha: float,
    k: int = 60,
) -> list[tuple[int, float, float | None, float | None]]:
    """Run RRF over BM25 + vector rankings, returning
    ``[(doc_idx, fused_score, bm25_score | None, vector_score | None), ...]``.

    ``alpha`` ∈ ``[0, 1]`` controls the lexical-vs-vector weighting:
    ``0`` = pure BM25, ``1`` = pure vector cosine, ``0.5`` = balanced.
    It is the vector stores' :func:`~loomflow.ranking.fusion.fuse_weighted`,
    so the two surfaces rank alike (an extreme ``alpha`` really drops
    the other ranking; it used to keep one vote).

    Per-component raw scores ride along so the caller can populate
    :class:`EpisodeMatch` ``bm25_score`` / ``vector_score`` fields
    for downstream consumers (rerankers, A/B experiments).
    """
    fused = fuse_weighted(vector_ranking, bm25_ranking, alpha)

    bm25_lookup = {idx: s for idx, s in bm25_ranking}
    vec_lookup = {idx: s for idx, s in vector_ranking}
    out: list[tuple[int, float, float | None, float | None]] = []
    for idx, score in fused:
        out.append(
            (
                idx,
                score,
                bm25_lookup.get(idx),
                vec_lookup.get(idx),
            )
        )
    return out


def hybrid_rank_episodes(
    candidates: list[Episode],
    *,
    query: str,
    query_embedding: list[float] | None,
    alpha: float,
    limit: int,
    embeddings: list[list[float]] | None = None,
    keyword_only: bool = False,
) -> list[EpisodeMatch]:
    """Shared BM25 + cosine + RRF ranking tail for the backends'
    ``recall_scored`` implementations.

    Every backend fetches its own candidate pool (already partitioned
    by ``user_id`` and filtered by ``time_range``) and hands it here:

    * ``query_embedding`` — the embedded query, or ``None`` for
      backends without a vector arm (BM25-only ranking then).
    * ``embeddings`` — optional parallel list of candidate vectors;
      when ``None``, each candidate's own ``Episode.embedding`` is
      used (candidates without one simply don't score on the vector
      arm).

    ``keyword_only`` says the vectors carry no meaning (the hash
    embedder): BM25 alone ranks, unless ``alpha=1`` asked for the
    vectors, and the most recent other candidates follow with ``0.0``.

    Non-positive cosine similarities are dropped so RRF doesn't
    promote them. When the fused ranking is empty (no lexical AND no
    vector signal), falls back to recency ordering with ``0.0``
    scores so the caller always gets *something* useful. Component
    scores (``bm25_score`` / ``vector_score``) ride along on each
    :class:`EpisodeMatch`.
    """
    from ..core.types import EpisodeMatch

    if not candidates:
        return []

    # Vector arm — cosine over candidate embeddings; drop
    # non-positive sims so RRF doesn't promote them.
    vector_scores: list[tuple[int, float]] = []
    if query_embedding is not None:
        for i, ep in enumerate(candidates):
            emb = (
                embeddings[i]
                if embeddings is not None
                else ep.embedding
            )
            if emb is None:
                continue
            sim = cosine(query_embedding, emb)
            if sim > 0:
                vector_scores.append((i, sim))
        vector_scores.sort(key=lambda x: x[1], reverse=True)

    # BM25 arm — lexical ranking over the same candidate pool.
    texts = [f"{e.input}\n{e.output}" for e in candidates]
    index = BM25Index()
    index.add(texts)
    bm25_ranking = index.search(query, len(texts))

    keyword_only = keyword_only and alpha < 1
    fused = hybrid_rank(
        bm25_ranking=bm25_ranking,
        vector_ranking=vector_scores,
        alpha=0.0 if keyword_only else alpha,
    )
    if keyword_only and fused:
        ranked = {idx for idx, *_ in fused}
        similarity = dict(vector_scores)
        fused += [
            (i, 0.0, None, similarity.get(i))
            for i in sorted(
                range(len(candidates)),
                key=lambda i: candidates[i].occurred_at,
                reverse=True,
            )
            if i not in ranked
        ]
    if not fused:
        recent = sorted(
            candidates, key=lambda e: e.occurred_at, reverse=True
        )[:limit]
        return [EpisodeMatch(episode=e, score=0.0) for e in recent]
    return [
        EpisodeMatch(
            episode=candidates[idx],
            score=score,
            bm25_score=bm25_score,
            vector_score=vector_score,
        )
        for idx, score, bm25_score, vector_score in fused[:limit]
    ]


def rank_episodes_by_words(query: str, episodes: list[Episode], limit: int) -> list[Episode]:
    """Episodes sharing words with ``query``, best BM25 score first
    (the newer one on a tie), then the most recent of the others."""
    recent = sorted(episodes, key=lambda e: e.occurred_at, reverse=True)
    order = rank_texts_by_words(query, [f"{e.input}\n{e.output}" for e in recent], limit)
    return [recent[i] for i in order]


def rank_texts_by_words(query: str, texts: list[str], limit: int) -> list[int]:
    """Indices of the ``limit`` best ``texts``: those sharing words
    with ``query`` by BM25 score, then the rest in the order given."""
    asked = tokenize(query)
    words = " ".join([w for w in asked if w not in _STOP_WORDS] or asked)
    # Only a text holding one of the words can score; the others are
    # not worth tokenizing.
    needles = words.split()
    maybe = [i for i, t in enumerate(texts) if any(w in t.lower() for w in needles)]
    index = BM25Index()
    index.add([texts[i] for i in maybe])
    order = [maybe[i] for i, _ in index.search(words, limit)]
    matched = set(order)
    for i in range(len(texts)):
        if len(order) >= limit:
            break
        if i not in matched:
            order.append(i)
    return order


__all__ = [
    "default_recall_scored",
    "hybrid_rank",
    "hybrid_rank_episodes",
    "rank_episodes_by_words",
    "rank_texts_by_words",
]
