"""Rank fusion: combining a vector ranking and a lexical one.

Reciprocal Rank Fusion scores by rank position only, so rankings from
different scoring systems (cosine in [-1, 1], BM25 in [0, inf)) can be
combined without normalising their scores. :func:`fuse_weighted` adds
the ``alpha`` knob every ``search_hybrid`` and memory's hybrid recall
share, so the two can't drift apart.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import TypeVar

K = TypeVar("K", bound=Hashable)


def reciprocal_rank_fusion(
    rankings: list[list[tuple[K, float]]],
    *,
    k: int = 60,
) -> list[tuple[K, float]]:
    """Combine multiple rankings via Reciprocal Rank Fusion.

    Each ranking is ``[(doc_key, score), ...]`` already sorted
    best-first — keys are any hashable (int positions for the
    in-memory store, row ids for Postgres). RRF scores by rank
    position only (ignores raw scores), which is robust when the
    rankings come from different scoring systems (cosine vs BM25).
    The constant ``k=60`` is the convention from Cormack et al. —
    it dampens the weight of top-1 just enough that doc #2 in
    ranking A can outrank doc #1 in ranking B if it appears in both.
    """
    fused: dict[K, float] = {}
    for ranking in rankings:
        for rank, (idx, _score) in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


def fuse_weighted(
    vector_ranking: list[tuple[K, float]],
    lexical_ranking: list[tuple[K, float]],
    alpha: float,
) -> list[tuple[K, float]]:
    """Alpha-weighted RRF over one vector and one lexical ranking.

    ``alpha`` is in [0, 1]: 0 = pure lexical, 1 = pure vector,
    0.5 = even weighting (RRF default). RRF ignores raw score
    magnitudes, so we apply ``alpha`` by replicating the favoured
    ranking proportionally — alpha=0.7 means "the vector ranking
    counts ~70%, lexical ~30%". Three buckets cover the common
    cases. Shared by every store's ``search_hybrid`` so the alpha
    semantics can't drift between backends.
    """
    alpha = max(0.0, min(1.0, alpha))
    rankings: list[list[tuple[K, float]]] = []
    if alpha > 0:
        rankings.append(vector_ranking)
    if alpha < 1:
        rankings.append(lexical_ranking)
    if 0 < alpha < 1 and abs(alpha - 0.5) > 0.05:
        extra = vector_ranking if alpha > 0.5 else lexical_ranking
        weight_replications = max(
            1, int(round(abs(alpha - 0.5) * 8))
        )
        rankings.extend([extra] * weight_replications)
    return reciprocal_rank_fusion(rankings)
