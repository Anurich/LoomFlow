"""Shared helpers for vector-store backends: the ids/chunks length
validation and the argument checks of the shared contract (see
:class:`~loomflow.vectorstore.base.VectorStore`). One copy here keeps
the backends from drifting apart.

Cosine similarity, ``embed_all`` and ``embedder_identity`` are shared
with memory too, so they live in :mod:`loomflow.embeddings`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, TypeVar

from ..core.ids import new_id
from ..embeddings.mismatch import EmbedderMismatchError

__all__ = [
    "dedupe_last",
    "resolve_ids",
    "validate_k",
    "validate_query_vector",
]

_T = TypeVar("_T")


def resolve_ids(ids: list[str] | None, n_chunks: int) -> list[str]:
    """Validate caller-supplied ``ids`` against the chunk count (or
    generate fresh ids when ``None``). Returns the assigned ids."""
    if ids is not None:
        if len(ids) != n_chunks:
            raise ValueError(
                f"ids length ({len(ids)}) must match chunks "
                f"length ({n_chunks})"
            )
        return list(ids)
    return [new_id("vec") for _ in range(n_chunks)]


def dedupe_last(ids: Sequence[str], items: Sequence[_T]) -> tuple[list[str], list[_T]]:
    """Drop all but the LAST occurrence of each id (an id repeated in
    one ``add`` call upserts onto itself, so the last one wins).
    Order of first appearance is kept."""
    if len(set(ids)) == len(ids):
        return list(ids), list(items)
    last = {cid: i for i, cid in enumerate(ids)}
    keep = [i for i, cid in enumerate(ids) if last[cid] == i]
    return [ids[i] for i in keep], [items[i] for i in keep]


def validate_k(k: Any, *, name: str = "k") -> int:
    """The shared contract: a result count must be a positive int."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError(f"{name} must be a positive integer, got {k!r}")
    if k <= 0:
        raise ValueError(f"{name} must be >= 1, got {k}")
    return int(k)


def validate_query_vector(
    vector: Sequence[float], *, dimensions: int | None = None
) -> None:
    """Reject query vectors that can only produce garbage: empty,
    NaN / infinite components, or (when the store's dimension is
    known) the wrong length."""
    if len(vector) == 0:
        raise ValueError("query vector is empty")
    if not all(math.isfinite(x) for x in vector):
        raise ValueError(
            "query vector contains NaN or infinite values"
        )
    if dimensions is not None and len(vector) != dimensions:
        raise EmbedderMismatchError(
            f"query vector has {len(vector)} dimensions but the store "
            f"holds {dimensions}-dimensional vectors. Query with the "
            "embedder the store was built with, or re-index the "
            "documents with the new embedder."
        )
