"""A deterministic embedder that needs no API key."""

from __future__ import annotations

import hashlib
import math
import random

DEFAULT_HASH_DIMENSIONS = 384


class HashEmbedder:
    """Deterministic SHA256-seeded unit vectors.

    Each text gets a fresh ``random.Random`` seeded by the SHA256 of
    its UTF-8 bytes, then samples ``dimensions`` Gaussian values and
    L2-normalises the result. Same text always produces the same
    vector; different texts produce well-distributed vectors with
    cosine distances that correlate with literal text equality (not
    semantic similarity).

    Use this in tests (fast, no network) and as a default for
    in-memory backends that need *some* vector but don't need real
    semantic recall.
    """

    def __init__(self, dimensions: int = DEFAULT_HASH_DIMENSIONS) -> None:
        if dimensions <= 0:
            raise ValueError(f"dimensions must be positive, got {dimensions}")
        self.name: str = f"hash-embedder-{dimensions}"
        self.dimensions: int = dimensions

    async def embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        rng = random.Random(digest)
        vec = [rng.gauss(0.0, 1.0) for _ in range(self.dimensions)]
        norm = math.sqrt(sum(v * v for v in vec))
        if norm <= 0.0:
            return vec
        return [v / norm for v in vec]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        # Per-text RNG seed makes batch-vs-single equivalent.
        return [await self.embed(t) for t in texts]
