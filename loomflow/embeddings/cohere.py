"""Embeddings from Cohere."""

from __future__ import annotations

import os
from typing import Any

from ..core._loop_clients import LoopClients
from ._batching import (
    DEFAULT_MAX_CONCURRENCY,
    _resolve_batch_size,
    _resolve_concurrency,
    embed_in_batches,
)

#: Most inputs Cohere's embed endpoint accepts in one call.
COHERE_MAX_BATCH = 96


class CohereEmbedder:
    """Embeddings via Cohere's ``cohere`` SDK.

    Models and dimensions:

    * ``embed-english-v3.0`` / ``embed-multilingual-v3.0`` -> 1024
    * ``embed-english-light-v3.0`` / ``embed-multilingual-light-v3.0`` -> 384

    ``input_type`` is required by Cohere v3 models:

    * ``"search_document"`` (default) — corpus / fact-store entries
    * ``"search_query"`` — retrieval queries
    * ``"classification"`` / ``"clustering"`` for non-retrieval uses
    """

    _DEFAULT_DIMS: dict[str, int] = {
        "embed-english-v3.0": 1024,
        "embed-multilingual-v3.0": 1024,
        "embed-english-light-v3.0": 384,
        "embed-multilingual-light-v3.0": 384,
    }

    def __init__(
        self,
        model: str = "embed-english-v3.0",
        *,
        client: Any | None = None,
        api_key: str | None = None,
        input_type: str = "search_document",
        batch_size: int | None = None,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    ) -> None:
        self.name: str = model
        self.dimensions: int = self._DEFAULT_DIMS.get(model, 1024)
        self._input_type = input_type
        # Cohere's embed endpoint takes at most 96 texts per call.
        self.batch_size: int = _resolve_batch_size(batch_size, COHERE_MAX_BATCH)
        self.max_concurrency: int = _resolve_concurrency(max_concurrency)

        if client is not None:
            self._clients = LoopClients(None)
            self._client = client
        else:
            try:
                import cohere  # type: ignore[import-not-found, import-untyped]
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "cohere is not installed. "
                    "Install with: pip install 'loomflow[cohere]'"
                ) from exc
            resolved_key = api_key or os.environ.get("COHERE_API_KEY")
            self._clients = LoopClients(lambda: cohere.AsyncClient(api_key=resolved_key))
            self._client = self._clients.first

    async def embed(self, text: str) -> list[float]:
        result = await self._clients.get(self._client).embed(
            texts=[text],
            model=self.name,
            input_type=self._input_type,
            embedding_types=["float"],
        )
        return list(result.embeddings.float[0])

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return await embed_in_batches(
            texts,
            self._embed_one_batch,
            batch_size=self.batch_size,
            max_concurrency=self.max_concurrency,
        )

    async def _embed_one_batch(self, texts: list[str]) -> list[list[float]]:
        result = await self._clients.get(self._client).embed(
            texts=texts,
            model=self.name,
            input_type=self._input_type,
            embedding_types=["float"],
        )
        return [list(e) for e in result.embeddings.float]
