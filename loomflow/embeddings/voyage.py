"""Embeddings from Voyage AI."""

from __future__ import annotations

import os
from typing import Any

from ._batching import (
    DEFAULT_MAX_CONCURRENCY,
    _resolve_batch_size,
    _resolve_concurrency,
    embed_in_batches,
)

#: Most inputs Voyage accepts in one embeddings request (kept below its
#: 1000 so typical chunks stay inside the per-request token budget).
VOYAGE_MAX_BATCH = 128
#: Voyage's smallest per-request budget is 120,000 tokens
#: (``voyage-3-large`` / ``voyage-code-3``); same byte-for-token bound.
VOYAGE_MAX_BATCH_BYTES = 120_000


class VoyageEmbedder:
    """Embeddings via Voyage AI's ``voyageai`` SDK.

    Models and dimensions:

    * ``voyage-3`` / ``voyage-3-large`` / ``voyage-code-3`` -> 1024
    * ``voyage-3-lite`` -> 512

    ``input_type`` controls how Voyage encodes the text:

    * ``"document"`` (default) — for corpus / fact-store entries
    * ``"query"`` — for retrieval queries

    Pass an explicit ``input_type=`` if your embedder is dedicated to
    one role; for the agent loop's mixed use (we embed both stored
    triples and recall queries through the same embedder), the
    ``"document"`` default is the safer choice.
    """

    _DEFAULT_DIMS: dict[str, int] = {
        "voyage-3": 1024,
        "voyage-3-large": 1024,
        "voyage-code-3": 1024,
        "voyage-3-lite": 512,
    }

    def __init__(
        self,
        model: str = "voyage-3",
        *,
        client: Any | None = None,
        api_key: str | None = None,
        input_type: str = "document",
        batch_size: int | None = None,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    ) -> None:
        self.name: str = model
        self.dimensions: int = self._DEFAULT_DIMS.get(model, 1024)
        self._input_type = input_type
        # Voyage accepts up to 1000 texts per request but with a
        # per-model token budget; 128 keeps typical chunks inside it.
        self.batch_size: int = _resolve_batch_size(batch_size, VOYAGE_MAX_BATCH)
        self.max_concurrency: int = _resolve_concurrency(max_concurrency)

        if client is not None:
            self._client = client
        else:
            try:
                import voyageai  # type: ignore[import-not-found, import-untyped]
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "voyageai is not installed. "
                    "Install with: pip install 'loomflow[voyage]'"
                ) from exc
            # voyageai ships py.typed in newer releases but doesn't
            # re-export AsyncClient from its package __init__. The
            # class exists at runtime (defined in voyageai.client_async
            # and bound on the package). Locally without the stubs the
            # whole module is Any and this never fires; CI with the
            # stubs sees attr-defined — hence the inline ignore.
            # Paired with disable_error_code = ["unused-ignore"] in
            # pyproject so the ignore is a no-op in stub-less envs.
            self._client = voyageai.AsyncClient(  # type: ignore[attr-defined]
                api_key=api_key or os.environ.get("VOYAGE_API_KEY"),
            )

    async def embed(self, text: str) -> list[float]:
        result = await self._client.embed(
            texts=[text],
            model=self.name,
            input_type=self._input_type,
        )
        return list(result.embeddings[0])

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return await embed_in_batches(
            texts,
            self._embed_one_batch,
            batch_size=self.batch_size,
            max_batch_bytes=VOYAGE_MAX_BATCH_BYTES,
            max_concurrency=self.max_concurrency,
        )

    async def _embed_one_batch(self, texts: list[str]) -> list[list[float]]:
        result = await self._client.embed(
            texts=texts,
            model=self.name,
            input_type=self._input_type,
        )
        return [list(e) for e in result.embeddings]
