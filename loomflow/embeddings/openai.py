"""Embeddings from OpenAI (``text-embedding-3-*``)."""

from __future__ import annotations

import os
from typing import Any

from ..core._loop_clients import LoopClients, loop_bound_http
from ._batching import (
    DEFAULT_MAX_CONCURRENCY,
    _resolve_batch_size,
    _resolve_concurrency,
    embed_in_batches,
)

#: Most inputs OpenAI accepts in one embeddings request.
OPENAI_MAX_BATCH = 2048
#: OpenAI caps one embeddings request at 300,000 tokens in total. A
#: token is at least one UTF-8 byte, so a byte budget of the same size
#: can never exceed it (and costs only a few extra requests for
#: ordinary text, where a token is ~4 bytes).
OPENAI_MAX_BATCH_BYTES = 300_000


class OpenAIEmbedder:
    """Embeddings via OpenAI's ``embeddings.create`` API.

    Dimensions are fixed by the model:

    * ``text-embedding-3-small`` -> 1536
    * ``text-embedding-3-large`` -> 3072
    * ``text-embedding-ada-002`` -> 1536

    Pass ``dimensions=`` only for ``text-embedding-3-*`` models, which
    support the ``dimensions`` parameter for projection.

    ``embed_batch`` splits its input into requests of at most
    ``batch_size`` texts (default and maximum 2048, OpenAI's limit)
    and ~300k tokens, run ``max_concurrency`` at a time.
    """

    _DEFAULT_DIMS: dict[str, int] = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        dimensions: int | None = None,
        client: Any | None = None,
        api_key: str | None = None,
        batch_size: int | None = None,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    ) -> None:
        self.name: str = model
        self.dimensions: int = dimensions or self._DEFAULT_DIMS.get(model, 1536)
        self._explicit_dimensions = dimensions
        self.batch_size: int = _resolve_batch_size(batch_size, OPENAI_MAX_BATCH)
        self.max_concurrency: int = _resolve_concurrency(max_concurrency)

        if client is not None:
            self._clients = LoopClients(None)
            self._client = client
        else:
            try:
                from openai import AsyncOpenAI
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "OpenAI SDK not installed. "
                    "Install with: pip install 'loomflow[openai]'"
                ) from exc
            resolved_key = api_key or os.environ.get("OPENAI_API_KEY")

            def build() -> Any:
                kwargs: dict[str, Any] = {}
                try:
                    from openai import DefaultAsyncHttpxClient
                except ImportError:  # an SDK too old to export it
                    pass
                else:
                    kwargs["http_client"] = loop_bound_http(DefaultAsyncHttpxClient)
                return AsyncOpenAI(api_key=resolved_key, **kwargs)

            self._clients = LoopClients(build)
            self._client = self._clients.first

    async def embed(self, text: str) -> list[float]:
        kwargs: dict[str, Any] = {"model": self.name, "input": text}
        if self._explicit_dimensions is not None:
            kwargs["dimensions"] = self._explicit_dimensions
        result = await self._clients.get(self._client).embeddings.create(**kwargs)
        embedding = result.data[0].embedding
        return list(embedding)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return await embed_in_batches(
            texts,
            self._embed_one_batch,
            batch_size=self.batch_size,
            max_batch_bytes=OPENAI_MAX_BATCH_BYTES,
            max_concurrency=self.max_concurrency,
        )

    async def _embed_one_batch(self, texts: list[str]) -> list[list[float]]:
        kwargs: dict[str, Any] = {"model": self.name, "input": texts}
        if self._explicit_dimensions is not None:
            kwargs["dimensions"] = self._explicit_dimensions
        result = await self._clients.get(self._client).embeddings.create(**kwargs)
        # OpenAI tags each embedding with the index of its input;
        # sort on it rather than trusting the response order.
        items = list(result.data)
        if all(isinstance(getattr(item, "index", None), int) for item in items):
            items.sort(key=lambda item: item.index)
        return [list(item.embedding) for item in items]
