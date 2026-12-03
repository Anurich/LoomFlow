"""Batching for the API-backed embedders.

``embed_batch`` on the API-backed embedders never sends one giant
request: the texts are split into provider-safe batches (OpenAI: at
most 2048 inputs and ~300k tokens per request; Voyage: 128 inputs;
Cohere: 96) and the batches run with bounded concurrency
(``max_concurrency``, default 4). Pass ``batch_size=`` to use smaller
batches. Results always come back in input order.

:func:`embed_all` is the other side: how memory and the vector stores
call *any* embedder, including custom ones without ``embed_batch``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

import anyio

from ..core.protocols import Embedder

#: How many embedding requests one ``embed_batch`` call runs at once.
DEFAULT_MAX_CONCURRENCY = 4


def _resolve_batch_size(batch_size: int | None, provider_max: int) -> int:
    if batch_size is None:
        return provider_max
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if batch_size > provider_max:
        raise ValueError(
            f"batch_size={batch_size} exceeds the provider limit of "
            f"{provider_max} inputs per request"
        )
    return batch_size


def _resolve_concurrency(max_concurrency: int) -> int:
    if (
        isinstance(max_concurrency, bool)
        or not isinstance(max_concurrency, int)
        or max_concurrency < 1
    ):
        raise ValueError(
            f"max_concurrency must be a positive integer, got {max_concurrency!r}"
        )
    return max_concurrency


def split_batches(
    texts: list[str],
    *,
    batch_size: int,
    max_batch_bytes: int | None = None,
) -> list[list[str]]:
    """Split ``texts`` into consecutive batches of at most
    ``batch_size`` items and (when given) at most ``max_batch_bytes``
    UTF-8 bytes. A single text over the byte budget gets a batch of
    its own — the provider decides whether it is too long."""
    batches: list[list[str]] = []
    current: list[str] = []
    current_bytes = 0
    for text in texts:
        size = len(text.encode("utf-8")) if max_batch_bytes is not None else 0
        if current and (
            len(current) >= batch_size
            or (
                max_batch_bytes is not None
                and current_bytes + size > max_batch_bytes
            )
        ):
            batches.append(current)
            current, current_bytes = [], 0
        current.append(text)
        current_bytes += size
    if current:
        batches.append(current)
    return batches


async def embed_in_batches(
    texts: list[str],
    embed_one_batch: Callable[[list[str]], Awaitable[list[list[float]]]],
    *,
    batch_size: int,
    max_batch_bytes: int | None = None,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
) -> list[list[float]]:
    """Embed ``texts`` through ``embed_one_batch`` in provider-safe
    batches, at most ``max_concurrency`` requests at a time, and
    return the vectors in input order. A batch that comes back with
    the wrong number of vectors raises instead of mis-pairing them."""
    if not texts:
        return []
    batches = split_batches(
        texts, batch_size=batch_size, max_batch_bytes=max_batch_bytes
    )
    results: list[list[list[float]] | None] = [None] * len(batches)

    async def _run(index: int, batch: list[str]) -> None:
        vectors = await embed_one_batch(batch)
        if len(vectors) != len(batch):
            raise ValueError(
                f"embedding provider returned {len(vectors)} vectors "
                f"for a batch of {len(batch)} texts"
            )
        results[index] = vectors

    if len(batches) == 1:
        await _run(0, batches[0])
    else:
        limiter = anyio.Semaphore(max_concurrency)

        async def _bounded(index: int, batch: list[str]) -> None:
            async with limiter:
                await _run(index, batch)

        try:
            async with anyio.create_task_group() as tg:
                for index, batch in enumerate(batches):
                    tg.start_soon(_bounded, index, batch)
        except BaseExceptionGroup as group:
            # Raise what a single request would have raised (a rate
            # limit, an auth error…), not a group wrapping it, so
            # callers' ``except`` clauses and retries keep working.
            error: BaseException = group
            while isinstance(error, BaseExceptionGroup):
                error = error.exceptions[0]
            raise error from None
    return [vec for batch_vecs in results if batch_vecs is not None for vec in batch_vecs]


async def embed_all(
    embedder: Embedder, texts: list[str]
) -> list[list[float]]:
    """Embed ``texts`` via :meth:`Embedder.embed_batch`, falling back
    to a per-item ``embed`` loop for embedders without batch support.

    "Without batch support" means the method is absent or raises
    :class:`NotImplementedError`. An :class:`AttributeError` raised
    *inside* a real ``embed_batch`` is a bug in that embedder and
    propagates (it used to be swallowed and silently retried one
    text at a time). A result of the wrong length raises too, so a
    short batch can never mis-pair vectors with chunks.

    Splitting into provider-sized requests is the embedder's job
    (see ``batch_size`` on the bundled embedders).
    """
    batch = getattr(embedder, "embed_batch", None)
    vectors: list[list[float]]
    if batch is None:
        vectors = [await embedder.embed(t) for t in texts]
    else:
        try:
            vectors = [list(v) for v in await batch(texts)]
        except NotImplementedError:
            vectors = [await embedder.embed(t) for t in texts]
    if len(vectors) != len(texts):
        raise ValueError(
            f"embedder returned {len(vectors)} vectors for "
            f"{len(texts)} texts"
        )
    return vectors
