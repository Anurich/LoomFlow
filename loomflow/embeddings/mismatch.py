"""Telling whether stored vectors and an embedder belong together.

Vectors from two embedders (a different model, or the same model at a
different size) aren't comparable: ranking one against the other
returns confident nonsense. Memory and the vector stores record which
embedder wrote their vectors and raise :class:`EmbedderMismatchError`
when a different one shows up.
"""

from __future__ import annotations

from typing import Any


class EmbedderMismatchError(ValueError):
    """Stored vectors and the configured embedder don't belong
    together (different model or different dimension). Comparing them
    would return confident nonsense, so this is raised instead."""


def embedder_identity(embedder: Any) -> tuple[str | None, int | None]:
    """``(name, dimensions)`` of an embedder; ``None`` for whatever a
    custom embedder doesn't declare."""
    name = getattr(embedder, "name", None)
    dims = getattr(embedder, "dimensions", None)
    return (
        name if isinstance(name, str) and name else None,
        dims if isinstance(dims, int) and not isinstance(dims, bool) else None,
    )


def embedder_mismatch_message(
    where: str,
    stored: tuple[str | None, int | None],
    current: tuple[str | None, int | None],
) -> str:
    """The one error text for "this store was written with another
    embedder" — what was found, and the ways out."""

    def _describe(identity: tuple[str | None, int | None]) -> str:
        name, dims = identity
        label = repr(name) if name else "an unnamed embedder"
        return f"{label} ({dims} dimensions)" if dims else label

    return (
        f"{where} was written with embedder {_describe(stored)} but is "
        f"being opened with {_describe(current)}. Vectors from different "
        "embedders are not comparable, so recall would silently return "
        "wrong results. Fix it by passing the original embedder "
        "(embedder=..., or LOOMFLOW_EMBEDDER / OPENAI_API_KEY as they "
        "were when the data was written), or start a fresh store for "
        "the new embedder and re-add the data."
    )
