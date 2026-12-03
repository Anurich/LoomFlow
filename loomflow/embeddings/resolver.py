"""Picking an embedder from a name, or from the environment.

``resolve_embedder("openai")`` is how ``memory={"embedder": "openai"}``
and ``LOOMFLOW_EMBEDDER=openai`` turn a name into an embedder; your
own code (a vector store, a chunker) can use it the same way::

    from loomflow.embeddings import resolve_embedder

    embedder = resolve_embedder()          # from the environment
    embedder = resolve_embedder("voyage")  # by name

Names: ``"hash"``, ``"openai"`` (``"openai-small"``), ``"openai-large"``,
``"voyage"``, ``"cohere"``.
"""

from __future__ import annotations

import os
import sys
import warnings

from ..core.errors import ConfigError
from ..core.protocols import Embedder
from .hash import HashEmbedder

__all__ = ["resolve_embedder"]

#: The names :func:`resolve_embedder` accepts.
EMBEDDER_NAMES = ("hash", "openai", "openai-small", "openai-large", "voyage", "cohere")


def resolve_embedder(spec: str | Embedder | None = None, *, used_by: str | None = None) -> Embedder:
    """Turn a name, an embedder or ``None`` into an embedder.

    Args:
        spec: A name (``"hash"``, ``"openai"`` / ``"openai-small"``,
            ``"openai-large"``, ``"voyage"``, ``"cohere"``), an embedder
            (returned as is), or ``None`` to pick from the environment:

            1. ``LOOMFLOW_EMBEDDER``, if set (any of the names above).
               A deployment whose chat model isn't OpenAI's can set it
               to ``"hash"`` so recall never calls OpenAI just because
               an ``OPENAI_API_KEY`` happens to be set.
            2. :class:`OpenAIEmbedder` (``text-embedding-3-small``) when
               ``OPENAI_API_KEY`` is set.
            3. Otherwise :class:`HashEmbedder`, with a one-time warning:
               it is deterministic but not semantic.
        used_by: What the embedder is for, named in that warning (e.g.
            ``"memory='sqlite'"``).

    Raises:
        ConfigError: An unknown name.
    """
    if spec is None:
        return _default_embedder(used_by)
    if isinstance(spec, str):
        name = spec.lower()
        if name == "hash":
            return HashEmbedder()
        if name in ("openai", "openai-small"):
            from .openai import OpenAIEmbedder

            return OpenAIEmbedder("text-embedding-3-small")
        if name == "openai-large":
            from .openai import OpenAIEmbedder

            return OpenAIEmbedder("text-embedding-3-large")
        if name == "voyage":
            from .voyage import VoyageEmbedder

            return VoyageEmbedder()
        if name == "cohere":
            from .cohere import CohereEmbedder

            return CohereEmbedder()
        raise ConfigError(
            f"embedder spec {spec!r} not recognised. Use one of: "
            "'hash', 'openai', 'openai-large', 'voyage', 'cohere', or "
            "pass an Embedder instance."
        )
    # Duck-typed: anything with ``embed``/``embed_batch`` is fine.
    return spec


def _default_embedder(used_by: str | None = None) -> Embedder:
    """The embedder ``resolve_embedder(None)`` picks; see there."""
    override = os.environ.get("LOOMFLOW_EMBEDDER")
    if override:
        # Same names as ``embedder=``, and the same error on a typo.
        return resolve_embedder(override.strip().lower())

    if os.environ.get("OPENAI_API_KEY"):
        try:
            from .openai import OpenAIEmbedder

            return OpenAIEmbedder("text-embedding-3-small")
        except ImportError:
            pass
    warn_hash_embedder_fallback(f"{used_by or 'memory'} (no embedder configured, no OPENAI_API_KEY)")
    return HashEmbedder()


# Process-wide flag — the HashEmbedder-fallback warning fires once no
# matter how many persistent backends get constructed without an
# embedder (mirrors the one-shot notice pattern in auto_extract.py).
_HASH_FALLBACK_WARNED = False


def _outside_loomflow() -> int:
    """``stacklevel`` for a warning raised by the caller of this
    function, pointing at the first frame outside the loomflow package:
    the user's line, however deep inside loomflow the warning fired."""
    frame = sys._getframe(1)  # the function that calls warnings.warn: level 1
    level = 1
    while frame is not None:
        name = frame.f_globals.get("__name__", "")
        if name != "loomflow" and not name.startswith("loomflow."):
            break
        frame = frame.f_back  # type: ignore[assignment]
        level += 1
    return level


def warn_hash_embedder_fallback(backend: str, *, stacklevel: int | None = None) -> None:
    """One-shot warning when a persistent / vector-capable memory
    backend silently falls back to :class:`HashEmbedder`.

    The HashEmbedder is deterministic but NOT semantic — recall only
    ranks exact-text matches well, so users who expected "semantic
    memory" from e.g. ``PostgresMemory`` get silently degraded
    results. Warn loudly, once per process. Fires both when a backend
    is constructed without an embedder and when the ``memory=``
    resolver picks the hash embedder because nothing else is
    configured.

    The warning points at the first line outside loomflow (the user's
    ``Agent(...)``, ``resolve_embedder()`` or backend constructor),
    unless ``stacklevel`` is given.
    """
    global _HASH_FALLBACK_WARNED
    if _HASH_FALLBACK_WARNED:
        return
    _HASH_FALLBACK_WARNED = True
    warnings.warn(
        f"{backend} was constructed without an embedder and is "
        "falling back to HashEmbedder, which is deterministic but "
        "NOT semantic — vector recall will only match near-identical "
        "text. Pass a real embedder for semantic recall, e.g. "
        "embedder=OpenAIEmbedder() (or VoyageEmbedder / "
        "CohereEmbedder from loomflow.embeddings), or set "
        "LOOMFLOW_EMBEDDER=hash to choose the hash embedder on "
        "purpose. Note that a store keeps the embedder it was first "
        "written with: switching later needs a fresh store.",
        UserWarning,
        stacklevel=stacklevel if stacklevel is not None else _outside_loomflow(),
    )

