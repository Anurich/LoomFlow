"""Memory: what an agent remembers between runs.

The simplest way to pick a backend is to pass a string or URL to
``Agent(memory=...)``::

    Agent(..., memory="inmemory")            # default; lost on restart
    Agent(..., memory="sqlite:./bot.db")     # persistent, no infra
    Agent(..., memory="chroma:./vectors")    # local Chroma
    Agent(..., memory="postgres://...")      # Postgres + pgvector
    Agent(..., memory="redis://...")         # Redis (+ RediSearch)

:func:`resolve_memory` handles the string parsing; it also accepts a
config dict (``{"backend": "chroma", ...}``) and already-constructed
Memory instances pass through unchanged.

What's where:

* ``backends/`` — the :class:`Memory` backends: :class:`InMemoryMemory`
  (default), :class:`VectorMemory`, :class:`SqliteMemory`,
  :class:`ChromaMemory`, :class:`PostgresMemory`, :class:`RedisMemory`.
* ``facts/`` — bi-temporal fact stores: the :class:`FactStore` protocol,
  :class:`InMemoryFactStore` and the SQLite, Chroma, Postgres, Redis
  and Neo4j stores.
* ``extraction/`` — learning facts from conversations:
  :class:`Consolidator`, :class:`AutoExtractMemory`,
  :class:`ConsolidationWorker`.
* ``graph`` — multi-hop traversal over facts (:class:`FactGraph`,
  :func:`recall_graph`); ``hybrid`` — BM25 + vector recall;
  ``injection`` — fitting memory into the prompt's token budget.

Embedders aren't memory: they live in :mod:`loomflow.embeddings`, used
by memory, vector stores and chunking alike.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import types
import warnings
from typing import Any

from .backends.chroma import ChromaMemory
from .backends.inmemory import InMemoryMemory
from .backends.postgres import PostgresMemory
from .backends.redis import RedisMemory
from .backends.sqlite import SqliteMemory
from .backends.vector import VectorMemory
from .extraction.auto_extract import AutoExtractMemory
from .extraction.consolidator import Consolidator
from .extraction.worker import ConsolidationWorker
from .facts.base import FactStore
from .facts.chroma import ChromaFactStore
from .facts.inmemory import InMemoryFactStore
from .facts.neo4j import Neo4jFactStore
from .facts.postgres import PostgresFactStore
from .facts.redis import RedisFactStore
from .facts.sqlite import SqliteFactStore
from .graph import Edge, FactGraph, Path, recall_graph
from .hybrid import default_recall_scored
from .lazy import LazyMemory
from .resolver import resolve_memory

__all__ = [
    "AutoExtractMemory",
    "ChromaFactStore",
    "ChromaMemory",
    "ConsolidationWorker",
    "Consolidator",
    "Edge",
    "FactGraph",
    "FactStore",
    "InMemoryFactStore",
    "InMemoryMemory",
    "LazyMemory",
    "Neo4jFactStore",
    "Path",
    "PostgresFactStore",
    "PostgresMemory",
    "RedisFactStore",
    "RedisMemory",
    "SqliteFactStore",
    "SqliteMemory",
    "VectorMemory",
    "default_recall_scored",
    "recall_graph",
    "resolve_memory",
]


# ---------------------------------------------------------------------------
# Old import paths (deprecated in 0.26.0). They keep working, with a
# DeprecationWarning that names the new path.
# ---------------------------------------------------------------------------

#: Names that moved to :mod:`loomflow.embeddings`.
_MOVED_NAMES = ("CohereEmbedder", "EmbedderMismatchError", "HashEmbedder", "OpenAIEmbedder", "VoyageEmbedder")

#: Old submodule -> where it is now.
_MOVED_MODULES = {
    **{m: f"loomflow.memory.backends.{m}" for m in ("inmemory", "vector", "sqlite", "chroma", "postgres", "redis")},
    **{f"{m}_facts": f"loomflow.memory.facts.{m}" for m in ("sqlite", "chroma", "postgres", "redis", "neo4j")},
    **{m: f"loomflow.memory.extraction.{m}" for m in ("consolidator", "auto_extract", "worker")},
    "embedder": "loomflow.embeddings",
}

#: ``loomflow.memory.embedder`` held what is now spread over these.
_EMBEDDER_PARTS = (
    "loomflow.embeddings.hash",
    "loomflow.embeddings.openai",
    "loomflow.embeddings.voyage",
    "loomflow.embeddings.cohere",
    "loomflow.embeddings._batching",
    "loomflow.embeddings.resolver",
)


def _deprecated(message: str) -> None:
    """Warn at the first frame outside this module and the import system,
    so the warning points at the caller's import line.

    ``warnings.warn`` itself skips the import system's ``_bootstrap``
    frames when it counts ``stacklevel``, so they aren't counted here.
    """
    frame = sys._getframe(0)
    level = 1
    while frame is not None:
        name = frame.f_globals.get("__name__", "")
        if name != __name__ and not name.startswith("importlib"):
            break
        frame = frame.f_back  # type: ignore[assignment]
        filename = frame.f_code.co_filename if frame is not None else ""
        if not ("importlib" in filename and "_bootstrap" in filename):
            level += 1
    warnings.warn(message, DeprecationWarning, stacklevel=level)


class _EmbedderModule(types.ModuleType):
    """``loomflow.memory.embedder`` as it was: every name it had, looked
    up where it lives now."""

    def __getattr__(self, attr: str) -> Any:
        for part in _EMBEDDER_PARTS:
            module = importlib.import_module(part)
            if hasattr(module, attr):
                return getattr(module, attr)
        raise AttributeError(f"module {self.__name__!r} has no attribute {attr!r}")


class _MovedModuleFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Answers ``import loomflow.memory.sqlite`` (and the other old
    paths) with the module that now lives elsewhere."""

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        prefix = f"{__name__}."
        if fullname.startswith(prefix) and fullname[len(prefix) :] in _MOVED_MODULES:
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def __init__(self) -> None:
        self._real_specs: dict[str, Any] = {}

    def create_module(self, spec: Any) -> types.ModuleType:
        old = spec.name.rsplit(".", 1)[1]
        new = _MOVED_MODULES[old]
        _deprecated(f"{spec.name} moved to {new}; import it from there. The old path will be removed in a future release.")
        if old == "embedder":
            return _EmbedderModule(spec.name, "Deprecated: use loomflow.embeddings.")
        module = importlib.import_module(new)
        # The import system sets ``module.__spec__ = spec`` on whatever
        # this returns; keep the real one to put back in exec_module, or
        # the module's own relative imports would resolve from here.
        self._real_specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module: types.ModuleType) -> None:
        real = self._real_specs.pop(module.__spec__.name if module.__spec__ else "", None)
        if real is not None:
            module.__spec__ = real


if not any(isinstance(f, _MovedModuleFinder) for f in sys.meta_path):
    sys.meta_path.append(_MovedModuleFinder())


def __getattr__(name: str) -> Any:
    if name in _MOVED_NAMES:
        # ``from loomflow.memory import X`` asks twice: the import system
        # first checks ``hasattr`` (in ``_handle_fromlist``), then the
        # statement reads it. Warn once, on the read.
        if sys._getframe(1).f_code.co_name == "_handle_fromlist":
            return getattr(importlib.import_module("loomflow.embeddings"), name)
        _deprecated(
            f"loomflow.memory.{name} moved to loomflow.embeddings; use "
            f"`from loomflow.embeddings import {name}`. The old path will be "
            "removed in a future release."
        )
        return getattr(importlib.import_module("loomflow.embeddings"), name)
    if name in _MOVED_MODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
