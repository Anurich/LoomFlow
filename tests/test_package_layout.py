"""The package layout: what lives where, and the old paths that still work.

* ``embeddings``, ``ranking``, ``memory`` and ``vectorstore`` each hold
  only their own things, and every shared helper has one definition.
* Everything that was importable from the old ``loomflow.memory.*``
  paths still is, as the same object, with a DeprecationWarning that
  points at the caller's import line.
* Vector stores raise :class:`EmbedderMismatchError` for vectors from
  another embedder, as memory does.
"""

from __future__ import annotations

import ast
import importlib
import sys
import warnings
from pathlib import Path

import pytest

import loomflow
import loomflow.embeddings
import loomflow.memory
from loomflow.core.errors import ConfigError
from loomflow.embeddings import (
    CohereEmbedder,
    EmbedderMismatchError,
    HashEmbedder,
    OpenAIEmbedder,
    VoyageEmbedder,
    resolve_embedder,
)
from loomflow.loader.base import Chunk
from loomflow.vectorstore import InMemoryVectorStore
from loomflow.vectorstore._util import validate_query_vector

PKG = Path(loomflow.__file__).parent


# ---------------------------------------------------------------------------
# What lives where
# ---------------------------------------------------------------------------


def _module_name(path: Path) -> tuple[str, str]:
    rel = path.relative_to(PKG.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
        return ".".join(parts), ".".join(parts)
    return ".".join(parts), ".".join(parts[:-1])


def _imports(path: Path) -> set[str]:
    """Every loomflow module ``path`` imports, relative imports resolved."""
    _, package = _module_name(path)
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")[: len(package.split(".")) - (node.level - 1)]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            found.add(module)
            found.update(f"{module}.{a.name}" for a in node.names)
    return {m for m in found if m.startswith("loomflow")}


def _files(package: str) -> list[Path]:
    return sorted((PKG / package).rglob("*.py"))


@pytest.mark.parametrize(
    ("package", "forbidden"),
    [
        ("vectorstore", ("loomflow.memory",)),
        ("embeddings", ("loomflow.memory", "loomflow.vectorstore", "loomflow.ranking")),
        ("ranking", ("loomflow.memory", "loomflow.vectorstore")),
    ],
)
def test_packages_only_depend_downwards(package: str, forbidden: tuple[str, ...]) -> None:
    bad = [
        f"{path.relative_to(PKG.parent)} imports {module}"
        for path in _files(package)
        for module in _imports(path)
        if module.startswith(forbidden)
    ]
    assert bad == []


def test_memory_uses_no_vector_store_internals() -> None:
    bad = [
        f"{path.relative_to(PKG.parent)} imports {module}"
        for path in _files("memory")
        for module in _imports(path)
        if module.startswith("loomflow.vectorstore.")
        and module.split(".")[2].startswith("_")
    ]
    assert bad == []


#: Each shared helper, and the one module allowed to define it.
_HOMES = {
    "cosine": "loomflow.embeddings._vectors",
    "embed_all": "loomflow.embeddings._batching",
    "embed_in_batches": "loomflow.embeddings._batching",
    "split_batches": "loomflow.embeddings._batching",
    "embedder_identity": "loomflow.embeddings.mismatch",
    "EmbedderMismatchError": "loomflow.embeddings.mismatch",
    "BM25Index": "loomflow.ranking.bm25",
    "reciprocal_rank_fusion": "loomflow.ranking.fusion",
    "fuse_weighted": "loomflow.ranking.fusion",
    "mmr_select": "loomflow.ranking.mmr",
    "_tokenize": "loomflow.memory.facts.base",
}
_COPIES = {"_cosine": "cosine", "_BM25": "BM25Index"}


def test_every_shared_helper_has_one_definition() -> None:
    defined: dict[str, list[str]] = {}
    embedders: list[str] = []
    for path in sorted(PKG.rglob("*.py")):
        module, _ = _module_name(path)
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            name = _COPIES.get(node.name, node.name)
            if name in _HOMES:
                defined.setdefault(name, []).append(module)
            if isinstance(node, ast.ClassDef):
                methods = {m.name for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}
                if {"embed", "embed_batch"} <= methods and module != "loomflow.core.protocols":
                    embedders.append(module)
    assert defined == {name: [home] for name, home in _HOMES.items()}
    assert embedders and all(m.startswith("loomflow.embeddings.") for m in embedders)


def test_the_public_names() -> None:
    assert loomflow.HashEmbedder is HashEmbedder
    assert loomflow.Embedder is loomflow.embeddings.Embedder
    assert set(loomflow.embeddings.__all__) == {
        "CohereEmbedder",
        "Embedder",
        "EmbedderMismatchError",
        "HashEmbedder",
        "OpenAIEmbedder",
        "VoyageEmbedder",
        "resolve_embedder",
    }
    assert not set(loomflow.memory.__all__) & set(loomflow.embeddings.__all__)


# ---------------------------------------------------------------------------
# The old paths
# ---------------------------------------------------------------------------

#: What each old module defined itself (recorded from the 0.25 layout).
_OLD_MODULES = {
    "loomflow.memory.auto_extract": ["AutoExtractMemory"],
    "loomflow.memory.chroma": ["ChromaMemory", "DEFAULT_COLLECTION"],
    "loomflow.memory.chroma_facts": ["ChromaFactStore", "DEFAULT_FACTS_COLLECTION"],
    "loomflow.memory.consolidator": ["Consolidator", "DEFAULT_SYSTEM_PROMPT"],
    "loomflow.memory.embedder": [
        "COHERE_MAX_BATCH", "CohereEmbedder", "DEFAULT_HASH_DIMENSIONS", "DEFAULT_MAX_CONCURRENCY",
        "HashEmbedder", "OPENAI_MAX_BATCH", "OPENAI_MAX_BATCH_BYTES", "OpenAIEmbedder",
        "VOYAGE_MAX_BATCH", "VOYAGE_MAX_BATCH_BYTES", "VoyageEmbedder", "embed_in_batches",
        "split_batches", "warn_hash_embedder_fallback",
    ],
    "loomflow.memory.inmemory": ["InMemoryMemory"],
    "loomflow.memory.neo4j_facts": ["MAX_HOPS", "Neo4jFactStore"],
    "loomflow.memory.postgres": ["DEFAULT_NAMESPACE", "PostgresMemory", "logger"],
    "loomflow.memory.postgres_facts": ["PostgresFactStore", "logger"],
    "loomflow.memory.redis": ["DEFAULT_INDEX_NAME", "DEFAULT_KEY_PREFIX", "RedisMemory"],
    "loomflow.memory.redis_facts": ["DEFAULT_KEY_PREFIX", "RedisFactStore"],
    "loomflow.memory.sqlite": ["SqliteMemory"],
    "loomflow.memory.sqlite_facts": ["SqliteFactStore", "open_target"],
    "loomflow.memory.vector": ["VectorMemory"],
    "loomflow.memory.worker": ["ConsolidationWorker", "OnConsolidatedCb", "OnErrorCb"],
}
#: Old modules still at their path (no warning).
_UNMOVED = {
    "loomflow.memory.facts": [
        "FactStore", "InMemoryFactStore", "as_utc", "count_facts", "delete_blocks",
        "delete_facts", "plan_supersession",
    ],
    "loomflow.memory.graph": ["Edge", "FactGraph", "Path", "recall_graph"],
    "loomflow.memory.lazy": ["LazyMemory"],
    "loomflow.memory.resolver": ["resolve_memory"],
}
_OLD_MEMORY_ALL = [
    "AutoExtractMemory", "ChromaFactStore", "ChromaMemory", "CohereEmbedder", "ConsolidationWorker",
    "Consolidator", "Edge", "EmbedderMismatchError", "FactGraph", "FactStore", "HashEmbedder",
    "InMemoryFactStore", "InMemoryMemory", "LazyMemory", "Neo4jFactStore", "OpenAIEmbedder", "Path",
    "PostgresFactStore", "PostgresMemory", "RedisFactStore", "RedisMemory", "SqliteFactStore",
    "SqliteMemory", "VectorMemory", "VoyageEmbedder", "default_recall_scored", "recall_graph",
    "resolve_memory",
]


def _forget(old: str) -> None:
    """Make the next import of ``old`` go through the import system again."""
    sys.modules.pop(old, None)
    loomflow.memory.__dict__.pop(old.rsplit(".", 1)[1], None)


@pytest.mark.parametrize("old", sorted(_OLD_MODULES))
def test_an_old_module_path_still_imports_with_a_warning(old: str) -> None:
    _forget(old)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        module = importlib.import_module(old)
    [warning] = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    new = loomflow.memory._MOVED_MODULES[old.rsplit(".", 1)[1]]
    assert f"{old} moved to {new}" in str(warning.message)
    missing = [name for name in _OLD_MODULES[old] if not hasattr(module, name)]
    assert missing == []
    if old.endswith(".embedder"):
        assert module.HashEmbedder is HashEmbedder
        assert module.split_batches is importlib.import_module("loomflow.embeddings._batching").split_batches
    else:
        assert module is importlib.import_module(new)


@pytest.mark.anyio
async def test_an_old_path_import_leaves_the_real_module_intact(tmp_path: Path) -> None:
    # The import system sets ``__spec__`` on the module an alias returns;
    # left there, the real module's relative imports resolved from the
    # old package ("__package__ != __spec__.parent").
    from loomflow.core.types import Episode
    from loomflow.memory.backends import sqlite as real

    _forget("loomflow.memory.sqlite")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        importlib.import_module("loomflow.memory.sqlite")
    assert real.__spec__ is not None and real.__spec__.name == "loomflow.memory.backends.sqlite"
    memory = real.SqliteMemory(tmp_path / "m.db", embedder=HashEmbedder(8))
    await memory.remember(Episode(session_id="s", input="alice likes tea", output="noted"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # recall_scored does ``from ..hybrid import ...`` at call time.
        [match] = await memory.recall_scored("tea", limit=1)
    assert match.episode.input == "alice likes tea"


@pytest.mark.parametrize("old", sorted(_UNMOVED))
def test_modules_that_did_not_move_import_without_a_warning(old: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        module = importlib.import_module(old)
    assert [name for name in _UNMOVED[old] if not hasattr(module, name)] == []


def test_every_old_name_on_loomflow_memory_still_works() -> None:
    moved = set(loomflow.memory._MOVED_NAMES)
    for name in _OLD_MEMORY_ALL:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            value = getattr(loomflow.memory, name)
        deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        if name in moved:
            assert value is getattr(loomflow.embeddings, name)
            assert len(deprecations) == 1 and "loomflow.embeddings" in str(deprecations[0].message)
        else:
            assert deprecations == []


def test_the_warning_points_at_the_callers_import_line() -> None:
    _forget("loomflow.memory.sqlite")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import loomflow.memory.sqlite  # noqa: F401

        from loomflow.memory import HashEmbedder as Old  # noqa: F401
    assert [Path(w.filename).name for w in caught] == [Path(__file__).name] * 2


# ---------------------------------------------------------------------------
# Picking an embedder
# ---------------------------------------------------------------------------


def test_resolve_embedder_by_name_instance_and_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    assert type(resolve_embedder("hash")) is HashEmbedder
    assert resolve_embedder("openai").name == "text-embedding-3-small"
    assert resolve_embedder("openai-large").name == "text-embedding-3-large"
    mine = HashEmbedder(8)
    assert resolve_embedder(mine) is mine
    with pytest.raises(ConfigError, match="embedder spec 'nope'"):
        resolve_embedder("nope")
    monkeypatch.setenv("LOOMFLOW_EMBEDDER", "hash")
    assert type(resolve_embedder()) is HashEmbedder
    monkeypatch.delenv("LOOMFLOW_EMBEDDER")
    assert type(resolve_embedder()) is OpenAIEmbedder


def test_the_provider_embedders_are_where_their_names_say() -> None:
    assert OpenAIEmbedder.__module__ == "loomflow.embeddings.openai"
    assert VoyageEmbedder.__module__ == "loomflow.embeddings.voyage"
    assert CohereEmbedder.__module__ == "loomflow.embeddings.cohere"
    assert HashEmbedder.__module__ == "loomflow.embeddings.hash"


# ---------------------------------------------------------------------------
# Vector stores: vectors from another embedder
# ---------------------------------------------------------------------------


class _Resizable:
    """An embedder whose output size can change: a stand-in for swapping models."""

    name = "resizable"

    def __init__(self) -> None:
        self.dimensions = 8

    async def embed(self, text: str) -> list[float]:
        return [1.0] * self.dimensions

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] * self.dimensions for _ in texts]


@pytest.mark.anyio
async def test_a_query_vector_from_another_embedder() -> None:
    store = InMemoryVectorStore(embedder=HashEmbedder(16))
    await store.add([Chunk(content="hello")])
    with pytest.raises(EmbedderMismatchError, match="8 dimensions but the store holds 16"):
        await store.search_by_vector([1.0] * 8, k=1)


@pytest.mark.anyio
async def test_adding_vectors_from_another_embedder() -> None:
    embedder = _Resizable()
    store = InMemoryVectorStore(embedder=embedder)
    await store.add([Chunk(content="a")])
    embedder.dimensions = 12
    with pytest.raises(EmbedderMismatchError, match="12-dimensional"):
        await store.add([Chunk(content="b")])


@pytest.mark.anyio
async def test_loading_a_saved_store_with_another_embedder(tmp_path: Path) -> None:
    store = InMemoryVectorStore(embedder=HashEmbedder(16))
    await store.add([Chunk(content="hello")])
    await store.save(tmp_path / "store.json")
    with pytest.raises(EmbedderMismatchError, match="saved with embedder"):
        await InMemoryVectorStore.load(tmp_path / "store.json", embedder=HashEmbedder(8))


def test_mismatch_is_still_a_value_error() -> None:
    # Code that caught ValueError before keeps working.
    with pytest.raises(ValueError):
        validate_query_vector([1.0, 2.0], dimensions=3)
    assert issubclass(EmbedderMismatchError, ValueError)
