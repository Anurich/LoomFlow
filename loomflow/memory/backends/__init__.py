"""The :class:`~loomflow.core.protocols.Memory` backends.

* :class:`InMemoryMemory` — dict-backed, no embeddings. Default.
* :class:`VectorMemory` — in-process with cosine recall. No persistence.
* :class:`SqliteMemory` — single sqlite file. Persistent, no server.
* :class:`ChromaMemory` — Chroma client (local persistent or in-process).
* :class:`PostgresMemory` — Postgres + pgvector + HNSW index.
* :class:`RedisMemory` — Redis (+ optional RediSearch HNSW vector index).
"""

from .chroma import ChromaMemory
from .inmemory import InMemoryMemory
from .postgres import PostgresMemory
from .redis import RedisMemory
from .sqlite import SqliteMemory
from .vector import VectorMemory

__all__ = [
    "ChromaMemory",
    "InMemoryMemory",
    "PostgresMemory",
    "RedisMemory",
    "SqliteMemory",
    "VectorMemory",
]
