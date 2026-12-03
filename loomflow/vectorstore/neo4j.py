"""Neo4j vector store.

Chunks are nodes; the vectors live in a native Neo4j vector index, so
the same database serves similarity search and graph traversal
(GraphRAG). Lazy import of the ``neo4j`` driver; install with
``pip install 'loomflow[vectorstore-neo4j]'``. Tested on Neo4j 5.26 and
2026.10 (see :mod:`loomflow.graphdb.neo4j` for the supported versions);
no APOC.

Schema (created by :meth:`Neo4jVectorStore.init_schema`, names
configurable)::

    (:Chunk {id, text, embedding, metadata, `metadata.<key>`, ...})
    CREATE CONSTRAINT ... FOR (n:Chunk) REQUIRE n.id IS UNIQUE
    CREATE VECTOR INDEX loomflow_vectors FOR (n:Chunk) ON n.embedding
    CREATE FULLTEXT INDEX <keyword_index_name> FOR (n:Chunk) ON EACH [n.text]

Metadata is stored as JSON text (so every value round-trips) plus a
native copy of each value Neo4j can hold, which is what filters run on
— see :mod:`loomflow.vectorstore._neo4j_filter`.

# Scores

Results follow the shared contract: ``score`` is the cosine similarity
in ``[-1, 1]``. Neo4j itself reports ``(1 + cosine) / 2``; the store
converts back. For an index created with ``similarity="euclidean"``
there is no cosine to report, so ``score`` is Neo4j's own
``1 / (1 + distance²)`` in ``(0, 1]`` (higher is still closer).

# Where a filter runs

Whichever path runs, the result follows the filter contract of
:mod:`loomflow.vectorstore._filter`. The paths differ in cost:

1. **No filter** — approximate search in the vector index (HNSW).
2. **In the index** (Neo4j 2026.01+) — when every key the filter uses
   was named in ``filterable=`` and the filter is an ``AND`` of
   equality / range / ``$in`` tests, it runs inside the index: still
   approximate search, restricted to matching nodes. If the server
   refuses the predicate (what ``SEARCH`` accepts grew over the 2026
   releases), path 3 answers instead. Neo4j 5 has no ``SEARCH``:
   there ``filterable=`` only keeps its scalars-only rule (so the data
   is ready for an upgrade), a warning says so once, and such filters
   take path 3.
3. **Exact search with a WHERE** — any other filter Cypher can express
   (``$or``, ``$not``, ``$ne``, ``$nin``, ``$exists``, list metadata,
   undeclared keys). Every node with the label is scanned and compared
   to the query vector: exact results, cost linear in the store size.
4. **Python** — a filter whose operand is a list or a dict (``{"$eq":
   [...]}``) can't be compared in Cypher with the contract's
   semantics. The store reads candidates best-first, checks them with
   :func:`~loomflow.vectorstore._filter.evaluate_filter` and widens
   the read until ``k`` match or the store is exhausted. Nodes whose
   value for a filtered key has no native copy (a nested value, a
   mixed list) are re-checked the same way.

Known differences from the in-memory store: a zero vector can't be
stored in or queried against a cosine index (``ValueError``; Neo4j's
cosine is undefined there), values under a ``filterable`` key must be
scalars, and non-JSON metadata values are stored as their ``str``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import anyio

from ..core.errors import ConfigError
from ..core.protocols import Embedder
from ..embeddings._batching import embed_all
from ..embeddings.mismatch import EmbedderMismatchError, embedder_identity
from ..graphdb._cypher import (
    CypherError,
    CypherTimeout,
    ServerInfo,
    lucene_query,
    quote,
    to_plain,
    validate_identifier,
)
from ..graphdb.neo4j import Neo4jGraph
from ..loader.base import Chunk
from ..ranking.fusion import fuse_weighted
from ..ranking.mmr import rerank_tail
from ._filter import evaluate_filter
from ._neo4j_filter import (
    Untranslatable,
    flatten_metadata,
    native_scalar,
    opaque_property,
    search_predicate,
    translate_filter,
)
from ._util import dedupe_last, resolve_ids, validate_k, validate_query_vector
from .base import SearchResult, _chunks_from_texts

logger = logging.getLogger(__name__)

_SIMILARITY_FUNCTIONS = {
    "cosine": "vector.similarity.cosine",
    "euclidean": "vector.similarity.euclidean",
}
_ADD_BATCH = 200
_INDEX_WAIT_SECONDS = 300


def contract_score(raw: float, similarity: str) -> float:
    """Neo4j's similarity score → the store's ``score``.

    Cosine: Neo4j reports ``(1 + cos) / 2`` in ``[0, 1]``; undo that to
    the contract's cosine in ``[-1, 1]``. Euclidean: Neo4j's
    ``1 / (1 + d²)`` is returned unchanged.
    """
    if similarity == "cosine":
        return max(-1.0, min(1.0, 2.0 * float(raw) - 1.0))
    return float(raw)


class Neo4jVectorStore:
    """Vector store backed by a Neo4j vector index.

    Connect with ``url`` + ``username`` / ``password`` (or ``token``),
    an existing async ``driver``, or a :class:`~loomflow.graphdb.
    Neo4jGraph` (``graph=``) to share one connection with the graph
    tools and the fact store. A graph or driver you pass in stays open
    after :meth:`aclose`.

    * ``index_name`` / ``node_label`` / ``text_property`` /
      ``embedding_property`` / ``id_property`` / ``metadata_property``
      — where chunks live. Plain identifiers only.
    * ``keyword_index_name`` — name of a full-text index over the text;
      set it to enable :meth:`search_hybrid`.
    * ``similarity`` — ``"cosine"`` (default) or ``"euclidean"``.
    * ``dimension`` — vector size; defaults to the embedder's.
    * ``filterable`` — metadata keys to put in the vector index so
      filters on them run inside it (Neo4j 2026.01+; see the module
      docstring). Values under these keys must be scalars. Fixed when
      the index is created.
    * ``retrieval_query`` — a Cypher fragment run for the hits of a
      search, with ``node`` (the matched chunk node), ``score`` (the
      store's score for it) and ``rank`` (0 = best) in scope. It must
      ``RETURN text, score, metadata`` and should return ``id`` (a
      result without one gets ``id=""``), e.g.::

          OPTIONAL MATCH (node)-[:MENTIONS]->(e:Entity)
          WITH node, score, rank, collect(e.id) AS entities ORDER BY rank
          RETURN node.text AS text, score, {entities: entities} AS metadata, node.id AS id

      The hits it runs for were already filtered, ranked and (with
      ``diversity``) reranked; rows come back in the order the fragment
      returns them. It is checked to be read-only before its first use
      and always runs in READ access mode.
    """

    name = "neo4j"

    def __init__(
        self,
        embedder: Embedder,
        *,
        url: str | None = None,
        username: str | None = None,
        password: str | None = None,
        token: str | None = None,
        database: str | None = None,
        driver: Any = None,
        graph: Neo4jGraph | None = None,
        index_name: str = "loomflow_vectors",
        node_label: str = "Chunk",
        text_property: str = "text",
        embedding_property: str = "embedding",
        id_property: str = "id",
        metadata_property: str = "metadata",
        keyword_index_name: str | None = None,
        similarity: str = "cosine",
        dimension: int | None = None,
        filterable: Sequence[str] = (),
        retrieval_query: str | None = None,
    ) -> None:
        if embedder is None:
            raise ValueError("embedder is required")
        # Everything below is interpolated into Cypher text, so it is
        # validated here and only ever emitted quoted.
        self._index_name = validate_identifier(index_name, "index_name")
        self._label = validate_identifier(node_label, "node_label")
        self._text = validate_identifier(text_property, "text_property")
        self._embedding = validate_identifier(embedding_property, "embedding_property")
        self._id = validate_identifier(id_property, "id_property")
        self._metadata = validate_identifier(metadata_property, "metadata_property")
        self._keyword_index = (
            validate_identifier(keyword_index_name, "keyword_index_name")
            if keyword_index_name is not None
            else None
        )
        self._constraint = validate_identifier(f"{index_name}_{id_property}_unique", "index_name")
        reserved = [self._text, self._embedding, self._id, self._metadata]
        if len(set(reserved)) != len(reserved):
            raise ConfigError(
                "text_property, embedding_property, id_property and "
                f"metadata_property must be different names, got {reserved}"
            )
        if self._keyword_index == self._index_name:
            raise ConfigError("keyword_index_name must differ from index_name")
        if similarity not in _SIMILARITY_FUNCTIONS:
            raise ConfigError(
                f"similarity must be 'cosine' or 'euclidean', got {similarity!r}"
            )
        if isinstance(filterable, str):
            raise ConfigError("filterable must be a list of metadata keys, not a string")
        self._filterable = tuple(
            dict.fromkeys(validate_identifier(k, "filterable metadata key") for k in filterable)
        )
        if dimension is not None and (
            isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1
        ):
            raise ValueError(f"dimension must be a positive integer, got {dimension!r}")
        _, embedder_dims = embedder_identity(embedder)
        if dimension is not None and embedder_dims is not None and dimension != embedder_dims:
            raise ValueError(
                f"dimension={dimension} does not match the embedder "
                f"({getattr(embedder, 'name', type(embedder).__name__)!r} "
                f"produces {embedder_dims}-dimensional vectors). Drop "
                "dimension= to use the embedder's, or pass an embedder "
                "with that output size."
            )
        if retrieval_query is not None and not retrieval_query.strip():
            raise ConfigError("retrieval_query is empty")
        if graph is not None and (url is not None or driver is not None):
            raise ConfigError("pass either graph= or url= / driver=, not both")
        self._owns_graph = graph is None
        self._graph = graph or Neo4jGraph(
            url,
            username=username,
            password=password,
            token=token,
            database=database,
            driver=driver,
        )
        self._embedder = embedder
        self._similarity = similarity
        self._dimension = dimension if dimension is not None else embedder_dims
        self._retrieval_query = retrieval_query
        self._retrieval_checked = False
        # Keys the live index can filter on (set once the index is known).
        self._index_filterable: tuple[str, ...] = ()
        self._index_known = False
        self._schema_done = False
        # Cleared if the server turns out not to take a full-text index
        # in SEARCH (the procedure is used from then on).
        self._fulltext_search = True
        self._pushdown_warned = False
        self._lock = anyio.Lock()

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    @property
    def graph(self) -> Neo4jGraph:
        """The connection this store runs on."""
        return self._graph

    # ---------------------------------------------------------------
    # Factory classmethods
    # ---------------------------------------------------------------

    @classmethod
    async def from_chunks(
        cls,
        chunks: list[Chunk],
        *,
        embedder: Embedder,
        ids: list[str] | None = None,
        **store_kwargs: Any,
    ) -> Neo4jVectorStore:
        """One-shot: construct a Neo4jVectorStore + add ``chunks``.
        ``store_kwargs`` are the constructor's keyword arguments.

        FACTORY — builds and returns a NEW store object. To add to an
        EXISTING store call ``store.add(chunks)``.
        """
        store = cls(embedder, **store_kwargs)
        await store.add(chunks, ids=ids)
        return store

    @classmethod
    async def from_texts(
        cls,
        texts: list[str],
        *,
        embedder: Embedder,
        metadatas: list[dict[str, Any]] | None = None,
        ids: list[str] | None = None,
        **store_kwargs: Any,
    ) -> Neo4jVectorStore:
        """One-shot: construct a Neo4jVectorStore from raw text strings
        (each becomes a :class:`Chunk` with the matching metadata dict,
        or empty if ``metadatas`` is None)."""
        return await cls.from_chunks(
            _chunks_from_texts(texts, metadatas), embedder=embedder, ids=ids, **store_kwargs
        )

    @classmethod
    async def from_existing_index(
        cls,
        embedder: Embedder,
        *,
        index_name: str,
        **store_kwargs: Any,
    ) -> Neo4jVectorStore:
        """Open a vector index that already exists.

        The label, embedding property, dimension and similarity are
        read from ``SHOW INDEXES``; pass the connection and, if they
        differ from the defaults, ``text_property`` / ``id_property`` /
        ``metadata_property`` / ``keyword_index_name``. Raises
        :class:`~loomflow.core.errors.ConfigError` if there is no node
        vector index of that name.

        Nodes another tool wrote (no JSON ``metadata`` property) are
        returned with their other properties as metadata; filters only
        match nodes written by this store.
        """
        for fixed in ("node_label", "embedding_property", "similarity", "dimension"):
            if fixed in store_kwargs:
                raise ConfigError(
                    f"from_existing_index reads {fixed} from the index; don't pass it"
                )
        probe = cls(embedder, index_name=index_name, **store_kwargs)
        try:
            row = (await probe._show_indexes([probe._index_name])).get(probe._index_name)
            if row is None:
                raise ConfigError(f"no index named {index_name!r} in the database")
            if row["type"] != "VECTOR" or row["entityType"] != "NODE":
                raise ConfigError(
                    f"index {index_name!r} is a {row['type']} index on "
                    f"{row['entityType']}, not a node vector index"
                )
            labels = list(row.get("labelsOrTypes") or ())
            properties = list(row.get("properties") or ())
            config = (row.get("options") or {}).get("indexConfig") or {}
            if len(labels) != 1 or not properties:
                raise ConfigError(f"index {index_name!r} has an unexpected shape: {row}")
            connection = ("url", "username", "password", "token", "database", "driver", "graph")
            store = cls(
                embedder,
                index_name=index_name,
                node_label=labels[0],
                embedding_property=properties[0],
                similarity=str(config.get("vector.similarity_function", "cosine")).lower(),
                dimension=int(config["vector.dimensions"]),
                graph=probe._graph,
                **{k: v for k, v in store_kwargs.items() if k not in connection},
            )
        except BaseException:
            await probe.aclose()
            raise
        store._owns_graph, probe._owns_graph = probe._owns_graph, False
        store._adopt(row, await store._graph.server_info())
        return store

    async def aclose(self) -> None:
        """Close the connection if this store opened it. Idempotent."""
        if self._owns_graph:
            await self._graph.aclose()

    # ---------------------------------------------------------------
    # Schema
    # ---------------------------------------------------------------

    def _flat(self, key: str) -> str:
        return f"{self._metadata}.{key}"

    async def _show_indexes(self, names: list[str]) -> dict[str, dict[str, Any]]:
        result = await self._graph._run(
            "SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties, "
            "options, state WHERE name IN $names "
            "RETURN name, type, entityType, labelsOrTypes, properties, options, state",
            {"names": names},
            read=True,
        )
        return {row["name"]: row for row in result.rows}

    def _adopt(self, row: Mapping[str, Any], info: ServerInfo) -> None:
        """Take the live vector index as the truth about dimension and
        filterable keys — after checking it is the index this store
        was configured for."""
        config = (row.get("options") or {}).get("indexConfig") or {}
        properties = list(row.get("properties") or ())
        found_dim = config.get("vector.dimensions")
        found_sim = str(config.get("vector.similarity_function", "")).lower()
        problems: list[str] = []
        in_index: tuple[str, ...] = ()
        if row.get("type") != "VECTOR" or row.get("entityType") != "NODE":
            problems.append(
                f"it is a {row.get('type')} index on {row.get('entityType')}, "
                "not a node vector index"
            )
        else:
            if list(row.get("labelsOrTypes") or ()) != [self._label]:
                problems.append(
                    f"label {list(row.get('labelsOrTypes') or ())} (configured: {self._label!r})"
                )
            if properties[:1] != [self._embedding]:
                problems.append(
                    f"property {properties[:1]} (configured: {self._embedding!r})"
                )
            if self._dimension is not None and found_dim != self._dimension:
                problems.append(f"dimension {found_dim} (configured: {self._dimension})")
            if found_sim != self._similarity:
                problems.append(f"similarity {found_sim!r} (configured: {self._similarity!r})")
            prefix = self._flat("")
            in_index = tuple(p[len(prefix) :] for p in properties[1:] if p.startswith(prefix))
            missing = [k for k in self._filterable if k not in in_index]
            # A server without SEARCH never has them in the index.
            if missing and info.search_clause:
                problems.append(
                    f"filterable keys {missing} are not in the index (it has {list(in_index)})"
                )
        if problems:
            raise ConfigError(
                f"an index named {self._index_name!r} already exists but differs: "
                + "; ".join(problems)
                + ". Use another index_name, match the existing index, or drop it "
                f"(DROP INDEX {self._index_name}) and re-index."
            )
        self._dimension = int(found_dim or 0) or self._dimension
        self._index_filterable = in_index
        self._index_known = True

    async def _ready(self) -> bool:
        """Learn about the vector index if it exists. ``False`` means
        there is none yet (nothing was ever added)."""
        if self._index_known:
            return True
        row = (await self._show_indexes([self._index_name])).get(self._index_name)
        if row is None:
            return False
        self._adopt(row, await self._graph.server_info())
        return True

    async def init_schema(self, dimension: int | None = None) -> None:
        """Create the uniqueness constraint, the vector index and (with
        ``keyword_index_name``) the full-text index. Idempotent; called
        by the first :meth:`add`.

        If an index of that name already exists it must be the one this
        store was configured for: a different label, property,
        dimension or similarity — or a full-text index over something
        else — raises :class:`~loomflow.core.errors.ConfigError`
        instead of silently searching the wrong thing.
        """
        async with self._lock:
            if dimension is None:
                dimension = self._dimension
            if dimension is None:
                raise ValueError(
                    "the vector dimension is unknown: pass init_schema(dimension), "
                    "dimension= to the store, or an embedder that declares .dimensions"
                )
            self._check_dimension(dimension)
            info = await self._graph.server_info()
            names = [self._index_name] + ([self._keyword_index] if self._keyword_index else [])
            existing = await self._show_indexes(names)
            label = quote(self._label)

            # Check what is already there before creating anything, so a
            # mismatch leaves the database as it was.
            if self._index_name in existing:
                self._adopt(existing[self._index_name], info)
            if self._filterable and not info.search_clause and not self._pushdown_warned:
                self._pushdown_warned = True
                logger.warning(
                    "Neo4jVectorStore: filterable=%s needs the SEARCH clause "
                    "(Neo4j 2026.01+); this server is %s, so filters on those keys "
                    "run as an exact scan",
                    list(self._filterable),
                    ".".join(map(str, info.version)),
                )
            keyword = existing.get(self._keyword_index or "")
            if keyword is not None and (
                keyword["type"] != "FULLTEXT"
                or keyword["entityType"] != "NODE"
                or list(keyword.get("labelsOrTypes") or ()) != [self._label]
                or list(keyword.get("properties") or ()) != [self._text]
            ):
                raise ConfigError(
                    f"an index named {self._keyword_index!r} already exists but is "
                    f"not a full-text index on (:{self._label}).{self._text}: it is a "
                    f"{keyword['type']} index on {keyword.get('labelsOrTypes')}"
                    f"{keyword.get('properties')}. Use another keyword_index_name or "
                    "drop it."
                )

            await self._graph._run(
                f"CREATE CONSTRAINT {quote(self._constraint)} IF NOT EXISTS "
                f"FOR (n:{label}) REQUIRE n.{quote(self._id)} IS UNIQUE"
            )
            if self._index_name not in existing:
                # Extra index properties are what SEARCH can filter on;
                # servers without SEARCH have no use for them.
                extra = self._filterable if info.search_clause else ()
                with_clause = (
                    " WITH [" + ", ".join(f"n.{quote(self._flat(k))}" for k in extra) + "]"
                    if extra
                    else ""
                )
                await self._graph._run(
                    f"CREATE VECTOR INDEX {quote(self._index_name)} IF NOT EXISTS "
                    f"FOR (n:{label}) ON n.{quote(self._embedding)}{with_clause} "
                    "OPTIONS { indexConfig: { `vector.dimensions`: $dimension, "
                    "`vector.similarity_function`: $similarity } }",
                    {"dimension": int(dimension), "similarity": self._similarity},
                )
                self._dimension = int(dimension)
                self._index_filterable = tuple(extra)
                self._index_known = True
            if self._keyword_index and keyword is None:
                await self._graph._run(
                    f"CREATE FULLTEXT INDEX {quote(self._keyword_index)} IF NOT EXISTS "
                    f"FOR (n:{label}) ON EACH [n.{quote(self._text)}]"
                )
            await self._graph._run(
                "CALL db.awaitIndexes($seconds)",
                {"seconds": _INDEX_WAIT_SECONDS},
                read=True,
                timeout=_INDEX_WAIT_SECONDS + 5,
            )
            self._schema_done = True

    def _check_dimension(self, actual: int) -> None:
        if self._dimension is not None and actual != self._dimension:
            raise EmbedderMismatchError(
                f"embedder produced {actual}-dimensional vectors but "
                f"the store holds {self._dimension}-dimensional ones. Use an "
                "embedder with that output size, or a new index for the new "
                "embedder."
            )

    # ---------------------------------------------------------------
    # Writes
    # ---------------------------------------------------------------

    def _node_properties(self, chunk_id: str, chunk: Chunk, filterable: Sequence[str]) -> dict[
        str, Any
    ]:
        # Through JSON first: what filters see is exactly what reads
        # return (tuples become lists, exotic values their ``str``).
        blob = json.dumps(
            {str(k): v for k, v in (chunk.metadata or {}).items()}, default=str
        )
        metadata = json.loads(blob)
        for key in filterable:
            value = metadata.get(key)
            if value is not None and not native_scalar(value):
                raise ValueError(
                    f"metadata key {key!r} is filterable in index "
                    f"{self._index_name!r}, so its value must be a string, number or "
                    f"bool (or None), got {value!r}"
                )
        props = flatten_metadata(metadata, self._metadata)
        props[self._id] = chunk_id
        props[self._text] = chunk.content
        props[self._metadata] = blob
        return props

    async def add(
        self,
        chunks: list[Chunk],
        ids: list[str] | None = None,
    ) -> list[str]:
        if not chunks:
            return []
        assigned = resolve_ids(ids, len(chunks))
        # An id repeated in one call upserts onto itself: last wins.
        unique_ids, unique_chunks = dedupe_last(assigned, chunks)
        await self._ready()
        # Declared keys and the keys the live index filters on.
        filterable = tuple(dict.fromkeys((*self._filterable, *self._index_filterable)))
        # Serialise metadata BEFORE embedding: a failure here shouldn't
        # cost an embedding call.
        rows: list[dict[str, Any]] = [
            {"id": cid, "props": self._node_properties(cid, chunk, filterable)}
            for cid, chunk in zip(unique_ids, unique_chunks, strict=True)
        ]
        vectors = await embed_all(self._embedder, [c.content for c in unique_chunks])
        for row, vec in zip(rows, vectors, strict=True):
            validate_query_vector(vec)
            self._check_dimension(len(vec))
            self._check_direction(vec, "a chunk's embedding")
            row["props"][self._embedding] = [float(x) for x in vec]

        if not self._schema_done:
            await self.init_schema(len(vectors[0]))

        # ``SET node = map`` replaces every property, so a re-added id
        # can't keep a stale metadata key from its previous version.
        cypher = (
            f"UNWIND $rows AS row MERGE (node:{quote(self._label)} "
            f"{{{quote(self._id)}: row.id}}) SET node = row.props"
        )

        async def work(tx: Any) -> None:
            for start in range(0, len(rows), _ADD_BATCH):
                result = await tx.run(cypher, {"rows": rows[start : start + _ADD_BATCH]})
                await result.consume()

        await self._graph._write_transaction(work)
        return assigned

    def _check_direction(self, vector: Sequence[float], what: str) -> None:
        if self._similarity == "cosine" and not any(vector):
            raise ValueError(
                f"{what} is a zero vector, which has no direction: a cosine "
                "index can't hold or search for it"
            )

    async def delete(self, ids: list[str]) -> None:
        if not ids:
            return
        await self._graph._run(
            f"UNWIND $ids AS id MATCH (node:{quote(self._label)} "
            f"{{{quote(self._id)}: id}}) DETACH DELETE node",
            {"ids": list(ids)},
        )

    async def count(self) -> int:
        result = await self._graph._run(
            f"MATCH (node:{quote(self._label)}) RETURN count(node) AS n", read=True
        )
        return int(result.rows[0]["n"]) if result.rows else 0

    # ---------------------------------------------------------------
    # Reads
    # ---------------------------------------------------------------

    def _return(self, *, score: str = "score", vectors: bool = False) -> str:
        """The RETURN every chunk query ends with. ``props`` carries the
        node's own properties for nodes another tool wrote (no JSON
        metadata), minus the embedding."""
        node_id = f"coalesce(toString(node.{quote(self._id)}), elementId(node))"
        metadata = f"node.{quote(self._metadata)}"
        embedding = f", node.{quote(self._embedding)} AS embedding" if vectors else ""
        order = f" ORDER BY {score} DESC, id" if score != "null" else ""
        return (
            f"RETURN {node_id} AS id, node.{quote(self._text)} AS text, "
            f"{metadata} AS metadata, "
            f"CASE WHEN {metadata} IS NULL THEN node {{.*, {quote(self._embedding)}: null}} "
            f"END AS props, {score} AS score{embedding}{order}"
        )

    def _row_chunk(self, row: Mapping[str, Any]) -> Chunk:
        blob = row.get("metadata")
        metadata: dict[str, Any] = {}
        if isinstance(blob, str):
            try:
                decoded = json.loads(blob)
            except ValueError:
                decoded = None
            if isinstance(decoded, dict):
                metadata = decoded
            else:
                metadata = {self._metadata: blob}
        elif row.get("props"):
            reserved = {self._id, self._text, self._embedding, self._metadata}
            metadata = {
                key: to_plain(value)
                for key, value in row["props"].items()
                if value is not None and key not in reserved
            }
        text = row.get("text")
        return Chunk(content=text if isinstance(text, str) else "", metadata=metadata)

    async def get_by_ids(self, ids: list[str]) -> list[Chunk]:
        if not ids:
            return []
        result = await self._graph._run(
            f"MATCH (node:{quote(self._label)}) WHERE node.{quote(self._id)} IN $ids "
            + self._return(score="null"),
            {"ids": list(ids)},
            read=True,
        )
        by_id = {row["id"]: self._row_chunk(row) for row in result.rows}
        return [by_id[cid] for cid in ids if cid in by_id]

    def _similarity_call(self) -> str:
        return f"{_SIMILARITY_FUNCTIONS[self._similarity]}(node.{quote(self._embedding)}, $q)"

    def _ann_cypher(self, info: ServerInfo, where: str | None, vectors: bool) -> str:
        """Approximate search in the vector index. The score is
        recomputed from the stored vector, so it is the same number the
        exact path returns (and unaffected by index quantisation)."""
        label = quote(self._label)
        if info.search_clause:
            head = (
                f"CYPHER 25 MATCH (node:{label}) SEARCH node IN (VECTOR INDEX "
                f"{quote(self._index_name)} FOR $q"
                + (f" WHERE {where}" if where else "")
                + " LIMIT $n)"
            )
        else:
            head = (
                "CALL db.index.vector.queryNodes($index, $n, $q) YIELD node "
                f"WITH node WHERE node:{label}"
            )
        return (
            f"{head} WITH node, {self._similarity_call()} AS score "
            + self._return(vectors=vectors)
        )

    def _exact_cypher(self, where: str | None, vectors: bool) -> str:
        """Exact nearest neighbours over every node with the label,
        using the index's own similarity function."""
        embedding = f"node.{quote(self._embedding)}"
        return (
            f"MATCH (node:{quote(self._label)}) WHERE {embedding} IS NOT NULL "
            f"AND size({embedding}) = $dimension"
            + (f" AND ({where})" if where else "")
            + f" WITH node, {self._similarity_call()} AS score "
            f"ORDER BY score DESC, node.{quote(self._id)} LIMIT $n "
            + self._return(vectors=vectors)
        )

    def _fulltext_cypher(self, info: ServerInfo) -> str:
        label = quote(self._label)
        if info.search_clause and self._fulltext_search:
            head = (
                f"CYPHER 25 MATCH (node:{label}) SEARCH node IN (FULLTEXT INDEX "
                f"{quote(self._keyword_index or '')} FOR $t LIMIT $n) SCORE AS score "
            )
        else:
            head = (
                "CALL db.index.fulltext.queryNodes($index, $t, {limit: $n}) "
                f"YIELD node, score WITH node, score WHERE node:{label} "
            )
        return head + self._return()

    def _result(self, row: Mapping[str, Any]) -> SearchResult:
        return SearchResult(
            chunk=self._row_chunk(row),
            score=contract_score(float(row["score"]), self._similarity),
            id=row["id"],
        )

    async def _vector_candidates(
        self,
        vector: Sequence[float],
        n: int,
        filter: Mapping[str, Any] | None,
        vectors: bool,
    ) -> list[dict[str, Any]]:
        """The best ``n`` rows for ``vector`` that satisfy ``filter``,
        by whichever path can answer (see the module docstring)."""
        info = await self._graph.server_info()
        params: dict[str, Any] = {"q": [float(x) for x in vector], "n": n}
        if not info.search_clause:
            params["index"] = self._index_name

        if not filter:
            return (await self._graph._run(
                self._ann_cypher(info, None, vectors), params, read=True
            )).rows

        if info.search_clause and self._index_filterable:
            pushed = search_predicate(
                filter, filterable=self._index_filterable, metadata_property=self._metadata
            )
            if pushed is not None:
                try:
                    return (await self._graph._run(
                        self._ann_cypher(info, pushed[0], vectors),
                        {**params, **pushed[1]},
                        read=True,
                    )).rows
                except CypherTimeout:
                    raise
                except CypherError as exc:
                    # Which predicates SEARCH accepts grew over the
                    # 2026 releases. One this server refuses is answered
                    # by the exact path below: same result, more work.
                    if not self._pushdown_warned:
                        self._pushdown_warned = True
                        logger.warning(
                            "Neo4jVectorStore: the server refused a filter inside "
                            "vector index %s (%s); answering with an exact scan instead",
                            self._index_name,
                            exc,
                        )

        params.pop("index", None)
        params["dimension"] = self._dimension
        where: str | None
        extra: dict[str, Any]
        try:
            predicate, extra, keys = translate_filter(filter, metadata_property=self._metadata)
        except Untranslatable:
            # Cypher can't decide this filter: read best-first and let
            # Python do it. Validate the filter's shape now, so a
            # malformed one fails even when no row is read.
            evaluate_filter(filter, {})
            where, extra, fetch = None, {}, max(n * 4, 50)
        else:
            # Also fetch nodes whose value for a filtered key has no
            # native copy; they are decided in Python below.
            opaque = f"node.{quote(opaque_property(self._metadata))}"
            where = f"{predicate} OR any(k IN $filter_keys WHERE k IN coalesce({opaque}, []))"
            extra = {**extra, "filter_keys": keys}
            fetch = n
        cypher = self._exact_cypher(where, vectors)
        while True:
            rows = (
                await self._graph._run(cypher, {**params, **extra, "n": fetch}, read=True)
            ).rows
            matched = [
                row for row in rows if evaluate_filter(filter, self._row_chunk(row).metadata)
            ]
            if len(matched) >= n or len(rows) < fetch:
                return matched[:n]
            fetch *= 4

    async def search(
        self,
        query: str,
        *,
        k: int = 4,
        filter: Mapping[str, Any] | None = None,
        diversity: float | None = None,
    ) -> list[SearchResult]:
        validate_k(k)
        q_vec = await self._embedder.embed(query)
        return await self.search_by_vector(q_vec, k=k, filter=filter, diversity=diversity)

    async def search_by_vector(
        self,
        vector: list[float],
        *,
        k: int = 4,
        filter: Mapping[str, Any] | None = None,
        diversity: float | None = None,
    ) -> list[SearchResult]:
        validate_k(k)
        validate_query_vector(vector)
        if not await self._ready():
            return []
        validate_query_vector(vector, dimensions=self._dimension)
        self._check_direction(vector, "the query vector")

        # MMR rerank needs the raw vectors and a wider candidate pool.
        want_mmr = diversity is not None and diversity > 0
        n_fetch = max(k * 4, 20) if want_mmr else k
        rows = await self._vector_candidates(vector, n_fetch, filter, want_mmr)
        candidates = [self._result(row) for row in rows]
        cand_vecs = [list(row["embedding"]) for row in rows] if want_mmr else []
        results = rerank_tail(list(vector), candidates, cand_vecs, k, diversity)
        return await self._apply_retrieval_query(results)

    async def _fulltext_candidates(
        self, lucene: str, n: int, filter: Mapping[str, Any] | None
    ) -> list[dict[str, Any]]:
        """The best ``n`` full-text hits that satisfy ``filter``. The
        full-text index can't filter, so the filter is applied in
        Python over a read that widens until ``n`` match."""
        info = await self._graph.server_info()
        fetch = n
        while True:
            params: dict[str, Any] = {"t": lucene, "n": fetch}
            by_search = info.search_clause and self._fulltext_search
            if not by_search:
                params["index"] = self._keyword_index
            try:
                rows = (
                    await self._graph._run(self._fulltext_cypher(info), params, read=True)
                ).rows
            except CypherError as exc:
                if by_search and exc.code == "Neo.ClientError.Statement.SyntaxError":
                    # SEARCH took vector indexes before it took
                    # full-text ones; fall back to the procedure.
                    self._fulltext_search = False
                    continue
                if self._keyword_index not in await self._show_indexes(
                    [self._keyword_index or ""]
                ):
                    raise ConfigError(
                        f"hybrid search needs the full-text index "
                        f"{self._keyword_index!r}, which doesn't exist yet. Create it "
                        "with: await store.init_schema() (idempotent)."
                    ) from exc
                raise
            if not filter:
                return rows
            matched = [
                row for row in rows if evaluate_filter(filter, self._row_chunk(row).metadata)
            ]
            if len(matched) >= n or len(rows) < fetch:
                return matched[:n]
            fetch *= 4

    async def search_hybrid(
        self,
        query: str,
        *,
        k: int = 4,
        filter: Mapping[str, Any] | None = None,
        alpha: float = 0.5,
    ) -> list[SearchResult]:
        """Hybrid lexical + vector search via RRF — same contract as
        :meth:`InMemoryVectorStore.search_hybrid` and the Postgres one.

        ``alpha`` is in [0, 1]: 0 = pure lexical, 1 = pure vector,
        0.5 = even weighting. The vector leg is :meth:`search`'s; the
        lexical leg is the Neo4j full-text (Lucene) index over the whole
        corpus, so an exact term surfaces even when it isn't
        vector-close. The two rankings are fused by weighted Reciprocal
        Rank Fusion; ``score`` is the fused score.

        The query text is matched as plain words: Lucene syntax in it
        (``field:``, ``*``, ``AND``, quotes, …) is escaped, not
        interpreted. Needs ``keyword_index_name=``. A ``filter`` on the
        lexical leg is applied in Python over the full-text hits.
        """
        validate_k(k)
        if self._keyword_index is None:
            raise ConfigError(
                "search_hybrid needs a full-text index: construct the store with "
                "keyword_index_name=..."
            )
        alpha = max(0.0, min(1.0, alpha))
        n_fetch = max(k * 4, 20)
        if not await self._ready():
            return []

        chunks_by_id: dict[str, Chunk] = {}

        def ranking(rows: list[dict[str, Any]]) -> list[tuple[str, float]]:
            out: list[tuple[str, float]] = []
            for row in rows:
                chunks_by_id.setdefault(row["id"], self._row_chunk(row))
                out.append((row["id"], float(row["score"])))
            return out

        # --- vector ranking (skipped when alpha=0 — also skips the
        # embedding call) ---
        v_rows: list[dict[str, Any]] = []
        if alpha > 0:
            q_vec = await self._embedder.embed(query)
            validate_query_vector(q_vec, dimensions=self._dimension)
            self._check_direction(q_vec, "the query vector")
            v_rows = await self._vector_candidates(q_vec, n_fetch, filter, False)

        # --- lexical ranking (skipped when alpha=1, or when the query
        # has no searchable text) ---
        l_rows: list[dict[str, Any]] = []
        lucene = lucene_query(query) if alpha < 1 else ""
        if lucene:
            l_rows = await self._fulltext_candidates(lucene, n_fetch, filter)

        fused = fuse_weighted(ranking(v_rows), ranking(l_rows), alpha)
        results = [
            SearchResult(chunk=chunks_by_id[cid], score=score, id=cid)
            for cid, score in fused[:k]
        ]
        return await self._apply_retrieval_query(results)

    # ---------------------------------------------------------------
    # retrieval_query (GraphRAG traversal)
    # ---------------------------------------------------------------

    def _retrieval_cypher(self) -> str:
        return (
            f"UNWIND $hits AS hit MATCH (node:{quote(self._label)} "
            f"{{{quote(self._id)}: hit.id}}) "
            "WITH node, hit.score AS score, hit.rank AS rank ORDER BY rank "
            f"{self._retrieval_query}"
        )

    async def _apply_retrieval_query(self, results: list[SearchResult]) -> list[SearchResult]:
        """Run ``retrieval_query`` for the chosen hits and return its
        rows instead. The hits were already filtered, ranked and (with
        ``diversity``) reranked, so this only reshapes them."""
        if self._retrieval_query is None or not results:
            return results
        cypher = self._retrieval_cypher()
        hits = [{"id": r.id, "score": r.score, "rank": i} for i, r in enumerate(results)]
        if not self._retrieval_checked:
            await self._graph._check_read_only(cypher, {"hits": hits})
            self._retrieval_checked = True
        rows = (await self._graph._run(cypher, {"hits": hits}, read=True)).rows
        out: list[SearchResult] = []
        for row in rows:
            missing = [c for c in ("text", "score", "metadata") if c not in row]
            if missing:
                raise ConfigError(
                    f"retrieval_query must RETURN text, score and metadata "
                    f"(and optionally id); missing: {missing}"
                )
            metadata = row["metadata"]
            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except ValueError:
                    metadata = {"metadata": metadata}
            metadata = to_plain(metadata) if isinstance(metadata, Mapping) else {}
            out.append(
                SearchResult(
                    chunk=Chunk(content=str(row["text"] or ""), metadata=metadata),
                    score=float(row["score"] or 0.0),
                    id=str(row["id"]) if row.get("id") is not None else "",
                )
            )
        return out
