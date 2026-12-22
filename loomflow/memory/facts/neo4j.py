"""Neo4j :class:`FactStore` — bi-temporal facts as a real graph.

Each fact is one relationship between two entity nodes::

    (:Entity {partition, key, name})
        -[:FACT {id, partition, user_id, subject, predicate, object,
                 confidence, valid_from, valid_until, recorded_at,
                 sources, embedding}]->
    (:Entity {partition, key, name})

Why a relationship rather than a reified ``(:Fact)`` node: a fact *is*
an edge between two entities, and modelled that way multi-hop questions
are plain Cypher (``(a)-[:FACT*1..2]-(b)``) for :meth:`Neo4jFactStore.
traverse`, for the graph tools, and for anyone looking at the database.
Nothing forces reification: Neo4j indexes relationship properties
(``id`` is unique, ``partition`` + ``recorded_at`` are range-indexed)
and relationships hold the embedding like nodes do.

One relationship type (``FACT``) with the predicate as a property, not
one type per predicate: predicates are free text from an extractor, and
a fixed type is what lets a constraint and an index cover every fact.

* ``partition`` is the user namespace (the encoded ``user_id``; the
  anonymous bucket has its own value). It is part of every entity's
  key and of every read and write, so one user's facts and entities
  are never visible to — or superseded by — another's.
* ``key`` is the entity name casefolded with whitespace collapsed (the
  same normalisation as :class:`~loomflow.memory.graph.FactGraph`), so
  ``"Acme"`` and ``"acme "`` are one node; the relationship keeps the
  exact ``subject`` / ``object`` text.

Semantics match :class:`~loomflow.memory.facts.InMemoryFactStore`:
valid-time supersession (:func:`~loomflow.memory.facts.
plan_supersession`), ``valid_at`` windows, most-recently-recorded
first. :meth:`recall_text` with an embedder is an exact cosine ranking
over the user's facts (a scan of that partition, not an index lookup);
without one it is the in-memory store's token-overlap ranking over the
same rows.

It is a fact store, not a full :class:`Memory` backend (episodes and
working blocks live elsewhere), so ``Agent(memory="...")`` strings
don't resolve to it. Attach it to a memory the way other fact stores
are attached::

    memory = InMemoryMemory()          # or SqliteMemory(...), ...
    memory.facts = await Neo4jFactStore.connect(
        "neo4j://localhost:7687", username="neo4j", password="...",
        embedder=embedder,
    )

Lazy ``neo4j`` import via :class:`~loomflow.graphdb.Neo4jGraph`;
install with ``pip install 'loomflow[neo4j]'``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import anyio

from ...core.protocols import Embedder
from ...core.types import Fact, _normalize_predicate
from ...embeddings._batching import embed_all
from ...graphdb._cypher import quote, validate_identifier
from ...graphdb.neo4j import Neo4jGraph
from .._user_key import encode_user_id
from ..graph import Edge, Path, _normalize_entity
from .base import (
    SingleValued,
    _tokenize,
    _triple_text,
    as_utc,
    fetch_unique,
    plan_supersession,
    resolve_single_valued,
    unique_facts,
)

__all__ = ["Neo4jFactStore"]

# Fact properties read back, embedding excluded (it is wide and no
# caller of the protocol needs it).
_FIELDS = (
    "id",
    "user_id",
    "subject",
    "predicate",
    "object",
    "confidence",
    "valid_from",
    "valid_until",
    "recorded_at",
    "sources",
)
# Variable-length patterns can't take their bound as a parameter, and a
# dense graph has exponentially many paths: keep the bound small.
MAX_HOPS = 6


def _projection(alias: str) -> str:
    return alias + " {" + ", ".join(f".{name}" for name in _FIELDS) + "}"


def _datetime(value: Any) -> datetime:
    """A stored ``ZONED DATETIME`` → UTC ``datetime``."""
    native = value.to_native() if hasattr(value, "to_native") else value
    return as_utc(native).astimezone(UTC)


def _to_fact(row: Mapping[str, Any]) -> Fact:
    return Fact(
        id=row["id"],
        user_id=row.get("user_id"),
        subject=row["subject"],
        predicate=row["predicate"],
        object=row["object"],
        confidence=float(row["confidence"]),
        valid_from=_datetime(row["valid_from"]),
        valid_until=(
            _datetime(row["valid_until"]) if row.get("valid_until") is not None else None
        ),
        recorded_at=_datetime(row["recorded_at"]),
        sources=list(row.get("sources") or ()),
    )


async def _rows(tx: Any, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
    result = await tx.run(cypher, dict(params))
    return [dict(record.items()) async for record in result]


class Neo4jFactStore:
    """Neo4j-backed bi-temporal fact store.

    Takes a :class:`~loomflow.graphdb.Neo4jGraph` (shared, left open by
    :meth:`aclose`); :meth:`connect` opens one of its own. With an
    ``embedder`` every fact's ``"subject predicate object"`` text is
    embedded and :meth:`recall_text` ranks by cosine similarity.

    ``entity_label`` / ``relationship_type`` move the facts out of the
    way of an application's own graph; both must be plain identifiers.
    """

    def __init__(
        self,
        graph: Neo4jGraph,
        *,
        embedder: Embedder | None = None,
        entity_label: str = "Entity",
        relationship_type: str = "FACT",
        single_valued_predicates: SingleValued = None,
    ) -> None:
        self._graph = graph
        self._owns_graph = False
        self._single_valued = resolve_single_valued(single_valued_predicates)
        self._embedder = embedder
        self._entity_label = validate_identifier(entity_label, "entity_label")
        self._rel_type = validate_identifier(relationship_type, "relationship_type")
        self._entity = quote(self._entity_label)
        self._rel = quote(self._rel_type)
        # Validate the longest derived schema name up front too.
        self._schema_name("partition_recorded")
        self._schema_done = False
        self._lock = anyio.Lock()

    def _schema_name(self, suffix: str) -> str:
        return validate_identifier(
            f"loomflow_{self._entity_label}_{self._rel_type}_{suffix}",
            "entity_label / relationship_type (their index names get too long)",
        )

    # ---- factory -----------------------------------------------------------

    @classmethod
    async def connect(
        cls,
        url: str,
        *,
        username: str | None = None,
        password: str | None = None,
        token: str | None = None,
        database: str | None = None,
        embedder: Embedder | None = None,
        entity_label: str = "Entity",
        relationship_type: str = "FACT",
    ) -> Neo4jFactStore:
        """Open a connection, check it, and create the schema."""
        graph = Neo4jGraph(
            url, username=username, password=password, token=token, database=database
        )
        store = cls(
            graph,
            embedder=embedder,
            entity_label=entity_label,
            relationship_type=relationship_type,
        )
        store._owns_graph = True
        try:
            await store.init_schema()
        except BaseException:
            await graph.aclose()
            raise
        return store

    async def aclose(self) -> None:
        if self._owns_graph:
            await self._graph.aclose()

    @property
    def embedder(self) -> Embedder | None:
        return self._embedder

    @property
    def graph(self) -> Neo4jGraph:
        return self._graph

    # ---- schema ------------------------------------------------------------

    def schema_cypher(self) -> list[str]:
        """The DDL for this store, for tests and migration scripts."""
        return [
            (
                f"CREATE CONSTRAINT {quote(self._schema_name('entity_key'))} IF NOT EXISTS "
                f"FOR (n:{self._entity}) REQUIRE (n.partition, n.key) IS UNIQUE"
            ),
            (
                f"CREATE CONSTRAINT {quote(self._schema_name('fact_id'))} IF NOT EXISTS "
                f"FOR ()-[r:{self._rel}]-() REQUIRE r.id IS UNIQUE"
            ),
            (
                f"CREATE INDEX {quote(self._schema_name('partition_recorded'))} IF NOT EXISTS "
                f"FOR ()-[r:{self._rel}]-() ON (r.partition, r.recorded_at)"
            ),
        ]

    async def init_schema(self) -> None:
        """Create the constraints and the index. Idempotent; also run
        by the first write."""
        async with self._lock:
            if self._schema_done:
                return
            await self._graph.server_info()
            for statement in self.schema_cypher():
                await self._graph._run(statement)
            await self._graph._run("CALL db.awaitIndexes(300)", read=True, timeout=305)
            self._schema_done = True

    # ---- mutation ----------------------------------------------------------

    async def append(self, fact: Fact) -> str:
        """Append a fact, invalidating any superseded predecessors
        (valid-time supersession inside the fact's own partition). An
        id that already exists is replaced."""
        embedding: list[float] | None = None
        if self._embedder is not None:
            embedding = await self._embedder.embed(_triple_text(fact))
        await self._append_all([(fact, embedding)])
        return fact.id

    async def append_many(self, facts: Iterable[Fact]) -> list[str]:
        """Batched append: one ``embed_batch`` call and one transaction
        for the whole batch. Facts are still applied in order inside
        it, so a later fact in the batch supersedes an earlier one."""
        materialised = list(facts)
        if not materialised:
            return []
        embeddings: list[list[float] | None] = [None] * len(materialised)
        if self._embedder is not None:
            embeddings = list(
                await embed_all(self._embedder, [_triple_text(f) for f in materialised])
            )
        await self._append_all(list(zip(materialised, embeddings, strict=True)))
        return [f.id for f in materialised]

    async def _append_all(self, items: list[tuple[Fact, list[float] | None]]) -> None:
        if not self._schema_done:
            await self.init_schema()

        async def work(tx: Any) -> None:
            for fact, embedding in items:
                await self._append_in_tx(tx, fact, embedding)

        await self._graph._write_transaction(work)

    async def reopen(self, fact_ids: Sequence[str]) -> None:
        """Make closed facts current again (see
        :func:`~loomflow.memory.facts.reopen_superseded_facts`)."""

        async def work(tx: Any) -> None:
            await _rows(
                tx,
                f"UNWIND $ids AS id MATCH ()-[f:{self._rel} {{id: id}}]->() "
                "SET f.valid_until = null",
                {"ids": list(fact_ids)},
            )

        await self._graph._write_transaction(work)

    async def _append_in_tx(self, tx: Any, fact: Fact, embedding: list[float] | None) -> None:
        partition = encode_user_id(fact.user_id)
        subject_key = _normalize_entity(fact.subject)
        object_key = _normalize_entity(fact.object)
        # Writing the subject node first takes its lock for the rest of
        # the transaction, so two concurrent appends about the same
        # subject can't both read "nothing to supersede".
        await _rows(
            tx,
            f"MERGE (s:{self._entity} {{partition: $partition, key: $subject_key}}) "
            "SET s.name = $subject "
            f"MERGE (o:{self._entity} {{partition: $partition, key: $object_key}}) "
            "ON CREATE SET o.name = $object",
            {
                "partition": partition,
                "subject_key": subject_key,
                "object_key": object_key,
                "subject": fact.subject,
                "object": fact.object,
            },
        )
        candidates = await _rows(
            tx,
            f"MATCH (:{self._entity} {{partition: $partition, key: $subject_key}})"
            f"-[f:{self._rel}]->() "
            "WHERE f.subject = $subject AND f.predicate = $predicate AND f.object <> $object "
            f"RETURN {_projection('f')} AS fact",
            {
                "partition": partition,
                "subject_key": subject_key,
                "subject": fact.subject,
                "predicate": fact.predicate,
                "object": fact.object,
            },
        )
        closes, until = plan_supersession(
            fact, [_to_fact(r["fact"]) for r in candidates], self._single_valued
        )
        if closes:
            await _rows(
                tx,
                f"UNWIND $closes AS c MATCH ()-[f:{self._rel} {{id: c.id}}]->() "
                "SET f.valid_until = c.until",
                {"closes": [{"id": i, "until": u} for i, u in closes.items()]},
            )
        properties: dict[str, Any] = {
            "id": fact.id,
            "partition": partition,
            "user_id": fact.user_id,
            "subject": fact.subject,
            "predicate": fact.predicate,
            "object": fact.object,
            "confidence": float(fact.confidence),
            "valid_from": fact.valid_from,
            "valid_until": until,
            "recorded_at": fact.recorded_at,
            "sources": [str(s) for s in fact.sources],
        }
        if embedding is not None:
            properties["embedding"] = [float(x) for x in embedding]
        await _rows(
            tx,
            f"OPTIONAL MATCH ()-[old:{self._rel} {{id: $id}}]->() DELETE old "
            "WITH count(*) AS replaced "
            f"MATCH (s:{self._entity} {{partition: $partition, key: $subject_key}}), "
            f"(o:{self._entity} {{partition: $partition, key: $object_key}}) "
            f"CREATE (s)-[f:{self._rel}]->(o) SET f = $properties",
            {
                "id": fact.id,
                "partition": partition,
                "subject_key": subject_key,
                "object_key": object_key,
                "properties": properties,
            },
        )

    # ---- queries -----------------------------------------------------------

    @staticmethod
    def _valid_clause(alias: str, valid_at: datetime | None) -> str:
        if valid_at is None:
            return ""
        return (
            f" AND {alias}.valid_from <= $valid_at "
            f"AND ({alias}.valid_until IS NULL OR $valid_at < {alias}.valid_until)"
        )

    async def _facts(self, cypher: str, params: Mapping[str, Any]) -> list[Fact]:
        result = await self._graph._run(cypher, params, read=True)
        return [_to_fact(row["fact"]) for row in result.rows]

    async def query(
        self,
        *,
        subject: str | None = None,
        predicate: str | None = None,
        object_: str | None = None,
        valid_at: datetime | None = None,
        limit: int = 10,
        user_id: str | None = None,
    ) -> list[Fact]:
        # Hard namespace partition by ``user_id``: always in the WHERE.
        clauses = ["f.partition = $partition"]
        params: dict[str, Any] = {"partition": encode_user_id(user_id), "limit": max(0, limit)}
        if subject is not None:
            clauses.append("f.subject = $subject")
            params["subject"] = subject
        if predicate is not None:
            clauses.append("f.predicate = $predicate")
            params["predicate"] = _normalize_predicate(predicate)
        if object_ is not None:
            clauses.append("f.object = $object")
            params["object"] = object_
        if valid_at is not None:
            params["valid_at"] = as_utc(valid_at)
        return await self._facts(
            f"MATCH ()-[f:{self._rel}]->() WHERE {' AND '.join(clauses)}"
            f"{self._valid_clause('f', valid_at)} "
            f"RETURN {_projection('f')} AS fact ORDER BY f.recorded_at DESC LIMIT $limit",
            params,
        )

    async def recall_text(
        self,
        query: str,
        *,
        limit: int = 5,
        valid_at: datetime | None = None,
        user_id: str | None = None,
    ) -> list[Fact]:
        """Rank the user's facts against ``query``: cosine similarity of
        the embeddings when an embedder is configured, token overlap
        (the in-memory store's rule) otherwise."""
        params: dict[str, Any] = {"partition": encode_user_id(user_id), "limit": max(0, limit)}
        if valid_at is not None:
            params["valid_at"] = as_utc(valid_at)
        match = f"MATCH ()-[f:{self._rel}]->() WHERE f.partition = $partition"
        valid = self._valid_clause("f", valid_at)

        if self._embedder is not None:
            vector = [float(x) for x in await self._embedder.embed(query)]
            if not any(vector):
                return []
            # Exact ranking over the partition, like the in-memory
            # store. The size test keeps facts embedded by a different
            # embedder from failing the similarity call.
            async def fetch(size: int) -> list[Fact]:
                return await self._facts(
                    f"{match} AND f.embedding IS NOT NULL AND size(f.embedding) = $dimension"
                    f"{valid} WITH f, vector.similarity.cosine(f.embedding, $q) AS score "
                    f"ORDER BY score DESC, f.id LIMIT $limit RETURN {_projection('f')} AS fact",
                    {**params, "limit": size, "q": vector, "dimension": len(vector)},
                )

            return await fetch_unique(fetch, limit)

        params.pop("limit")
        facts = await self._facts(
            f"{match}{valid} RETURN {_projection('f')} AS fact ORDER BY f.recorded_at DESC",
            params,
        )
        query_tokens = _tokenize(query)
        if not query_tokens:
            return unique_facts(facts, limit)
        scored: list[tuple[int, int, Fact]] = []
        for fact in facts:
            haystack = _triple_text(fact)
            haystack_tokens = _tokenize(haystack)
            overlap = sum(1 for t in query_tokens if t in haystack_tokens)
            if overlap > 0:
                scored.append((-overlap, len(haystack), fact))
        # Higher overlap first; shorter haystack second.
        scored.sort(key=lambda item: (item[0], item[1]))
        return unique_facts((fact for _, _, fact in scored), limit)

    async def all_facts(self) -> list[Fact]:
        """Every fact of every user, most recently recorded first."""
        return await self._facts(
            f"MATCH ()-[f:{self._rel}]->() "
            f"RETURN {_projection('f')} AS fact ORDER BY f.recorded_at DESC",
            {},
        )

    # ---- GDPR surface ------------------------------------------------------

    async def delete(
        self,
        *,
        user_id: str | None = None,
        before: datetime | None = None,
    ) -> int:
        """Delete every fact in the ``user_id`` partition (optionally
        only those recorded before ``before``), then the entity nodes
        that are left with no fact. Returns the number of facts
        removed."""
        params: dict[str, Any] = {"partition": encode_user_id(user_id)}
        clause = ""
        if before is not None:
            clause = " AND f.recorded_at < $before"
            params["before"] = as_utc(before)

        async def work(tx: Any) -> int:
            rows = await _rows(
                tx,
                f"MATCH ()-[f:{self._rel}]->() WHERE f.partition = $partition{clause} "
                "DELETE f RETURN count(*) AS n",
                params,
            )
            await _rows(
                tx,
                f"MATCH (e:{self._entity} {{partition: $partition}}) "
                "WHERE NOT (e)--() DELETE e",
                params,
            )
            return int(rows[0]["n"]) if rows else 0

        return await self._graph._write_transaction(work)

    async def count(self, *, user_id: str | None = None) -> int:
        """Number of facts in the ``user_id`` partition."""
        result = await self._graph._run(
            f"MATCH ()-[f:{self._rel}]->() WHERE f.partition = $partition "
            "RETURN count(f) AS n",
            {"partition": encode_user_id(user_id)},
            read=True,
        )
        return int(result.rows[0]["n"]) if result.rows else 0

    # ---- native graph traversal --------------------------------------------

    @staticmethod
    def _current_clause(alias: str, valid_at: datetime | None) -> tuple[str, dict[str, Any]]:
        """Edge validity as :class:`~loomflow.memory.graph.FactGraph`
        defines it: ``None`` means valid *now*, a concrete instant
        replays the graph as of then."""
        if valid_at is None:
            return (
                f"({alias}.valid_until IS NULL OR {alias}.valid_until > $now)",
                {"now": datetime.now(UTC)},
            )
        return (
            f"({alias}.valid_from <= $valid_at AND "
            f"({alias}.valid_until IS NULL OR $valid_at < {alias}.valid_until))",
            {"valid_at": as_utc(valid_at)},
        )

    async def neighbors(
        self,
        entity: str,
        *,
        user_id: str | None = None,
        direction: str = "both",
        valid_at: datetime | None = None,
        limit: int = 100,
    ) -> list[Edge]:
        """The facts touching ``entity`` — one Cypher hop, the
        counterpart of :meth:`FactGraph.neighbors
        <loomflow.memory.graph.FactGraph.neighbors>`.

        ``direction``: ``"out"`` (entity is the subject), ``"in"``
        (the object) or ``"both"``. ``valid_at=None`` keeps currently
        valid facts; a concrete instant replays that moment. Most
        recently recorded first.
        """
        if direction not in ("out", "in", "both"):
            raise ValueError(f"direction must be 'out', 'in', or 'both', got {direction!r}")
        pattern = {
            "out": f"(e)-[f:{self._rel}]->()",
            "in": f"(e)<-[f:{self._rel}]-()",
            "both": f"(e)-[f:{self._rel}]-()",
        }[direction]
        valid, params = self._current_clause("f", valid_at)
        result = await self._graph._run(
            f"MATCH (e:{self._entity} {{partition: $partition, key: $key}}) "
            f"MATCH {pattern} WHERE {valid} "
            f"WITH DISTINCT f RETURN {_projection('f')} AS fact, "
            "startNode(f).key AS subject, endNode(f).key AS object "
            "ORDER BY f.recorded_at DESC LIMIT $limit",
            {
                **params,
                "partition": encode_user_id(user_id),
                "key": _normalize_entity(entity),
                "limit": max(0, limit),
            },
            read=True,
        )
        return [_to_edge(row["fact"], row["subject"], row["object"]) for row in result.rows]

    async def traverse(
        self,
        seeds: str | list[str],
        *,
        user_id: str | None = None,
        hops: int = 2,
        valid_at: datetime | None = None,
        limit: int = 50,
    ) -> list[Path]:
        """Multi-hop traversal done in the database: every simple path
        of 1..``hops`` facts from each seed entity, in either
        direction — what :meth:`FactGraph.traverse
        <loomflow.memory.graph.FactGraph.traverse>` computes in
        process, without fetching the user's facts first.

        Returns up to ``limit`` :class:`~loomflow.memory.graph.Path`
        objects, shortest first, ties broken by the newest fact on the
        path. Facts not valid at ``valid_at`` (``None`` = now) are
        never walked. ``hops`` is capped at ``MAX_HOPS`` (6): the
        number of paths grows exponentially with it on a dense graph.
        """
        if isinstance(hops, bool) or not isinstance(hops, int):
            raise ValueError(f"hops must be an integer, got {hops!r}")
        if hops < 1:
            return []
        hops = min(hops, MAX_HOPS)
        keys = list(
            dict.fromkeys(
                key
                for key in (
                    _normalize_entity(s) for s in ([seeds] if isinstance(seeds, str) else seeds)
                )
                if key
            )
        )
        if not keys:
            return []
        valid, params = self._current_clause("r", valid_at)
        result = await self._graph._run(
            "UNWIND $seeds AS seed "
            f"MATCH p = (:{self._entity} {{partition: $partition, key: seed}})"
            f"-[:{self._rel}*1..{hops}]-(:{self._entity}) "
            f"WHERE all(r IN relationships(p) WHERE {valid}) "
            # A simple path: no entity is visited twice.
            "AND all(n IN nodes(p) WHERE single(m IN nodes(p) WHERE m = n)) "
            "WITH p, reduce(newest = relationships(p)[0].recorded_at, r IN relationships(p) | "
            "CASE WHEN r.recorded_at > newest THEN r.recorded_at ELSE newest END) AS newest "
            "ORDER BY length(p), newest DESC LIMIT $limit "
            "RETURN [n IN nodes(p) | n.key] AS nodes, "
            f"[r IN relationships(p) | {{fact: {_projection('r')}, "
            "subject: startNode(r).key, object: endNode(r).key}] AS edges",
            {
                **params,
                "seeds": keys,
                "partition": encode_user_id(user_id),
                "limit": max(0, limit),
            },
            read=True,
        )
        paths: list[Path] = []
        for row in result.rows:
            edges = tuple(
                _to_edge(e["fact"], e["subject"], e["object"]) for e in row["edges"]
            )
            # A hop is "forward" when it leaves the node we stand on as
            # the fact's subject.
            directions = tuple(
                edge.subject == node
                for edge, node in zip(edges, row["nodes"], strict=False)
            )
            paths.append(Path(edges=edges, directions=directions))
        return paths


def _to_edge(fact: Mapping[str, Any], subject: str, object_: str) -> Edge:
    converted = _to_fact(fact)
    return Edge(subject=subject, predicate=converted.predicate, object=object_, fact=converted)
