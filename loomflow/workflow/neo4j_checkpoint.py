"""Workflow checkpoints in Neo4j.

:class:`Neo4jCheckpointer` implements :class:`~loomflow.workflow.
checkpoint.WorkflowCheckpointer` (``load`` / ``save`` / ``delete`` of
one opaque blob per key) on a :class:`~loomflow.graphdb.Neo4jGraph`,
for deployments whose durable store is already Neo4j::

    graph = Neo4jGraph("neo4j://localhost:7687", username="neo4j", password="...")
    await wf.run(order, session_id="order-1", checkpointer=Neo4jCheckpointer(graph))

One node per checkpoint — ``(:WorkflowCheckpoint {key, state,
updated_at})`` with ``key`` unique and ``state`` a byte array. Each
``save`` is a single ``MERGE ... SET`` statement, so a crash leaves
either the previous checkpoint or the new one.
"""

from __future__ import annotations

import time

from ..graphdb._cypher import quote, validate_identifier
from ..graphdb.neo4j import Neo4jGraph

__all__ = ["Neo4jCheckpointer"]


class Neo4jCheckpointer:
    """Checkpoints as nodes in a Neo4j database — durable across
    restarts and shared by every process that can reach it.

    ``graph`` is left open by :meth:`aclose` unless the checkpointer
    opened it (:meth:`connect`). ``label`` must be a plain identifier.
    """

    def __init__(self, graph: Neo4jGraph, *, label: str = "WorkflowCheckpoint") -> None:
        self._graph = graph
        self._owns_graph = False
        self._label = quote(validate_identifier(label, "label"))
        self._constraint = quote(validate_identifier(f"loomflow_{label}_key_unique", "label"))
        self._schema_done = False

    @classmethod
    def connect(
        cls,
        url: str,
        *,
        username: str | None = None,
        password: str | None = None,
        token: str | None = None,
        database: str | None = None,
        label: str = "WorkflowCheckpoint",
    ) -> Neo4jCheckpointer:
        """A checkpointer with its own connection (opened on first use,
        closed by :meth:`aclose`)."""
        store = cls(
            Neo4jGraph(url, username=username, password=password, token=token, database=database),
            label=label,
        )
        store._owns_graph = True
        return store

    async def init_schema(self) -> None:
        """Create the uniqueness constraint on ``key``. Idempotent;
        also run by the first :meth:`save`."""
        await self._graph._run(
            f"CREATE CONSTRAINT {self._constraint} IF NOT EXISTS "
            f"FOR (n:{self._label}) REQUIRE n.key IS UNIQUE"
        )
        self._schema_done = True

    async def load(self, key: str) -> bytes | None:
        result = await self._graph._run(
            f"MATCH (n:{self._label} {{key: $key}}) RETURN n.state AS state",
            {"key": key},
            read=True,
        )
        if not result.rows or result.rows[0]["state"] is None:
            return None
        return bytes(result.rows[0]["state"])

    async def save(self, key: str, state: bytes) -> None:
        if not self._schema_done:
            await self.init_schema()
        await self._graph._run(
            f"MERGE (n:{self._label} {{key: $key}}) "
            "SET n.state = $state, n.updated_at = $updated_at",
            {"key": key, "state": bytes(state), "updated_at": time.time()},
        )

    async def delete(self, key: str) -> None:
        await self._graph._run(f"MATCH (n:{self._label} {{key: $key}}) DELETE n", {"key": key})

    async def keys(self) -> list[str]:
        """The keys with a saved checkpoint (unfinished runs)."""
        result = await self._graph._run(
            f"MATCH (n:{self._label}) RETURN n.key AS key ORDER BY key", read=True
        )
        return [row["key"] for row in result.rows]

    async def aclose(self) -> None:
        if self._owns_graph:
            await self._graph.aclose()
