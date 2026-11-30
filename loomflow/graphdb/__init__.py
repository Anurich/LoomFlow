"""Graph databases: run Cypher, read the schema, give an agent a graph.

* :class:`Neo4jGraph` — one Neo4j database over the async driver:
  ``query`` (with a read-only mode that refuses writes), ``schema`` /
  ``schema_text`` without APOC, ``add_triples``, and agent tools
  (``tools`` / ``cypher_tool`` / ``schema_tool`` / ``write_tool``).

The same connection backs the other Neo4j pieces::

    from loomflow.graphdb import Neo4jGraph
    from loomflow.vectorstore import Neo4jVectorStore
    from loomflow.memory import Neo4jFactStore

    graph = Neo4jGraph("neo4j://localhost:7687", username="neo4j", password="...")
    store = Neo4jVectorStore(embedder, graph=graph)
    facts = Neo4jFactStore(graph, embedder=embedder)

Optional dependency::

    pip install 'loomflow[neo4j]'
"""

from ._cypher import (
    CypherError,
    CypherNotReadOnly,
    CypherTimeout,
    GraphError,
    GraphUnavailable,
    ServerInfo,
)
from .neo4j import (
    ConstraintInfo,
    GraphSchema,
    GraphTransaction,
    IndexInfo,
    Neo4jGraph,
    PropertyInfo,
    Triple,
)
from .sync import SyncGraphTransaction, SyncNeo4jGraph

__all__ = [
    "ConstraintInfo",
    "CypherError",
    "CypherNotReadOnly",
    "CypherTimeout",
    "GraphError",
    "GraphSchema",
    "GraphTransaction",
    "GraphUnavailable",
    "IndexInfo",
    "Neo4jGraph",
    "PropertyInfo",
    "ServerInfo",
    "SyncGraphTransaction",
    "SyncNeo4jGraph",
    "Triple",
]
