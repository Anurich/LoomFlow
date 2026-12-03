"""35_neo4j_graphrag.py — one Neo4j database as vector store, knowledge graph and tools.

Four things on a single :class:`~loomflow.graphdb.Neo4jGraph` connection:

**Vector search next to the graph** — ``Neo4jVectorStore`` keeps chunks
as nodes in a native vector index, with the same contract as every
other store (cosine scores in ``[-1, 1]``, Mongo-style filters, MMR,
hybrid search over a full-text index).

**A knowledge graph without APOC** — ``graph.add_triples`` merges
``(subject)-[predicate]->(object)`` triples and links them to the chunk
they came from.

**GraphRAG** — ``retrieval_query=`` runs a Cypher fragment for each
vector hit, so a search returns the chunk *plus* the entities one hop
away::

    alice joined acme in 2021 | entities: acme, alice

**An agent that queries the graph** — ``await graph.tools()`` gives the
model a schema tool and a READ-ONLY Cypher tool. A statement that
writes, changes the schema or uses ``LOAD CSV`` is refused (checked
with ``EXPLAIN``, then run in READ access mode) and the model gets the
reason back as a tool error. ``graph.write_tool()`` exists too; it is
marked destructive, so an agent with
``permissions=StandardPermissions()`` asks for approval before each
call (an agent without ``permissions=`` allows it).

Needs a running Neo4j 5.26 (or 2025 / 2026) and a model key::

    docker run -p 7687:7687 -e NEO4J_AUTH=neo4j/<password> neo4j:latest
    pip install 'loomflow[neo4j,openai]'
    export NEO4J_URL=bolt://localhost:7687 NEO4J_USERNAME=neo4j NEO4J_PASSWORD=<password>
    export OPENAI_API_KEY=sk-...
    python examples/35_neo4j_graphrag.py

It writes under its own labels (``DemoChunk`` / ``DemoEntity``) and
index names, and removes them again at the end.
"""

from __future__ import annotations

import os

import anyio

from loomflow import Agent
from loomflow.embeddings import OpenAIEmbedder
from loomflow.graphdb import CypherNotReadOnly, Neo4jGraph, Triple
from loomflow.loader.base import Chunk
from loomflow.vectorstore import Neo4jVectorStore

CHUNKS = {
    "c1": ("Alice joined Acme in 2021 as a staff engineer.", {"year": 2021, "kind": "hr"}),
    "c2": ("Acme opened its Tokyo office in 2023.", {"year": 2023, "kind": "news"}),
    "c3": ("Bob leads the Globex research lab in Berlin.", {"year": 2022, "kind": "hr"}),
    "c4": ("Quarterly weather summary: mild, some rain.", {"year": 2023, "kind": "misc"}),
}

# In a real pipeline an LLM extracts these from each chunk.
TRIPLES = {
    "c1": [Triple("alice", "WORKS_AT", "acme", "Person", "Company", {"since": 2021})],
    "c2": [Triple("acme", "OPERATES_IN", "tokyo", "Company", "City")],
    "c3": [
        Triple("bob", "WORKS_AT", "globex", "Person", "Company"),
        Triple("globex", "OPERATES_IN", "berlin", "Company", "City"),
    ],
}

# Runs once per vector hit, with ``node`` (the chunk) and ``score`` in scope.
RETRIEVAL_QUERY = """
OPTIONAL MATCH (node)-[:MENTIONS]->(e:DemoEntity)
WITH node, score, rank, e ORDER BY e.id
WITH node, score, rank, collect(e.id) AS entities ORDER BY rank
RETURN node.text + ' | entities: ' + reduce(s = '', x IN entities | s + x + ' ') AS text,
       score, {entities: entities} AS metadata, node.id AS id
"""


async def main() -> None:
    graph = Neo4jGraph(
        os.environ.get("NEO4J_URL", "bolt://localhost:7687"),
        username=os.environ.get("NEO4J_USERNAME", "neo4j"),
        password=os.environ.get("NEO4J_PASSWORD"),
    )
    info = await graph.verify()
    print(f"connected to Neo4j {'.'.join(map(str, info.version))} ({info.edition})")

    embedder = OpenAIEmbedder("text-embedding-3-small")
    names = {
        "index_name": "demo_chunks",
        "node_label": "DemoChunk",
        "keyword_index_name": "demo_chunks_text",
        # Keys named here are filtered inside the vector index (2026.01+).
        "filterable": ["year", "kind"],
    }
    store = Neo4jVectorStore(embedder, graph=graph, **names)
    try:
        # ---- 1) index chunks ------------------------------------------------
        await store.add(
            [Chunk(content=text, metadata=meta) for text, meta in CHUNKS.values()],
            ids=list(CHUNKS),
        )

        print("\n1) vector search, filtered, hybrid")
        for hit in await store.search("who works where?", k=2):
            print(f"   {hit.score:+.3f}  {hit.chunk.content}")
        for hit in await store.search("offices", k=2, filter={"year": {"$gte": 2023}}):
            print(f"   year>=2023: {hit.chunk.content}")
        for hit in await store.search_hybrid("Tokyo", k=1, alpha=0.3):
            print(f"   hybrid: {hit.chunk.content}")

        # ---- 2) knowledge graph, linked to its source chunks -----------------
        for chunk_id, triples in TRIPLES.items():
            await graph.add_triples(
                triples, base_label="DemoEntity", source=chunk_id, source_label="DemoChunk"
            )
        print("\n2) schema, read without APOC")
        print("   " + (await graph.schema_text(refresh=True)).replace("\n", "\n   "))

        # ---- 3) GraphRAG: vector hit + one hop --------------------------------
        print("\n3) retrieval_query")
        graphrag = Neo4jVectorStore(
            embedder, graph=graph, retrieval_query=RETRIEVAL_QUERY, **names
        )
        for hit in await graphrag.search("where does Alice's employer operate?", k=2):
            print(f"   {hit.chunk.content}")

        # ---- 4) an agent with read-only graph tools ---------------------------
        print("\n4) agent")
        try:
            await graph.query("MATCH (n:DemoEntity) DETACH DELETE n", read_only=True)
        except CypherNotReadOnly as exc:
            print(f"   the read-only path refuses writes: {exc.reason}")
        agent = Agent(
            "Answer questions from the Neo4j graph. Write Cypher against the schema "
            "in the query tool's description; if a query fails, fix it and retry.",
            model=os.environ.get("LOOM_MODEL", "gpt-4o-mini"),
            tools=await graph.tools(),
        )
        result = await agent.run("In which city does the company Alice works at operate?")
        print(f"   {result.output}")
    finally:
        await graph.query("MATCH (n) WHERE n:DemoChunk OR n:DemoEntity DETACH DELETE n")
        await graph.query("DROP INDEX demo_chunks IF EXISTS")
        await graph.query("DROP INDEX demo_chunks_text IF EXISTS")
        await graph.query("DROP CONSTRAINT demo_chunks_id_unique IF EXISTS")
        await graph.query("DROP CONSTRAINT loomflow_DemoEntity_id_unique IF EXISTS")
        await graph.query("DROP CONSTRAINT loomflow_DemoChunk_id_unique IF EXISTS")
        await graph.aclose()


if __name__ == "__main__":
    anyio.run(main)
