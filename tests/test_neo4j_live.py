"""Neo4j backends against a real server.

Skipped unless ``JEEVES_TEST_NEO4J_URL`` is set (plus, when the server
needs them, ``JEEVES_TEST_NEO4J_USER`` / ``JEEVES_TEST_NEO4J_PASSWORD``
and ``JEEVES_TEST_NEO4J_DATABASE``). Needs the ``neo4j`` driver.

Every label, relationship type, index and constraint a test creates
carries that test's random tag, and the ``graph`` fixture removes
everything carrying it afterwards — and fails the test if something is
left behind.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import anyio
import pytest

from loomflow import Agent, InMemoryMemory, Mode, ScriptedModel, ScriptedTurn, StandardPermissions
from loomflow.core.errors import ConfigError
from loomflow.core.types import Fact, ToolCall
from loomflow.graphdb import (
    CypherError,
    CypherNotReadOnly,
    CypherTimeout,
    GraphError,
    GraphUnavailable,
    Neo4jGraph,
    ServerInfo,
    SyncNeo4jGraph,
    Triple,
)
from loomflow.loader.base import Chunk
from loomflow.memory import InMemoryFactStore, Neo4jFactStore, recall_graph
from loomflow.memory.embedder import HashEmbedder
from loomflow.memory.graph import FactGraph
from loomflow.vectorstore import InMemoryVectorStore, Neo4jVectorStore, VectorStore
from loomflow.vectorstore._filter import FilterError
from loomflow.workflow import Neo4jCheckpointer, Workflow, WorkflowCheckpointer

pytestmark = pytest.mark.anyio

URL = os.environ.get("JEEVES_TEST_NEO4J_URL")
if not URL:
    pytest.skip("JEEVES_TEST_NEO4J_URL not set", allow_module_level=True)
pytest.importorskip("neo4j")

DIM = 24
EMB = HashEmbedder(dimensions=DIM)


def _connect(**kwargs: Any) -> Neo4jGraph:
    return Neo4jGraph(
        URL,
        username=os.environ.get("JEEVES_TEST_NEO4J_USER"),
        password=os.environ.get("JEEVES_TEST_NEO4J_PASSWORD"),
        database=os.environ.get("JEEVES_TEST_NEO4J_DATABASE"),
        **kwargs,
    )


@pytest.fixture
def tag() -> str:
    return "T" + uuid.uuid4().hex[:10]


async def _tagged_schema(graph: Neo4jGraph, tag: str) -> list[str]:
    rows = await graph.query(
        "SHOW INDEXES YIELD name WHERE name CONTAINS $tag RETURN name", {"tag": tag}
    )
    rows += await graph.query(
        "SHOW CONSTRAINTS YIELD name WHERE name CONTAINS $tag RETURN name", {"tag": tag}
    )
    return sorted({r["name"] for r in rows})


@pytest.fixture
async def graph(tag: str) -> AsyncIterator[Neo4jGraph]:
    g = _connect()
    try:
        yield g
    finally:
        await g.query(
            "MATCH (n) WHERE any(l IN labels(n) WHERE l STARTS WITH $tag) DETACH DELETE n",
            {"tag": tag},
        )
        for row in await g.query(
            "SHOW CONSTRAINTS YIELD name WHERE name CONTAINS $tag RETURN name", {"tag": tag}
        ):
            await g.query(f"DROP CONSTRAINT `{row['name']}` IF EXISTS")
        for row in await g.query(
            "SHOW INDEXES YIELD name WHERE name CONTAINS $tag RETURN name", {"tag": tag}
        ):
            await g.query(f"DROP INDEX `{row['name']}` IF EXISTS")
        leftovers = await _tagged_schema(g, tag)
        nodes = await g.query(
            "MATCH (n) WHERE any(l IN labels(n) WHERE l STARTS WITH $tag) RETURN count(n) AS n",
            {"tag": tag},
        )
        await g.aclose()
        assert leftovers == [] and nodes[0]["n"] == 0


def _store(graph: Neo4jGraph, tag: str, **kwargs: Any) -> Neo4jVectorStore:
    return Neo4jVectorStore(
        EMB,
        graph=graph,
        index_name=f"{tag}_vec",
        node_label=f"{tag}Chunk",
        **kwargs,
    )


async def _has_search(graph: Neo4jGraph) -> bool:
    """Does the REAL server have the SEARCH clause (2026.01+)? Asked
    before any test pretends the server is older."""
    return (await graph.server_info()).search_clause


def _spy(graph: Neo4jGraph) -> list[str]:
    """Record every statement the graph runs."""
    seen: list[str] = []
    original = graph._run

    async def run(cypher: str, *args: Any, **kwargs: Any) -> Any:
        seen.append(cypher)
        return await original(cypher, *args, **kwargs)

    graph._run = run  # type: ignore[method-assign]
    return seen


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


async def test_verify_reports_the_server(graph: Neo4jGraph) -> None:
    info = await graph.verify()
    assert isinstance(info, ServerInfo) and info.version >= (5, 18, 0)
    assert await graph.server_info() is info  # asked once


async def test_an_existing_driver_is_used_and_left_open() -> None:
    import neo4j

    auth = None
    if os.environ.get("JEEVES_TEST_NEO4J_USER"):
        auth = (
            os.environ["JEEVES_TEST_NEO4J_USER"],
            os.environ.get("JEEVES_TEST_NEO4J_PASSWORD", ""),
        )
    driver = neo4j.AsyncGraphDatabase.driver(URL, auth=auth)
    try:
        async with Neo4jGraph(driver=driver) as g:
            assert await g.query("RETURN 1 AS x") == [{"x": 1}]
        # aclose() did not close a driver it was handed.
        await driver.verify_connectivity()
    finally:
        await driver.close()


async def test_wrong_password_fails_on_first_use() -> None:
    g = Neo4jGraph(URL, username="neo4j", password="definitely-not-the-password")
    try:
        with pytest.raises(Exception) as err:  # noqa: PT011 — the driver's own auth error
            await g.verify()
        assert "auth" in type(err.value).__name__.lower() or "Unauthorized" in str(err.value)
    finally:
        await g.aclose()


# ---------------------------------------------------------------------------
# query(): conversion, limits, timeouts
# ---------------------------------------------------------------------------


async def test_query_converts_graph_and_temporal_values(graph: Neo4jGraph, tag: str) -> None:
    await graph.query(
        f"CREATE (a:{tag}P {{name: 'a', born: date('2000-01-02'), blob: $blob}})"
        f"-[:{tag}KNOWS {{since: 2020}}]->(b:{tag}P {{name: 'b'}})",
        {"blob": b"\x00\xff"},
    )
    rows = await graph.query(
        f"MATCH p = (a:{tag}P)-[r]->(b) RETURN p, a, r, a.born AS born, "
        "datetime('2024-01-02T03:04:05Z') AS at, duration('P1D') AS d, "
        "point({x: 1.0, y: 2.0}) AS pt, range(1, 200) AS big, {k: [1, 'a']} AS m",
        read_only=True,
    )
    assert len(rows) == 1
    row = rows[0]
    json.dumps(row)  # everything is JSON-friendly
    assert row["a"]["labels"] == [f"{tag}P"]
    assert row["a"]["properties"]["name"] == "a"
    assert row["a"]["properties"]["born"] == "2000-01-02"
    assert row["a"]["properties"]["blob"] == {"base64": "AP8="}
    assert row["r"]["type"] == f"{tag}KNOWS" and row["r"]["properties"] == {"since": 2020}
    assert row["r"]["start"] == row["a"]["element_id"]
    assert [n["properties"]["name"] for n in row["p"]["nodes"]] == ["a", "b"]
    assert len(row["p"]["relationships"]) == 1
    assert row["born"] == "2000-01-02" and row["at"].startswith("2024-01-02T03:04:05")
    assert row["d"] == "P1D"
    assert row["pt"]["x"] == 1.0 and row["pt"]["y"] == 2.0
    # Long lists (embeddings) are cut short, with a marker.
    assert row["big"][:3] == [1, 2, 3] and len(row["big"]) == 65
    assert row["big"][-1] == "... (+136 more)"
    assert row["m"] == {"k": [1, "a"]}

    whole = _connect(max_list_items=None)
    try:
        assert len((await whole.query("RETURN range(1, 200) AS big"))[0]["big"]) == 200
    finally:
        await whole.aclose()


async def test_row_limits(graph: Neo4jGraph) -> None:
    rows = await graph.query("UNWIND range(1, 5000) AS x RETURN x")
    assert len(rows) == 1000  # the graph's max_rows
    assert len(await graph.query("UNWIND range(1, 5000) AS x RETURN x", limit=7)) == 7
    result = await graph._query(
        "UNWIND range(1, 50) AS x RETURN x", None, read_only=True, timeout=None, limit=10
    )
    assert len(result.rows) == 10 and result.truncated is True
    exact = await graph._query(
        "UNWIND range(1, 10) AS x RETURN x", None, read_only=True, timeout=None, limit=10
    )
    assert len(exact.rows) == 10 and exact.truncated is False
    with pytest.raises(ValueError, match="limit"):
        await graph.query("RETURN 1", limit=0)


async def test_timeout_terminates_the_query(graph: Neo4jGraph) -> None:
    slow = "UNWIND range(1, 100000000) AS x WITH x WHERE x % 7 = 3 RETURN count(x) AS c"
    for read_only in (True, False):
        with pytest.raises(CypherTimeout):
            await graph.query(slow, read_only=read_only, timeout=0.3)
    # The connection is still usable afterwards.
    assert await graph.query("RETURN 1 AS x", read_only=True) == [{"x": 1}]


async def test_server_errors_are_cypher_errors(graph: Neo4jGraph) -> None:
    with pytest.raises(CypherError) as err:
        await graph.query("MATCH (n RETURN n")
    assert err.value.code == "Neo.ClientError.Statement.SyntaxError"
    with pytest.raises(CypherError, match="empty"):
        await graph.query("   ")
    # Two statements in one call are not a thing.
    with pytest.raises(CypherError):
        await graph.query("RETURN 1 AS x; MATCH (n) DETACH DELETE n")


# ---------------------------------------------------------------------------
# The read-only guard
# ---------------------------------------------------------------------------

_WRITES: list[tuple[str, str]] = [
    ("CREATE (n:{tag}W {{a: 1}})", "writes"),
    ("CREATE (n:{tag}W {{a: 1}}) RETURN n", "writes"),
    ("MERGE (n:{tag}W {{a: 1}})", "writes"),
    ("MATCH (n:{tag}W) DELETE n", "writes"),
    ("MATCH (n:{tag}W) DETACH DELETE n", "writes"),
    ("MATCH (n:{tag}W) SET n.a = 2", "writes"),
    ("MATCH (n:{tag}W) SET n:{tag}Other", "writes"),
    ("MATCH (n:{tag}W) REMOVE n.a", "writes"),
    ("FOREACH (x IN [1] | CREATE (:{tag}W))", "writes"),
    ("MATCH (n:{tag}W) RETURN n UNION MATCH (n:{tag}W) DETACH DELETE n RETURN n", "writes"),
    ("CALL () {{ CREATE (:{tag}W) }} RETURN 1 AS x", "writes"),
    ("CREATE INDEX {tag}_i IF NOT EXISTS FOR (n:{tag}W) ON (n.a)", "schema"),
    ("DROP INDEX {tag}_i IF EXISTS", "schema"),
    ("CREATE CONSTRAINT {tag}_c IF NOT EXISTS FOR (n:{tag}W) REQUIRE n.a IS UNIQUE", "schema"),
    ("DROP CONSTRAINT {tag}_c IF EXISTS", "schema"),
    ("MATCH (n:{tag}W) CALL (n) {{ SET n.a = 2 }} IN TRANSACTIONS OF 10 ROWS", "writes"),
    ("MATCH (n:{tag}W) CALL (n) {{ RETURN n.a AS a }} IN TRANSACTIONS RETURN a", "TRANSACTIONS"),
    ("CALL db.createLabel('{tag}W')", "writes"),
    ("CALL db.create.setNodeVectorProperty(null, 'a', [1.0])", "writes"),
    ("LOAD CSV FROM 'file:///nope.csv' AS row RETURN row", "LOAD CSV"),
    ("LOAD CSV FROM 'file:///nope.csv' AS row CREATE (:{tag}W {{a: row[0]}})", "writes"),
    ("TERMINATE TRANSACTIONS 'neo4j-transaction-0'", "TERMINATE"),
    ("SHOW TRANSACTIONS", "SHOW TRANSACTIONS"),
    ("SHOW SETTINGS", "SHOW SETTINGS"),
    ("CALL dbms.listConfig() YIELD name RETURN name LIMIT 1", "schema or administration"),
    ("CALL db.stats.retrieve('GRAPH COUNTS')", "allow-list"),
    ("CALL db.stats.collect('QUERIES')", "allow-list"),
    ("CALL db.clearQueryCaches()", "schema or administration"),
    ("EXPLAIN CREATE (n:{tag}W)", "writes"),
]


async def test_read_only_refuses_everything_that_is_not_a_read(
    graph: Neo4jGraph, tag: str
) -> None:
    await graph.query(f"CREATE (:{tag}W {{a: 1}})")
    wrong: list[str] = []
    for template, reason in _WRITES:
        cypher = template.format(tag=tag)
        try:
            await graph.query(cypher, read_only=True)
        except CypherNotReadOnly as exc:
            if reason not in str(exc):
                wrong.append(f"{cypher!r}: refused for {exc.reason!r}, expected {reason!r}")
        except Exception as exc:  # noqa: BLE001 — collected, reported below
            wrong.append(f"{cypher!r}: {type(exc).__name__}: {exc}")
        else:
            wrong.append(f"{cypher!r}: was allowed")
    assert wrong == []
    # Nothing above changed anything.
    assert await graph.query(
        f"MATCH (n:{tag}W) RETURN count(n) AS n, collect(n.a) AS a"
    ) == [{"n": 1, "a": [1]}]
    assert await _tagged_schema(graph, tag) == []


async def test_read_only_allows_reads(graph: Neo4jGraph, tag: str) -> None:
    await graph.query(f"CREATE (:{tag}W {{a: 1}})-[:{tag}R]->(:{tag}W {{a: 2}})")
    reads = [
        f"MATCH (n:{tag}W) RETURN n.a AS a ORDER BY a",
        f"CYPHER 5 MATCH (n:{tag}W) RETURN count(n) AS n",
        f"MATCH (a:{tag}W)-[r]->(b) WITH a, b CALL (a) {{ RETURN a.a + 1 AS c }} RETURN c",
        f"MATCH p = (:{tag}W)-[*1..2]-() RETURN length(p) AS l",
        "RETURN 1 AS x UNION RETURN 2 AS x",
        "CALL db.labels() YIELD label RETURN count(label) AS n",
        "CALL db.schema.visualization()",
        "SHOW INDEXES YIELD name RETURN count(name) AS n",
        "SHOW PROCEDURES YIELD name RETURN count(name) AS n",
        f"EXPLAIN MATCH (n:{tag}W) RETURN n",
    ]
    for cypher in reads:
        await graph.query(cypher, read_only=True)
    assert await graph.query(f"MATCH (n:{tag}W) RETURN n.a AS a ORDER BY a", read_only=True) == [
        {"a": 1},
        {"a": 2},
    ]


async def test_a_procedure_can_be_allowed_by_name(tag: str) -> None:
    g = _connect(allowed_procedures=["db.stats.retrieve"])
    try:
        await g.query("CALL db.stats.retrieve('GRAPH COUNTS')", read_only=True)
        with pytest.raises(CypherNotReadOnly):
            await g.query("CALL db.stats.collect('QUERIES')", read_only=True)
    finally:
        await g.aclose()


async def test_read_only_execution_is_in_read_access_mode(graph: Neo4jGraph, tag: str) -> None:
    """Even with the EXPLAIN check out of the way, the server refuses a
    write on the read path — the guard does not rest on one check."""

    async def no_check(*args: Any, **kwargs: Any) -> None:
        return None

    graph._check_read_only = no_check  # type: ignore[method-assign]
    for cypher in (
        f"CREATE (:{tag}W)",
        f"CREATE INDEX {tag}_i IF NOT EXISTS FOR (n:{tag}W) ON (n.a)",
        f"CALL db.createLabel('{tag}W')",
    ):
        with pytest.raises(CypherError) as err:
            await graph.query(cypher, read_only=True)
        assert err.value.code == "Neo.ClientError.Statement.AccessMode"
    assert await graph.query(f"MATCH (n:{tag}W) RETURN count(n) AS n") == [{"n": 0}]
    assert await _tagged_schema(graph, tag) == []


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


async def test_schema_introspection(graph: Neo4jGraph, tag: str) -> None:
    await graph.query(
        f"CREATE (a:{tag}Person {{name: 'Ada', age: 36}}), (b:{tag}Person {{name: 'Bo'}}), "
        f"(c:{tag}Company:{tag}Org {{name: 'Acme', tags: ['x']}}), (:{tag}Lonely), "
        f"(a)-[:{tag}WORKS_AT {{since: 2020}}]->(c), (b)-[:{tag}WORKS_AT]->(c), "
        f"(a)-[:{tag}KNOWS]->(b)"
    )
    await graph.query(f"CREATE INDEX {tag}_name IF NOT EXISTS FOR (n:{tag}Person) ON (n.name)")
    await graph.query(
        f"CREATE CONSTRAINT {tag}_co IF NOT EXISTS FOR (n:{tag}Company) REQUIRE n.name IS UNIQUE"
    )
    schema = await graph.schema()
    person = {p.name: p for p in schema.nodes[f"{tag}Person"]}
    assert person["name"].types == ("STRING",) and person["name"].mandatory is True
    assert person["age"].types == ("INTEGER",) and person["age"].mandatory is False
    company = {p.name: p.types for p in schema.nodes[f"{tag}Company"]}
    assert company == {"name": ("STRING",), "tags": ("LIST<STRING>",)}
    assert f"{tag}Org" in schema.nodes and schema.nodes[f"{tag}Lonely"] == ()
    works = schema.relationships[f"{tag}WORKS_AT"]
    assert [(p.name, p.types, p.mandatory) for p in works] == [("since", ("INTEGER",), False)]
    assert schema.relationships[f"{tag}KNOWS"] == ()
    mine = {p for p in schema.patterns if p[1].startswith(tag)}
    assert mine == {
        (f"{tag}Person", f"{tag}WORKS_AT", f"{tag}Company"),
        (f"{tag}Person", f"{tag}WORKS_AT", f"{tag}Org"),
        (f"{tag}Person", f"{tag}KNOWS", f"{tag}Person"),
    }
    indexes = {i.name: i for i in schema.indexes}
    assert indexes[f"{tag}_name"].type == "RANGE"
    assert indexes[f"{tag}_name"].labels_or_types == (f"{tag}Person",)
    assert indexes[f"{tag}_name"].properties == ("name",)
    assert all(i.type != "LOOKUP" for i in schema.indexes)
    constraints = {c.name: c for c in schema.constraints}
    assert "UNIQUE" in constraints[f"{tag}_co"].type
    assert constraints[f"{tag}_co"].properties == ("name",)

    text = await graph.schema_text()
    assert f"(:{tag}Person {{age: INTEGER, name: STRING}})" in text
    assert f"(:{tag}Person)-[:{tag}WORKS_AT]->(:{tag}Company)" in text
    assert f"[:{tag}WORKS_AT {{since: INTEGER}}]" in text
    json.dumps(schema.to_dict())

    # Cached until asked to refresh.
    await graph.query(f"CREATE (:{tag}New {{x: 1.5}})")
    assert f"{tag}New" not in (await graph.schema()).nodes
    assert (await graph.schema(refresh=True)).nodes[f"{tag}New"][0].types == ("FLOAT",)


# ---------------------------------------------------------------------------
# add_triples
# ---------------------------------------------------------------------------


async def _graph_counts(graph: Neo4jGraph, tag: str) -> tuple[int, int]:
    row = (
        await graph.query(
            "MATCH (n) WHERE any(l IN labels(n) WHERE l STARTS WITH $tag) "
            "OPTIONAL MATCH (n)-[r]->() RETURN count(DISTINCT n) AS n, count(r) AS r",
            {"tag": tag},
        )
    )[0]
    return row["n"], row["r"]


@pytest.mark.parametrize("version", [None, (5, 20, 0)], ids=["dynamic-labels", "grouped"])
async def test_add_triples_is_idempotent(
    graph: Neo4jGraph, tag: str, version: tuple[int, int, int] | None
) -> None:
    if version is not None:
        # The pre-5.26 path (no ``SET n:$(label)``): rows grouped per
        # label / type. Its plain Cypher runs on any server.
        await graph.server_info()
        graph._info = ServerInfo(version=version)
    triples: list[Any] = [
        ("alice", f"{tag}WORKS_AT", "acme"),
        Triple("acme", f"{tag}OPERATES_IN", "tokyo", f"{tag}Company", f"{tag}City", {"since": 1}),
        Triple("alice", f"{tag}WORKS_AT", "acme", subject_label=f"{tag}Person"),
        ("we`ird } id'\"", f"{tag}WORKS_AT", "acme"),
    ]
    first = await graph.add_triples(triples, base_label=f"{tag}Entity")
    assert first["nodes_created"] == 4 and first["relationships_created"] == 3
    assert await _graph_counts(graph, tag) == (4, 3)
    again = await graph.add_triples(triples, base_label=f"{tag}Entity")
    # Nothing new (re-setting an unchanged property still counts as a set).
    assert set(again) <= {"properties_set"}
    assert await _graph_counts(graph, tag) == (4, 3)
    rows = await graph.query(
        f"MATCH (a:{tag}Entity)-[r]->(b:{tag}Entity) "
        "RETURN a.id AS a, labels(a) AS la, type(r) AS t, r.since AS since, b.id AS b, "
        "labels(b) AS lb ORDER BY a, t"
    )
    assert [(r["a"], r["t"], r["b"], r["since"]) for r in rows] == [
        ("acme", f"{tag}OPERATES_IN", "tokyo", 1),
        ("alice", f"{tag}WORKS_AT", "acme", None),
        ("we`ird } id'\"", f"{tag}WORKS_AT", "acme", None),
    ]
    assert sorted(rows[0]["la"]) == [f"{tag}Company", f"{tag}Entity"]
    assert sorted(rows[0]["lb"]) == [f"{tag}City", f"{tag}Entity"]
    assert sorted(rows[1]["la"]) == [f"{tag}Entity", f"{tag}Person"]
    assert f"loomflow_{tag}Entity_id_unique" in await _tagged_schema(graph, tag)

    # With a source: every node is linked from it, once.
    for _ in range(2):
        await graph.add_triples(
            triples, base_label=f"{tag}Entity", source="doc-1", source_label=f"{tag}Doc"
        )
    mentions = await graph.query(
        f"MATCH (d:{tag}Doc {{id: 'doc-1'}})-[:MENTIONS]->(n) RETURN count(n) AS n"
    )
    assert mentions == [{"n": 4}]


async def test_add_triples_rejects_hostile_labels_and_types(
    graph: Neo4jGraph, tag: str
) -> None:
    bad: list[Any] = [
        ("a", "REL`]->() DETACH DELETE n //", "b"),
        ("a", "has space", "b"),
        ("a", "", "b"),
        Triple("a", "OK", "b", subject_label="L`) DETACH DELETE (n"),
        ("a", "OK", ""),
        ("only", "two"),
    ]
    for triple in bad:
        with pytest.raises((ConfigError, ValueError)):
            await graph.add_triples([triple], base_label=f"{tag}Entity")
    with pytest.raises(ConfigError):
        await graph.add_triples([("a", "OK", "b")], base_label="Entity`) DETACH DELETE (n")
    assert await _graph_counts(graph, tag) == (0, 0)


# ---------------------------------------------------------------------------
# Agent tools
# ---------------------------------------------------------------------------


def _tool_messages(model: ScriptedModel, call: int) -> str:
    return "\n".join(str(m.content) for m in model.calls[call].messages)


async def test_agent_fixes_a_bad_query_with_the_tools(graph: Neo4jGraph, tag: str) -> None:
    await graph.add_triples(
        [("alice", f"{tag}WORKS_AT", "acme"), ("bob", f"{tag}WORKS_AT", "acme")],
        base_label=f"{tag}Entity",
    )
    tools = await graph.tools()
    assert [t.name for t in tools] == ["graph_schema", "query_graph"]
    assert all(not t.destructive for t in tools)
    # The query tool's description carries the schema snapshot.
    assert f"(:{tag}Entity)-[:{tag}WORKS_AT]->(:{tag}Entity)" in tools[1].description

    good = (
        f"MATCH (p:{tag}Entity)-[:{tag}WORKS_AT]->(c:{tag}Entity {{id: 'acme'}}) "
        "RETURN p.id AS person ORDER BY person"
    )
    model = ScriptedModel(
        [
            ScriptedTurn(tool_calls=[ToolCall(tool="graph_schema", args={})]),
            ScriptedTurn(
                tool_calls=[ToolCall(tool="query_graph", args={"cypher": "MATCH (p RETURN p"})]
            ),
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        tool="query_graph",
                        args={"cypher": f"MATCH (n:{tag}Entity) DETACH DELETE n"},
                    )
                ]
            ),
            ScriptedTurn(tool_calls=[ToolCall(tool="query_graph", args={"cypher": good})]),
            ScriptedTurn(text="alice and bob"),
        ]
    )
    agent = Agent("Answer from the graph.", model=model, memory=InMemoryMemory(), tools=tools)
    result = await agent.run("who works at acme?")
    assert result.output == "alice and bob"
    assert f"[:{tag}WORKS_AT]" in _tool_messages(model, 1)  # the schema tool's answer
    assert "SyntaxError" in _tool_messages(model, 2)  # the model saw its mistake
    assert "not read-only: it writes to the graph" in _tool_messages(model, 3)
    answer = _tool_messages(model, 4)
    assert '"rows": [{"person": "alice"}, {"person": "bob"}]' in answer
    assert await _graph_counts(graph, tag) == (3, 2)  # the DELETE never ran


async def test_query_tool_truncates_and_times_out(graph: Neo4jGraph, tag: str) -> None:
    with pytest.raises(ConfigError, match="schema"):
        graph.cypher_tool()  # include_schema needs the schema loaded
    tool = graph.cypher_tool(max_rows=3, timeout=0.3, include_schema=False, name="q")
    assert tool.name == "q" and "Graph schema" not in tool.description
    payload = json.loads(await tool.execute({"cypher": "UNWIND range(1, 10) AS x RETURN x"}))
    assert payload["rows"] == [{"x": 1}, {"x": 2}, {"x": 3}]
    assert payload["truncated"] is True and "first 3 rows" in payload["note"]
    payload = json.loads(await tool.execute({"cypher": "RETURN 1 AS x"}))
    assert payload == {"rows": [{"x": 1}], "row_count": 1}
    with pytest.raises(CypherTimeout):
        await tool.execute(
            {"cypher": "UNWIND range(1, 100000000) AS x WITH x WHERE x % 7 = 3 RETURN count(x)"}
        )
    await graph.schema()
    assert "Graph schema (a snapshot" in graph.cypher_tool().description


async def test_write_tool_is_destructive_and_asks_for_approval(
    graph: Neo4jGraph, tag: str
) -> None:
    tools = await graph.tools(write=True)
    write = tools[-1]
    assert write.name == "write_graph" and write.destructive is True
    assert write.to_def().destructive is True
    create = f"CREATE (:{tag}Made {{by: 'agent'}})"
    asked: list[ToolCall] = []

    def agent_with(answer: bool) -> Agent:
        async def handler(call: ToolCall, _user: str | None) -> bool:
            asked.append(call)
            return answer

        return Agent(
            "Maintain the graph.",
            model=ScriptedModel(
                [
                    ScriptedTurn(tool_calls=[ToolCall(tool="write_graph", args={"cypher": create})]),
                    ScriptedTurn(text="finished"),
                ]
            ),
            memory=InMemoryMemory(),
            permissions=StandardPermissions(mode=Mode.DEFAULT),
            tools=tools,
            approval_handler=handler,
        )

    await agent_with(False).run("add a node")
    assert len(asked) == 1 and asked[0].tool == "write_graph"
    assert await _graph_counts(graph, tag) == (0, 0)  # denied: nothing written

    await agent_with(True).run("add a node")
    assert len(asked) == 2
    assert await _graph_counts(graph, tag) == (1, 0)
    payload = json.loads(await write.execute({"cypher": create}))
    assert payload["changes"]["nodes_created"] == 1


# ---------------------------------------------------------------------------
# VectorStore contract
# ---------------------------------------------------------------------------


async def test_vectorstore_contract(graph: Neo4jGraph, tag: str) -> None:
    store = _store(graph, tag)
    assert isinstance(store, VectorStore)
    # Before anything was added: empty, not an error.
    assert await store.count() == 0
    assert await store.search("anything") == []
    assert await store.get_by_ids(["nope"]) == []
    await store.delete(["nope"])
    assert await store.add([]) == []

    chunks = [Chunk(content=f"text {i}", metadata={"i": i}) for i in range(5)]
    generated = await store.add(chunks[:2])
    assert len(generated) == 2 and len(set(generated)) == 2
    assert await store.add(chunks[2:], ids=["c", "d", "e"]) == ["c", "d", "e"]
    assert await store.count() == 5

    # Upsert: content, metadata and vector are replaced; no duplicate,
    # and no key of the old metadata survives.
    await store.add([Chunk(content="replaced", metadata={"other": True})], ids=["c"])
    assert await store.count() == 5
    (got,) = await store.get_by_ids(["c"])
    assert got.content == "replaced" and got.metadata == {"other": True}
    assert (await store.search("replaced", k=1))[0].id == "c"
    assert (await store.search("replaced", k=1))[0].score == pytest.approx(1.0, abs=1e-5)
    assert await store.search("x", k=5, filter={"i": 2}) == []

    # An id repeated in one call: the last occurrence wins.
    ids = await store.add(
        [Chunk(content="first"), Chunk(content="second"), Chunk(content="third")],
        ids=["dup", "other", "dup"],
    )
    assert ids == ["dup", "other", "dup"]
    assert [c.content for c in await store.get_by_ids(["dup", "other"])] == ["third", "second"]
    with pytest.raises(ValueError, match="ids length"):
        await store.add([Chunk(content="x")], ids=["a", "b"])

    # get_by_ids keeps the caller's order and skips unknown ids.
    assert [c.content for c in await store.get_by_ids(["e", "missing", "d", "e"])] == [
        "text 4",
        "text 3",
        "text 4",
    ]

    # k and query-vector validation.
    vector = await EMB.embed("text 3")
    for bad_k in (0, -1, 1.5, True, "3"):
        with pytest.raises(ValueError):
            await store.search("x", k=bad_k)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await store.search_by_vector(vector, k=bad_k)  # type: ignore[arg-type]
    for bad_vector in ([], [float("nan")] * DIM, [float("inf")] * DIM, [0.1] * (DIM + 1)):
        with pytest.raises(ValueError):
            await store.search_by_vector(bad_vector)
    with pytest.raises(ValueError, match="zero vector"):
        await store.search_by_vector([0.0] * DIM)
    # More than the store holds: what there is.
    assert len(await store.search("text", k=100)) == await store.count() == 7

    # delete ignores unknown ids; deleting also removes relationships.
    await graph.query(
        f"MATCH (n:{tag}Chunk {{id: 'd'}}) CREATE (n)-[:{tag}LINK]->(:{tag}Extra)"
    )
    await store.delete(["d", "missing", "dup"])
    assert await store.count() == 5
    assert await store.get_by_ids(["d", "dup"]) == []
    await store.delete([])


async def test_scores_match_the_in_memory_store(graph: Neo4jGraph, tag: str) -> None:
    store = _store(graph, tag)
    mem = InMemoryVectorStore(embedder=EMB)
    chunks = [Chunk(content=f"passage {i} of the corpus") for i in range(40)]
    ids = [f"p{i:02d}" for i in range(40)]
    await store.add(chunks, ids=ids)
    await mem.add(chunks, ids=ids)
    for query in ("passage 7 of the corpus", "something else entirely"):
        ours = await store.search(query, k=40)
        theirs = await mem.search(query, k=40)
        assert [r.id for r in ours] == [r.id for r in theirs]
        assert [r.score for r in ours] == pytest.approx([r.score for r in theirs], abs=1e-5)
        assert all(-1.0 <= r.score <= 1.0 for r in ours)
        # Cosine in [-1, 1], not Neo4j's (1 + cos) / 2: some are negative.
        assert min(r.score for r in ours) < 0
    assert (await store.search("passage 7 of the corpus", k=1))[0].score == pytest.approx(
        1.0, abs=1e-5
    )
    # The vector index is current as soon as add() returns.
    await store.add([Chunk(content="brand new")], ids=["new"])
    assert (await store.search("brand new", k=1))[0].id == "new"


async def test_euclidean_index_uses_the_matching_similarity(
    graph: Neo4jGraph, tag: str
) -> None:
    class Plain:
        name = "plain"
        dimensions = 2

        async def embed(self, text: str) -> list[float]:
            x, y = text.split(",")
            return [float(x), float(y)]

    store = Neo4jVectorStore(
        Plain(),
        graph=graph,
        index_name=f"{tag}_vec",
        node_label=f"{tag}Chunk",
        similarity="euclidean",
    )
    # "far" points the same way as the query (cosine 1.0) but is the
    # most distant; a store that hard-coded cosine would rank it first.
    await store.add(
        [Chunk(content="1,0"), Chunk(content="0,1"), Chunk(content="9,0"), Chunk(content="0,0")],
        ids=["same", "near", "far", "origin"],
    )
    for flt in (None, {"$or": [{"x": 1}, {"x": {"$ne": 1}}]}):  # index path, exact path
        results = await store.search("1,0", k=4, filter=flt)
        assert [r.id for r in results] == ["same", "origin", "near", "far"]
        # Neo4j's euclidean score, 1 / (1 + d²), unchanged.
        assert [r.score for r in results] == pytest.approx([1.0, 0.5, 1 / 3, 1 / 65], abs=1e-6)


# ---------------------------------------------------------------------------
# Filters: parity with the in-memory store
# ---------------------------------------------------------------------------

_BIG = 2**70
_CORPUS: list[dict[str, Any]] = [
    {"year": 2020, "flag": True, "tags": ["red", "green"], "name": "alpha", "score": 0.5},
    {"year": "2020", "flag": 1, "tags": ["red"], "name": "Beta", "score": 1},
    {"year": 2021.0, "flag": False, "tags": [], "name": "￿", "score": 1.0},
    {"year": 2021, "flag": 0, "tags": "red", "name": "\U00010000", "score": -2.5},
    {"year": 2022, "nums": [1, 2, 3], "nested": {"a": 1}, "name": "delta"},
    {"year": None, "nums": [2.5], "nested": {"a": 2, "b": [1]}, "none": None},
    {"mixed": [1, "a", True], "big": _BIG, "empty": [], "name": "m"},
    {"mixed": [2, None], "big": 5, "a.b": 1, "we`ird } key'\"": "v"},
    {"a.b": "1", "we`ird } key'\"": "w", "nums": [True, False], "tags": ["blue", "red"]},
    {},
    {"year": 2023, "flag": True, "name": "", "score": 0, "tags": ["GREEN"]},
    {"year": -1, "flag": False, "name": "zeta zed", "score": 3.25, "nested": [[1], [2]]},
]

_FILTERS: list[dict[str, Any]] = [
    {"year": 2020},
    {"year": "2020"},
    {"year": 2021},
    {"year": 2021.0},
    {"year": {"$eq": 2022}},
    {"year": {"$gt": 2020}},
    {"year": {"$gte": 2020}},
    {"year": {"$gte": "2020"}},
    {"year": {"$lt": 2022, "$gte": 2021}},
    {"year": {"$lte": 2020.5}},
    {"year": {"$ne": 2020}},
    {"year": {"$in": [2020, "2021"]}},
    {"year": {"$in": [None, 2020]}},
    {"year": {"$in": []}},
    {"year": {"$nin": []}},
    {"year": {"$nin": [2020, 2021]}},
    {"year": [2021, 2022]},
    {"year": None},
    {"year": {"$ne": None}},
    {"year": {"$exists": True}},
    {"year": {"$exists": False}},
    {"year": {"$gt": None}},
    {"year": {"$gt": [1]}},
    {"year": {"$gt": True}},
    {"year": {"$gt": float("inf")}},
    {"year": {"$lt": float("inf")}},
    {"none": None},
    {"none": {"$exists": True}},
    {"none": {"$ne": None}},
    {"flag": True},
    {"flag": False},
    {"flag": 1},
    {"flag": 0},
    {"flag": {"$in": [1, False]}},
    {"flag": {"$gt": False}},
    {"flag": {"$gte": 0}},
    {"flag": {"$ne": True}},
    {"tags": "red"},
    {"tags": "green"},
    {"tags": {"$in": ["green", "blue"]}},
    {"tags": ["green"]},
    {"tags": {"$eq": ["red", "green"]}},
    {"tags": {"$eq": ["red"]}},
    {"tags": {"$eq": []}},
    {"tags": {"$ne": "red"}},
    {"tags": {"$nin": ["red"]}},
    {"tags": {"$gt": "a"}},
    {"tags": None},
    {"nums": 2},
    {"nums": 2.5},
    {"nums": True},
    {"nums": 1},
    {"nums": {"$gt": 1}},
    {"nested": {"a": 1}},
    {"nested": {"a": 2, "b": [1]}},
    {"nested": {"$ne": None}},
    {"nested": {"$exists": True}},
    {"nested": 1},
    {"nested": {"$in": [[1], 5]}},
    {"mixed": 1},
    {"mixed": "a"},
    {"mixed": True},
    {"mixed": 2},
    {"mixed": {"$in": [True, "zz"]}},
    {"mixed": {"$ne": 1}},
    {"mixed": None},
    {"empty": None},
    {"empty": {"$exists": True}},
    {"empty": "x"},
    {"empty": {"$ne": "x"}},
    {"big": _BIG},
    {"big": {"$gt": 2**65}},
    {"big": {"$gt": 4}},
    {"big": 5},
    {"name": "alpha"},
    {"name": ""},
    {"name": {"$gt": "m"}},
    {"name": {"$gte": "m"}},
    {"name": {"$lt": "a"}},
    {"name": {"$lte": "￿"}},
    {"name": {"$gt": "￿"}},
    {"name": {"$gt": 0}},
    {"name": {"$in": ["Beta", "delta", "zeta zed"]}},
    {"score": 1},
    {"score": {"$gte": 0.5}},
    {"score": {"$lt": 0}},
    {"score": {"$gt": 0, "$lte": 1.0}},
    {"a.b": 1},
    {"a.b": "1"},
    {"we`ird } key'\"": "v"},
    {"we`ird } key'\"": {"$ne": "v"}},
    {"missing": {"$ne": "x"}},
    {"missing": {"$nin": ["x"]}},
    {"$not": {"missing": 1}},
    {"$not": {"year": 2020}},
    {"$not": {"year": {"$gt": 2020}}},
    {"$and": [{"year": {"$gte": 2020}}, {"flag": True}]},
    {"$and": [{"year": 2020}, {"name": "alpha"}, {"score": {"$lt": 1}}]},
    {"$and": []},
    {"$or": [{"year": 2020}, {"tags": "blue"}]},
    {"$or": []},
    {"$or": [{"nested": {"a": 1}}, {"flag": 1}]},
    {"$and": [{"$or": [{"year": 2020}, {"year": 2021}]}, {"$not": {"flag": False}}]},
    {"$not": {"$or": [{"year": None}, {"tags": "red"}]}},
    {"year": 2020, "flag": True},
    {"year": {"$gte": 2020}, "name": {"$in": ["alpha", "delta"]}},
    {"year": 2020, "$or": [{"flag": True}, {"flag": 1}]},
    {"flag": True, "name": {"$gte": ""}, "score": {"$lte": 0.5}},
]

_MALFORMED: list[dict[str, Any]] = [
    {"$bogus": 1},
    {"year": {"$foo": 1}},
    {"$and": {"year": 1}},
    {"$or": "x"},
    {"$not": [1]},
    {"year": {"$in": 5}},
    {"year": {"$nin": "x"}},
]


async def _parity_stores(
    graph: Neo4jGraph, tag: str, **kwargs: Any
) -> tuple[Neo4jVectorStore, InMemoryVectorStore, list[str]]:
    store = _store(graph, tag, **kwargs)
    mem = InMemoryVectorStore(embedder=EMB)
    chunks = [Chunk(content=f"entry {i}", metadata=md) for i, md in enumerate(_CORPUS)]
    ids = [f"m{i:02d}" for i in range(len(chunks))]
    await store.add(chunks, ids=ids)
    await mem.add(chunks, ids=ids)
    return store, mem, ids


@pytest.mark.parametrize(
    "mode",
    ["exact", "in-index", "procedures"],
)
async def test_filters_match_the_in_memory_store(
    graph: Neo4jGraph, tag: str, mode: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Every filter gives the same ids, in the same order, with the
    same scores as ``InMemoryVectorStore`` — whichever path answers:

    * ``exact`` — no filterable keys: exact search with a WHERE.
    * ``in-index`` — keys declared filterable: SEARCH ... WHERE on
      2026.01+; on Neo4j 5 the same filters take the exact path, after
      one warning.
    * ``procedures`` — the pre-2026.01 syntax (``db.index.vector.
      queryNodes``): what a Neo4j 5 server runs anyway, and forced on
      a newer one by pretending it is older.
    """
    has_search = await _has_search(graph)
    kwargs: dict[str, Any] = {}
    if mode == "in-index":
        kwargs["filterable"] = ["year", "flag", "name", "score"]
    if mode == "procedures":
        await graph.server_info()
        graph._info = ServerInfo(version=(5, 20, 0))
    store, mem, _ = await _parity_stores(graph, tag, **kwargs)
    # Metadata round-trips exactly (through JSON).
    stored = await store.get_by_ids([f"m{i:02d}" for i in range(len(_CORPUS))])
    assert [c.metadata for c in stored] == json.loads(json.dumps(_CORPUS))

    seen = _spy(graph)
    wrong: list[str] = []
    for flt in [None, *_FILTERS]:
        for k in (3, 50):
            ours = await store.search("entry 4", k=k, filter=flt)
            theirs = await mem.search("entry 4", k=k, filter=flt)
            if [r.id for r in ours] != [r.id for r in theirs]:
                wrong.append(f"{flt!r} k={k}: {[r.id for r in ours]} != {[r.id for r in theirs]}")
            elif [r.score for r in ours] != pytest.approx([r.score for r in theirs], abs=1e-5):
                wrong.append(f"{flt!r} k={k}: scores differ")
            elif [r.chunk.metadata for r in ours] != [
                json.loads(json.dumps(r.chunk.metadata)) for r in theirs
            ]:
                wrong.append(f"{flt!r} k={k}: metadata differs")
    assert wrong == []

    used_search = [c for c in seen if "SEARCH node IN (VECTOR INDEX" in c]
    used_where = [c for c in used_search if " WHERE node.`metadata." in c]
    used_procedure = [c for c in seen if "db.index.vector.queryNodes" in c]
    warnings = [r for r in caplog.records if "needs the SEARCH clause" in r.message]
    if mode == "procedures" or not has_search:
        assert used_procedure and not used_search
        # Declared filterable keys are announced once as not usable here.
        assert len(warnings) == (1 if mode == "in-index" else 0)
        assert store._index_filterable == ()
    elif mode == "exact":
        assert used_search and not used_where and not used_procedure
    else:
        assert len(used_where) >= 40  # 20+ filters x 2 values of k ran inside the index
        assert not warnings

    for bad in _MALFORMED:
        with pytest.raises(FilterError):
            await mem.search("entry 4", filter=bad)
        with pytest.raises(FilterError):
            await store.search("entry 4", filter=bad)


async def test_filter_paths_are_the_documented_ones(graph: Neo4jGraph, tag: str) -> None:
    store, mem, _ = await _parity_stores(graph, tag, filterable=["year", "flag"])
    seen = _spy(graph)

    async def path(flt: dict[str, Any]) -> str:
        seen.clear()
        ours = await store.search("entry 1", k=4, filter=flt)
        assert [r.id for r in ours] == [r.id for r in await mem.search("entry 1", k=4, filter=flt)]
        (cypher,) = [c for c in seen if "vector.similarity" in c]
        if "SEARCH node IN" in cypher:
            return "in-index" if "LIMIT $n)" in cypher and " WHERE node." in cypher else "ann"
        assert "queryNodes" not in cypher  # a filter never post-filters an ANN result
        return "python" if " AND (" not in cypher else "exact"

    # Inside the index where the server has SEARCH; an exact scan on
    # Neo4j 5, which can't filter inside a vector index.
    pushed = "in-index" if await _has_search(graph) else "exact"
    assert await path({"year": 2020}) == pushed
    assert await path({"year": {"$gte": 2020, "$lt": 2022}, "flag": True}) == pushed
    assert await path({"$and": [{"year": {"$in": [2020, 2021]}}, {"flag": {"$ne": None}}]}) == (
        pushed
    )
    assert await path({"year": None}) == pushed
    # Not expressible inside the index: OR, NOT, $ne, an undeclared key,
    # two tests on one property.
    assert await path({"$or": [{"year": 2020}, {"flag": True}]}) == "exact"
    assert await path({"year": {"$ne": 2020}}) == "exact"
    assert await path({"year": 2020, "name": "alpha"}) == "exact"
    assert await path({"year": {"$gt": 1, "$gte": 2}}) == "exact"
    assert await path({"year": {"$exists": True}}) == "exact"
    # Not expressible in Cypher at all: Python decides.
    assert await path({"tags": {"$eq": ["red", "green"]}}) == "python"
    assert await path({"nested": {"a": 1}}) == "python"

    # A filterable key takes scalars only — refused before any write,
    # on every server (so the data is the same after an upgrade).
    with pytest.raises(ValueError, match="filterable"):
        await store.add([Chunk(content="x", metadata={"year": [2020]})], ids=["bad"])
    assert await store.get_by_ids(["bad"]) == []
    # Another store object declaring the same keys opens the same index.
    again = _store(graph, tag, filterable=["year", "flag"])
    assert [r.id for r in await again.search("entry 1", k=2, filter={"year": 2020})] == [
        r.id for r in await mem.search("entry 1", k=2, filter={"year": 2020})
    ]


async def test_search_falls_back_when_the_server_refuses_the_newer_syntax(
    graph: Neo4jGraph, tag: str, caplog: pytest.LogCaptureFixture
) -> None:
    """SEARCH gained full-text indexes and more filter predicates over
    the 2026 releases. A server that refuses either is still answered
    — by the procedure, or by the exact path — with the same result."""
    store, mem, _ = await _parity_stores(
        graph, tag, filterable=["year", "flag"], keyword_index_name=f"{tag}_ft"
    )
    seen = _spy(graph)
    expected_filtered = [r.id for r in await store.search("entry 1", k=4, filter={"year": 2020})]
    expected_lexical = [r.id for r in await store.search_hybrid("entry 4", k=3, alpha=0.0)]
    assert expected_filtered == [
        r.id for r in await mem.search("entry 1", k=4, filter={"year": 2020})
    ]
    assert expected_filtered and expected_lexical
    if not await _has_search(graph):
        # A real pre-SEARCH server: nothing to fall back from. It was
        # never sent the newer syntax, and said once why not.
        assert not any("SEARCH node IN" in c or "CYPHER 25" in c for c in seen)
        assert any("db.index.fulltext.queryNodes" in c for c in seen)
        assert len([r for r in caplog.records if "needs the SEARCH clause" in r.message]) == 1
        return

    original = graph._run
    refused: list[str] = []

    async def older_server(cypher: str, *args: Any, **kwargs: Any) -> Any:
        if "FULLTEXT INDEX" in cypher or " WHERE node.`metadata." in cypher:
            refused.append(cypher)
            raise CypherError("SyntaxError: nope", code="Neo.ClientError.Statement.SyntaxError")
        return await original(cypher, *args, **kwargs)

    graph._run = older_server  # type: ignore[method-assign]
    for _ in range(2):
        hits = await store.search("entry 1", k=4, filter={"year": 2020})
        assert [r.id for r in hits] == expected_filtered
        lexical = await store.search_hybrid("entry 4", k=3, alpha=0.0)
        assert [r.id for r in lexical] == expected_lexical
    # Full-text switched to the procedure after one refusal; the filter
    # is retried in the index each time (other filters may be accepted).
    assert len([c for c in refused if "FULLTEXT INDEX" in c]) == 1
    assert len([c for c in refused if "VECTOR INDEX" in c]) == 2
    assert len([r for r in caplog.records if "refused a filter" in r.message]) == 1


async def test_python_filter_widens_until_k_match(graph: Neo4jGraph, tag: str) -> None:
    """A filter only Python can decide still returns k matches when
    they are far down the ranking."""
    store = _store(graph, tag)
    mem = InMemoryVectorStore(embedder=EMB)
    chunks = [
        Chunk(content=f"row {i}", metadata={"shape": [i % 97, "x"] if i % 60 else ["hit", "x"]})
        for i in range(300)
    ]
    ids = [f"r{i:03d}" for i in range(300)]
    await store.add(chunks, ids=ids)
    await mem.add(chunks, ids=ids)
    for flt in ({"shape": {"$eq": ["hit", "x"]}}, {"shape": "hit"}):
        ours = await store.search("row 1", k=5, filter=flt)
        assert len(ours) == 5
        assert [r.id for r in ours] == [r.id for r in await mem.search("row 1", k=5, filter=flt)]


# ---------------------------------------------------------------------------
# Hostile input
# ---------------------------------------------------------------------------

_HOSTILE = [
    "plain",
    "it's a 'quoted' \"string\"",
    "back`tick`` and ``double",
    "braces } { ]) $param $$ ${x}",
    "'}) DETACH DELETE n //",
    "`) MATCH (n) DETACH DELETE n //",
    "lucene + - && || ! ( ) { } [ ] ^ \" ~ * ? : \\ / AND OR NOT",
    "unicode: héllo 日本語 🎉 ‮ rtl \x00 nul \t tab \n newline",
    "\\\\ backslashes \\' \\\" \\u0041",
    "x" * 20_000,
    "",
]


async def test_hostile_identifiers_are_rejected() -> None:
    bad = [
        "Chunk`) DETACH DELETE (n",
        "has space",
        "semi;colon",
        "quote'",
        "dash-ed",
        "1leading",
        "",
        "x" * 64,
        "a.b",
        "ünïcode",
        None,
        5,
    ]
    for name in bad:
        for field in (
            "index_name",
            "node_label",
            "text_property",
            "embedding_property",
            "id_property",
            "metadata_property",
            "keyword_index_name",
        ):
            if name is None and field == "keyword_index_name":
                continue
            with pytest.raises(ConfigError):
                Neo4jVectorStore(EMB, url=URL, **{field: name})  # type: ignore[arg-type]
        with pytest.raises(ConfigError):
            Neo4jVectorStore(EMB, url=URL, filterable=[name])  # type: ignore[list-item]
        g = Neo4jGraph(URL)
        with pytest.raises(ConfigError):
            Neo4jFactStore(g, entity_label=name)  # type: ignore[arg-type]
        with pytest.raises(ConfigError):
            Neo4jFactStore(g, relationship_type=name)  # type: ignore[arg-type]
        with pytest.raises(ConfigError):
            Neo4jCheckpointer(g, label=name)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="similarity"):
        Neo4jVectorStore(EMB, url=URL, similarity="cosine') //")
    with pytest.raises(ConfigError, match="different names"):
        Neo4jVectorStore(EMB, url=URL, text_property="x", id_property="x")


async def test_hostile_values_round_trip(graph: Neo4jGraph, tag: str) -> None:
    store = _store(graph, tag, keyword_index_name=f"{tag}_ft")
    mem = InMemoryVectorStore(embedder=EMB)
    chunks = [
        Chunk(content=value or "empty", metadata={"v": value, value[:50]: i, "list": [value]})
        for i, value in enumerate(_HOSTILE)
    ]
    ids = [f"{value[:40]}#{i}" for i, value in enumerate(_HOSTILE)]
    assert await store.add(chunks, ids=ids) == ids
    await mem.add(chunks, ids=ids)
    assert await store.count() == len(_HOSTILE)
    got = await store.get_by_ids(ids)
    assert [c.content for c in got] == [c.content for c in chunks]
    assert [c.metadata for c in got] == [c.metadata for c in chunks]

    for i, value in enumerate(_HOSTILE):
        for flt in (
            {"v": value},
            {"list": value},
            {value[:50]: i},
            {"v": {"$in": [value, "nope"]}},
            {"v": {"$gte": value}},
            {"$not": {"v": value}},
        ):
            if not value and flt in ({"": i},):
                continue
            ours = await store.search("plain", k=20, filter=flt)
            theirs = await mem.search("plain", k=20, filter=flt)
            assert [r.id for r in ours] == [r.id for r in theirs], flt
        # As a search query and as a hybrid (full-text) query: no error,
        # and the text is matched as words, not as Lucene syntax.
        await store.search(value or " ", k=2)
        hits = await store.search_hybrid(value, k=3, alpha=0.0)
        assert all(h.id in ids for h in hits)
        await store.search_hybrid(value, k=3)
    # Nothing was deleted or created by any of it.
    assert await store.count() == len(_HOSTILE)
    assert [r["l"] for r in await graph.query(
        "MATCH (n) WHERE any(l IN labels(n) WHERE l STARTS WITH $tag) "
        "RETURN DISTINCT labels(n) AS l",
        {"tag": tag},
    )] == [[f"{tag}Chunk"]]

    await store.delete(ids)
    assert await store.count() == 0


# ---------------------------------------------------------------------------
# Hybrid, MMR, retrieval_query
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["search-clause", "procedures"])
async def test_hybrid_search(graph: Neo4jGraph, tag: str, mode: str) -> None:
    has_search = await _has_search(graph)
    if mode == "procedures":
        await graph.server_info()
        graph._info = ServerInfo(version=(5, 20, 0))
    store = _store(graph, tag, keyword_index_name=f"{tag}_ft")
    texts = [
        "the quick brown fox",
        "error code E1234 raised in the payment service",
        "a lazy dog sleeps",
        "payment received, thank you",
        "the fox AND the hound",
        "field:value is not a field",
    ]
    ids = [f"h{i}" for i in range(len(texts))]
    await store.add(
        [Chunk(content=t, metadata={"even": i % 2 == 0}) for i, t in enumerate(texts)], ids=ids
    )
    seen = _spy(graph)

    # Pure lexical: the exact term wins, and only docs with a term match.
    lexical = await store.search_hybrid("E1234", k=3, alpha=0.0)
    assert [r.id for r in lexical] == ["h1"]
    assert {r.id for r in await store.search_hybrid("payment", k=5, alpha=0.0)} == {"h1", "h3"}
    # Pure vector: the same ranking as search().
    vector_only = await store.search_hybrid(texts[2], k=3, alpha=1.0)
    assert [r.id for r in vector_only] == [r.id for r in await store.search(texts[2], k=3)]
    # Fused: a document both rankings like comes first.
    fused = await store.search_hybrid(texts[1], k=3)
    assert fused[0].id == "h1" and fused[0].score > fused[1].score > 0
    # alpha is clamped, k is validated.
    assert [r.id for r in await store.search_hybrid("E1234", k=3, alpha=-5)] == ["h1"]
    with pytest.raises(ValueError):
        await store.search_hybrid("x", k=0)

    # A filter applies to both legs.
    filtered = await store.search_hybrid("payment fox", k=6, filter={"even": True})
    assert {r.id for r in filtered} <= {"h0", "h2", "h4"} and "h0" in {r.id for r in filtered}
    only_odd = await store.search_hybrid("payment", k=5, alpha=0.0, filter={"even": False})
    assert {r.id for r in only_odd} == {"h1", "h3"}
    assert await store.search_hybrid("payment", k=5, alpha=0.0, filter={"even": True}) == []

    # Lucene syntax in the query is text, not syntax.
    assert {r.id for r in await store.search_hybrid("fox AND hound", k=5, alpha=0.0)} == {
        "h0",
        "h4",
    }
    assert [r.id for r in await store.search_hybrid("field:value", k=5, alpha=0.0)] == ["h5"]
    assert await store.search_hybrid("text:* OR *:*", k=5, alpha=0.0) == []
    for nothing in ("", "   ", "!!! ???", "*", "OR"):
        assert await store.search_hybrid(nothing, k=5, alpha=0.0) == []
    # A bare operator is just the word.
    assert [r.id for r in await store.search_hybrid("AND", k=5, alpha=0.0)] == ["h4"]
    assert [r.id for r in await store.search_hybrid("NOT", k=5, alpha=0.0)] == ["h5"]
    assert len(await store.search_hybrid(" ".join(["fox"] * 3000), k=2, alpha=0.0)) == 2

    if mode == "procedures" or not has_search:
        assert any("db.index.fulltext.queryNodes" in c for c in seen)
        assert not any("SEARCH node IN" in c for c in seen)
    else:
        assert any("SEARCH node IN (FULLTEXT INDEX" in c for c in seen)

    # Without a keyword index the store says how to get one.
    plain = _store(graph, tag)
    with pytest.raises(ConfigError, match="keyword_index_name"):
        await plain.search_hybrid("x")


async def test_hybrid_needs_the_fulltext_index_to_exist(graph: Neo4jGraph, tag: str) -> None:
    await _store(graph, tag).add([Chunk(content="hello world")], ids=["a"])
    late = _store(graph, tag, keyword_index_name=f"{tag}_ft")
    with pytest.raises(ConfigError, match="init_schema"):
        await late.search_hybrid("hello", alpha=0.0)
    await late.init_schema()
    assert [r.id for r in await late.search_hybrid("hello", alpha=0.0)] == ["a"]


async def test_mmr_matches_the_in_memory_store(graph: Neo4jGraph, tag: str) -> None:
    store = _store(graph, tag)
    mem = InMemoryVectorStore(embedder=EMB)
    chunks = [Chunk(content=f"note {i % 6}", metadata={"i": i}) for i in range(30)]
    ids = [f"n{i:02d}" for i in range(30)]
    await store.add(chunks, ids=ids)
    await mem.add(chunks, ids=ids)
    plain = await store.search("note 3", k=5)
    assert {r.chunk.content for r in plain} == {"note 3"}  # five copies of the best text
    diverse = await store.search("note 3", k=5, diversity=0.7)
    assert len({r.chunk.content for r in diverse}) > 1
    assert diverse[0].chunk.content == "note 3"
    assert [r.id for r in await store.search("note 3", k=5, diversity=0.0)] == [
        r.id for r in plain
    ]
    for flt in (None, {"i": {"$gte": 6}}):
        ours = await store.search("note 3", k=6, diversity=0.5, filter=flt)
        theirs = await mem.search("note 3", k=6, diversity=0.5, filter=flt)
        assert [r.chunk.content for r in ours] == [r.chunk.content for r in theirs]


async def test_retrieval_query_traverses_from_the_hits(graph: Neo4jGraph, tag: str) -> None:
    retrieval = (
        f"OPTIONAL MATCH (node)-[:MENTIONS]->(e:{tag}Entity) "
        "WITH node, score, rank, e ORDER BY e.id "
        "WITH node, score, rank, collect(e.id) AS entities ORDER BY rank "
        "RETURN node.text + ' | ' + reduce(s = '', x IN entities | s + x + ';') AS text, "
        "score, {entities: entities, source: node.id} AS metadata, node.id AS id"
    )
    store = _store(graph, tag, retrieval_query=retrieval)
    plain = _store(graph, tag)
    texts = ["alice joined acme", "acme opened in tokyo", "unrelated weather report"]
    await store.add(
        [Chunk(content=t, metadata={"n": i}) for i, t in enumerate(texts)],
        ids=["c0", "c1", "c2"],
    )
    await graph.add_triples(
        [("alice", "WORKS_AT", "acme")],
        base_label=f"{tag}Entity",
        source="c0",
        source_label=f"{tag}Chunk",
    )
    await graph.add_triples(
        [("acme", "OPERATES_IN", "tokyo")],
        base_label=f"{tag}Entity",
        source="c1",
        source_label=f"{tag}Chunk",
    )
    for flt, diversity in ((None, None), ({"n": {"$lte": 2}}, None), (None, 0.3)):
        results = await store.search(texts[0], k=3, filter=flt, diversity=diversity)
        base = await plain.search(texts[0], k=3, filter=flt, diversity=diversity)
        assert [r.id for r in results] == [r.id for r in base]
        assert [r.score for r in results] == pytest.approx([r.score for r in base])
        by_id = {r.id: r for r in results}
        assert by_id["c0"].chunk.content == "alice joined acme | acme;alice;"
        assert by_id["c0"].chunk.metadata == {"entities": ["acme", "alice"], "source": "c0"}
        assert by_id["c1"].chunk.metadata["entities"] == ["acme", "tokyo"]
        assert by_id["c2"].chunk.content == "unrelated weather report | "
    filtered = await store.search(texts[0], k=3, filter={"n": 1})
    assert [r.id for r in filtered] == ["c1"]

    # It must be read-only, and must return the three columns.
    writer = _store(
        graph,
        tag,
        retrieval_query=f"CREATE (x:{tag}Oops) RETURN node.text AS text, score, {{}} AS metadata",
    )
    with pytest.raises(CypherNotReadOnly):
        await writer.search(texts[0], k=1)
    assert await graph.query(f"MATCH (x:{tag}Oops) RETURN count(x) AS n") == [{"n": 0}]
    short = _store(graph, tag, retrieval_query="RETURN node.text AS text, score")
    with pytest.raises(ConfigError, match="metadata"):
        await short.search(texts[0], k=1)


# ---------------------------------------------------------------------------
# Index management
# ---------------------------------------------------------------------------


async def test_from_existing_index(graph: Neo4jGraph, tag: str) -> None:
    original = _store(
        graph,
        tag,
        text_property="body",
        embedding_property="vec",
        id_property="uid",
        filterable=["kind"],
    )
    await original.add(
        [Chunk(content="one", metadata={"kind": "a"}), Chunk(content="two", metadata={"kind": "b"})],
        ids=["1", "2"],
    )
    opened = await Neo4jVectorStore.from_existing_index(
        EMB, index_name=f"{tag}_vec", graph=graph, text_property="body", id_property="uid"
    )
    assert opened._label == f"{tag}Chunk" and opened._embedding == "vec"
    assert opened._dimension == DIM and opened._similarity == "cosine"
    # The index carries the filterable keys only where SEARCH can use them.
    assert opened._index_filterable == (("kind",) if await _has_search(graph) else ())
    assert [r.id for r in await opened.search("two", k=1)] == ["2"]
    assert [r.id for r in await opened.search("two", k=2, filter={"kind": "a"})] == ["1"]
    await opened.add([Chunk(content="three", metadata={"kind": "a"})], ids=["3"])
    assert await original.count() == 3

    with pytest.raises(ConfigError, match="no index named"):
        await Neo4jVectorStore.from_existing_index(EMB, index_name=f"{tag}_nope", graph=graph)
    with pytest.raises(ConfigError, match="reads node_label"):
        await Neo4jVectorStore.from_existing_index(
            EMB, index_name=f"{tag}_vec", graph=graph, node_label="X"
        )
    with pytest.raises(ValueError, match="does not match the embedder"):
        await Neo4jVectorStore.from_existing_index(
            HashEmbedder(dimensions=8), index_name=f"{tag}_vec", graph=graph
        )
    await graph.query(f"CREATE INDEX {tag}_range IF NOT EXISTS FOR (n:{tag}Chunk) ON (n.body)")
    with pytest.raises(ConfigError, match="not a node vector index"):
        await Neo4jVectorStore.from_existing_index(EMB, index_name=f"{tag}_range", graph=graph)

    # An index another tool made: plain properties, no JSON metadata.
    await graph.query(
        f"CREATE VECTOR INDEX {tag}_foreign FOR (n:{tag}Doc) ON n.embedding "
        "OPTIONS { indexConfig: { `vector.dimensions`: $d, `vector.similarity_function`: 'cosine' } }",
        {"d": DIM},
    )
    await graph.query(
        f"CREATE (:{tag}Doc {{id: 'f1', text: 'foreign text', embedding: $v, source: 's.pdf', "
        "page: 3})",
        {"v": await EMB.embed("foreign text")},
    )
    await graph.query("CALL db.awaitIndexes(60)")
    foreign = await Neo4jVectorStore.from_existing_index(
        EMB, index_name=f"{tag}_foreign", graph=graph
    )
    (hit,) = await foreign.search("foreign text", k=1)
    assert hit.id == "f1" and hit.chunk.content == "foreign text"
    assert hit.chunk.metadata == {"source": "s.pdf", "page": 3}
    assert hit.score == pytest.approx(1.0, abs=1e-5)


async def test_index_mismatch_is_an_error(graph: Neo4jGraph, tag: str) -> None:
    await _store(graph, tag, keyword_index_name=f"{tag}_ft").add(
        [Chunk(content="hello")], ids=["a"]
    )
    cases: list[tuple[dict[str, Any], str]] = [
        ({"node_label": f"{tag}Other"}, "label"),
        ({"embedding_property": "vec"}, "property"),
        ({"similarity": "euclidean"}, "similarity"),
    ]
    if await _has_search(graph):
        # Keys the index wasn't created with can't be filtered in it.
        cases.append(({"filterable": ["year"]}, "filterable"))
    else:
        # Neo4j 5 never has them in the index: the store opens, and
        # filters on those keys are exact scans.
        declared = _store(graph, tag, filterable=["year"])
        assert [r.id for r in await declared.search("hello", filter={"year": None})] == ["a"]
        assert declared._index_filterable == ()
    for kwargs, word in cases:
        other = Neo4jVectorStore(
            EMB, graph=graph, **{"index_name": f"{tag}_vec", "node_label": f"{tag}Chunk", **kwargs}
        )
        for attempt in (
            lambda s=other: s.init_schema(),
            lambda s=other: s.search("hello"),
            lambda s=other: s.add([Chunk(content="x")]),
        ):
            with pytest.raises(ConfigError, match=word):
                await attempt()
    small = Neo4jVectorStore(
        HashEmbedder(dimensions=8), graph=graph, index_name=f"{tag}_vec", node_label=f"{tag}Chunk"
    )
    with pytest.raises(ConfigError, match="dimension 24"):
        await small.add([Chunk(content="x")])
    with pytest.raises(ConfigError, match="dimension 24"):
        await small.search("x")
    # The vector index name taken by a full-text index, and the reverse.
    swapped = Neo4jVectorStore(EMB, graph=graph, index_name=f"{tag}_ft", node_label=f"{tag}Chunk")
    with pytest.raises(ConfigError, match="FULLTEXT"):
        await swapped.init_schema()
    wrong_ft = _store(graph, tag, keyword_index_name=f"{tag}_ft", text_property="body")
    with pytest.raises(ConfigError, match="not a full-text index on"):
        await wrong_ft.init_schema()
    # A mismatch is found before anything is created.
    fresh = Neo4jVectorStore(
        EMB,
        graph=graph,
        index_name=f"{tag}_other",
        node_label=f"{tag}Chunk",
        keyword_index_name=f"{tag}_vec",
    )
    with pytest.raises(ConfigError, match="not a full-text index on"):
        await fresh.init_schema()
    # A vector of another size is refused before it reaches the server.
    store = _store(graph, tag)

    class Wrong:
        name = "wrong"

        async def embed(self, text: str) -> list[float]:
            return [1.0] * 7

    store._embedder = Wrong()  # type: ignore[assignment]
    with pytest.raises(ValueError, match="7-dimensional"):
        await store.add([Chunk(content="x")], ids=["w"])
    with pytest.raises(ValueError, match="7 dimensions"):
        await store.search("x")
    # None of the failures wrote anything.
    assert await store.count() == 1
    assert await _tagged_schema(graph, tag) == sorted(
        [f"{tag}_ft", f"{tag}_vec", f"{tag}_vec_id_unique"]
    )


async def test_factories_and_owned_connection(tag: str) -> None:
    kwargs: dict[str, Any] = {
        "url": URL,
        "username": os.environ.get("JEEVES_TEST_NEO4J_USER"),
        "password": os.environ.get("JEEVES_TEST_NEO4J_PASSWORD"),
        "database": os.environ.get("JEEVES_TEST_NEO4J_DATABASE"),
        "index_name": f"{tag}_vec",
        "node_label": f"{tag}Chunk",
    }
    store = await Neo4jVectorStore.from_texts(
        ["alpha", "beta"], embedder=EMB, metadatas=[{"n": 1}, {"n": 2}], ids=["a", "b"], **kwargs
    )
    try:
        assert await store.count() == 2
        assert (await store.search("beta", k=1))[0].chunk.metadata == {"n": 2}
        with pytest.raises(ValueError, match="metadatas length"):
            await Neo4jVectorStore.from_texts(["x"], embedder=EMB, metadatas=[], **kwargs)
        again = await Neo4jVectorStore.from_chunks(
            [Chunk(content="gamma")], embedder=EMB, ids=["c"], **kwargs
        )
        assert await again.count() == 3
        await again.aclose()
        opened = await Neo4jVectorStore.from_existing_index(
            EMB, **{k: v for k, v in kwargs.items() if k != "node_label"}
        )
        assert [r.id for r in await opened.search("gamma", k=1)] == ["c"]
        await opened.aclose()
    finally:
        await store.graph.query(f"MATCH (n:{tag}Chunk) DETACH DELETE n")
        await store.graph.query(f"DROP INDEX {tag}_vec IF EXISTS")
        await store.graph.query(f"DROP CONSTRAINT {tag}_vec_id_unique IF EXISTS")
        assert await _tagged_schema(store.graph, tag) == []
        await store.aclose()
        await store.aclose()  # idempotent


async def test_concurrent_adds_and_searches(graph: Neo4jGraph, tag: str) -> None:
    store = _store(graph, tag, keyword_index_name=f"{tag}_ft")
    results: list[Any] = []

    async def add(batch: int) -> None:
        chunks = [Chunk(content=f"batch {batch} item {i}", metadata={"b": batch}) for i in range(10)]
        # Every batch also rewrites the shared ids.
        chunks += [Chunk(content=f"shared {i}", metadata={"b": batch}) for i in range(3)]
        ids = [f"b{batch}-{i}" for i in range(10)] + ["s0", "s1", "s2"]
        await store.add(chunks, ids=ids)

    async def search(n: int) -> None:
        results.append(await store.search(f"batch {n} item 1", k=3))
        results.append(await store.search("shared 1", k=3, filter={"b": {"$gte": 0}}))
        results.append(await store.search_hybrid("item", k=3))

    async with anyio.create_task_group() as tg:
        for n in range(8):
            tg.start_soon(add, n)
            tg.start_soon(search, n)
    assert await store.count() == 83  # 8 x 10 + the 3 shared ids, no duplicates
    assert len(results) == 24
    for n in range(8):
        assert (await store.search(f"batch {n} item 1", k=1))[0].id == f"b{n}-1"
    assert await _tagged_schema(graph, tag) == sorted(
        [f"{tag}_ft", f"{tag}_vec", f"{tag}_vec_id_unique"]
    )


# ---------------------------------------------------------------------------
# Fact store
# ---------------------------------------------------------------------------

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def _day(n: float) -> datetime:
    return T0 + timedelta(days=n)


def _fact_script() -> list[Fact]:
    """A sequence with supersession, a backfill, two users, the
    anonymous bucket, repeated spellings and awkward text."""
    n = iter(range(1000))

    def fact(user: str | None, s: str, p: str, o: str, start: float, **kw: Any) -> Fact:
        i = next(n)
        return Fact(
            id=f"f{i:03d}",
            user_id=user,
            subject=s,
            predicate=p,
            object=o,
            valid_from=_day(start),
            recorded_at=_day(100) + timedelta(seconds=i),
            **kw,
        )

    return [
        fact("alice", "alice", "works_at", "Acme", 0, confidence=0.9, sources=["ep1", "ep2"]),
        fact("alice", "Acme", "operates_in", "Tokyo", 0),
        fact("alice", "alice", "lives_in", "Paris", 0),
        fact("alice", "alice", "works_at", "Globex", 10),  # supersedes Acme
        fact("alice", "alice", "lives_in", "Lyon", -5),  # backfill: ends at Paris's start
        fact("alice", "Globex", "operates_in", "Berlin", 10),
        fact("alice", "  ACME ", "Founded-By", "Wile E.", 0),  # same node as "Acme"
        fact("alice", "alice", "works_at", "Initech", 20, valid_until=_day(30)),
        fact("alice", "Tokyo", "located_in", "Japan", 0),
        fact("alice", "bob", "knows", "alice", 0),
        fact("alice", "alice", "likes", "alice", 0),  # self-loop
        fact("bob", "alice", "works_at", "Hooli", 0),  # another user's alice
        fact("bob", "bob", "lives_in", "Oslo", 0),
        fact(None, "anon", "works_at", "Nowhere", 0),
        fact(None, "anon", "works_at", "Somewhere", 5),
        fact("alice", "it's", 'quo"te', "back`tick } $x 🎉", 0),
        fact("alice", "alice", "works_at", "Globex", 40),  # same object again: no supersession
    ]


def _fact_key(f: Fact) -> tuple[Any, ...]:
    return (
        f.id,
        f.user_id,
        f.subject,
        f.predicate,
        f.object,
        round(f.confidence, 6),
        f.valid_from,
        f.valid_until,
        f.recorded_at,
        tuple(f.sources),
    )


async def _fact_stores(
    graph: Neo4jGraph, tag: str, embedder: Any = None
) -> tuple[Neo4jFactStore, InMemoryFactStore]:
    store = Neo4jFactStore(
        graph, embedder=embedder, entity_label=f"{tag}Entity", relationship_type=f"{tag}FACT"
    )
    return store, InMemoryFactStore(embedder=embedder)


@pytest.mark.filterwarnings("ignore::loomflow.core.context.IsolationWarning")
@pytest.mark.parametrize("embedded", [False, True], ids=["tokens", "embeddings"])
async def test_fact_store_matches_the_in_memory_store(
    graph: Neo4jGraph, tag: str, embedded: bool
) -> None:
    store, mem = await _fact_stores(graph, tag, EMB if embedded else None)
    script = _fact_script()
    for fact in script[:8]:
        assert await store.append(fact) == await mem.append(fact) == fact.id
    assert await store.append_many(script[8:]) == await mem.append_many(script[8:])

    async def same(call: Callable[[Any], Any], *, ordered: bool = True) -> list[Fact]:
        ours, theirs = await call(store), await call(mem)
        a, b = [_fact_key(f) for f in ours], [_fact_key(f) for f in theirs]
        assert (a == b) if ordered else (sorted(a) == sorted(b)), (ours, theirs)
        return list(ours)

    # Everything, including the intervals supersession closed.
    everything = await same(lambda s: s.all_facts(), ordered=False)
    assert len(everything) == len(script)
    by_id = {f.id: f for f in everything}
    assert by_id["f000"].valid_until == _day(10)  # Acme closed by Globex
    assert by_id["f004"].valid_until == _day(0)  # the backfilled Lyon ends where Paris starts
    assert by_id["f003"].valid_until == _day(20)  # Globex closed by Initech
    assert by_id["f016"].valid_until is None
    assert by_id["f011"].valid_until is None  # bob's alice untouched by alice's facts
    assert by_id["f000"].sources == ["ep1", "ep2"] and by_id["f000"].confidence == 0.9
    assert by_id["f006"].predicate == "founded_by" and by_id["f006"].subject == "  ACME "
    assert by_id["f013"].valid_until == _day(5) and by_id["f013"].user_id is None

    queries: list[dict[str, Any]] = [
        {"user_id": "alice", "limit": 100},
        {"user_id": "alice"},  # default limit
        {"user_id": "alice", "limit": 3},
        {"user_id": "bob", "limit": 100},
        {"user_id": None, "limit": 100},
        {"user_id": "nobody", "limit": 100},
        {"user_id": "alice", "subject": "alice", "limit": 100},
        {"user_id": "alice", "subject": "Alice", "limit": 100},  # subjects are exact
        {"user_id": "alice", "subject": "alice", "predicate": "works_at", "limit": 100},
        {"user_id": "alice", "predicate": "Works-At", "limit": 100},  # normalised
        {"user_id": "alice", "predicate": "worksAt", "object_": "Globex", "limit": 100},
        {"user_id": "alice", "object_": "alice", "limit": 100},
        {"user_id": "alice", "subject": "it's", "limit": 100},
        {"user_id": "alice", "object_": "back`tick } $x 🎉", "limit": 100},
        {"user_id": "alice", "valid_at": _day(5), "limit": 100},
        {"user_id": "alice", "valid_at": _day(10), "limit": 100},  # half-open intervals
        {"user_id": "alice", "valid_at": _day(25), "subject": "alice", "limit": 100},
        {"user_id": "alice", "valid_at": _day(-3), "limit": 100},
        {"user_id": "alice", "valid_at": _day(-30), "limit": 100},
        {"user_id": "alice", "valid_at": datetime(2024, 1, 6), "limit": 100},  # naive = UTC
        {"user_id": None, "valid_at": _day(7), "limit": 100},
        {"user_id": "bob", "subject": "alice", "limit": 100},
    ]
    for kwargs in queries:
        await same(lambda s, kw=kwargs: s.query(**kw))
    assert [f.object for f in await store.query(user_id="alice", subject="alice",
                                                predicate="works_at", valid_at=_day(15))] == [
        "Globex"
    ]

    for user in ("alice", "bob", None, "nobody"):
        assert await store.count(user_id=user) == await mem.count(user_id=user)
    assert await store.count(user_id="alice") == 13

    for text, kwargs in [
        ("where does alice work?", {"user_id": "alice", "limit": 4}),
        ("alice works_at Globex", {"user_id": "alice", "limit": 2}),
        ("alice works_at Hooli", {"user_id": "bob", "limit": 5}),
        ("alice works_at Hooli", {"user_id": "alice", "limit": 50}),
        ("anon works_at Somewhere", {"user_id": None, "limit": 5}),
        ("alice works_at Acme", {"user_id": "alice", "limit": 3, "valid_at": _day(5)}),
        ("tokyo japan", {"user_id": "alice", "limit": 5}),
        ("nothing matches zzzz", {"user_id": "alice", "limit": 5}),
        ("anything", {"user_id": "nobody", "limit": 5}),
    ]:
        if embedded:
            await same(lambda s, t=text, kw=kwargs: s.recall_text(t, **kw))
        else:
            # Without an embedder the ranking is token overlap, where
            # ties are common: compare the full, untruncated result as
            # a set. (The in-memory store raises TypeError when two
            # facts tie on overlap and length — it then compares the
            # Fact objects — so those queries have no reference.)
            wide = {**kwargs, "limit": 100}
            ours = await store.recall_text(text, **wide)
            assert all(f.user_id == kwargs["user_id"] for f in ours)
            try:
                theirs = await mem.recall_text(text, **wide)
            except TypeError:
                continue
            assert sorted(_fact_key(f) for f in ours) == sorted(_fact_key(f) for f in theirs)
    if not embedded:
        assert [f.object for f in await store.recall_text("tokyo japan", user_id="alice")][0] in (
            "Japan",
            "Tokyo",
        )
        assert await store.recall_text("zzzz", user_id="alice") == []
        newest = await store.recall_text("the of and", user_id="alice", limit=2)
        assert [f.id for f in newest] == ["f016", "f015"]  # no tokens: most recent
    assert [f.user_id for f in await store.recall_text("alice works_at Hooli", user_id="bob")][
        0
    ] == "bob"

    # recall_graph works unchanged on the store, and agrees.
    for text, kwargs in [
        ("where does alice's employer operate?", {"user_id": "alice"}),
        ("acme", {"user_id": "alice", "hops": 3, "limit": 50}),
        ("alice", {"user_id": "alice", "valid_at": _day(5), "limit": 50}),
        ("alice", {"user_id": "bob"}),
        ("anon", {"user_id": None}),
    ]:
        ours_paths = await recall_graph(store, text, **kwargs)
        their_paths = await recall_graph(mem, text, **kwargs)
        assert [p.render() for p in ours_paths] == [p.render() for p in their_paths]
    assert any(
        p.render() == "alice —works_at→ globex —operates_in→ berlin"
        for p in await recall_graph(store, "alice", user_id="alice", limit=50)
    )

    # delete(before=) removes only older facts of that user…
    cut = _day(100) + timedelta(seconds=5)
    assert await store.delete(user_id="alice", before=cut) == await mem.delete(
        user_id="alice", before=cut
    ) == 5
    await same(lambda s: s.all_facts(), ordered=False)
    # …and delete() the whole partition, entities included.
    assert await store.delete(user_id="alice") == await mem.delete(user_id="alice") == 8
    assert await store.delete(user_id="alice") == 0
    remaining = await same(lambda s: s.all_facts(), ordered=False)
    assert {f.user_id for f in remaining} == {"bob", None}
    assert await graph.query(
        f"MATCH (e:{tag}Entity) WHERE e.partition = 'alice' RETURN count(e) AS n"
    ) == [{"n": 0}]
    assert await store.delete(user_id=None) == await mem.delete(user_id=None) == 2
    assert await store.count(user_id="bob") == 2


async def test_fact_store_native_traversal(graph: Neo4jGraph, tag: str) -> None:
    store, _ = await _fact_stores(graph, tag)
    script = _fact_script()
    await store.append_many(script)
    alice = [f for f in await store.all_facts() if f.user_id == "alice"]
    reference = FactGraph.from_facts(alice)

    def rendered(paths: list[Any]) -> list[str]:
        return sorted(p.render() for p in paths)

    cases: list[dict[str, Any]] = [
        {"seeds": ["alice"], "hops": 1},
        {"seeds": ["alice"], "hops": 2},
        {"seeds": ["Alice ", "ACME"], "hops": 3},
        {"seeds": ["tokyo"], "hops": 4},
        {"seeds": ["alice"], "hops": 2, "valid_at": _day(5)},
        {"seeds": ["alice"], "hops": 2, "valid_at": _day(25)},
        {"seeds": ["alice"], "hops": 3, "valid_at": _day(-3)},
        {"seeds": ["nobody"], "hops": 2},
        {"seeds": ["alice"], "hops": 0},
    ]
    for case in cases:
        seeds = case.pop("seeds")
        ours = await store.traverse(seeds, user_id="alice", limit=1000, **case)
        theirs = reference.traverse(seeds, limit=1000, **case)
        assert rendered(ours) == rendered(theirs), (seeds, case)
        # Same ranking rule: shortest first.
        assert [len(p.edges) for p in ours] == sorted(len(p.edges) for p in ours)
        for path in ours:
            assert len(set(path.nodes)) == len(path.nodes)  # simple paths
            assert all(f.user_id == "alice" for f in path.facts)
    two_hop = await store.traverse("alice", user_id="alice", hops=2, limit=1000)
    assert "alice —works_at→ globex —operates_in→ berlin" in rendered(two_hop)
    assert "alice ←knows— bob" in rendered(two_hop)
    # Superseded employers are not walked now, but are at the time.
    assert not any("acme" in p.render() and "works_at" in p.render() for p in two_hop)
    then = await store.traverse("alice", user_id="alice", hops=2, valid_at=_day(5), limit=1000)
    assert "alice —works_at→ acme —operates_in→ tokyo" in rendered(then)
    assert len(await store.traverse("alice", user_id="alice", hops=3, limit=2)) == 2
    # Another user's graph is another graph.
    assert rendered(await store.traverse("alice", user_id="bob", hops=3)) == [
        "alice —works_at→ hooli"
    ]
    assert await store.traverse("alice", user_id="carol") == []
    with pytest.raises(ValueError):
        await store.traverse("alice", hops="2")  # type: ignore[arg-type]

    for direction in ("out", "in", "both"):
        for valid_at in (None, _day(5)):
            ours_edges = await store.neighbors(
                "ALICE", user_id="alice", direction=direction, valid_at=valid_at
            )
            their_edges = reference.neighbors("alice", direction=direction, valid_at=valid_at)
            assert [(e.render(), e.fact.id) for e in ours_edges] == [
                (e.render(), e.fact.id) for e in their_edges
            ]
    assert [e.fact.id for e in await store.neighbors("alice", user_id="alice", limit=2)] == [
        "f016",
        "f010",
    ]
    assert await store.neighbors("alice", user_id="carol") == []
    with pytest.raises(ValueError):
        await store.neighbors("alice", direction="sideways")


async def test_fact_store_upsert_connect_and_concurrency(graph: Neo4jGraph, tag: str) -> None:
    store, mem = await _fact_stores(graph, tag, EMB)
    await store.init_schema()
    await store.init_schema()  # idempotent
    assert len(await _tagged_schema(graph, tag)) == 3
    assert len(store.schema_cypher()) == 3

    # The same id again replaces the fact (endpoints included).
    first = Fact(id="same", user_id="u", subject="a", predicate="p", object="b")
    second = first.model_copy(update={"subject": "c", "object": "d", "confidence": 0.5})
    for s in (store, mem):
        await s.append(first)
        await s.append(second)
    assert [_fact_key(f) for f in await store.all_facts()] == [
        _fact_key(f) for f in await mem.all_facts()
    ]
    assert await store.count(user_id="u") == 1

    # Concurrent appends about one subject: exactly one stays open.
    facts = [
        Fact(
            user_id="race",
            subject="svc",
            predicate="status",
            object=f"state-{i}",
            valid_from=_day(i),
            recorded_at=_day(200 + i),
        )
        for i in range(12)
    ]
    async with anyio.create_task_group() as tg:
        for fact in facts:
            tg.start_soon(store.append, fact)
    stored = await store.query(user_id="race", limit=100)
    assert len(stored) == 12
    open_now = [f for f in stored if f.valid_until is None]
    assert [f.object for f in open_now] == ["state-11"]
    for f in stored:
        if f.valid_until is not None:
            assert f.valid_until == f.valid_from + timedelta(days=1)
    assert len(await store.query(user_id="race", valid_at=_day(4.5), limit=100)) == 1

    # connect() opens (and closes) its own connection and makes the schema.
    own = await Neo4jFactStore.connect(
        URL,  # type: ignore[arg-type]
        username=os.environ.get("JEEVES_TEST_NEO4J_USER"),
        password=os.environ.get("JEEVES_TEST_NEO4J_PASSWORD"),
        database=os.environ.get("JEEVES_TEST_NEO4J_DATABASE"),
        entity_label=f"{tag}Entity",
        relationship_type=f"{tag}FACT",
    )
    try:
        assert await own.count(user_id="race") == 12
        # A memory backend carries it like any other fact store.
        memory = InMemoryMemory()
        memory.facts = own
        assert await memory.facts.count(user_id="race") == 12
    finally:
        await own.aclose()
    await store.aclose()  # a shared graph is left open
    assert await graph.query("RETURN 1 AS x") == [{"x": 1}]


# ---------------------------------------------------------------------------
# Checkpointer
# ---------------------------------------------------------------------------


async def test_checkpointer_round_trip(graph: Neo4jGraph, tag: str) -> None:
    store = Neo4jCheckpointer(graph, label=f"{tag}Checkpoint")
    assert isinstance(store, WorkflowCheckpointer)
    assert await store.load("missing") is None
    await store.delete("missing")
    blob = bytes(range(256)) * 400  # ~100 kB, every byte value
    await store.save("workflow:a:1", blob)
    await store.save("we`ird } key'\"", b"")
    loaded = await store.load("workflow:a:1")
    assert loaded == blob and isinstance(loaded, bytes)
    assert await store.load("we`ird } key'\"") == b""
    await store.save("workflow:a:1", b"replaced")
    assert await store.load("workflow:a:1") == b"replaced"
    assert await store.keys() == ["we`ird } key'\"", "workflow:a:1"]
    await store.delete("workflow:a:1")
    assert await store.load("workflow:a:1") is None and await store.keys() == ["we`ird } key'\""]
    await store.aclose()  # a shared graph is left open
    assert await graph.query("RETURN 1 AS x") == [{"x": 1}]


async def test_workflow_resumes_from_a_neo4j_checkpoint(graph: Neo4jGraph, tag: str) -> None:
    calls: list[str] = []
    failing = {"ship"}

    def node(name: str) -> Any:
        async def run(value: Any) -> Any:
            calls.append(name)
            if name in failing:
                raise RuntimeError(f"{name} crashed")
            return f"{name}({value})"

        run.__name__ = name
        return run

    def chain() -> Workflow:
        return Workflow.chain([node("charge"), node("ship"), node("notify")], name="order")

    first = Neo4jCheckpointer(graph, label=f"{tag}Checkpoint")
    with pytest.raises(RuntimeError, match="ship crashed"):
        await chain().run("o1", session_id="order-1", checkpointer=first)
    assert len(await first.keys()) == 1

    # "A new process": another connection, a rebuilt workflow.
    failing.clear()
    second = Neo4jCheckpointer.connect(
        URL,  # type: ignore[arg-type]
        username=os.environ.get("JEEVES_TEST_NEO4J_USER"),
        password=os.environ.get("JEEVES_TEST_NEO4J_PASSWORD"),
        database=os.environ.get("JEEVES_TEST_NEO4J_DATABASE"),
        label=f"{tag}Checkpoint",
    )
    try:
        result = await chain().run("o1", session_id="order-1", checkpointer=second)
        assert calls == ["charge", "ship", "ship", "notify"]  # charge ran once
        assert result.resumed is True and result.output == "notify(ship(charge(o1)))"
        assert await second.keys() == []  # finished: nothing left behind
    finally:
        await second.aclose()


# ---------------------------------------------------------------------------
# Transactions, an unreachable server, and the sync facade
# ---------------------------------------------------------------------------


async def test_a_transaction_commits_its_statements_together(graph: Neo4jGraph, tag: str) -> None:
    async with graph.transaction() as tx:
        await tx.run(f"CREATE (:{tag}Order {{id: $id}})", {"id": 7})
        seen = await tx.run(f"MATCH (o:{tag}Order) RETURN o.id AS id")
        await tx.run(f"CREATE (:{tag}Line {{order: $id}})", {"id": 7})
        # Not visible outside until the block ends.
        assert await graph.query(f"MATCH (o:{tag}Order) RETURN o.id AS id") == []
    assert seen == [{"id": 7}]
    assert await graph.query(f"MATCH (o:{tag}Order) RETURN o.id AS id") == [{"id": 7}]
    assert await graph.query(f"MATCH (l:{tag}Line) RETURN count(l) AS n") == [{"n": 1}]
    with pytest.raises(GraphError, match="has ended"):
        await tx.run("RETURN 1")


async def test_a_failed_transaction_writes_nothing(graph: Neo4jGraph, tag: str) -> None:
    with pytest.raises(RuntimeError, match="mine"):
        async with graph.transaction() as tx:
            await tx.run(f"CREATE (:{tag}Order {{id: 1}})")
            raise RuntimeError("mine")
    with pytest.raises(CypherError) as caught:
        async with graph.transaction() as tx:
            await tx.run(f"CREATE (:{tag}Order {{id: 2}})")
            await tx.run("THIS IS NOT CYPHER")
    assert "SyntaxError" in (caught.value.code or "")
    assert await graph.query(f"MATCH (o:{tag}Order) RETURN count(o) AS n") == [{"n": 0}]


async def test_a_cancelled_transaction_rolls_back(graph: Neo4jGraph, tag: str) -> None:
    with anyio.move_on_after(0.3):
        async with graph.transaction() as tx:
            await tx.run(f"CREATE (:{tag}Order {{id: 3}})")
            await anyio.sleep(30)
    assert await graph.query(f"MATCH (o:{tag}Order) RETURN count(o) AS n") == [{"n": 0}]


async def test_transaction_rows_are_plain_and_limited(graph: Neo4jGraph, tag: str) -> None:
    async with graph.transaction() as tx:
        rows = await tx.run(f"CREATE (n:{tag}Thing {{name: 'a'}}) RETURN n")
        assert rows[0]["n"]["properties"] == {"name": "a"}
        assert len(await tx.run("UNWIND range(1, 50) AS i RETURN i", limit=5)) == 5
        with pytest.raises(CypherError, match="empty"):
            await tx.run("  ")


async def test_an_unreachable_server_raises_graph_unavailable() -> None:
    down = Neo4jGraph("bolt://127.0.0.1:1", username="neo4j", password="x")
    try:
        for read_only in (False, True):
            with pytest.raises(GraphUnavailable) as caught:
                await down.query("RETURN 1", read_only=read_only)
            assert isinstance(caught.value, GraphError)
            assert type(caught.value.__cause__).__name__ == "ServiceUnavailable"
        with pytest.raises(GraphUnavailable):
            async with down.transaction() as tx:
                await tx.run("RETURN 1")
        store = Neo4jVectorStore(EMB, graph=down, index_name="x_vec", node_label="XChunk")
        with pytest.raises(GraphUnavailable):
            await store.count()
    finally:
        await down.aclose()


async def test_wrong_credentials_are_a_cypher_error() -> None:
    wrong = Neo4jGraph(URL, username="neo4j", password="definitely-not-the-password")
    try:
        with pytest.raises(CypherError) as caught:
            await wrong.query("RETURN 1")
        assert "Security" in (caught.value.code or "")
        assert not isinstance(caught.value, GraphUnavailable)
    finally:
        await wrong.aclose()


def _sync_connect() -> SyncNeo4jGraph:
    return SyncNeo4jGraph(
        URL,
        username=os.environ.get("JEEVES_TEST_NEO4J_USER"),
        password=os.environ.get("JEEVES_TEST_NEO4J_PASSWORD"),
        database=os.environ.get("JEEVES_TEST_NEO4J_DATABASE"),
    )


def _sync_scenario(tag: str) -> dict[str, Any]:
    """Everything a non-async caller does, from a plain thread."""
    out: dict[str, Any] = {}
    with _sync_connect() as db:
        out["version"] = db.verify().version
        try:
            with db.transaction() as tx:
                tx.run(f"CREATE (:{tag}Order {{id: 1}})")
                tx.run(f"CREATE (:{tag}Order {{id: 2}})")
            out["committed"] = db.query(f"MATCH (o:{tag}Order) RETURN count(o) AS n")
            try:
                with db.transaction() as tx:
                    tx.run(f"CREATE (:{tag}Order {{id: 3}})")
                    raise RuntimeError("mine")
            except RuntimeError as exc:
                out["raised"] = str(exc)
            out["after_rollback"] = db.query(f"MATCH (o:{tag}Order) RETURN count(o) AS n")
            try:
                db.query(f"CREATE (:{tag}Bad)", read_only=True)
            except CypherNotReadOnly:
                out["guard"] = True
            store = Neo4jVectorStore(
                EMB, graph=db.graph, index_name=f"{tag}_svec", node_label=f"{tag}SChunk"
            )
            db.run(store.add([Chunk(content="graph database"), Chunk(content="tea")], ids=["1", "2"]))
            out["hits"] = [r.id for r in db.run(store.search("graph database", k=1))]
            out["schema"] = f"{tag}Order" in db.schema_text(refresh=True)

            def worker(i: int) -> int:
                return int(db.query("RETURN $i AS i", {"i": i})[0]["i"])

            threads: list[threading.Thread] = []
            results: list[int] = []
            for i in range(8):
                t = threading.Thread(target=lambda i=i: results.append(worker(i)))
                threads.append(t)
                t.start()
            for t in threads:
                t.join(30)
            out["threads"] = sorted(results)
        finally:
            db.query(
                "MATCH (n) WHERE any(l IN labels(n) WHERE l STARTS WITH $tag) DETACH DELETE n",
                {"tag": tag},
            )
            for row in db.query(
                "SHOW CONSTRAINTS YIELD name WHERE name CONTAINS $tag RETURN name", {"tag": tag}
            ):
                db.query(f"DROP CONSTRAINT `{row['name']}` IF EXISTS")
            for row in db.query(
                "SHOW INDEXES YIELD name WHERE name CONTAINS $tag RETURN name", {"tag": tag}
            ):
                db.query(f"DROP INDEX `{row['name']}` IF EXISTS")
    try:
        db.query("RETURN 1")
    except GraphError as exc:
        out["closed"] = str(exc)
    return out


async def test_the_sync_facade_from_a_plain_thread(tag: str) -> None:
    out = await anyio.to_thread.run_sync(_sync_scenario, tag)
    assert out["version"] >= (5, 18, 0)
    assert out["committed"] == [{"n": 2}]
    assert out["raised"] == "mine"
    assert out["after_rollback"] == [{"n": 2}]
    assert out["guard"] is True
    assert out["hits"] == ["1"]
    assert out["schema"] is True
    assert out["threads"] == list(range(8))
    assert "closed" in out["closed"]


async def test_the_sync_facade_refuses_to_block_an_event_loop() -> None:
    db = await anyio.to_thread.run_sync(_sync_connect)
    try:
        with pytest.raises(GraphError, match="running event loop"):
            db.query("RETURN 1")
    finally:
        await anyio.to_thread.run_sync(db.close)
