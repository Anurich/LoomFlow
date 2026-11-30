"""Neo4j backends without a driver or a server.

Everything here runs with the ``neo4j`` package absent: the pure
helpers (identifiers, Lucene escaping, filter → Cypher, scores, value
conversion, the read-only decision) are tested directly, and
:class:`Neo4jGraph` is driven through a fake driver. The behaviour
against a real server is in ``test_neo4j_live.py``.
"""

from __future__ import annotations

import builtins
import json
import sys
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from loomflow.core.errors import ConfigError, LoomError
from loomflow.graphdb import (
    CypherError,
    CypherNotReadOnly,
    CypherTimeout,
    GraphUnavailable,
    Neo4jGraph,
    ServerInfo,
    Triple,
)
from loomflow.graphdb import neo4j as graph_module
from loomflow.graphdb._cypher import (
    check_read_only,
    lucene_query,
    parse_version,
    quote,
    to_plain,
    validate_identifier,
)
from loomflow.loader.base import Chunk
from loomflow.memory import FactStore, Neo4jFactStore
from loomflow.memory.embedder import HashEmbedder
from loomflow.vectorstore import Neo4jVectorStore, VectorStore
from loomflow.vectorstore._filter import FilterError, evaluate_filter
from loomflow.vectorstore._neo4j_filter import (
    Untranslatable,
    flatten_metadata,
    search_predicate,
    translate_filter,
)
from loomflow.vectorstore.neo4j import contract_score
from loomflow.workflow import Neo4jCheckpointer, WorkflowCheckpointer

pytestmark = pytest.mark.anyio

EMB = HashEmbedder(dimensions=8)


# ---------------------------------------------------------------------------
# Identifiers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["Chunk", "_x", "a1_b2", "loomflow_vectors", "x" * 63])
def test_plain_identifiers_pass(name: str) -> None:
    assert validate_identifier(name, "label") == name
    assert quote(name) == f"`{name}`"


@pytest.mark.parametrize(
    "name",
    [
        "",
        "1abc",
        "has space",
        "back`tick",
        "quo'te",
        'quo"te',
        "semi;colon",
        "a.b",
        "a-b",
        "brace}",
        "Chunk`) DETACH DELETE (n",
        "x" * 64,
        "ünïcode",
        "new\nline",
        None,
        7,
        ["Chunk"],
    ],
)
def test_other_identifiers_are_rejected(name: Any) -> None:
    with pytest.raises(ConfigError, match="invalid node label"):
        validate_identifier(name, "node label")


def test_quote_doubles_backticks() -> None:
    assert quote("weird type`x") == "`weird type``x`"
    assert quote("metadata.year") == "`metadata.year`"


def test_every_configurable_name_is_validated() -> None:
    hostile = "x`) DETACH DELETE (n"
    for field in (
        "index_name",
        "node_label",
        "text_property",
        "embedding_property",
        "id_property",
        "metadata_property",
        "keyword_index_name",
    ):
        with pytest.raises(ConfigError):
            Neo4jVectorStore(EMB, url="bolt://x", **{field: hostile})
    with pytest.raises(ConfigError):
        Neo4jVectorStore(EMB, url="bolt://x", filterable=["ok", hostile])
    with pytest.raises(ConfigError, match="not a string"):
        Neo4jVectorStore(EMB, url="bolt://x", filterable="year")
    graph = Neo4jGraph("bolt://x")
    with pytest.raises(ConfigError):
        Neo4jFactStore(graph, entity_label=hostile)
    with pytest.raises(ConfigError):
        Neo4jFactStore(graph, relationship_type=hostile)
    with pytest.raises(ConfigError):
        Neo4jFactStore(graph, entity_label="E" * 40, relationship_type="R" * 40)  # index names
    with pytest.raises(ConfigError):
        Neo4jCheckpointer(graph, label=hostile)


def test_constructor_argument_checks() -> None:
    with pytest.raises(ConfigError, match="url="):
        Neo4jGraph()
    with pytest.raises(ConfigError, match="token"):
        Neo4jGraph("bolt://x", token="t", username="u")
    with pytest.raises(ConfigError, match="timeout"):
        Neo4jGraph("bolt://x", timeout=0)
    with pytest.raises(ValueError, match="embedder is required"):
        Neo4jVectorStore(None, url="bolt://x")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="similarity"):
        Neo4jVectorStore(EMB, url="bolt://x", similarity="dot")
    with pytest.raises(ConfigError, match="different names"):
        Neo4jVectorStore(EMB, url="bolt://x", text_property="p", embedding_property="p")
    with pytest.raises(ConfigError, match="keyword_index_name must differ"):
        Neo4jVectorStore(EMB, url="bolt://x", index_name="i", keyword_index_name="i")
    with pytest.raises(ValueError, match="does not match the embedder"):
        Neo4jVectorStore(EMB, url="bolt://x", dimension=3)
    with pytest.raises(ValueError, match="positive integer"):
        Neo4jVectorStore(EMB, url="bolt://x", dimension=0)
    with pytest.raises(ConfigError, match="either graph="):
        Neo4jVectorStore(EMB, url="bolt://x", graph=Neo4jGraph("bolt://y"))
    with pytest.raises(ConfigError, match="retrieval_query is empty"):
        Neo4jVectorStore(EMB, url="bolt://x", retrieval_query="  ")
    with pytest.raises(ConfigError, match="url="):
        Neo4jVectorStore(EMB)


def test_protocols_are_satisfied_without_a_driver() -> None:
    graph = Neo4jGraph("bolt://x")
    assert isinstance(Neo4jVectorStore(EMB, graph=graph), VectorStore)
    assert isinstance(Neo4jFactStore(graph), FactStore)
    assert isinstance(Neo4jCheckpointer(graph), WorkflowCheckpointer)
    assert issubclass(CypherNotReadOnly, CypherError) and issubclass(CypherError, LoomError)
    assert issubclass(CypherTimeout, CypherError)


# ---------------------------------------------------------------------------
# Version
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "version"),
    [
        ("5.18.0", (5, 18, 0)),
        ("5.26", (5, 26, 0)),
        ("5.27-aura", (5, 27, 0)),
        ("2025.01.0", (2025, 1, 0)),
        ("2026.10.2", (2026, 10, 2)),
        (" 5.23.1-SNAPSHOT ", (5, 23, 1)),
    ],
)
def test_parse_version(text: str, version: tuple[int, int, int]) -> None:
    assert parse_version(text) == version


def test_unparseable_version_is_an_error() -> None:
    with pytest.raises(ConfigError, match="unrecognised Neo4j version"):
        parse_version("latest")


def test_feature_switches_follow_the_version() -> None:
    old, mid, new = ServerInfo((5, 18, 0)), ServerInfo((5, 26, 0)), ServerInfo((2026, 1, 0))
    assert (old.search_clause, old.dynamic_labels) == (False, False)
    assert (mid.search_clause, mid.dynamic_labels) == (False, True)
    assert (new.search_clause, new.dynamic_labels) == (True, True)
    assert ServerInfo((2025, 12, 9)).search_clause is False


# ---------------------------------------------------------------------------
# Lucene
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hello world", "hello world"),
        ("  spaced \t out\n", "spaced out"),
        ("", ""),
        ("   ", ""),
        ("title:secret", "title\\:secret"),
        ("wild* ca?d fuzzy~2 boost^3", "wild\\* ca\\?d fuzzy\\~2 boost\\^3"),
        ('"phrase" (group) [a TO b] {x}', '\\"phrase\\" \\(group\\) \\[a TO b\\] \\{x\\}'),
        ("a && b || !c", "a \\&\\& b \\|\\| \\!c"),
        ("+must -not", "\\+must \\-not"),
        ("path/to\\file", "path\\/to\\\\file"),
        ("cats AND dogs OR NOT birds", "cats and dogs or not birds"),
        ("ANDroid ORacle", "ANDroid ORacle"),
        ("*:*", "\\*\\:\\*"),
        ("o'reilly", "o'reilly"),
        ("héllo 日本語 🎉", "héllo 日本語 🎉"),
    ],
)
def test_lucene_query_escapes_syntax(text: str, expected: str) -> None:
    assert lucene_query(text) == expected


def test_lucene_query_caps_the_number_of_terms() -> None:
    assert len(lucene_query("word " * 5000).split()) == 512  # Lucene allows 1024 clauses


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def test_cosine_scores_are_converted_back_to_the_contract() -> None:
    # Neo4j reports (1 + cos) / 2.
    assert contract_score(1.0, "cosine") == 1.0
    assert contract_score(0.5, "cosine") == 0.0
    assert contract_score(0.0, "cosine") == -1.0
    assert contract_score(0.9, "cosine") == pytest.approx(0.8)
    # Float32 noise can't push a score out of range.
    assert contract_score(1.0000001, "cosine") == 1.0
    assert contract_score(-0.0000001, "cosine") == -1.0


def test_euclidean_scores_are_neo4j_s_own() -> None:
    assert contract_score(0.2, "euclidean") == 0.2
    assert contract_score(1.0, "euclidean") == 1.0


# ---------------------------------------------------------------------------
# Metadata layout
# ---------------------------------------------------------------------------


def test_flatten_metadata_keeps_native_values_and_lists_the_rest() -> None:
    props = flatten_metadata(
        {
            "s": "text",
            "i": 3,
            "f": 1.5,
            "b": False,
            "none": None,
            "tags": ["a", "b"],
            "empty": [],
            "ints": [1, 2],
            "mixed": [1, "a"],
            "int_float": [1, 2.5],
            "bool_int": [True, 1],
            "with_none": [1, None],
            "nested": {"a": 1},
            "lists": [[1], [2]],
            "huge": 2**63,
            "nan": float("nan"),
            "nul\x00key": "v",
            "we`ird } key": 1,
        },
        "metadata",
    )
    assert props["metadata#keys"] == [
        "s", "i", "f", "b", "none", "tags", "empty", "ints", "mixed", "int_float",
        "bool_int", "with_none", "nested", "lists", "huge", "nan", "nul\x00key",
        "we`ird } key",
    ]  # fmt: skip
    assert props["metadata#opaque"] == [
        "mixed", "int_float", "bool_int", "with_none", "nested", "lists", "huge", "nan",
        "nul\x00key",
    ]  # fmt: skip
    native = {k: v for k, v in props.items() if k.startswith("metadata.")}
    assert native == {
        "metadata.s": "text",
        "metadata.i": 3,
        "metadata.f": 1.5,
        "metadata.b": False,
        "metadata.tags": ["a", "b"],
        "metadata.empty": [],
        "metadata.ints": [1, 2],
        "metadata.we`ird } key": 1,
    }


def test_metadata_keys_cannot_collide_with_the_store_s_properties() -> None:
    store = Neo4jVectorStore(EMB, url="bolt://x")
    chunk = Chunk(
        content="body",
        metadata={"id": "evil", "text": "evil", "embedding": [9], "metadata": "evil", 7: "int key"},
    )
    props = store._node_properties("real-id", chunk, ())
    assert props["id"] == "real-id" and props["text"] == "body"
    assert json.loads(props["metadata"]) == {
        "id": "evil",
        "text": "evil",
        "embedding": [9],
        "metadata": "evil",
        "7": "int key",
    }
    assert props["metadata.id"] == "evil" and props["metadata.metadata"] == "evil"
    assert "embedding" not in props  # set from the embedder, never from metadata
    # Reserved names are plain identifiers; derived ones never are.
    derived = [k for k in props if k not in ("id", "text", "metadata")]
    assert derived and all("." in k or "#" in k for k in derived)


def test_filterable_keys_take_scalars_only() -> None:
    store = Neo4jVectorStore(EMB, url="bolt://x", filterable=["year"])
    store._node_properties("a", Chunk(content="x", metadata={"year": 2020}), ("year",))
    store._node_properties("a", Chunk(content="x", metadata={"year": None}), ("year",))
    store._node_properties("a", Chunk(content="x", metadata={}), ("year",))
    for bad in ([2020], {"y": 1}, 2**70):
        with pytest.raises(ValueError, match="filterable"):
            store._node_properties("a", Chunk(content="x", metadata={"year": bad}), ("year",))


# ---------------------------------------------------------------------------
# Filter → Cypher
# ---------------------------------------------------------------------------


def _translate(flt: dict[str, Any]) -> tuple[str, dict[str, Any], list[str]]:
    return translate_filter(flt, metadata_property="metadata")


def test_translate_equality_is_element_wise_and_never_null() -> None:
    where, params, keys = _translate({"source": "a.pdf"})
    assert where == "(coalesce($f1 IN ([] + node[$f0]), false))"
    assert params == {"f0": "metadata.source", "f1": "a.pdf"}
    assert keys == ["source"]


def test_translate_none_matches_a_missing_value() -> None:
    assert _translate({"k": None})[0] == "(node[$f0] IS NULL)"
    assert _translate({"k": {"$ne": None}})[0] == "((NOT (node[$f0] IS NULL)))"
    where, params, _ = _translate({"k": {"$in": [None, 1]}})
    assert where == (
        "(((coalesce(any(x IN ([] + node[$f0]) WHERE x IN $f1), false) OR node[$f0] IS NULL)))"
    )
    assert params["f1"] == [1]


def test_translate_operators() -> None:
    where, params, keys = _translate(
        {"year": {"$gte": 2020, "$lt": 2023}, "tag": ["a", "b"], "n": {"$nin": [1]}}
    )
    assert where == (
        "((coalesce(node[$f0] >= $f1, false) AND coalesce(node[$f0] < $f2, false)) AND "
        "(coalesce(any(x IN ([] + node[$f3]) WHERE x IN $f4), false)) AND "
        "(NOT (coalesce(any(x IN ([] + node[$f5]) WHERE x IN $f6), false))))"
    )
    assert params == {
        "f0": "metadata.year",
        "f1": 2020,
        "f2": 2023,
        "f3": "metadata.tag",
        "f4": ["a", "b"],
        "f5": "metadata.n",
        "f6": [1],
    }
    assert keys == ["year", "tag", "n"]


def test_translate_exists_uses_the_key_list() -> None:
    where, params, _ = _translate({"k": {"$exists": True}})
    assert where == "((coalesce($f1 IN node.`metadata#keys`, false)))"
    assert params == {"f0": "metadata.k", "f1": "k"}
    assert _translate({"k": {"$exists": False}})[0] == (
        "((NOT coalesce($f1 IN node.`metadata#keys`, false)))"
    )


def test_translate_logic() -> None:
    where, params, keys = _translate(
        {"$or": [{"a": 1}, {"$and": [{"b": 2}, {"$not": {"c": 3}}]}], "$and": [], "d": None}
    )
    assert where == (
        "(((coalesce($f1 IN ([] + node[$f0]), false)) OR "
        "(((coalesce($f3 IN ([] + node[$f2]), false)) AND "
        "(NOT (coalesce($f5 IN ([] + node[$f4]), false)))))) AND true AND node[$f6] IS NULL)"
    )
    assert keys == ["a", "b", "c", "d"]
    assert _translate({"$or": []})[0] == "(false)"
    assert _translate({})[0] == "true"


def test_translate_ordering_against_a_non_orderable_operand_is_false() -> None:
    for operand in (None, True, [1], {"a": 1}):
        assert _translate({"k": {"$gt": operand}})[0] == "((false))"
    assert _translate({"k": {"$in": []}})[0] == "((false))"
    assert _translate({"k": {"$nin": []}})[0] == "((NOT false))"
    assert _translate({"k": []})[0] == "(false)"


def test_keys_and_operands_are_always_parameters() -> None:
    hostile = "x'] OR true WITH node MATCH (m) DETACH DELETE m //"
    for flt in (
        {hostile: hostile},
        {hostile: {"$in": [hostile]}},
        {hostile: {"$gt": hostile}},
        {hostile: {"$exists": True}},
        {"$or": [{hostile: {"$ne": hostile}}]},
    ):
        where, params, keys = _translate(flt)
        assert "DETACH" not in where and "'" not in where
        assert keys == [hostile]
        assert f"metadata.{hostile}" in params.values()
    where, params = search_predicate(  # type: ignore[misc]
        {"year": hostile}, filterable=["year"], metadata_property="metadata"
    )
    assert where == "node.`metadata.year` = $f0" and params == {"f0": hostile}


@pytest.mark.parametrize(
    "flt",
    [
        {"k": {"$eq": [1, 2]}},
        {"k": {"a": 1}},
        {"k": {"$in": [[1], 2]}},
        {"k": 2**63},
        {"k": {"$gt": 2**70}},
        {"k": float("nan")},
        {"k": {"$lt": float("inf")}},
        {"k": {"$gt": "\uffff"}},
        {"k": {"$lte": "a\U0001f389"}},
        {"nul\x00key": 1},
        {"$not": {"k": {"$ne": (1, 2)}}},
    ],
)
def test_filters_cypher_cannot_decide_are_left_to_python(flt: dict[str, Any]) -> None:
    with pytest.raises(Untranslatable):
        _translate(flt)
    evaluate_filter(flt, {})  # still a valid filter


@pytest.mark.parametrize(
    "flt",
    [
        {"$bogus": 1},
        {"k": {"$regex": "x"}},
        {"$and": {"k": 1}},
        {"$or": "x"},
        {"$not": [1]},
        {"k": {"$in": 5}},
        {"k": {"$nin": "x"}},
    ],
)
def test_malformed_filters_raise_like_the_evaluator(flt: dict[str, Any]) -> None:
    with pytest.raises(FilterError):
        _translate(flt)
    with pytest.raises(FilterError):
        evaluate_filter(flt, {"k": 1})


def _pushed(flt: dict[str, Any], filterable: Any = ("year", "cat", "flag")) -> Any:
    return search_predicate(flt, filterable=filterable, metadata_property="metadata")


def test_search_predicate_for_what_the_index_can_filter() -> None:
    assert _pushed({"year": 2020}) == ("node.`metadata.year` = $f0", {"f0": 2020})
    assert _pushed({"year": {"$gte": 2020, "$lt": 2023}, "cat": "a"}) == (
        "node.`metadata.year` >= $f0 AND node.`metadata.year` < $f1 "
        "AND node.`metadata.cat` = $f2",
        {"f0": 2020, "f1": 2023, "f2": "a"},
    )
    assert _pushed({"$and": [{"cat": ["a", "b"]}, {"flag": {"$ne": None}}, {"year": None}]}) == (
        "node.`metadata.cat` IN $f0 AND node.`metadata.flag` IS NOT NULL "
        "AND node.`metadata.year` IS NULL",
        {"f0": ["a", "b"]},
    )
    assert _pushed({"cat": {"$gt": "m"}}) == ("node.`metadata.cat` > $f0", {"f0": "m"})


@pytest.mark.parametrize(
    "flt",
    [
        {},
        {"other": 1},  # not declared filterable
        {"year": 2020, "other": 1},
        {"$or": [{"year": 2020}]},
        {"$not": {"year": 2020}},
        {"year": {"$ne": 2020}},
        {"year": {"$nin": [2020]}},
        {"year": {"$exists": True}},
        {"year": {"$in": []}},
        {"year": {"$in": [2020, None]}},
        {"year": {"$gt": 1, "$gte": 2}},  # two lower bounds
        {"year": {"$eq": 1, "$lt": 5}},  # exact + range on one property
        {"$and": [{"year": 1}, {"year": 2}]},
        {"year": {"$gt": True}},
        {"year": {"$gt": None}},
        {"year": [[1]]},
        {"year": {"a": 1}},
        {"year": 2**70},
        {"cat": {"$gt": "\uffff"}},
        {"$and": "x"},
    ],
)
def test_search_predicate_declines_the_rest(flt: dict[str, Any]) -> None:
    assert _pushed(flt) is None
    assert _pushed({"year": 2020}, filterable=()) is None


# ---------------------------------------------------------------------------
# Generated search Cypher
# ---------------------------------------------------------------------------


def _vector_store(**kwargs: Any) -> Neo4jVectorStore:
    return Neo4jVectorStore(
        EMB, url="bolt://x", index_name="idx", node_label="Doc", keyword_index_name="ft", **kwargs
    )


def test_ann_cypher_uses_search_where_the_server_has_it() -> None:
    store = _vector_store()
    new = store._ann_cypher(ServerInfo((2026, 1, 0)), None, False)
    assert new.startswith(
        "CYPHER 25 MATCH (node:`Doc`) SEARCH node IN (VECTOR INDEX `idx` FOR $q LIMIT $n) "
        "WITH node, vector.similarity.cosine(node.`embedding`, $q) AS score RETURN "
    )
    assert new.endswith("score AS score ORDER BY score DESC, id")
    assert "queryNodes" not in new
    pushed = store._ann_cypher(ServerInfo((2026, 10, 2)), "node.`metadata.year` = $f0", True)
    assert "FOR $q WHERE node.`metadata.year` = $f0 LIMIT $n)" in pushed
    assert "node.`embedding` AS embedding" in pushed
    old = store._ann_cypher(ServerInfo((5, 26, 0)), None, False)
    assert old.startswith(
        "CALL db.index.vector.queryNodes($index, $n, $q) YIELD node WITH node WHERE node:`Doc` "
    )
    assert "SEARCH" not in old and "CYPHER 25" not in old


def test_exact_cypher_uses_the_index_s_similarity_function() -> None:
    cosine = _vector_store()._exact_cypher("node[$f0] IS NULL", False)
    assert cosine.startswith(
        "MATCH (node:`Doc`) WHERE node.`embedding` IS NOT NULL AND "
        "size(node.`embedding`) = $dimension AND (node[$f0] IS NULL) "
        "WITH node, vector.similarity.cosine(node.`embedding`, $q) AS score "
        "ORDER BY score DESC, node.`id` LIMIT $n RETURN "
    )
    euclid = _vector_store(similarity="euclidean")._exact_cypher(None, False)
    assert "vector.similarity.euclidean(node.`embedding`, $q)" in euclid
    assert "cosine" not in euclid


def test_fulltext_cypher_for_both_server_generations() -> None:
    store = _vector_store()
    assert store._fulltext_cypher(ServerInfo((2026, 1, 0))).startswith(
        "CYPHER 25 MATCH (node:`Doc`) SEARCH node IN (FULLTEXT INDEX `ft` FOR $t LIMIT $n) "
        "SCORE AS score RETURN "
    )
    assert store._fulltext_cypher(ServerInfo((5, 18, 0))).startswith(
        "CALL db.index.fulltext.queryNodes($index, $t, {limit: $n}) YIELD node, score "
        "WITH node, score WHERE node:`Doc` RETURN "
    )


def test_custom_names_are_quoted_everywhere() -> None:
    store = Neo4jVectorStore(
        EMB,
        url="bolt://x",
        index_name="my_index",
        node_label="Passage",
        text_property="body",
        embedding_property="vec",
        id_property="uid",
        metadata_property="meta",
        retrieval_query="RETURN node.body AS text, score, {} AS metadata",
    )
    cypher = store._exact_cypher(None, True)
    for quoted in ("`Passage`", "`body`", "`vec`", "`uid`", "`meta`"):
        assert quoted in cypher
    assert store._retrieval_cypher() == (
        "UNWIND $hits AS hit MATCH (node:`Passage` {`uid`: hit.id}) "
        "WITH node, hit.score AS score, hit.rank AS rank ORDER BY rank "
        "RETURN node.body AS text, score, {} AS metadata"
    )
    assert "meta.year" in store._flat("year")


def test_fact_store_schema_cypher() -> None:
    store = Neo4jFactStore(Neo4jGraph("bolt://x"), entity_label="Thing", relationship_type="SAYS")
    assert store.schema_cypher() == [
        "CREATE CONSTRAINT `loomflow_Thing_SAYS_entity_key` IF NOT EXISTS "
        "FOR (n:`Thing`) REQUIRE (n.partition, n.key) IS UNIQUE",
        "CREATE CONSTRAINT `loomflow_Thing_SAYS_fact_id` IF NOT EXISTS "
        "FOR ()-[r:`SAYS`]-() REQUIRE r.id IS UNIQUE",
        "CREATE INDEX `loomflow_Thing_SAYS_partition_recorded` IF NOT EXISTS "
        "FOR ()-[r:`SAYS`]-() ON (r.partition, r.recorded_at)",
    ]


# ---------------------------------------------------------------------------
# Value conversion
# ---------------------------------------------------------------------------


class _Node(dict):  # type: ignore[type-arg]
    def __init__(self, element_id: str, labels: set[str], props: dict[str, Any]) -> None:
        super().__init__(props)
        self.element_id = element_id
        self.labels = frozenset(labels)


class _Rel(dict):  # type: ignore[type-arg]
    def __init__(self, element_id: str, type_: str, start: Any, end: Any, props: Any) -> None:
        super().__init__(props)
        self.element_id = element_id
        self.type = type_
        self.start_node = start
        self.end_node = end


class _Point(tuple):  # type: ignore[type-arg]
    srid = 4326


class _Temporal:
    def __init__(self, text: str) -> None:
        self._text = text

    def iso_format(self) -> str:
        return self._text


class _Vector:
    def to_native(self) -> list[float]:
        return [0.5, 1.5]


def test_to_plain_converts_graph_values() -> None:
    a = _Node("n1", {"Person", "Admin"}, {"name": "Ada", "embedding": list(range(10))})
    b = _Node("n2", {"Company"}, {"name": "Acme"})
    rel = _Rel("r1", "WORKS_AT", a, b, {"since": _Temporal("2020-01-01")})
    path = SimpleNamespace(nodes=[a, b], relationships=[rel])
    assert to_plain(a, max_list_items=3) == {
        "element_id": "n1",
        "labels": ["Admin", "Person"],
        "properties": {"name": "Ada", "embedding": [0, 1, 2, "... (+7 more)"]},
    }
    assert to_plain(rel) == {
        "element_id": "r1",
        "type": "WORKS_AT",
        "start": "n1",
        "end": "n2",
        "properties": {"since": "2020-01-01"},
    }
    plain_path = to_plain(path)
    assert [n["element_id"] for n in plain_path["nodes"]] == ["n1", "n2"]
    assert plain_path["relationships"][0]["type"] == "WORKS_AT"
    json.dumps(plain_path)


def test_to_plain_converts_scalars_and_containers() -> None:
    when = datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC)
    value = {
        "none": None,
        "flag": True,
        "n": 3,
        "x": 1.5,
        "s": "text",
        "bytes": b"\x00\xff",
        "when": when,
        "day": date(2024, 1, 2),
        "delta": timedelta(seconds=90),
        "neo_time": _Temporal("12:00:00"),
        "point2": _Point((1.0, 2.0)),
        "point3": _Point((1.0, 2.0, 3.0)),
        "vector": _Vector(),
        "nested": [{"a": (1, 2)}, {3}],
        "other": object,
    }
    plain = to_plain(value)
    assert plain["bytes"] == {"base64": "AP8="}
    assert plain["when"] == "2024-01-02T03:04:05+00:00" and plain["day"] == "2024-01-02"
    assert plain["delta"] == 90.0 and plain["neo_time"] == "12:00:00"
    assert plain["point2"] == {"srid": 4326, "x": 1.0, "y": 2.0}
    assert plain["point3"] == {"srid": 4326, "x": 1.0, "y": 2.0, "z": 3.0}
    assert plain["vector"] == [0.5, 1.5]
    assert plain["nested"] == [{"a": [1, 2]}, [3]]
    assert plain["none"] is None and plain["flag"] is True and plain["n"] == 3
    assert isinstance(plain["other"], str)
    json.dumps(plain)
    # Whole by default; cut only when asked.
    assert to_plain(list(range(500))) == list(range(500))
    assert to_plain(list(range(500)), max_list_items=2) == [0, 1, "... (+498 more)"]
    assert to_plain("a long string stays whole", max_list_items=2) == "a long string stays whole"


# ---------------------------------------------------------------------------
# The read-only decision
# ---------------------------------------------------------------------------


def _plan(*operators: str, details: str = "") -> dict[str, Any]:
    """A linear plan: the first operator is the root."""
    node: dict[str, Any] | None = None
    for operator in reversed(operators):
        node = {
            "operatorType": f"{operator}@neo4j",
            "args": {"Details": details},
            "children": [node] if node else [],
        }
    assert node is not None
    return node


def test_a_plain_read_is_allowed() -> None:
    check_read_only("r", _plan("ProduceResults", "Limit", "AllNodesScan"))
    check_read_only("r", _plan("ProduceResults", "ShowIndexes"))
    check_read_only(
        "r", _plan("ProduceResults", "ProcedureCall", details="db.labels() :: (label :: STRING)")
    )
    check_read_only(
        "r",
        _plan(
            "ProduceResults",
            "ProcedureCall",
            details="db.index.vector.queryNodes($autostring_0, $autoint_1, $q) :: (node :: NODE)",
        ),
    )


@pytest.mark.parametrize(
    ("query_type", "reason"),
    [
        ("w", "writes to the graph"),
        ("rw", "writes to the graph"),
        ("s", "schema or administration"),
        (None, "unknown statement type"),
        ("x", "unknown statement type"),
    ],
)
def test_anything_the_server_does_not_type_as_a_read_is_refused(
    query_type: str | None, reason: str
) -> None:
    with pytest.raises(CypherNotReadOnly, match=reason) as err:
        check_read_only(query_type, _plan("ProduceResults", "AllNodesScan"))
    assert reason in err.value.reason and "not read-only" in str(err.value)


@pytest.mark.parametrize(
    ("operator", "reason"),
    [
        ("LoadCSV", "LOAD CSV"),
        ("TransactionForeach", "IN TRANSACTIONS"),
        ("TransactionApply", "IN TRANSACTIONS"),
        ("TerminateTransactions", "TERMINATE TRANSACTIONS"),
        ("ShowTransactions", "SHOW TRANSACTIONS"),
        ("ShowSettings", "SHOW SETTINGS"),
    ],
)
def test_side_effects_the_server_types_as_reads_are_refused(operator: str, reason: str) -> None:
    # Anywhere in the plan, not only at the root.
    with pytest.raises(CypherNotReadOnly, match=reason):
        check_read_only("r", _plan("ProduceResults", "Filter", operator, "Argument"))


def test_a_read_without_a_plan_is_refused() -> None:
    with pytest.raises(CypherNotReadOnly, match="no query plan"):
        check_read_only("r", None)


@pytest.mark.parametrize(
    "details",
    [
        "db.stats.retrieve($autostring_0) :: (section :: STRING, data :: MAP)",
        "db.resampleIndex($autostring_0)",
        "apoc.load.json($autostring_0) :: (value :: MAP)",
        "apoc.cypher.run($q, {}) :: (value :: MAP)",
        "genai.vector.encodeBatch($a, $b, $c) :: (index :: INTEGER)",
        "db.labelsX() :: (label :: STRING)",
        "",
    ],
)
def test_procedures_outside_the_allow_list_are_refused(details: str) -> None:
    with pytest.raises(CypherNotReadOnly, match="allow-list"):
        check_read_only("r", _plan("ProduceResults", "ProcedureCall", details=details))


def test_procedures_can_be_allowed_by_name_or_namespace() -> None:
    plan = _plan("ProduceResults", "ProcedureCall", details="apoc.meta.schema() :: (value :: MAP)")
    check_read_only("r", plan, allowed_procedures=["apoc.meta.schema"])
    check_read_only("r", plan, allowed_procedures=["apoc.meta.*"])
    for not_enough in (["apoc.meta.schem"], ["apoc.met.*"], ["apoc.meta.schema.x"], ["meta.*"]):
        with pytest.raises(CypherNotReadOnly):
            check_read_only("r", plan, allowed_procedures=not_enough)
    # Allowing a procedure never allows a write.
    with pytest.raises(CypherNotReadOnly, match="writes"):
        check_read_only("w", plan, allowed_procedures=["apoc.*"])


# ---------------------------------------------------------------------------
# A fake driver
# ---------------------------------------------------------------------------


class _ServerError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{{neo4j_code: {code}}} {{message: {message}}}")
        self.code = code
        self.message = message


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]], summary: Any) -> None:
        self._rows = rows
        self._summary = summary
        self.read = 0

    def __aiter__(self) -> _FakeResult:
        return self

    async def __anext__(self) -> dict[str, Any]:
        if self.read >= len(self._rows):
            raise StopAsyncIteration
        self.read += 1
        return self._rows[self.read - 1]

    async def consume(self) -> Any:
        return self._summary


class _FakeSession:
    def __init__(self, driver: _FakeDriver, mode: str, database: str | None) -> None:
        self._driver = driver
        self._mode = mode
        self._database = database

    async def __aenter__(self) -> _FakeSession:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None

    async def run(self, query: Any, params: dict[str, Any] | None = None) -> _FakeResult:
        text = getattr(query, "text", query)
        self._driver.calls.append(
            SimpleNamespace(
                mode=self._mode,
                cypher=text,
                timeout=getattr(query, "timeout", None),
                params=dict(params or {}),
                database=self._database,
            )
        )
        rows, query_type, plan = self._driver.respond(text)
        result = _FakeResult(
            rows,
            SimpleNamespace(
                query_type=query_type,
                plan=plan,
                counters=SimpleNamespace(nodes_created=len(rows) if query_type == "w" else 0),
            ),
        )
        self._driver.results.append(result)
        return result

    async def execute_write(self, work: Any) -> Any:
        return await work(self)


class _FakeDriver:
    """Answers ``EXPLAIN`` from ``explains`` (statement → type, plan)
    and everything else from ``rows``."""

    def __init__(self) -> None:
        self.calls: list[Any] = []
        self.results: list[_FakeResult] = []
        self.explains: dict[str, tuple[str, Any]] = {}
        self.rows: dict[str, list[dict[str, Any]]] = {}
        self.errors: dict[str, Exception] = {}
        self.closed = 0

    def session(self, **kwargs: Any) -> _FakeSession:
        return _FakeSession(self, kwargs["default_access_mode"], kwargs.get("database"))

    def respond(self, text: str) -> tuple[list[dict[str, Any]], str, Any]:
        if text in self.errors:
            raise self.errors[text]
        if text.startswith("EXPLAIN "):
            query_type, plan = self.explains.get(
                text[len("EXPLAIN ") :], ("r", _plan("ProduceResults", "AllNodesScan"))
            )
            return [], query_type, plan
        if text.startswith("CALL dbms.components()"):
            version = self.rows.get("version", [{"v": "2026.10.2"}])[0]["v"]
            return (
                [{"name": "Neo4j Kernel", "versions": [version], "edition": "community"}],
                "s",
                None,
            )
        return list(self.rows.get(text, [])), "w" if "MERGE" in text else "r", None

    async def close(self) -> None:
        self.closed += 1


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> _FakeDriver:
    """A graph module whose ``neo4j`` is a stand-in, plus a driver."""
    driver = _FakeDriver()
    module = SimpleNamespace(
        READ_ACCESS="READ",
        WRITE_ACCESS="WRITE",
        Query=lambda text, timeout=None: SimpleNamespace(text=text, timeout=timeout),
        basic_auth=lambda user, password: ("basic", user, password),
        bearer_auth=lambda token: ("bearer", token),
        AsyncGraphDatabase=SimpleNamespace(
            driver=lambda url, auth=None, **config: setattr(driver, "opened", (url, auth, config))
            or driver
        ),
    )
    monkeypatch.setattr(graph_module, "_import_neo4j", lambda: module)
    return driver


# ---------------------------------------------------------------------------
# Missing driver
# ---------------------------------------------------------------------------


async def test_missing_driver_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def no_neo4j(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "neo4j" or name.startswith("neo4j."):
            raise ImportError("No module named 'neo4j'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "neo4j", raising=False)
    monkeypatch.setattr(builtins, "__import__", no_neo4j)
    # Constructing never needs the driver; first use does.
    graph = Neo4jGraph("bolt://localhost:1")
    store = Neo4jVectorStore(EMB, graph=graph)
    facts = Neo4jFactStore(graph)
    checkpoints = Neo4jCheckpointer(graph)
    attempts = [
        graph.query("RETURN 1"),
        graph.verify(),
        store.add([Chunk(content="x")]),
        store.search("x"),
        store.count(),
        facts.count(),
        checkpoints.load("k"),
    ]
    for attempt in attempts:
        with pytest.raises(ImportError, match=r"pip install 'loomflow\[neo4j\]'"):
            await attempt


# ---------------------------------------------------------------------------
# Neo4jGraph over the fake driver
# ---------------------------------------------------------------------------


async def test_driver_is_created_lazily_with_the_given_auth(fake: _FakeDriver) -> None:
    graph = Neo4jGraph(
        "neo4j://db:7687", username="u", password="p", driver_config={"max_connection_pool_size": 5}
    )
    assert not hasattr(fake, "opened")
    await graph.query("RETURN 1")
    assert fake.opened == (  # type: ignore[attr-defined]
        "neo4j://db:7687",
        ("basic", "u", "p"),
        {"max_connection_pool_size": 5},
    )
    await graph.aclose()
    await graph.aclose()
    assert fake.closed == 1

    token_graph = Neo4jGraph("neo4j://db:7687", token="jwt")
    await token_graph.query("RETURN 1")
    assert fake.opened[1] == ("bearer", "jwt")  # type: ignore[attr-defined]


async def test_a_driver_passed_in_is_not_closed(fake: _FakeDriver) -> None:
    async with Neo4jGraph(driver=fake, database="movies") as graph:
        await graph.query("RETURN 1")
    assert fake.closed == 0
    assert fake.calls[0].database == "movies"


async def test_write_queries_run_in_write_mode_without_explain(fake: _FakeDriver) -> None:
    graph = Neo4jGraph(driver=fake, timeout=12.0)
    fake.rows["MATCH (n) RETURN n.x AS x"] = [{"x": 1}, {"x": 2}]
    assert await graph.query("MATCH (n) RETURN n.x AS x", {"p": 1}) == [{"x": 1}, {"x": 2}]
    (call,) = fake.calls
    assert (call.mode, call.timeout, call.params) == ("WRITE", 12.0, {"p": 1})


async def test_read_only_explains_first_then_runs_in_read_mode(fake: _FakeDriver) -> None:
    graph = Neo4jGraph(driver=fake)
    cypher = "MATCH (n) RETURN n.x AS x"
    fake.rows[cypher] = [{"x": 1}]
    assert await graph.query(cypher, {"p": 1}, read_only=True, timeout=3.0) == [{"x": 1}]
    explain, run = fake.calls
    assert (explain.cypher, explain.mode, explain.params) == (f"EXPLAIN {cypher}", "READ", {"p": 1})
    assert (run.cypher, run.mode, run.timeout) == (cypher, "READ", 3.0)


@pytest.mark.parametrize(
    ("query_type", "plan"),
    [
        ("w", _plan("ProduceResults", "Create")),
        ("rw", _plan("ProduceResults", "Create")),
        ("s", _plan("CreateIndex")),
        ("r", _plan("ProduceResults", "LoadCSV")),
        ("r", _plan("ProduceResults", "ProcedureCall", details="apoc.do.it()")),
        ("r", None),
    ],
)
async def test_a_refused_statement_is_never_executed(
    fake: _FakeDriver, query_type: str, plan: Any
) -> None:
    graph = Neo4jGraph(driver=fake)
    fake.explains["DO SOMETHING"] = (query_type, plan)
    with pytest.raises(CypherNotReadOnly):
        await graph.query("DO SOMETHING", read_only=True)
    assert [c.cypher for c in fake.calls] == ["EXPLAIN DO SOMETHING"]
    assert all(c.mode == "READ" for c in fake.calls)


async def test_allowed_procedures_reach_the_guard(fake: _FakeDriver) -> None:
    fake.explains["CALL x.y()"] = (
        "r",
        _plan("ProduceResults", "ProcedureCall", details="x.y() :: (v :: ANY)"),
    )
    with pytest.raises(CypherNotReadOnly):
        await Neo4jGraph(driver=fake).query("CALL x.y()", read_only=True)
    allowed = Neo4jGraph(driver=fake, allowed_procedures=["x.*"])
    assert await allowed.query("CALL x.y()", read_only=True) == []


async def test_rows_are_limited_and_the_rest_left_unread(fake: _FakeDriver) -> None:
    graph = Neo4jGraph(driver=fake, max_rows=3)
    fake.rows["Q"] = [{"i": i} for i in range(10)]
    assert await graph.query("Q") == [{"i": 0}, {"i": 1}, {"i": 2}]
    assert fake.results[-1].read == 4  # one extra row to know there were more
    assert len(await graph.query("Q", limit=7)) == 7
    result = await graph._query("Q", None, read_only=False, timeout=None, limit=3)
    assert result.truncated is True
    assert (await graph._query("Q", None, read_only=False, timeout=None, limit=10)).truncated is (
        False
    )
    unlimited = Neo4jGraph(driver=fake, max_rows=None)
    assert len(await unlimited.query("Q")) == 10
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="limit"):
            await graph.query("Q", limit=bad)


async def test_values_are_converted_and_long_lists_cut(fake: _FakeDriver) -> None:
    fake.rows["Q"] = [{"n": _Node("n1", {"A"}, {"e": list(range(100))}), "t": _Temporal("P1D")}]
    row = (await Neo4jGraph(driver=fake, max_list_items=2).query("Q"))[0]
    assert row == {
        "n": {"element_id": "n1", "labels": ["A"], "properties": {"e": [0, 1, "... (+98 more)"]}},
        "t": "P1D",
    }
    whole = (await Neo4jGraph(driver=fake, max_list_items=None).query("Q"))[0]
    assert len(whole["n"]["properties"]["e"]) == 100


async def test_server_errors_become_cypher_errors(fake: _FakeDriver) -> None:
    graph = Neo4jGraph(driver=fake)
    fake.errors["BAD"] = _ServerError(
        "Neo.ClientError.Statement.SyntaxError", "Invalid input 'BAD'"
    )
    fake.errors["SLOW"] = _ServerError(
        "Neo.ClientError.Transaction.TransactionTimedOutClientConfiguration", "terminated"
    )
    fake.errors["EXPLAIN BAD"] = fake.errors["BAD"]
    fake.errors["DOWN"] = ConnectionError("connection refused")
    with pytest.raises(CypherError, match="SyntaxError: Invalid input 'BAD'") as err:
        await graph.query("BAD")
    assert err.value.code == "Neo.ClientError.Statement.SyntaxError"
    assert not isinstance(err.value, CypherNotReadOnly | CypherTimeout)
    with pytest.raises(CypherError, match="SyntaxError"):
        await graph.query("BAD", read_only=True)  # raised by the EXPLAIN
    with pytest.raises(CypherTimeout, match="timed out"):
        await graph.query("SLOW")
    # No server to reach: one error type, the driver's as its cause.
    with pytest.raises(GraphUnavailable) as down:
        await graph.query("DOWN")
    assert isinstance(down.value.__cause__, ConnectionError)
    with pytest.raises(CypherError, match="empty"):
        await graph.query("  ")


async def test_server_version_is_read_once_and_checked(fake: _FakeDriver) -> None:
    graph = Neo4jGraph(driver=fake)
    info = await graph.verify()
    assert info == ServerInfo((2026, 10, 2), "community") and info.search_clause
    await graph.server_info()
    assert len(fake.calls) == 1

    fake.rows["version"] = [{"v": "5.17.0"}]
    with pytest.raises(ConfigError, match="too old"):
        await Neo4jGraph(driver=fake).verify()
    fake.rows["version"] = [{"v": "5.18.0"}]
    assert (await Neo4jGraph(driver=fake).verify()).version == (5, 18, 0)


# ---------------------------------------------------------------------------
# Tools over the fake driver
# ---------------------------------------------------------------------------


async def test_query_tool_runs_read_only_and_returns_json(fake: _FakeDriver) -> None:
    graph = Neo4jGraph(driver=fake)
    tool = graph.cypher_tool(max_rows=2, timeout=4.0, include_schema=False)
    assert tool.name == "query_graph" and tool.destructive is False
    assert tool.input_schema["properties"] == {"cypher": {"type": "string"}}
    assert tool.input_schema["required"] == ["cypher"]
    assert "read-only" in tool.description and "at most 2" in tool.description

    fake.rows["Q"] = [{"i": 1}, {"i": 2}, {"i": 3}]
    payload = json.loads(await tool.execute({"cypher": "Q"}))
    assert payload["rows"] == [{"i": 1}, {"i": 2}] and payload["row_count"] == 2
    assert payload["truncated"] is True and "first 2 rows" in payload["note"]
    assert [(c.cypher, c.mode, c.timeout) for c in fake.calls] == [
        ("EXPLAIN Q", "READ", 4.0),
        ("Q", "READ", 4.0),
    ]
    fake.rows["Q"] = [{"i": 1}]
    assert json.loads(await tool.execute({"cypher": "Q"})) == {"rows": [{"i": 1}], "row_count": 1}

    fake.explains["CREATE (n)"] = ("w", _plan("ProduceResults", "Create"))
    with pytest.raises(CypherNotReadOnly, match="writes to the graph"):
        await tool.execute({"cypher": "CREATE (n)"})
    with pytest.raises(ConfigError, match="max_rows"):
        graph.cypher_tool(max_rows=0, include_schema=False)


async def test_tool_errors_reach_the_model_as_tool_errors(fake: _FakeDriver) -> None:
    from loomflow.tools import InProcessToolHost

    graph = Neo4jGraph(driver=fake)
    host = InProcessToolHost([graph.cypher_tool(include_schema=False)])
    fake.explains["CREATE (n)"] = ("w", _plan("ProduceResults", "Create"))
    fake.errors["EXPLAIN MATCH (n"] = _ServerError(
        "Neo.ClientError.Statement.SyntaxError", "Invalid input ''"
    )
    refused = await host.call("query_graph", {"cypher": "CREATE (n)"}, call_id="1")
    assert refused.ok is False
    assert "CypherNotReadOnly" in str(refused) and "it writes to the graph" in str(refused)
    broken = await host.call("query_graph", {"cypher": "MATCH (n"}, call_id="2")
    assert broken.ok is False and "SyntaxError: Invalid input" in str(broken)
    fine = await host.call("query_graph", {"cypher": "RETURN 1"}, call_id="3")
    assert fine.ok is True


async def test_schema_is_built_from_the_built_in_procedures(fake: _FakeDriver) -> None:
    person, company = _Node("v1", {"Person"}, {}), _Node("v2", {"Company", "Org"}, {})
    fake.rows["CALL db.schema.nodeTypeProperties()"] = [
        {
            "nodeLabels": ["Person"],
            "propertyName": "name",
            "propertyTypes": ["STRING NOT NULL"],
            "mandatory": True,
        },
        {
            "nodeLabels": ["Person", "Admin"],
            "propertyName": "name",
            "propertyTypes": ["STRING NOT NULL"],
            "mandatory": True,
        },
        {
            "nodeLabels": ["Person"],
            "propertyName": "age",
            "propertyTypes": ["INTEGER NOT NULL", "FLOAT NOT NULL"],
            "mandatory": False,
        },
        {
            "nodeLabels": ["Person", "Admin"],
            "propertyName": "level",
            "propertyTypes": ["LIST<FLOAT NOT NULL> NOT NULL"],
            "mandatory": True,
        },
        {"nodeLabels": ["Empty"], "propertyName": None, "propertyTypes": None, "mandatory": False},
    ]
    fake.rows["CALL db.schema.relTypeProperties()"] = [
        {
            "relType": ":`WORKS_AT`",
            "propertyName": "since",
            "propertyTypes": ["DATE NOT NULL"],
            "mandatory": False,
        },
        {"relType": ":`odd type`x`", "propertyName": None, "propertyTypes": None},
    ]
    fake.rows["CALL db.schema.visualization()"] = [
        {
            "nodes": [person, company],
            "relationships": [_Rel("e1", "WORKS_AT", person, company, {})],
        }
    ]
    show_indexes = (
        "SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties, state "
        "WHERE type <> 'LOOKUP' RETURN name, type, entityType, labelsOrTypes, properties, "
        "state ORDER BY name"
    )
    fake.rows[show_indexes] = [
        {
            "name": "people",
            "type": "VECTOR",
            "entityType": "NODE",
            "labelsOrTypes": ["Person"],
            "properties": ["embedding"],
            "state": "ONLINE",
        }
    ]
    graph = Neo4jGraph(driver=fake)
    schema = await graph.schema()
    assert all(c.mode == "READ" for c in fake.calls)
    assert [(p.name, p.types, p.mandatory) for p in schema.nodes["Person"]] == [
        ("age", ("FLOAT", "INTEGER"), False),
        ("level", ("LIST<FLOAT>",), True),
        ("name", ("STRING",), True),
    ]
    assert schema.nodes["Empty"] == () and "Org" in schema.nodes and "Admin" in schema.nodes
    assert schema.relationships["WORKS_AT"][0].types == ("DATE",)
    assert schema.relationships["odd type`x"] == ()
    assert schema.patterns == (("Person", "WORKS_AT", "Company"), ("Person", "WORKS_AT", "Org"))
    assert [(i.name, i.type, i.properties) for i in schema.indexes] == [
        ("people", "VECTOR", ("embedding",))
    ]
    text = schema.to_text()
    assert "(:Person {age: FLOAT | INTEGER, level: LIST<FLOAT>, name: STRING})" in text
    assert "(:Empty)" in text and "[:WORKS_AT {since: DATE}]" in text
    assert "(:Person)-[:WORKS_AT]->(:Company)" in text
    assert "VECTOR people ON NODE Person(embedding)" in text
    assert "Constraints:" not in text

    # Cached: no new statements until refresh.
    before = len(fake.calls)
    assert await graph.schema() is schema and len(fake.calls) == before
    assert await graph.schema(refresh=True) is not schema and len(fake.calls) > before


async def test_schema_types_are_the_same_names_on_neo4j_5(fake: _FakeDriver) -> None:
    """Neo4j 5 reports storage type names (``Long``, ``StringArray``);
    2025+ reports Cypher ones. The schema uses the Cypher names."""
    legacy = {
        "s": "String",
        "i": "Long",
        "f": "Double",
        "b": "Boolean",
        "tags": "StringArray",
        "vec": "DoubleArray",
        "ids": "LongArray",
        "flags": "BooleanArray",
        "d": "Date",
        "at": "DateTime",
        "local": "LocalDateTime",
        "t": "Time",
        "lt": "LocalTime",
        "dur": "Duration",
        "p": "Point",
        "raw": "ByteArray",
    }
    fake.rows["CALL db.schema.nodeTypeProperties()"] = [
        {"nodeLabels": ["N"], "propertyName": k, "propertyTypes": [v], "mandatory": True}
        for k, v in legacy.items()
    ]
    fake.rows["CALL db.schema.relTypeProperties()"] = [
        {"relType": ":`R`", "propertyName": "w", "propertyTypes": ["Double"], "mandatory": True}
    ]
    schema = await Neo4jGraph(driver=fake).schema()
    assert {p.name: p.types[0] for p in schema.nodes["N"]} == {
        "s": "STRING",
        "i": "INTEGER",
        "f": "FLOAT",
        "b": "BOOLEAN",
        "tags": "LIST<STRING>",
        "vec": "LIST<FLOAT>",
        "ids": "LIST<INTEGER>",
        "flags": "LIST<BOOLEAN>",
        "d": "DATE",
        "at": "ZONED DATETIME",
        "local": "LOCAL DATETIME",
        "t": "ZONED TIME",
        "lt": "LOCAL TIME",
        "dur": "DURATION",
        "p": "POINT",
        "raw": "ByteArray",  # no Cypher name mapped: passed through
    }
    assert schema.relationships["R"][0].types == ("FLOAT",)


async def test_tools_factory_embeds_the_schema_snapshot(fake: _FakeDriver) -> None:
    graph = Neo4jGraph(driver=fake)
    with pytest.raises(ConfigError, match=r"await graph\.schema\(\)"):
        graph.cypher_tool()
    fake.rows["CALL db.schema.nodeTypeProperties()"] = [
        {"nodeLabels": ["Movie"], "propertyName": "title", "propertyTypes": ["STRING"]}
    ]
    schema_tool, query_tool = await graph.tools()
    assert (schema_tool.name, query_tool.name) == ("graph_schema", "query_graph")
    assert "a snapshot from when this tool was built" in query_tool.description
    assert "(:Movie {title: STRING})" in query_tool.description
    assert graph.cypher_tool().description == query_tool.description  # schema now loaded
    assert schema_tool.input_schema.get("properties", {}) == {}
    assert "(:Movie {title: STRING})" in await schema_tool.execute({})

    bare = await Neo4jGraph(driver=fake).tools(include_schema=False, max_rows=5)
    assert "Graph schema" not in bare[1].description and "at most 5" in bare[1].description

    with_write = await graph.tools(write=True)
    assert [t.name for t in with_write] == ["graph_schema", "query_graph", "write_graph"]
    assert [t.destructive for t in with_write] == [False, False, True]
    assert with_write[2].to_def().destructive is True


async def test_write_tool_runs_in_write_mode_and_reports_changes(fake: _FakeDriver) -> None:
    graph = Neo4jGraph(driver=fake)
    tool = graph.write_tool(name="mutate", timeout=9.0)
    assert tool.name == "mutate" and tool.destructive is True
    fake.rows["MERGE (n:X) RETURN n.id AS id"] = [{"id": 1}]
    payload = json.loads(await tool.execute({"cypher": "MERGE (n:X) RETURN n.id AS id"}))
    assert payload == {"rows": [{"id": 1}], "row_count": 1, "changes": {"nodes_created": 1}}
    (call,) = fake.calls
    assert (call.mode, call.timeout) == ("WRITE", 9.0)  # no EXPLAIN, write access


# ---------------------------------------------------------------------------
# add_triples over the fake driver
# ---------------------------------------------------------------------------

_TRIPLES: list[Any] = [
    ("alice", "WORKS_AT", "acme"),
    Triple("acme", "OPERATES_IN", "tokyo", "Company", "City", {"since": 2020}),
    Triple("alice", "WORKS_AT", "acme", subject_label="Person"),
]


async def test_add_triples_uses_dynamic_labels_on_new_servers(fake: _FakeDriver) -> None:
    graph = Neo4jGraph(driver=fake)
    await graph.add_triples(_TRIPLES, base_label="Thing", source="doc-1", source_label="Chunk")
    statements = [c.cypher for c in fake.calls if "dbms.components" not in c.cypher]
    assert statements == [
        "CREATE CONSTRAINT `loomflow_Thing_id_unique` IF NOT EXISTS "
        "FOR (n:`Thing`) REQUIRE n.`id` IS UNIQUE",
        "CREATE CONSTRAINT `loomflow_Chunk_id_unique` IF NOT EXISTS "
        "FOR (n:`Chunk`) REQUIRE n.`id` IS UNIQUE",
        "UNWIND $ids AS id MERGE (n:`Thing` {id: id})",
        "UNWIND $rows AS row MATCH (n:`Thing` {id: row.id}) SET n:$(row.label)",
        "UNWIND $rows AS row MATCH (a:`Thing` {id: row.s}), (b:`Thing` {id: row.o}) "
        "MERGE (a)-[r:$(row.type)]->(b) SET r += row.props",
        "MERGE (d:`Chunk` {id: $source}) WITH d UNWIND $ids AS id "
        "MATCH (n:`Thing` {id: id}) MERGE (d)-[:MENTIONS]->(n)",
    ]
    by_text = {c.cypher: c.params for c in fake.calls}
    assert by_text[statements[2]] == {"ids": ["alice", "acme", "tokyo"]}
    assert by_text[statements[3]] == {
        "rows": [
            {"id": "acme", "label": "Company"},
            {"id": "tokyo", "label": "City"},
            {"id": "alice", "label": "Person"},
        ]
    }
    assert by_text[statements[4]] == {
        "rows": [
            {"s": "alice", "type": "WORKS_AT", "o": "acme", "props": {}},
            {"s": "acme", "type": "OPERATES_IN", "o": "tokyo", "props": {"since": 2020}},
        ]
    }
    assert by_text[statements[5]] == {"source": "doc-1", "ids": ["alice", "acme", "tokyo"]}

    # The constraint is made once per graph object.
    before = len(fake.calls)
    await graph.add_triples([("a", "R", "b")], base_label="Thing")
    assert not any("CREATE CONSTRAINT" in c.cypher for c in fake.calls[before:])
    assert await graph.add_triples([], base_label="Thing") == {}


async def test_add_triples_groups_by_label_and_type_on_old_servers(fake: _FakeDriver) -> None:
    fake.rows["version"] = [{"v": "5.20.0"}]
    graph = Neo4jGraph(driver=fake)
    await graph.add_triples(_TRIPLES, base_label="Thing")
    statements = [c.cypher for c in fake.calls if "dbms.components" not in c.cypher][1:]
    assert statements == [
        "UNWIND $ids AS id MERGE (n:`Thing` {id: id})",
        "UNWIND $ids AS id MATCH (n:`Thing` {id: id}) SET n:`City`",
        "UNWIND $ids AS id MATCH (n:`Thing` {id: id}) SET n:`Company`",
        "UNWIND $ids AS id MATCH (n:`Thing` {id: id}) SET n:`Person`",
        "UNWIND $rows AS row MATCH (a:`Thing` {id: row.s}), (b:`Thing` {id: row.o}) "
        "MERGE (a)-[r:`OPERATES_IN`]->(b) SET r += row.props",
        "UNWIND $rows AS row MATCH (a:`Thing` {id: row.s}), (b:`Thing` {id: row.o}) "
        "MERGE (a)-[r:`WORKS_AT`]->(b) SET r += row.props",
    ]
    assert "$(" not in "".join(statements)


@pytest.mark.parametrize(
    "triple",
    [
        ("a", "REL`]->() DETACH DELETE n //", "b"),
        ("a", "has space", "b"),
        ("a", "", "b"),
        ("", "R", "b"),
        ("a", "R", None),
        ("a", "R"),
        "a-R-b",
        Triple("a", "R", "b", subject_label="L`) DETACH DELETE (n"),
        Triple("a", "R", "b", object_label="two words"),
    ],
)
async def test_add_triples_validates_before_touching_the_server(
    fake: _FakeDriver, triple: Any
) -> None:
    graph = Neo4jGraph(driver=fake)
    with pytest.raises((ConfigError, ValueError)):
        await graph.add_triples([("ok", "R", "ok2"), triple])
    with pytest.raises(ConfigError):
        await graph.add_triples([("a", "R", "b")], base_label="bad label")
    with pytest.raises(ConfigError):
        await graph.add_triples([("a", "R", "b")], source="s", source_label="bad`label")
    assert fake.calls == []


# ---------------------------------------------------------------------------
# Checkpointer over the fake driver
# ---------------------------------------------------------------------------


async def test_checkpointer_statements(fake: _FakeDriver) -> None:
    store = Neo4jCheckpointer(Neo4jGraph(driver=fake), label="Saved")
    load = "MATCH (n:`Saved` {key: $key}) RETURN n.state AS state"
    assert await store.load("k") is None
    fake.rows[load] = [{"state": bytearray(b"abc")}]
    loaded = await store.load("k")
    assert loaded == b"abc" and type(loaded) is bytes
    assert (fake.calls[-1].mode, fake.calls[-1].params) == ("READ", {"key": "k"})

    await store.save("k", b"state")
    await store.save("k", b"again")
    writes = [c for c in fake.calls if c.mode == "WRITE"]
    assert [c.cypher for c in writes] == [
        "CREATE CONSTRAINT `loomflow_Saved_key_unique` IF NOT EXISTS "
        "FOR (n:`Saved`) REQUIRE n.key IS UNIQUE",
        "MERGE (n:`Saved` {key: $key}) SET n.state = $state, n.updated_at = $updated_at",
        "MERGE (n:`Saved` {key: $key}) SET n.state = $state, n.updated_at = $updated_at",
    ]
    assert writes[1].params["key"] == "k" and writes[1].params["state"] == b"state"
    await store.delete("k")
    assert fake.calls[-1].cypher == "MATCH (n:`Saved` {key: $key}) DELETE n"
    await store.aclose()
    assert fake.closed == 0  # the graph was handed in

    owned = Neo4jCheckpointer.connect("bolt://db", username="u", password="p")
    await owned.load("k")
    await owned.aclose()
    assert fake.closed == 1


# ---------------------------------------------------------------------------
# Errors for an unreachable server; the sync facade without a server
# ---------------------------------------------------------------------------


def test_connection_failures_become_graph_unavailable() -> None:
    from loomflow.graphdb import CypherError, GraphError, GraphUnavailable

    class DriverError(Exception):
        pass

    class ServiceUnavailable(DriverError):  # the driver's class, by name
        pass

    class SessionExpired(DriverError):
        pass

    class ReadServiceUnavailable(ServiceUnavailable):
        pass

    for exc in (
        ServiceUnavailable("refused"),
        SessionExpired("gone"),
        ReadServiceUnavailable("no reader"),
        ConnectionRefusedError("refused"),
    ):
        wrapped = graph_module._wrap_error(exc)
        assert isinstance(wrapped, GraphUnavailable) and isinstance(wrapped, GraphError)
        assert not isinstance(wrapped, CypherError)

    # Other driver errors and the caller's own exceptions pass through.
    assert graph_module._wrap_error(DriverError("misuse")) is None
    assert graph_module._wrap_error(ValueError("mine")) is None
    assert graph_module._wrap_error(GraphUnavailable("already")) is None

    # A server-reported failure is still a CypherError, and a GraphError.
    server = DriverError("bad")
    server.code = "Neo.ClientError.Statement.SyntaxError"  # type: ignore[attr-defined]
    wrapped = graph_module._wrap_error(server)
    assert type(wrapped) is CypherError and isinstance(wrapped, GraphError)


def test_sync_facade_runs_coroutines_and_guards_misuse() -> None:
    import asyncio
    import threading

    from loomflow.graphdb import GraphError, SyncNeo4jGraph

    with pytest.raises(ConfigError, match="either graph="):
        SyncNeo4jGraph("bolt://x", graph=object())  # type: ignore[arg-type]

    db = SyncNeo4jGraph("bolt://127.0.0.1:1", username="neo4j", password="x")

    async def where() -> str:
        return threading.current_thread().name

    assert db.run(where()) == "loomflow-neo4j"

    async def slow() -> None:
        await asyncio.sleep(30)

    with pytest.raises(TimeoutError):
        db.run(slow(), timeout=0.05)

    async def from_a_loop() -> None:
        with pytest.raises(GraphError, match="running event loop"):
            db.run(where())

    asyncio.run(from_a_loop())

    async def from_its_own_loop() -> str:
        try:
            db.run(where())
        except GraphError as exc:
            return str(exc)
        return ""

    assert "own event loop" in db.run(from_its_own_loop())

    db.close()
    db.close()  # idempotent
    with pytest.raises(GraphError, match="closed"):
        db.run(where())
