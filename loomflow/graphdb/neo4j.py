"""Neo4j graph connection: Cypher, schema introspection, agent tools.

:class:`Neo4jGraph` wraps one async Neo4j driver. It is the connection
the other Neo4j backends share (:class:`~loomflow.vectorstore.neo4j.
Neo4jVectorStore`, :class:`~loomflow.memory.neo4j_facts.Neo4jFactStore`,
:class:`~loomflow.workflow.neo4j_checkpoint.Neo4jCheckpointer`) and it
is useful on its own::

    from loomflow.graphdb import Neo4jGraph

    graph = Neo4jGraph("neo4j://localhost:7687", username="neo4j", password="...")
    rows = await graph.query("MATCH (p:Person) RETURN p.name AS name LIMIT 5")
    agent = Agent("Answer from the graph.", tools=await graph.tools())

Lazy import of the ``neo4j`` driver; install with
``pip install 'loomflow[neo4j]'``. Supported servers: Neo4j 5.26 (LTS) and the
2025 / 2026 calendar releases — tested on 5.26.33 and 2026.10.2.
5.18–5.25 are accepted but untested; older servers are refused.
No APOC. The driver's async API runs on asyncio only (not trio).

# Read-only queries

``graph.query(cypher, read_only=True)`` — what the agent tool uses —
refuses anything that isn't a read, in two independent steps:

1. ``EXPLAIN`` the statement (it is planned, not run) and inspect the
   summary: the server must type it ``"r"``, and the plan must be free
   of ``LOAD CSV``, ``CALL { } IN TRANSACTIONS``, ``TERMINATE`` /
   ``SHOW TRANSACTIONS``, ``SHOW SETTINGS`` and of procedures outside a
   short allow-list (see :func:`~loomflow.graphdb._cypher.
   check_read_only`).
2. Run it in a session opened in READ access mode, so the server
   itself rejects a write even if step 1 were wrong, with a
   transaction timeout.

User-defined *functions* are not inspected: if a plugin installs a
function with side effects, a read-only query can call it.

Labels, relationship types, property keys and index names can't be
Cypher parameters. Wherever this module puts one into query text it
has been validated as a plain identifier and is backtick-quoted;
values always travel as parameters.

# Transactions, errors, sync callers

``async with graph.transaction() as tx`` runs several statements as
one write transaction. Everything the graph raises is a
:class:`~loomflow.graphdb.GraphError`: :class:`CypherError` for a
statement the server refused, :class:`GraphUnavailable` when there was
no server to reach. From code that isn't async, use
:class:`~loomflow.graphdb.SyncNeo4jGraph`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

import anyio

from ..core.errors import ConfigError
from ._cypher import (
    CypherError,
    CypherTimeout,
    GraphError,
    GraphUnavailable,
    ServerInfo,
    check_read_only,
    parse_version,
    quote,
    to_plain,
    validate_identifier,
)

if TYPE_CHECKING:
    from ..tools.registry import Tool

__all__ = [
    "ConstraintInfo",
    "GraphSchema",
    "GraphTransaction",
    "IndexInfo",
    "Neo4jGraph",
    "PropertyInfo",
    "Triple",
]

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# Below this the ``vector.similarity.*`` functions don't exist. The
# versions actually tested are 5.26 and 2026.10 (see the module
# docstring).
MIN_VERSION = (5, 18, 0)
# Extra seconds the client waits past the server-side transaction
# timeout before giving up on its own.
_CLIENT_GRACE = 10.0
_WRITE_BATCH = 1000

_COUNTERS = (
    "nodes_created",
    "nodes_deleted",
    "relationships_created",
    "relationships_deleted",
    "properties_set",
    "labels_added",
    "labels_removed",
    "indexes_added",
    "indexes_removed",
    "constraints_added",
    "constraints_removed",
)


def _import_neo4j() -> Any:
    try:
        import neo4j  # type: ignore[import-not-found, import-untyped]
    except ImportError as exc:
        raise ImportError(
            "the neo4j driver is not installed. "
            "Install with: pip install 'loomflow[neo4j]'."
        ) from exc
    return neo4j


# Driver exceptions that mean "no server to talk to", by class name
# (the driver is an optional import, so no isinstance on its types).
_UNAVAILABLE = frozenset({"ServiceUnavailable", "SessionExpired"})


def _wrap_error(exc: BaseException) -> GraphError | None:
    """A failure as the :class:`GraphError` to raise in its place:
    :class:`CypherError` for one the server reported,
    :class:`GraphUnavailable` when there was no server to reach.
    ``None`` for anything else (it propagates as it is)."""
    if isinstance(exc, GraphError):
        return None
    code = getattr(exc, "code", None)
    if not isinstance(code, str) or not code.startswith("Neo."):
        if isinstance(exc, OSError) or any(
            cls.__name__ in _UNAVAILABLE for cls in type(exc).__mro__
        ):
            return GraphUnavailable(f"the Neo4j server can't be reached: {exc}")
        return None
    message = getattr(exc, "message", None) or str(exc)
    if "TransactionTimedOut" in code:
        return CypherTimeout(f"query timed out and was terminated: {message}", code=code)
    return CypherError(f"{code.rsplit('.', 1)[-1]}: {message}", code=code)


@dataclass
class _Result:
    rows: list[dict[str, Any]]
    truncated: bool = False
    query_type: str | None = None
    plan: Mapping[str, Any] | None = None
    counters: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Schema model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PropertyInfo:
    """One property of a label or relationship type. ``types`` are
    Cypher type names (``STRING``, ``INTEGER``, ``LIST<FLOAT>``, …);
    ``mandatory`` means every sampled entity had it."""

    name: str
    types: tuple[str, ...]
    mandatory: bool = False


@dataclass(frozen=True)
class IndexInfo:
    name: str
    type: str
    entity_type: str
    labels_or_types: tuple[str, ...]
    properties: tuple[str, ...]
    state: str = ""


@dataclass(frozen=True)
class ConstraintInfo:
    name: str
    type: str
    entity_type: str
    labels_or_types: tuple[str, ...]
    properties: tuple[str, ...]


@dataclass(frozen=True)
class GraphSchema:
    """What is in the graph, as read by :meth:`Neo4jGraph.schema`.

    * ``nodes`` — label → its properties.
    * ``relationships`` — relationship type → its properties.
    * ``patterns`` — ``(start label, type, end label)`` triples that
      exist. A node with several labels contributes one per label.
    * ``indexes`` / ``constraints`` — everything but the built-in
      lookup indexes.
    """

    nodes: dict[str, tuple[PropertyInfo, ...]] = field(default_factory=dict)
    relationships: dict[str, tuple[PropertyInfo, ...]] = field(default_factory=dict)
    patterns: tuple[tuple[str, str, str], ...] = ()
    indexes: tuple[IndexInfo, ...] = ()
    constraints: tuple[ConstraintInfo, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_text(self) -> str:
        """A compact description for a model's prompt."""

        def props(items: tuple[PropertyInfo, ...]) -> str:
            if not items:
                return ""
            return " {" + ", ".join(f"{p.name}: {' | '.join(p.types)}" for p in items) + "}"

        lines = ["Node labels and properties:"]
        lines += [f"  (:{label}{props(p)})" for label, p in sorted(self.nodes.items())] or [
            "  (none)"
        ]
        lines.append("Relationship types and properties:")
        lines += [
            f"  [:{rel}{props(p)}]" for rel, p in sorted(self.relationships.items())
        ] or ["  (none)"]
        lines.append("Relationship patterns:")
        lines += [f"  (:{a})-[:{rel}]->(:{b})" for a, rel, b in self.patterns] or ["  (none)"]
        if self.indexes:
            lines.append("Indexes:")
            lines += [
                f"  {i.type} {i.name} ON {i.entity_type} "
                f"{':'.join(i.labels_or_types)}({', '.join(i.properties)})"
                for i in self.indexes
            ]
        if self.constraints:
            lines.append("Constraints:")
            lines += [
                f"  {c.type} {c.name} ON {c.entity_type} "
                f"{':'.join(c.labels_or_types)}({', '.join(c.properties)})"
                for c in self.constraints
            ]
        return "\n".join(lines)


# Neo4j 5 reports property types by their storage names; 2025+ uses
# the Cypher type names. One vocabulary for both.
_LEGACY_TYPES = {
    "String": "STRING",
    "Long": "INTEGER",
    "Double": "FLOAT",
    "Boolean": "BOOLEAN",
    "Date": "DATE",
    "DateTime": "ZONED DATETIME",
    "LocalDateTime": "LOCAL DATETIME",
    "Time": "ZONED TIME",
    "LocalTime": "LOCAL TIME",
    "Duration": "DURATION",
    "Point": "POINT",
}


def _clean_type(name: str) -> str:
    """``"LIST<FLOAT NOT NULL> NOT NULL"`` (2025+) and ``"DoubleArray"``
    (Neo4j 5) → ``"LIST<FLOAT>"``."""
    name = name.replace(" NOT NULL", "")
    if name in _LEGACY_TYPES:
        return _LEGACY_TYPES[name]
    if name.endswith("Array") and name[:-5] in _LEGACY_TYPES:
        return f"LIST<{_LEGACY_TYPES[name[:-5]]}>"
    return name


def _merge_property(
    into: dict[str, PropertyInfo], name: str, types: Iterable[str], mandatory: bool
) -> None:
    cleaned = tuple(sorted({_clean_type(t) for t in types}))
    existing = into.get(name)
    if existing is None:
        into[name] = PropertyInfo(name, cleaned, mandatory)
    else:
        into[name] = PropertyInfo(
            name,
            tuple(sorted(set(existing.types) | set(cleaned))),
            existing.mandatory and mandatory,
        )


def _strip_rel_type(raw: str) -> str:
    """``":`WORKS_AT`"`` (``db.schema.relTypeProperties``) → ``WORKS_AT``."""
    text = raw[1:] if raw.startswith(":") else raw
    if len(text) >= 2 and text.startswith("`") and text.endswith("`"):
        text = text[1:-1]
    return text


# ---------------------------------------------------------------------------
# Triples
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Triple:
    """One ``(subject) -[predicate]-> (object)`` edge for
    :meth:`Neo4jGraph.add_triples`. ``subject`` / ``object`` are node
    ids; the optional labels are added to those nodes; ``properties``
    are set on the relationship."""

    subject: str
    predicate: str
    object: str
    subject_label: str | None = None
    object_label: str | None = None
    properties: Mapping[str, Any] = field(default_factory=dict)


def _as_triple(item: Any) -> Triple:
    if isinstance(item, Triple):
        triple = item
    elif isinstance(item, Sequence) and not isinstance(item, str) and len(item) == 3:
        triple = Triple(*item)
    else:
        raise ValueError(
            f"a triple is a Triple or a (subject, predicate, object) tuple, got {item!r}"
        )
    for part, what in ((triple.subject, "subject"), (triple.object, "object")):
        if not isinstance(part, str) or not part:
            raise ValueError(f"triple {what} must be a non-empty string, got {part!r}")
    validate_identifier(triple.predicate, "relationship type (triple predicate)")
    for label in (triple.subject_label, triple.object_label):
        if label is not None:
            validate_identifier(label, "node label")
    return triple


def _batches(items: list[_T], size: int = _WRITE_BATCH) -> Iterable[list[_T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------


class GraphTransaction:
    """An open write transaction (see :meth:`Neo4jGraph.transaction`).

    Every :meth:`run` belongs to it: they are committed together when
    the block ends, and none of them happened if it raises.
    """

    def __init__(self, tx: Any, max_rows: int | None, max_list_items: int | None) -> None:
        self._tx = tx
        self._max_rows = max_rows
        self._max_list_items = max_list_items
        self._finished = False

    async def run(
        self,
        cypher: str,
        params: Mapping[str, Any] | None = None,
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run one statement in the transaction; return its rows as
        plain dicts, like :meth:`Neo4jGraph.query`. A later statement
        sees what an earlier one wrote."""
        if self._finished:
            raise GraphError("this transaction has ended; open a new one")
        if not isinstance(cypher, str) or not cypher.strip():
            raise CypherError("the query is empty")
        limit = self._max_rows if limit is None else limit
        if limit is not None and (isinstance(limit, bool) or limit < 1):
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        rows: list[dict[str, Any]] = []
        try:
            result = await self._tx.run(cypher, dict(params or {}))
            async for record in result:
                if limit is not None and len(rows) >= limit:
                    break
                rows.append(dict(record.items()))
            await result.consume()
        except Exception as exc:
            wrapped = _wrap_error(exc)
            if wrapped is None:
                raise
            raise wrapped from exc
        return [
            {k: to_plain(v, max_list_items=self._max_list_items) for k, v in row.items()}
            for row in rows
        ]


class Neo4jGraph:
    """One Neo4j database, reached through the async driver.

    Pass ``url`` (``neo4j://`` / ``bolt://`` / ``neo4j+s://`` …) with
    ``username`` + ``password`` or a bearer ``token``, or pass an
    existing ``driver`` (then :meth:`aclose` leaves it open — it is
    yours). The driver is created on first use.

    * ``database`` — the database name; ``None`` is the server default.
    * ``timeout`` — seconds a statement may run before the server
      terminates it (``None``: no limit). Per call: ``timeout=``.
    * ``max_rows`` — rows :meth:`query` returns when no ``limit=`` is
      given (``None``: all of them).
    * ``max_list_items`` — lists longer than this (embeddings) are cut
      short in :meth:`query` results; ``None`` keeps them whole.
    * ``allowed_procedures`` — procedures a read-only query may call
      besides the built-in schema and index-query ones: exact names or
      ``"namespace.*"``.
    * ``driver_config`` — extra keyword arguments for
      ``AsyncGraphDatabase.driver``.
    """

    name = "neo4j"

    def __init__(
        self,
        url: str | None = None,
        *,
        username: str | None = None,
        password: str | None = None,
        token: str | None = None,
        database: str | None = None,
        driver: Any = None,
        timeout: float | None = 30.0,
        max_rows: int | None = 1000,
        max_list_items: int | None = 64,
        allowed_procedures: Sequence[str] = (),
        driver_config: Mapping[str, Any] | None = None,
    ) -> None:
        if driver is None and not url:
            raise ConfigError("Neo4jGraph needs url= (or an existing driver=)")
        if token is not None and (username is not None or password is not None):
            raise ConfigError("pass either token= or username=/password=, not both")
        if timeout is not None and not timeout > 0:
            raise ConfigError(f"timeout must be a positive number of seconds, got {timeout!r}")
        self._url = url
        self._username = username
        self._password = password
        self._token = token
        self._database = database
        self._driver = driver
        self._owns_driver = driver is None
        self._timeout = timeout
        self._max_rows = max_rows
        self._max_list_items = max_list_items
        self._allowed_procedures = tuple(allowed_procedures)
        self._driver_config = dict(driver_config or {})
        self._info: ServerInfo | None = None
        self._schema: GraphSchema | None = None
        self._constraints_made: set[str] = set()
        self._lock = anyio.Lock()

    # ---- connection --------------------------------------------------------

    async def _get_driver(self) -> Any:
        if self._driver is not None:
            return self._driver
        neo4j = _import_neo4j()
        async with self._lock:
            if self._driver is None:
                auth: Any = None
                if self._token is not None:
                    auth = neo4j.bearer_auth(self._token)
                elif self._username is not None:
                    auth = neo4j.basic_auth(self._username, self._password or "")
                self._driver = neo4j.AsyncGraphDatabase.driver(
                    self._url, auth=auth, **self._driver_config
                )
        return self._driver

    async def verify(self) -> ServerInfo:
        """Connect, check the credentials and the server version.
        Returns the :class:`~loomflow.graphdb._cypher.ServerInfo`."""
        return await self.server_info()

    async def server_info(self) -> ServerInfo:
        """The server's version and edition (asked once, then cached)."""
        if self._info is None:
            result = await self._run(
                "CALL dbms.components() YIELD name, versions, edition "
                "RETURN name, versions, edition"
            )
            rows = [r for r in result.rows if r.get("name") == "Neo4j Kernel"] or result.rows
            if not rows or not rows[0].get("versions"):
                raise ConfigError("the server did not report a Neo4j version")
            info = ServerInfo(
                version=parse_version(str(rows[0]["versions"][0])),
                edition=str(rows[0].get("edition") or ""),
            )
            if info.version < MIN_VERSION:
                raise ConfigError(
                    f"Neo4j {'.'.join(map(str, info.version))} is too old: "
                    "loomflow supports 5.26 and newer (5.18-5.25 untested)"
                )
            self._info = info
        return self._info

    async def aclose(self) -> None:
        """Close the driver if this graph created it. Idempotent."""
        if self._driver is not None and self._owns_driver:
            driver, self._driver = self._driver, None
            await driver.close()

    async def __aenter__(self) -> Neo4jGraph:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    # ---- running statements ------------------------------------------------

    def _session(self, driver: Any, neo4j: Any, *, read: bool) -> Any:
        kwargs: dict[str, Any] = {
            "default_access_mode": neo4j.READ_ACCESS if read else neo4j.WRITE_ACCESS
        }
        if self._database is not None:
            kwargs["database"] = self._database
        return driver.session(**kwargs)

    async def _run(
        self,
        cypher: str,
        params: Mapping[str, Any] | None = None,
        *,
        read: bool = False,
        timeout: float | None = None,  # noqa: ASYNC109 — the server-side limit
        limit: int | None = None,
    ) -> _Result:
        """Run one auto-commit statement and return its rows as the
        driver produced them (no conversion). ``limit`` stops reading
        after that many rows and sets ``truncated`` if there were more.
        ``read`` opens the session in READ access mode."""
        neo4j = _import_neo4j()
        driver = await self._get_driver()
        timeout = self._timeout if timeout is None else timeout
        rows: list[dict[str, Any]] = []
        truncated = False
        try:
            with anyio.fail_after(None if timeout is None else timeout + _CLIENT_GRACE):
                async with self._session(driver, neo4j, read=read) as session:
                    result = await session.run(
                        neo4j.Query(cypher, timeout=timeout), dict(params or {})
                    )
                    async for record in result:
                        if limit is not None and len(rows) >= limit:
                            truncated = True
                            break
                        rows.append(dict(record.items()))
                    summary = await result.consume()
        except TimeoutError as exc:
            raise CypherTimeout(f"query did not finish within {timeout}s") from exc
        except Exception as exc:
            wrapped = _wrap_error(exc)
            if wrapped is None:
                raise
            raise wrapped from exc
        counters = getattr(summary, "counters", None)
        return _Result(
            rows=rows,
            truncated=truncated,
            query_type=getattr(summary, "query_type", None),
            plan=getattr(summary, "plan", None),
            counters={
                name: int(getattr(counters, name, 0) or 0)
                for name in _COUNTERS
                if getattr(counters, name, 0)
            },
        )

    async def _write_transaction(self, work: Callable[[Any], Awaitable[_T]]) -> _T:
        """Run ``work(tx)`` in one managed write transaction (retried by
        the driver on a transient error, so it must be idempotent)."""
        neo4j = _import_neo4j()
        driver = await self._get_driver()
        try:
            async with self._session(driver, neo4j, read=False) as session:
                done: _T = await session.execute_write(work)
                return done
        except Exception as exc:
            wrapped = _wrap_error(exc)
            if wrapped is None:
                raise
            raise wrapped from exc

    @asynccontextmanager
    async def transaction(
        self,
        *,
        timeout: float | None = None,  # noqa: ASYNC109 — the server-side limit
    ) -> AsyncIterator[GraphTransaction]:
        """Several statements as one write transaction::

            async with graph.transaction() as tx:
                await tx.run("CREATE (:Order {id: $id})", {"id": 7})
                await tx.run("MATCH (s:Stock {sku: $sku}) SET s.left = s.left - 1", {"sku": "a"})

        Leaving the block commits them together; an exception inside it
        (yours or the server's) rolls all of them back and is raised
        again. ``timeout`` is the whole transaction's limit in seconds
        (default: the graph's ``timeout``). Nothing is retried, and
        statements here are not checked to be read-only.
        """
        neo4j = _import_neo4j()
        driver = await self._get_driver()
        timeout = self._timeout if timeout is None else timeout
        # An exception raised by the caller's own code in the block is
        # raised again as it is: an OSError there (a timeout, a failed
        # HTTP call) says nothing about the Neo4j server. ``tx.run``
        # already reports the server's errors as GraphError.
        body_error: BaseException | None = None
        try:
            async with self._session(driver, neo4j, read=False) as session:
                tx = await session.begin_transaction(timeout=timeout)
                handle = GraphTransaction(tx, self._max_rows, self._max_list_items)
                try:
                    yield handle
                except BaseException as exc:
                    handle._finished = True
                    with anyio.CancelScope(shield=True):
                        await tx.rollback()
                    body_error = exc
                    raise
                handle._finished = True
                await tx.commit()
        except Exception as exc:
            if exc is body_error:
                raise
            wrapped = _wrap_error(exc)
            if wrapped is None:
                raise
            raise wrapped from exc

    async def _check_read_only(
        self,
        cypher: str,
        params: Mapping[str, Any] | None,
        timeout: float | None = None,  # noqa: ASYNC109 — the server-side limit
    ) -> None:
        """``EXPLAIN`` ``cypher`` (planned, never run) and raise
        :class:`CypherNotReadOnly` unless it is a plain read."""
        explained = await self._run(f"EXPLAIN {cypher}", params, read=True, timeout=timeout)
        check_read_only(
            explained.query_type,
            explained.plan,
            allowed_procedures=self._allowed_procedures,
        )

    async def _query(
        self,
        cypher: str,
        params: Mapping[str, Any] | None,
        *,
        read_only: bool,
        timeout: float | None,  # noqa: ASYNC109 — the server-side limit
        limit: int | None,
    ) -> _Result:
        if not isinstance(cypher, str) or not cypher.strip():
            raise CypherError("the query is empty")
        if limit is not None and (isinstance(limit, bool) or limit < 1):
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        if read_only:
            await self._check_read_only(cypher, params, timeout)
        result = await self._run(cypher, params, read=read_only, timeout=timeout, limit=limit)
        result.rows = [
            {k: to_plain(v, max_list_items=self._max_list_items) for k, v in row.items()}
            for row in result.rows
        ]
        return result

    async def query(
        self,
        cypher: str,
        params: Mapping[str, Any] | None = None,
        *,
        read_only: bool = False,
        timeout: float | None = None,  # noqa: ASYNC109 — the server-side limit
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run one Cypher statement; return its rows as plain dicts.

        Nodes, relationships, paths, temporal and spatial values are
        converted to JSON-friendly Python (see :func:`~loomflow.graphdb.
        _cypher.to_plain`); long lists are cut to ``max_list_items``.
        At most ``limit`` rows are returned (default: the graph's
        ``max_rows``); the rest are discarded unread.

        ``read_only=True`` refuses a statement that isn't a plain read
        (:class:`CypherNotReadOnly`, see the module docstring) and runs
        the rest in READ access mode. Without it the statement runs as
        written — writes and schema commands included — so never pass
        text from a model or a user that way.

        Raises :class:`CypherError` for a statement the server rejects,
        :class:`CypherTimeout` when it runs past ``timeout`` seconds
        (default: the graph's ``timeout``), and :class:`GraphUnavailable`
        when the server can't be reached. All are :class:`GraphError`.
        """
        result = await self._query(
            cypher,
            params,
            read_only=read_only,
            timeout=timeout,
            limit=self._max_rows if limit is None else limit,
        )
        return result.rows

    # ---- schema ------------------------------------------------------------

    async def schema(self, *, refresh: bool = False) -> GraphSchema:
        """Labels, relationship types, their properties, which labels
        each relationship connects, indexes and constraints.

        Read with built-in procedures only (``db.schema.
        nodeTypeProperties``, ``db.schema.relTypeProperties``,
        ``db.schema.visualization``, ``SHOW INDEXES``, ``SHOW
        CONSTRAINTS``) — no APOC. The two property procedures scan the
        graph, so on a large database this takes a while; the result is
        cached until ``refresh=True``.
        """
        if self._schema is not None and not refresh:
            return self._schema

        nodes: dict[str, dict[str, PropertyInfo]] = {}
        for row in (await self._run("CALL db.schema.nodeTypeProperties()", read=True)).rows:
            for label in row.get("nodeLabels") or ():
                bucket = nodes.setdefault(label, {})
                if row.get("propertyName") is not None:
                    _merge_property(
                        bucket,
                        row["propertyName"],
                        row.get("propertyTypes") or (),
                        bool(row.get("mandatory")),
                    )

        rels: dict[str, dict[str, PropertyInfo]] = {}
        for row in (await self._run("CALL db.schema.relTypeProperties()", read=True)).rows:
            bucket = rels.setdefault(_strip_rel_type(str(row.get("relType") or "")), {})
            if row.get("propertyName") is not None:
                _merge_property(
                    bucket,
                    row["propertyName"],
                    row.get("propertyTypes") or (),
                    bool(row.get("mandatory")),
                )

        patterns: set[tuple[str, str, str]] = set()
        for row in (await self._run("CALL db.schema.visualization()", read=True)).rows:
            for rel in row.get("relationships") or ():
                starts = getattr(rel.start_node, "labels", ())
                ends = getattr(rel.end_node, "labels", ())
                patterns.update((a, rel.type, b) for a in starts for b in ends)
                rels.setdefault(rel.type, {})
            for node in row.get("nodes") or ():
                for label in node.labels:
                    nodes.setdefault(label, {})

        indexes = [
            IndexInfo(
                name=row["name"],
                type=row["type"],
                entity_type=row["entityType"],
                labels_or_types=tuple(row.get("labelsOrTypes") or ()),
                properties=tuple(row.get("properties") or ()),
                state=str(row.get("state") or ""),
            )
            for row in (
                await self._run(
                    "SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, "
                    "properties, state WHERE type <> 'LOOKUP' "
                    "RETURN name, type, entityType, labelsOrTypes, properties, state "
                    "ORDER BY name",
                    read=True,
                )
            ).rows
        ]
        constraints = [
            ConstraintInfo(
                name=row["name"],
                type=row["type"],
                entity_type=row["entityType"],
                labels_or_types=tuple(row.get("labelsOrTypes") or ()),
                properties=tuple(row.get("properties") or ()),
            )
            for row in (
                await self._run(
                    "SHOW CONSTRAINTS YIELD name, type, entityType, labelsOrTypes, "
                    "properties RETURN name, type, entityType, labelsOrTypes, properties "
                    "ORDER BY name",
                    read=True,
                )
            ).rows
        ]

        def ordered(source: dict[str, dict[str, PropertyInfo]]) -> dict[
            str, tuple[PropertyInfo, ...]
        ]:
            return {
                name: tuple(sorted(props.values(), key=lambda p: p.name))
                for name, props in sorted(source.items())
            }

        self._schema = GraphSchema(
            nodes=ordered(nodes),
            relationships=ordered(rels),
            patterns=tuple(sorted(patterns)),
            indexes=tuple(indexes),
            constraints=tuple(constraints),
        )
        return self._schema

    async def schema_text(self, *, refresh: bool = False) -> str:
        """:meth:`schema` as compact text for a prompt."""
        return (await self.schema(refresh=refresh)).to_text()

    # ---- agent tools -------------------------------------------------------

    def cypher_tool(
        self,
        *,
        name: str = "query_graph",
        description: str | None = None,
        max_rows: int = 50,
        timeout: float | None = None,
        include_schema: bool = True,
    ) -> Tool:
        """A tool that runs one READ-ONLY Cypher query and returns its
        rows as JSON.

        The query goes through the read-only guard (``query(...,
        read_only=True)``): a write, a schema command, ``LOAD CSV`` or
        an unlisted procedure comes back to the model as a tool error
        that says why, as do syntax errors and timeouts, so it can fix
        the query. At most ``max_rows`` rows are returned, with a note
        when there were more.

        ``include_schema=True`` puts the graph's schema in the tool
        description. It is the snapshot :meth:`schema` holds *now* — it
        does not follow later changes to the graph — so the schema must
        have been loaded: ``await graph.schema()`` first, or build the
        tools with ``await graph.tools()``, which does that. Pass
        ``include_schema=False`` (and give the model
        :meth:`schema_tool`) to skip it.
        """
        from ..tools.registry import tool

        if max_rows < 1:
            raise ConfigError(f"max_rows must be >= 1, got {max_rows!r}")
        text = description or (
            "Run one read-only Cypher query on the Neo4j graph and get the rows "
            f"back as JSON (at most {max_rows}). Only reads are allowed: a statement "
            "that writes, changes the schema, uses LOAD CSV or calls an unlisted "
            "procedure is refused with the reason. If the call fails, read the "
            "error, fix the query and call again."
        )
        if include_schema:
            if self._schema is None:
                raise ConfigError(
                    "cypher_tool(include_schema=True) needs the schema loaded: "
                    "call `await graph.schema()` first, use `await graph.tools()`, "
                    "or pass include_schema=False"
                )
            text += (
                "\n\nGraph schema (a snapshot from when this tool was built):\n"
                + self._schema.to_text()
            )

        async def query_graph(cypher: str) -> str:
            result = await self._query(
                cypher, None, read_only=True, timeout=timeout, limit=max_rows
            )
            return _rows_json(result, max_rows)

        return tool(name=name, description=text)(query_graph)

    def schema_tool(self, *, name: str = "graph_schema", description: str | None = None) -> Tool:
        """A tool that returns the graph's current schema as text (it
        re-reads the schema on every call)."""
        from ..tools.registry import tool

        async def graph_schema() -> str:
            return await self.schema_text(refresh=True)

        return tool(
            name=name,
            description=description
            or (
                "Describe the Neo4j graph: node labels, relationship types, their "
                "properties, which labels each relationship connects, and indexes. "
                "Call this before writing a Cypher query."
            ),
        )(graph_schema)

    def write_tool(
        self,
        *,
        name: str = "write_graph",
        description: str | None = None,
        max_rows: int = 50,
        timeout: float | None = None,
    ) -> Tool:
        """A tool that runs one Cypher statement with WRITE access.

        Marked ``destructive``, which only matters when the agent has
        permissions that ask: with
        ``Agent(permissions=StandardPermissions(), approval_handler=...)``
        every call needs approval. An agent built without
        ``permissions=`` allows every tool, this one included. It runs
        whatever it is given — ``DETACH DELETE``, ``DROP INDEX`` — so
        only hand it to an agent whose approvals someone answers.
        """
        from ..tools.registry import tool

        async def write_graph(cypher: str) -> str:
            result = await self._query(
                cypher, None, read_only=False, timeout=timeout, limit=max_rows
            )
            return _rows_json(result, max_rows, counters=True)

        return tool(
            name=name,
            description=description
            or (
                "Run one Cypher statement that changes the Neo4j graph (CREATE, "
                "MERGE, SET, DELETE, index and constraint commands). Returns the "
                "rows it produced and what it changed, as JSON."
            ),
            destructive=True,
        )(write_graph)

    async def tools(
        self,
        *,
        write: bool = False,
        max_rows: int = 50,
        timeout: float | None = None,  # noqa: ASYNC109 — the server-side limit
        include_schema: bool = True,
    ) -> list[Tool]:
        """``[schema tool, read-only query tool]`` (plus the write tool
        with ``write=True``), ready for ``Agent(tools=...)``. Loads the
        schema first so the query tool's description can carry it."""
        if include_schema:
            await self.schema()
        out = [
            self.schema_tool(),
            self.cypher_tool(max_rows=max_rows, timeout=timeout, include_schema=include_schema),
        ]
        if write:
            out.append(self.write_tool(max_rows=max_rows, timeout=timeout))
        return out

    # ---- writing a knowledge graph -----------------------------------------

    async def _ensure_unique(self, label: str, key: str = "id") -> None:
        """A uniqueness constraint on ``(label).key`` — what makes
        ``MERGE`` by id safe under concurrency. Made once per graph
        object."""
        name = f"loomflow_{label}_{key}_unique"[:63]
        if name in self._constraints_made:
            return
        await self._run(
            f"CREATE CONSTRAINT {quote(name)} IF NOT EXISTS "
            f"FOR (n:{quote(label)}) REQUIRE n.{quote(key)} IS UNIQUE"
        )
        self._constraints_made.add(name)

    async def add_triples(
        self,
        triples: Iterable[Triple | tuple[str, str, str]],
        *,
        base_label: str = "Entity",
        source: str | None = None,
        source_label: str = "Document",
    ) -> dict[str, int]:
        """Write ``(subject) -[predicate]-> (object)`` triples.

        Every node gets ``base_label`` and is merged on ``(base_label,
        id)`` (a uniqueness constraint is created for it); a
        :class:`Triple`'s ``subject_label`` / ``object_label`` are added
        as extra labels. A relationship is merged on ``(start, type,
        end)``, so writing the same triples again changes nothing.

        ``source`` links what was written to where it came from:
        ``(:source_label {id: source})-[:MENTIONS]->(node)`` for every
        node. With ``source_label`` set to a vector store's chunk label
        and ``source`` to a chunk id, a ``retrieval_query`` can walk
        from a matched chunk to its entities.

        Labels and predicates must be plain identifiers (they become
        labels and relationship types). On Neo4j 5.26+ they are sent as
        parameters (``SET n:$(label)``); on older servers, where that
        syntax doesn't exist, rows are grouped per label / type and the
        validated name is quoted into the statement. No APOC either way.

        All of it is one transaction. Returns the server's counters
        (``nodes_created``, ``relationships_created``, …; zero ones
        omitted).
        """
        items = [_as_triple(t) for t in triples]
        base = quote(validate_identifier(base_label, "base_label"))
        src = quote(validate_identifier(source_label, "source_label"))
        if not items:
            return {}
        info = await self.server_info()
        await self._ensure_unique(base_label)
        if source is not None:
            await self._ensure_unique(source_label)

        node_ids: dict[str, None] = {}
        labelled: dict[tuple[str, str], None] = {}
        edges: dict[tuple[str, str, str], dict[str, Any]] = {}
        for t in items:
            node_ids[t.subject] = node_ids[t.object] = None
            if t.subject_label:
                labelled[(t.subject, t.subject_label)] = None
            if t.object_label:
                labelled[(t.object, t.object_label)] = None
            edges.setdefault((t.subject, t.predicate, t.object), {}).update(t.properties)

        statements: list[tuple[str, dict[str, Any]]] = []
        for ids in _batches(list(node_ids)):
            statements.append((f"UNWIND $ids AS id MERGE (n:{base} {{id: id}})", {"ids": ids}))
        label_rows: list[dict[str, str]] = [{"id": i, "label": label} for i, label in labelled]
        edge_rows: list[dict[str, Any]] = [
            {"s": s, "type": p, "o": o, "props": props} for (s, p, o), props in edges.items()
        ]
        if info.dynamic_labels:
            for batch in _batches(label_rows):
                statements.append(
                    (
                        f"UNWIND $rows AS row MATCH (n:{base} {{id: row.id}}) "
                        "SET n:$(row.label)",
                        {"rows": batch},
                    )
                )
            for rows in _batches(edge_rows):
                statements.append(
                    (
                        f"UNWIND $rows AS row MATCH (a:{base} {{id: row.s}}), "
                        f"(b:{base} {{id: row.o}}) "
                        "MERGE (a)-[r:$(row.type)]->(b) SET r += row.props",
                        {"rows": rows},
                    )
                )
        else:
            for label in sorted({r["label"] for r in label_rows}):
                ids = [r["id"] for r in label_rows if r["label"] == label]
                statements.append(
                    (
                        f"UNWIND $ids AS id MATCH (n:{base} {{id: id}}) SET n:{quote(label)}",
                        {"ids": ids},
                    )
                )
            for rel_type in sorted({r["type"] for r in edge_rows}):
                rows = [r for r in edge_rows if r["type"] == rel_type]
                statements.append(
                    (
                        f"UNWIND $rows AS row MATCH (a:{base} {{id: row.s}}), "
                        f"(b:{base} {{id: row.o}}) "
                        f"MERGE (a)-[r:{quote(rel_type)}]->(b) SET r += row.props",
                        {"rows": rows},
                    )
                )
        if source is not None:
            statements.append(
                (
                    f"MERGE (d:{src} {{id: $source}}) WITH d UNWIND $ids AS id "
                    f"MATCH (n:{base} {{id: id}}) MERGE (d)-[:MENTIONS]->(n)",
                    {"source": source, "ids": list(node_ids)},
                )
            )

        async def work(tx: Any) -> dict[str, int]:
            totals: dict[str, int] = {}
            for cypher, params in statements:
                result = await tx.run(cypher, params)
                counters = (await result.consume()).counters
                for name in _COUNTERS:
                    value = int(getattr(counters, name, 0) or 0)
                    if value:
                        totals[name] = totals.get(name, 0) + value
            return totals

        totals = await self._write_transaction(work)
        self._schema = None  # the cached schema may be stale now
        return totals


def _rows_json(result: _Result, max_rows: int, *, counters: bool = False) -> str:
    payload: dict[str, Any] = {"rows": result.rows, "row_count": len(result.rows)}
    if result.truncated:
        payload["truncated"] = True
        payload["note"] = (
            f"Only the first {max_rows} rows are shown; there were more. "
            "Add LIMIT, a narrower WHERE or an aggregation."
        )
    if counters:
        payload["changes"] = result.counters
    return json.dumps(payload, ensure_ascii=False, default=str)
