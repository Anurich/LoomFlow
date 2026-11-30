"""Driver-free Cypher helpers shared by the Neo4j backends.

Everything here is pure Python (no ``neo4j`` import), so it is unit
tested without a driver or a server:

* identifier validation and quoting — labels, relationship types,
  property keys and index names can't be query parameters, so they
  are validated once and only ever emitted backtick-quoted;
* the server version parser and the feature switches that depend on it;
* Lucene query escaping for the full-text index;
* conversion of driver values (nodes, relationships, paths, temporal
  and spatial values) to JSON-friendly Python;
* the read-only decision taken from an ``EXPLAIN`` summary.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any

from ..core.errors import ConfigError, LoomError

__all__ = [
    "CypherError",
    "CypherNotReadOnly",
    "CypherTimeout",
    "GraphError",
    "GraphUnavailable",
    "ServerInfo",
    "check_read_only",
    "lucene_query",
    "parse_version",
    "quote",
    "to_plain",
    "validate_identifier",
]


class GraphError(LoomError):
    """Anything the graph raises: catch this to handle a failed
    statement and an unreachable server alike."""


class GraphUnavailable(GraphError):
    """The server could not be reached: it is stopped, the address is
    wrong, or the connection dropped. The driver's own exception is
    the ``__cause__``."""


class CypherError(GraphError):
    """A Cypher statement was refused or failed on the server.

    ``code`` is the Neo4j status code (``Neo.ClientError.Statement.
    SyntaxError``, …) when the server produced one.
    """

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


class CypherNotReadOnly(CypherError):
    """A statement sent through the read-only path would write, change
    the schema, or do something else a read must not. ``reason`` says
    which."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"query refused, it is not read-only: {reason}")
        self.reason = reason


class CypherTimeout(CypherError):
    """A statement ran past its timeout and was terminated."""


# ---------------------------------------------------------------------------
# Identifiers
# ---------------------------------------------------------------------------

# Neo4j accepts almost anything between backticks; we accept much less.
# A name that passes can't contain a backtick, a quote, whitespace or a
# brace, so quoting it is always safe.
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,62}\Z")


def validate_identifier(name: Any, what: str) -> str:
    """Return ``name`` if it is a plain identifier (a letter or ``_``
    followed by letters, digits and ``_``, at most 63 characters), else
    raise :class:`ConfigError` naming ``what``."""
    if not isinstance(name, str) or not _IDENTIFIER_RE.fullmatch(name):
        raise ConfigError(
            f"invalid {what}: {name!r} (expected a letter or '_' followed by "
            "letters, digits and '_', at most 63 characters)"
        )
    return name


def quote(name: str) -> str:
    """Backtick-quote ``name`` for use in Cypher text. A backtick inside
    is doubled, so even a name read back from the database is safe."""
    return "`" + name.replace("`", "``") + "`"


# ---------------------------------------------------------------------------
# Server version
# ---------------------------------------------------------------------------

_VERSION_RE = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")


def parse_version(text: str) -> tuple[int, int, int]:
    """``"5.26.1"`` / ``"2026.10.2"`` / ``"5.27-aura"`` →
    ``(major, minor, patch)``."""
    match = _VERSION_RE.match(text.strip())
    if match is None:
        raise ConfigError(f"unrecognised Neo4j version: {text!r}")
    return (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0))


@dataclass(frozen=True)
class ServerInfo:
    """What the connected server is, and which syntax it accepts."""

    version: tuple[int, int, int]
    edition: str = ""

    @property
    def search_clause(self) -> bool:
        """The ``SEARCH`` clause (vector and full-text), 2026.01+.
        Older servers use the ``db.index.*.queryNodes`` procedures."""
        return self.version >= (2026, 1, 0)

    @property
    def dynamic_labels(self) -> bool:
        """``SET n:$(expr)`` / ``MERGE ()-[:$(expr)]->()``, 5.26+."""
        return self.version >= (5, 26, 0)


# ---------------------------------------------------------------------------
# Lucene (full-text index) query text
# ---------------------------------------------------------------------------

_LUCENE_SPECIAL = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')
_LUCENE_KEYWORDS = frozenset({"AND", "OR", "NOT"})
# Lucene refuses a boolean query of more than 1024 clauses.
_LUCENE_MAX_TERMS = 512


def lucene_query(text: str) -> str:
    """Turn free text into a Lucene query that matches its words and
    nothing else.

    Every character Lucene gives a meaning (``+ - && || ! ( ) { } [ ]
    ^ " ~ * ? : \\ /``) is escaped and the bare operators ``AND`` /
    ``OR`` / ``NOT`` are lower-cased, so a user's query can't select a
    field, open a range or fail to parse. Terms are OR-ed (Lucene's
    default), ranked by the index. Returns ``""`` when there is nothing
    to search for; the caller must not send that to the index.
    """
    terms: list[str] = []
    for raw in text.split():
        if raw in _LUCENE_KEYWORDS:
            raw = raw.lower()
        terms.append(_LUCENE_SPECIAL.sub(r"\\\1", raw))
        if len(terms) >= _LUCENE_MAX_TERMS:
            break
    return " ".join(terms)


# ---------------------------------------------------------------------------
# Driver values → plain Python
# ---------------------------------------------------------------------------


def to_plain(value: Any, *, max_list_items: int | None = None) -> Any:
    """Convert a value returned by the driver to JSON-friendly Python.

    * node → ``{"element_id", "labels", "properties"}``
    * relationship → ``{"element_id", "type", "start", "end", "properties"}``
    * path → ``{"nodes": [...], "relationships": [...]}``
    * date / time / datetime / duration → ISO-8601 text
    * point → ``{"srid", "x", "y"[, "z"]}``
    * bytes → ``{"base64": ...}``

    A list longer than ``max_list_items`` (an embedding, usually) is cut
    to that many items followed by a ``"... (+N more)"`` marker;
    ``None`` keeps lists whole. Types are recognised by shape rather
    than by class, so this needs no driver import.
    """
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, bytes | bytearray):
        return {"base64": base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, datetime | date | time):
        return value.isoformat()
    if isinstance(value, timedelta):
        return value.total_seconds()
    # Paths before nodes: a path also has ``nodes``.
    if hasattr(value, "relationships") and hasattr(value, "nodes"):
        return {
            "nodes": [to_plain(n, max_list_items=max_list_items) for n in value.nodes],
            "relationships": [
                to_plain(r, max_list_items=max_list_items) for r in value.relationships
            ],
        }
    if hasattr(value, "element_id") and hasattr(value, "labels"):
        return {
            "element_id": value.element_id,
            "labels": sorted(value.labels),
            "properties": _plain_map(value, max_list_items),
        }
    if hasattr(value, "element_id") and hasattr(value, "type"):
        return {
            "element_id": value.element_id,
            "type": value.type,
            "start": getattr(getattr(value, "start_node", None), "element_id", None),
            "end": getattr(getattr(value, "end_node", None), "element_id", None),
            "properties": _plain_map(value, max_list_items),
        }
    if hasattr(value, "srid") and isinstance(value, tuple):
        point: dict[str, Any] = {"srid": getattr(value, "srid", None)}
        point.update(zip(("x", "y", "z"), value, strict=False))
        return point
    iso = getattr(value, "iso_format", None)
    if callable(iso):  # neo4j.time.Date / Time / DateTime / Duration
        return iso()
    if isinstance(value, Mapping):
        return _plain_map(value, max_list_items)
    native = getattr(value, "to_native", None)
    if callable(native):  # neo4j.vector.Vector and friends
        return to_plain(native(), max_list_items=max_list_items)
    if isinstance(value, Iterable):
        items = list(value)
        extra = 0
        if max_list_items is not None and len(items) > max_list_items:
            extra = len(items) - max_list_items
            items = items[:max_list_items]
        out = [to_plain(item, max_list_items=max_list_items) for item in items]
        if extra:
            out.append(f"... (+{extra} more)")
        return out
    return str(value)


def _plain_map(value: Any, max_list_items: int | None) -> dict[str, Any]:
    return {str(k): to_plain(v, max_list_items=max_list_items) for k, v in value.items()}


# ---------------------------------------------------------------------------
# Read-only decision
# ---------------------------------------------------------------------------

# Plan operators a read-only query must not contain even though the
# server types the statement "r": they reach outside the graph or act
# on other sessions.
_FORBIDDEN_OPERATORS: dict[str, str] = {
    "LoadCSV": "LOAD CSV makes the server read a file or URL",
    "TransactionForeach": "CALL { ... } IN TRANSACTIONS commits its own transactions",
    "TransactionApply": "CALL { ... } IN TRANSACTIONS commits its own transactions",
    "TerminateTransactions": "TERMINATE TRANSACTIONS stops other sessions' work",
    "ShowTransactions": "SHOW TRANSACTIONS exposes other sessions' queries",
    "ShowSettings": "SHOW SETTINGS exposes the server configuration",
}

# Built-in procedures that only read the graph or its schema. Other
# read-mode built-ins are left out on purpose: ``db.stats.*`` records
# and returns other sessions' queries, ``db.resampleIndex`` and
# ``db.prepareForReplanning`` change planner state.
_READ_PROCEDURES = frozenset(
    {
        "db.awaitIndex",
        "db.awaitIndexes",
        "db.index.fulltext.listAvailableAnalyzers",
        "db.index.fulltext.queryNodes",
        "db.index.fulltext.queryRelationships",
        "db.index.vector.queryNodes",
        "db.index.vector.queryRelationships",
        "db.info",
        "db.labels",
        "db.ping",
        "db.propertyKeys",
        "db.relationshipTypes",
        "db.schema.nodeTypeProperties",
        "db.schema.relTypeProperties",
        "db.schema.visualization",
    }
)

_QUERY_TYPES: dict[str, str] = {
    "w": "it writes to the graph",
    "rw": "it writes to the graph",
    "s": "it is a schema or administration command",
}

_PROCEDURE_RE = re.compile(r"\s*([A-Za-z_][\w.]*)\s*\(")


def _walk_plan(plan: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    stack = [plan]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(node.get("children") or ())


def check_read_only(
    query_type: str | None,
    plan: Mapping[str, Any] | None,
    *,
    allowed_procedures: Iterable[str] = (),
) -> None:
    """Decide from an ``EXPLAIN`` summary whether a statement may run on
    the read-only path; raise :class:`CypherNotReadOnly` if not.

    Allowed: a statement the server types ``"r"`` whose plan has no
    ``LOAD CSV``, no ``CALL { } IN TRANSACTIONS``, no ``TERMINATE`` /
    ``SHOW TRANSACTIONS``, no ``SHOW SETTINGS``, and calls no procedure
    other than the built-in schema, index-query and label listing ones
    (plus ``allowed_procedures``: exact names or ``"ns.*"`` prefixes).
    Procedures are treated conservatively because a read-mode procedure
    (a plugin's, or ``db.stats.*``) can still fetch URLs, read files,
    run nested Cypher or expose other sessions' queries. Functions are
    not inspected.
    """
    if query_type != "r":
        raise CypherNotReadOnly(
            _QUERY_TYPES.get(query_type or "", f"unknown statement type {query_type!r}")
        )
    if plan is None:
        raise CypherNotReadOnly("the server returned no query plan to inspect")
    allowed = tuple(allowed_procedures)
    for node in _walk_plan(plan):
        operator = str(node.get("operatorType", "")).split("@", 1)[0]
        if operator in _FORBIDDEN_OPERATORS:
            raise CypherNotReadOnly(_FORBIDDEN_OPERATORS[operator])
        if operator == "ProcedureCall":
            details = str((node.get("args") or {}).get("Details", ""))
            match = _PROCEDURE_RE.match(details)
            name = match.group(1) if match else ""
            if not _procedure_allowed(name, allowed):
                raise CypherNotReadOnly(
                    f"procedure {name or details!r} is not on the read-only allow-list "
                    "(schema, index-query and label procedures, plus allowed_procedures=)"
                )


def _procedure_allowed(name: str, allowed: tuple[str, ...]) -> bool:
    if not name:
        return False
    if name in _READ_PROCEDURES:
        return True
    for entry in allowed:
        if entry.endswith(".*"):
            if name.startswith(entry[:-1]):
                return True
        elif name == entry:
            return True
    return False
