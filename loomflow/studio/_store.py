"""Studio's storage: one SQLite file.

The recording process writes it from a single background thread
(:class:`~loomflow.studio._writer.Writer`); the ``loom studio``
web app reads it, and writes only what people add from its pages
(scores, dataset cases). WAL mode lets them run at once, in one
process or several.

Search goes through an FTS5 full-text index (the ``search`` table,
with ``search_docs`` mapping each finished trace to its row there)
that the writer keeps up to date, when the SQLite build has FTS5;
otherwise it scans the recorded text.

Times are stored as UTC epoch seconds (``REAL``); JSON columns hold
compact ``json.dumps`` text.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import sqlite3
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from ._queries import StudioQueries
from ._sql import _dumps, _has_column, _has_table, _loads, _meta, _set_meta

_LOG = logging.getLogger("loomflow.studio")

SCHEMA_VERSION = 3

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    project TEXT NOT NULL,
    kind TEXT NOT NULL,
    name TEXT,
    agent_key TEXT,
    agent_version INTEGER,
    run_id TEXT,
    user_id TEXT,
    session_id TEXT,
    input TEXT,
    output TEXT,
    status TEXT NOT NULL,
    error TEXT,
    interruption_reason TEXT,
    model TEXT,
    started_at REAL NOT NULL,
    ended_at REAL,
    duration_ms REAL,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    tags TEXT,
    metadata TEXT,
    experiment_id TEXT,
    case_key TEXT,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    tool_errors INTEGER NOT NULL DEFAULT 0,
    steps INTEGER NOT NULL DEFAULT 0,
    heartbeat_at REAL
);
CREATE INDEX IF NOT EXISTS traces_by_time ON traces (project, started_at DESC);
CREATE INDEX IF NOT EXISTS traces_by_session ON traces (session_id);
CREATE INDEX IF NOT EXISTS traces_by_agent ON traces (project, agent_key, agent_version);
CREATE INDEX IF NOT EXISTS traces_by_user ON traces (project, user_id);
CREATE INDEX IF NOT EXISTS traces_by_model ON traces (project, model);
CREATE INDEX IF NOT EXISTS traces_by_experiment ON traces (experiment_id, case_key)
    WHERE experiment_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS traces_for_trends ON traces (project, started_at, experiment_id, status,
    duration_ms, cost_usd, tokens_in, tokens_out, agent_key, tool_errors, heartbeat_at);
CREATE TABLE IF NOT EXISTS spans (
    span_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    parent_id TEXT,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    run_id TEXT,
    started_at REAL NOT NULL,
    ended_at REAL,
    duration_ms REAL,
    status TEXT NOT NULL,
    error TEXT,
    attributes TEXT,
    content TEXT
);
CREATE INDEX IF NOT EXISTS spans_by_trace ON spans (trace_id, started_at);
CREATE INDEX IF NOT EXISTS spans_by_run ON spans (run_id);
CREATE TABLE IF NOT EXISTS agents (
    project TEXT NOT NULL,
    agent_key TEXT NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    first_seen REAL NOT NULL,
    last_seen REAL NOT NULL,
    PRIMARY KEY (project, agent_key)
);
CREATE TABLE IF NOT EXISTS agent_versions (
    project TEXT NOT NULL,
    agent_key TEXT NOT NULL,
    version INTEGER NOT NULL,
    fingerprint TEXT NOT NULL,
    definition TEXT NOT NULL,
    changes TEXT NOT NULL,
    first_seen REAL NOT NULL,
    PRIMARY KEY (project, agent_key, version),
    UNIQUE (project, agent_key, fingerprint)
);
CREATE TABLE IF NOT EXISTS scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT,
    span_id TEXT,
    run_id TEXT,
    key TEXT NOT NULL,
    score REAL,
    value TEXT,
    comment TEXT,
    source TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS scores_by_trace ON scores (trace_id);
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    project TEXT NOT NULL,
    name TEXT NOT NULL,
    dataset TEXT NOT NULL,
    agent_key TEXT,
    agent_version INTEGER,
    agent_definition TEXT,
    started_at REAL NOT NULL,
    ended_at REAL,
    summary TEXT,
    metadata TEXT
);
CREATE TABLE IF NOT EXISTS experiment_cases (
    experiment_id TEXT NOT NULL,
    case_key TEXT NOT NULL,
    position INTEGER NOT NULL,
    input TEXT,
    expected TEXT,
    output TEXT,
    trace_id TEXT,
    run_id TEXT,
    scores TEXT,
    error TEXT,
    trials TEXT,
    PRIMARY KEY (experiment_id, case_key)
);
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    project TEXT NOT NULL,
    name TEXT NOT NULL,
    created_at REAL NOT NULL,
    UNIQUE (project, name)
);
CREATE TABLE IF NOT EXISTS dataset_cases (
    id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    input TEXT NOT NULL,
    expected TEXT,
    trace_id TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS dataset_cases_by_dataset ON dataset_cases (dataset_id, created_at);
"""

# Columns added since the first schema, for files an older version made:
#
# * ``traces.cached_tokens``: input tokens read from the provider's cache.
# * ``traces.tool_errors``: tool calls in the run that failed.
# * ``traces.steps``: steps recorded so far (a running trace shows it).
# * ``traces.heartbeat_at``: when the recording process last wrote about
#   a running trace; one that went quiet has stopped reporting.
# * ``experiment_cases.trials``: when each case runs more than once, a JSON
#   list of its runs: ``{"trace_id", "run_id", "output", "scores", "error"}``.
#   The row's own ``scores`` are then the means over them.
_ADDED_COLUMNS = (
    ("traces", "cached_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("traces", "tool_errors", "INTEGER NOT NULL DEFAULT 0"),
    ("traces", "steps", "INTEGER NOT NULL DEFAULT 0"),
    ("traces", "heartbeat_at", "REAL"),
    ("experiment_cases", "trials", "TEXT"),
)

_SEARCH_TABLE = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(body, tokenize = 'unicode61 remove_diacritics 2')"
)
# A trace's row in ``search``, so it can be replaced or deleted without
# scanning the index.
_SEARCH_DOCS = "CREATE TABLE IF NOT EXISTS search_docs (trace_id TEXT PRIMARY KEY, doc INTEGER NOT NULL)"
# Text indexed per trace, at most.
_SEARCH_MAX = 100_000


# Held to open or close a connection: SQLite 3.51.0 and 3.51.1 can
# deadlock when one thread opens a file as another closes it.
opening = threading.Lock()


class _Connection(sqlite3.Connection):
    # Whether this (writer) connection keeps the search index up to date.
    search_ready = False

    def close(self) -> None:
        with opening:
            super().close()


def _open(target: str | Path, *, timeout: float = 10.0, uri: bool = False) -> _Connection:
    with opening:
        conn: _Connection = sqlite3.connect(
            target, timeout=timeout, uri=uri, check_same_thread=False, factory=_Connection
        )
    return conn


def _use_wal(conn: sqlite3.Connection) -> None:
    """Put the file in WAL mode. Switching can report "locked" without
    waiting while another process creates the same file, so retry."""
    delay = 0.02
    deadline = time.monotonic() + 10.0
    while True:
        try:
            if conn.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
                conn.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or time.monotonic() > deadline:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.5)


def _add_columns(conn: sqlite3.Connection) -> None:
    """Bring a file an older version made up to this schema. Another
    process may be doing the same: a column it added first is fine."""
    for table, column, kind in _ADDED_COLUMNS:
        if _has_table(conn, table) and not _has_column(conn, table, column):
            try:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
            except sqlite3.OperationalError as exc:
                if "duplicate column" not in str(exc):
                    raise


def _strings(value: Any, out: list[str]) -> None:
    """Every string and number in ``value``, and its mappings' keys."""
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            out.append(str(key))
            _strings(item, out)
    elif isinstance(value, list | tuple):
        for item in value:
            _strings(item, out)
    elif isinstance(value, int | float) and not isinstance(value, bool):
        out.append(str(value))


def search_body(trace: Mapping[str, Any], spans: Sequence[Mapping[str, Any]]) -> str:
    """The text a trace is found by: its ids, input, output and error,
    and each step's name and content. Model messages are left out:
    each call repeats the conversation so far, which the other steps
    already hold."""
    out = [
        str(trace[key])
        for key in ("trace_id", "run_id", "name", "user_id", "session_id", "input", "output", "error")
        if trace.get(key)
    ]
    for span in spans:
        out.extend(str(span[key]) for key in ("name", "run_id", "error") if span.get(key))
        content = span.get("content") or {}
        if isinstance(content, str):
            content = _loads(content) or {}
        for key, value in content.items():
            if key != "messages":
                _strings(value, out)
    return "\n".join(out)[:_SEARCH_MAX]


def _index(conn: sqlite3.Connection, trace_id: str, body: str) -> None:
    row = conn.execute("SELECT doc FROM search_docs WHERE trace_id = ?", (trace_id,)).fetchone()
    if row is not None:
        conn.execute("UPDATE search SET body = ? WHERE rowid = ?", (body, row[0]))
    else:
        doc = conn.execute("INSERT INTO search (body) VALUES (?)", (body,)).lastrowid
        conn.execute("INSERT INTO search_docs (trace_id, doc) VALUES (?, ?)", (trace_id, doc))


def _team(definition: Mapping[str, Any]) -> tuple[Any, ...]:
    """The agents in a structure and how they're connected, tools left
    out (the tools line covers those)."""
    graph = definition.get("structure") or {}
    nodes = {n["id"]: n for n in graph.get("nodes", []) if n.get("kind") != "tool"}
    labels = sorted((n["kind"], n["label"], n.get("detail", "")) for n in nodes.values())
    edges = sorted(
        (nodes[e["source"]]["label"], nodes[e["target"]]["label"], e.get("label", ""))
        for e in graph.get("edges", [])
        if e["source"] in nodes and e["target"] in nodes
    )
    return tuple(labels), tuple(edges)


def _sum_up(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What a case's row says about its runs: the mean of each score,
    how many failed, and the first one's answer."""
    values: dict[str, list[float]] = {}
    for run in runs:
        for name, value in run["scores"].items():
            values.setdefault(name, []).append(float(value))
    errors = [run["error"] for run in runs if run["error"]]
    return {
        "output": runs[0]["output"],
        "run_id": runs[0]["run_id"],
        "scores": {name: sum(v) / len(v) for name, v in values.items()},
        "error": f"{len(errors)} of {len(runs)} runs: {errors[0]}" if errors else None,
    }


def describe_changes(old: Mapping[str, Any], new: Mapping[str, Any]) -> str:
    """One readable line saying how ``new`` differs from ``old``
    (two agent definitions), e.g. ``"Model a to b. Tool added: x."``."""
    parts: list[str] = []
    for key in ("model", "architecture", "classifier"):
        if old.get(key) != new.get(key) and (old.get(key) or new.get(key)):
            parts.append(f"{key.capitalize()} {old.get(key) or 'none'} to {new.get(key) or 'none'}.")
    old_tools = {t["name"]: t for t in old.get("tools") or []}
    new_tools = {t["name"]: t for t in new.get("tools") or []}
    if added := sorted(new_tools.keys() - old_tools.keys()):
        parts.append(f"Tool{'s' if len(added) > 1 else ''} added: {', '.join(added)}.")
    if removed := sorted(old_tools.keys() - new_tools.keys()):
        parts.append(f"Tool{'s' if len(removed) > 1 else ''} removed: {', '.join(removed)}.")
    # Versions from before a tool's description was kept don't have it.
    if edited := sorted(
        name for name in old_tools.keys() & new_tools.keys()
        if any(
            field in old_tools[name] and field in new_tools[name]
            and old_tools[name][field] != new_tools[name][field]
            for field in ("destructive", "description", "parameters", "digest")
        )
    ):
        parts.append(f"Tool{'s' if len(edited) > 1 else ''} changed: {', '.join(edited)}.")
    if any(old.get(key) != new.get(key) for key in ("instructions", "instructions_digest")):
        parts.append("Instructions edited.")
    if old.get("nodes") != new.get("nodes") or old.get("edges") != new.get("edges"):
        parts.append("Graph changed.")
    elif _team(old) != _team(new):
        parts.append("Team or routing changed.")
    elif old.get("structure") != new.get("structure") and not (added or removed):
        parts.append("A team member's tools changed.")
    shown = {
        "model", "architecture", "classifier", "tools", "instructions", "instructions_digest", "nodes",
        "edges", "structure",
    }
    others = sorted(k for k in set(old) | set(new) if k not in shown and old.get(k) != new.get(k))
    if others:
        parts.append(f"Changed: {', '.join(others)}.")
    return " ".join(parts) or "No visible change."


def newer_schema(path: Path, version: int) -> str:
    return (
        f"{path} was written by a newer loomflow (Studio schema {version}, this one knows {SCHEMA_VERSION})."
        " Upgrade loomflow here; until then parts of it may be missing or fail to show."
    )


def check_file(path: Path) -> None:
    """Raise if runs can't be recorded to ``path``: a folder that can't
    be made or written, a file that isn't a Studio database. A new file
    gets its schema. Anything slow (a lock another process holds, an
    upgrade of a large older file) is left to the writer thread."""
    if not path.exists() or path.stat().st_size == 0:
        StudioStore(path)
        return
    conn = _open(path, timeout=0.2)
    try:
        conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
        conn.execute("BEGIN IMMEDIATE")
        conn.rollback()
    except sqlite3.OperationalError as exc:
        if "locked" not in str(exc) and "busy" not in str(exc):
            raise
    finally:
        conn.close()


class StudioStore(StudioQueries):
    """The Studio database at ``path``.

    A store opened for writing creates the file and schema; a
    read-only store (``readonly=True``, what the web app reads with)
    never creates or changes anything. Every method opens its own short
    connection, except :meth:`writer`, which the recorder's thread
    holds for its lifetime.
    """

    def __init__(self, path: str | Path, *, readonly: bool = False) -> None:
        self.path = Path(path)
        self.readonly = readonly
        if readonly:
            self._warn_if_newer()
        if not readonly:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # A new file holds prompts and replies: for its owner only.
            # (An existing file keeps its mode; SQLite gives its -wal and
            # -shm files the same one.)
            with suppress(FileExistsError):
                os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
            conn = self._connect()
            try:
                self._upgrade(conn)
            finally:
                conn.close()

    def _warn_if_newer(self) -> None:
        with suppress(sqlite3.Error, ValueError), self._read() as conn:
            found = int(_meta(conn, "schema_version") or 0)
            if found > SCHEMA_VERSION:
                _LOG.warning(newer_schema(self.path, found))

    def is_blank(self) -> bool:
        """Whether nothing has been created in the file yet."""
        with self._read() as conn:
            return not conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0]

    def _upgrade(self, conn: _Connection) -> None:
        """Create what the file lacks of this version's schema."""
        found = _meta(conn, "schema_version") if _has_table(conn, "meta") else None
        _add_columns(conn)
        # A new file gets all of it at once: a page may be reading already.
        conn.executescript(_SCHEMA if found is not None else f"BEGIN IMMEDIATE;{_SCHEMA};COMMIT;")
        if found is not None and int(found) >= SCHEMA_VERSION:
            if int(found) > SCHEMA_VERSION:
                _LOG.warning(newer_schema(self.path, int(found)))
            return
        with conn:
            conn.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            conn.execute(
                "UPDATE meta SET value = ? WHERE key = 'schema_version' AND CAST(value AS INTEGER) < ?",
                (str(SCHEMA_VERSION), SCHEMA_VERSION),
            )

    # ---- connections ---------------------------------------------------

    def _connect(self) -> _Connection:
        # ``timeout`` waits out another process's lock (several
        # processes may record to one file), including while the
        # first of them switches the file to WAL.
        if self.readonly:
            # As a URI, with ``%``, ``#`` and ``?`` in the path escaped.
            conn = _open(f"{self.path.absolute().as_uri()}?mode=ro", uri=True)
        else:
            conn = _open(self.path)
            if conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0] == 0:
                # A new file: let pruning hand space back. SQLite takes
                # this only before the first table and the switch to WAL.
                conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
            _use_wal(conn)
            conn.execute("PRAGMA synchronous=NORMAL")
        conn.row_factory = sqlite3.Row
        return conn

    def writer(self) -> _Connection:
        """A connection for the recorder's writer thread."""
        if self.readonly:
            raise RuntimeError("a read-only StudioStore can't write")
        return self._connect()

    @contextmanager
    def write(self) -> Iterator[_Connection]:
        """One transaction on a new connection (the web app's writes)."""
        conn = self.writer()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    # ---- search and pruning (the writer) -------------------------------

    @staticmethod
    def prepare_search(conn: _Connection) -> bool:
        """Get the search index ready for ``conn`` to keep up to date:
        create it, and index the traces already recorded, unless it is
        complete. Returns ``False`` when this SQLite has no FTS5; search
        then scans the recorded text, for every reader of the file."""
        conn.execute("BEGIN IMMEDIATE")
        try:
            state = _meta(conn, "search")
            try:
                conn.execute(_SEARCH_TABLE)
            except sqlite3.OperationalError:
                if state != "off":
                    _set_meta(conn, "search", "off")
                conn.commit()
                conn.search_ready = False
                return False
            conn.execute(_SEARCH_DOCS)
            if state != "fts5":
                conn.execute("DELETE FROM search")
                conn.execute("DELETE FROM search_docs")
                traces = conn.execute(
                    "SELECT trace_id, run_id, name, user_id, session_id, input, output, error FROM traces"
                    " WHERE status != 'running'"
                ).fetchall()
                for trace in traces:
                    spans = conn.execute(
                        "SELECT name, run_id, error, content FROM spans WHERE trace_id = ?",
                        (trace["trace_id"],),
                    ).fetchall()
                    _index(conn, trace["trace_id"], search_body(dict(trace), [dict(s) for s in spans]))
                _set_meta(conn, "search", "fts5")
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        conn.search_ready = True
        return True

    @staticmethod
    def prune(conn: _Connection, before: float, *, batch: int = 500) -> int:
        """Delete the runs started before ``before`` (epoch seconds) with
        their steps, scores and search entries; eval runs are kept.
        Commits after each ``batch`` traces, so other writers aren't
        held up. Returns how many traces were deleted."""
        deleted = 0
        while True:
            ids = [
                r[0]
                for r in conn.execute(
                    "SELECT trace_id FROM traces WHERE started_at < ? AND experiment_id IS NULL LIMIT ?",
                    (before, batch),
                ).fetchall()
            ]
            if not ids:
                break
            marks = ", ".join("?" for _ in ids)
            with conn:
                conn.execute(f"DELETE FROM spans WHERE trace_id IN ({marks})", ids)
                conn.execute(f"DELETE FROM scores WHERE trace_id IN ({marks})", ids)
                if conn.search_ready:
                    conn.execute(
                        f"DELETE FROM search WHERE rowid IN (SELECT doc FROM search_docs WHERE trace_id IN ({marks}))",
                        ids,
                    )
                    conn.execute(f"DELETE FROM search_docs WHERE trace_id IN ({marks})", ids)
                conn.execute(f"DELETE FROM traces WHERE trace_id IN ({marks})", ids)
            deleted += len(ids)
        if deleted:
            conn.execute("PRAGMA incremental_vacuum").fetchall()
        return deleted

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN")  # one view of the file, while runs are being written
            yield conn
        finally:
            conn.close()

    # ---- writes (called on the writer thread's connection) -------------

    @staticmethod
    def upsert_agent(
        conn: sqlite3.Connection,
        project: str,
        agent: Mapping[str, Any],
        at: float,
    ) -> int:
        """Record ``agent`` (``key``, ``name``, ``kind``, ``fingerprint``,
        ``definition``) in the catalog; return its version number. A
        fingerprint not seen before for this agent becomes the next
        version, with a note on what changed since the previous one. A
        version from before tools' descriptions were kept (no second
        part in its fingerprint) that is the same in all else is this
        one, and gets them now."""
        key, fingerprint = agent["key"], agent["fingerprint"]
        conn.execute(
            "INSERT INTO agents (project, agent_key, name, kind, first_seen, last_seen)"
            " VALUES (?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (project, agent_key) DO UPDATE SET"
            " name = excluded.name, kind = excluded.kind,"
            " last_seen = MAX(agents.last_seen, excluded.last_seen)",
            (project, key, agent["name"], agent["kind"], at, at),
        )
        row = conn.execute(
            "SELECT version FROM agent_versions WHERE project = ? AND agent_key = ? AND fingerprint = ?",
            (project, key, fingerprint),
        ).fetchone()
        if row is not None:
            return int(row["version"])
        older, _, tools = fingerprint.partition(".")
        if tools:
            adopted = conn.execute(
                "UPDATE agent_versions SET fingerprint = ?, definition = ?"
                " WHERE project = ? AND agent_key = ? AND fingerprint = ? RETURNING version",
                (fingerprint, _dumps(agent["definition"]), project, key, older),
            ).fetchone()
            if adopted is not None:
                return int(adopted["version"])
        prev = conn.execute(
            "SELECT version, definition FROM agent_versions WHERE project = ? AND agent_key = ?"
            " ORDER BY version DESC LIMIT 1",
            (project, key),
        ).fetchone()
        version = int(prev["version"]) + 1 if prev is not None else 1
        changes = (
            describe_changes(json.loads(prev["definition"]), agent["definition"])
            if prev is not None
            else "First seen."
        )
        conn.execute(
            "INSERT INTO agent_versions"
            " (project, agent_key, version, fingerprint, definition, changes, first_seen)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (project, key, version, fingerprint, _dumps(agent["definition"]), changes, at),
        )
        return version

    @staticmethod
    def write_trace(
        conn: sqlite3.Connection,
        trace: Mapping[str, Any],
        spans: Sequence[Mapping[str, Any]],
        agents: Sequence[Mapping[str, Any]],
        *,
        search: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        """Insert or replace a trace with its spans, cataloguing every
        agent / workflow that ran in it. When ``spans`` are only those
        that changed since the last call, ``search`` is all of them."""
        project = trace["project"]
        versions: dict[str, int] = {}
        for agent in agents:
            versions[agent["key"]] = StudioStore.upsert_agent(
                conn, project, agent, trace["started_at"]
            )
        row = dict(trace)
        if row.get("agent_key") in versions:
            row["agent_version"] = versions[row["agent_key"]]
        row["tags"] = _dumps(row.get("tags") or [])
        row["metadata"] = _dumps(row.get("metadata") or {})
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        conn.execute(f"INSERT OR REPLACE INTO traces ({cols}) VALUES ({marks})", tuple(row.values()))
        conn.executemany(
            "INSERT OR REPLACE INTO spans (span_id, trace_id, parent_id, name, kind, run_id,"
            " started_at, ended_at, duration_ms, status, error, attributes, content)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    s["span_id"], trace["trace_id"], s.get("parent_id"), s["name"], s["kind"],
                    s.get("run_id"), s["started_at"], s.get("ended_at"), s.get("duration_ms"),
                    s.get("status", "ok"), s.get("error"),
                    _dumps(s.get("attributes") or {}), _dumps(s.get("content") or {}),
                )
                for s in spans
            ],
        )
        # A finished trace is indexed; its ``running`` row isn't.
        if getattr(conn, "search_ready", False) and row["status"] != "running":
            _index(conn, trace["trace_id"], search_body(trace, spans if search is None else search))

    @staticmethod
    def add_late_step(conn: sqlite3.Connection, run_id: str, span: Mapping[str, Any]) -> None:
        """Add a step to a run that is already stored (what a judge
        said about it), under the run's own step."""
        found = conn.execute(
            "SELECT trace_id, span_id FROM spans WHERE run_id = ? LIMIT 1", (run_id,)
        ).fetchone()
        if found is None:
            return  # the run wasn't recorded
        conn.execute(
            "INSERT OR REPLACE INTO spans (span_id, trace_id, parent_id, name, kind, run_id,"
            " started_at, ended_at, duration_ms, status, error, attributes, content)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                span["span_id"], found["trace_id"], found["span_id"], span["name"], span["kind"], None,
                span["started_at"], span["ended_at"], span["duration_ms"], span["status"], span["error"],
                _dumps(span["attributes"]), _dumps(span["content"]),
            ),
        )
        conn.execute("UPDATE traces SET steps = steps + 1 WHERE trace_id = ?", (found["trace_id"],))

    @staticmethod
    def add_score(conn: sqlite3.Connection, score: Mapping[str, Any]) -> None:
        """Insert a score, resolving its trace and span from ``run_id``
        when only that is known."""
        row = dict(score)
        if row.get("trace_id") is None and row.get("run_id"):
            found = conn.execute(
                "SELECT trace_id, span_id FROM spans WHERE run_id = ? LIMIT 1", (row["run_id"],)
            ).fetchone()
            if found is not None:
                row["trace_id"], row["span_id"] = found["trace_id"], found["span_id"]
        conn.execute(
            "INSERT INTO scores (trace_id, span_id, run_id, key, score, value, comment, source, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                row.get("trace_id"), row.get("span_id"), row.get("run_id"), row["key"],
                row.get("score"), row.get("value"), row.get("comment"), row["source"],
                row.get("created_at", time.time()),
            ),
        )

    @staticmethod
    def start_experiment(conn: sqlite3.Connection, exp: Mapping[str, Any]) -> None:
        version: int | None = None
        agent = exp.get("agent")
        if agent is not None:
            version = StudioStore.upsert_agent(conn, exp["project"], agent, exp["started_at"])
        conn.execute(
            "INSERT OR REPLACE INTO experiments (id, project, name, dataset, agent_key,"
            " agent_version, agent_definition, started_at, metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                exp["id"], exp["project"], exp["name"], exp["dataset"],
                agent["key"] if agent else None, version,
                _dumps(agent["definition"]) if agent else None,
                exp["started_at"], _dumps(exp.get("metadata") or {}),
            ),
        )

    @staticmethod
    def add_experiment_case(conn: sqlite3.Connection, case: Mapping[str, Any]) -> None:
        """Record a case's result. With ``trial`` set it is one run of a
        case that runs several times: it joins the case's ``trials``,
        and the row then sums up the runs so far."""
        trial = case.get("trial")
        trace_id = case.get("trace_id")
        if trace_id is None and case.get("run_id"):
            found = conn.execute(
                "SELECT trace_id FROM spans WHERE run_id = ? LIMIT 1", (case["run_id"],)
            ).fetchone()
            trace_id = found["trace_id"] if found is not None else None
        if trace_id is None:
            # A run that raised has no run id to go by.
            found = conn.execute(
                "SELECT trace_id, metadata FROM traces WHERE experiment_id = ? AND case_key = ?"
                " ORDER BY started_at DESC",
                (case["experiment_id"], case["case_key"]),
            ).fetchall()
            trace_id = next(
                (r["trace_id"] for r in found
                 if trial is None or (_loads(r["metadata"]) or {}).get("eval.trial") == trial),
                None,
            )
        if trace_id is not None:
            for score in case.get("score_rows") or ():
                StudioStore.add_score(conn, {**score, "trace_id": trace_id})
        trials: str | None = None
        if trial is not None:
            row = conn.execute(
                "SELECT trials FROM experiment_cases WHERE experiment_id = ? AND case_key = ?",
                (case["experiment_id"], case["case_key"]),
            ).fetchone()
            runs = [t for t in (_loads(row["trials"]) if row is not None else None) or [] if t["trial"] != trial]
            runs.append({
                "trial": trial, "trace_id": trace_id, "run_id": case.get("run_id"), "output": case.get("output"),
                "scores": dict(case.get("scores") or {}), "error": case.get("error"),
            })
            runs.sort(key=lambda t: int(t["trial"]))
            trials = _dumps(runs)
            case = {**case, **_sum_up(runs)}
            trace_id = runs[0]["trace_id"]
        conn.execute(
            "INSERT OR REPLACE INTO experiment_cases (experiment_id, case_key, position, input,"
            " expected, output, trace_id, run_id, scores, error, trials) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                case["experiment_id"], case["case_key"], case["position"], case.get("input"),
                case.get("expected"), case.get("output"), trace_id, case.get("run_id"),
                _dumps(case.get("scores") or {}), case.get("error"), trials,
            ),
        )

    @staticmethod
    def finish_experiment(conn: sqlite3.Connection, exp_id: str, ended_at: float, summary: Any) -> None:
        conn.execute(
            "UPDATE experiments SET ended_at = ?, summary = ? WHERE id = ?",
            (ended_at, _dumps(summary), exp_id),
        )

    @staticmethod
    def delete_score(conn: sqlite3.Connection, score_id: int) -> None:
        conn.execute("DELETE FROM scores WHERE id = ?", (score_id,))

    @staticmethod
    def delete_experiment(conn: sqlite3.Connection, exp_id: str) -> int:
        """Delete an experiment with its cases, and its runs with their
        steps, scores and search entries. Returns how many runs."""
        ids = "SELECT trace_id FROM traces WHERE experiment_id = ?"
        for table in ("spans", "scores"):
            conn.execute(f"DELETE FROM {table} WHERE trace_id IN ({ids})", (exp_id,))
        if _has_table(conn, "search_docs"):
            # The index goes stale, not wrong, where this SQLite can't change it.
            with suppress(sqlite3.OperationalError):
                conn.execute(
                    f"DELETE FROM search WHERE rowid IN (SELECT doc FROM search_docs WHERE trace_id IN ({ids}))",
                    (exp_id,),
                )
            conn.execute(f"DELETE FROM search_docs WHERE trace_id IN ({ids})", (exp_id,))
        deleted = conn.execute("DELETE FROM traces WHERE experiment_id = ?", (exp_id,)).rowcount
        conn.execute("DELETE FROM experiment_cases WHERE experiment_id = ?", (exp_id,))
        conn.execute("DELETE FROM experiments WHERE id = ?", (exp_id,))
        return deleted

    @staticmethod
    def add_dataset(conn: sqlite3.Connection, project: str, name: str) -> str:
        """The id of the dataset ``name`` in ``project``, created if new."""
        row = conn.execute("SELECT id FROM datasets WHERE project = ? AND name = ?", (project, name)).fetchone()
        if row is not None:
            return str(row["id"])
        dataset_id = "ds_" + secrets.token_hex(8)
        conn.execute(
            "INSERT INTO datasets (id, project, name, created_at) VALUES (?, ?, ?, ?)",
            (dataset_id, project, name, time.time()),
        )
        return dataset_id

    @staticmethod
    def rename_dataset(conn: sqlite3.Connection, dataset_id: str, name: str) -> bool:
        """Rename a dataset, and name it so in the experiments run on it,
        which are compared by dataset name. ``False`` when its project
        already has a dataset called ``name``."""
        row = conn.execute("SELECT project, name FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if row is None:
            return False
        try:
            conn.execute("UPDATE datasets SET name = ? WHERE id = ?", (name, dataset_id))
        except sqlite3.IntegrityError:
            return False
        conn.execute(
            "UPDATE experiments SET dataset = ? WHERE project = ? AND dataset = ?", (name, row["project"], row["name"])
        )
        return True

    @staticmethod
    def delete_dataset(conn: sqlite3.Connection, dataset_id: str) -> None:
        conn.execute("DELETE FROM dataset_cases WHERE dataset_id = ?", (dataset_id,))
        conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))

    @staticmethod
    def add_dataset_case(
        conn: sqlite3.Connection,
        *,
        project: str,
        dataset: str,
        input: str,
        expected: str | None,
        trace_id: str | None,
    ) -> str:
        """Add a case to the dataset named ``dataset`` in ``project``
        (created if new); a run already in it has its case updated.
        Returns the dataset's id."""
        dataset_id = StudioStore.add_dataset(conn, project, dataset)
        if trace_id is not None:
            row = conn.execute(
                "SELECT id FROM dataset_cases WHERE dataset_id = ? AND trace_id = ?", (dataset_id, trace_id)
            ).fetchone()
            if row is not None:
                StudioStore.save_case(conn, dataset_id, input=input, expected=expected, case_id=row["id"])
                return dataset_id
        StudioStore.save_case(conn, dataset_id, input=input, expected=expected, trace_id=trace_id)
        return dataset_id

    @staticmethod
    def save_case(
        conn: sqlite3.Connection,
        dataset_id: str,
        *,
        input: str,
        expected: str | None,
        case_id: str | None = None,
        trace_id: str | None = None,
    ) -> bool:
        """Change the dataset's case ``case_id``, or add a case (under
        that id, or one made from it if another dataset uses it). Returns whether it was
        already there."""
        if case_id is not None:
            # Ids are unique in the file: a case whose id another dataset
            # uses gets this one, so that importing it again finds it.
            own_id = f"{case_id}.{dataset_id.removeprefix('ds_')}"
            for known in (case_id, own_id):
                if conn.execute(
                    "UPDATE dataset_cases SET input = ?, expected = ? WHERE id = ? AND dataset_id = ?",
                    (input, expected, known, dataset_id),
                ).rowcount:
                    return True
            if conn.execute("SELECT 1 FROM dataset_cases WHERE id = ?", (case_id,)).fetchone() is not None:
                case_id = own_id
        conn.execute(
            "INSERT INTO dataset_cases (id, dataset_id, input, expected, trace_id, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (case_id or "case_" + secrets.token_hex(8), dataset_id, input, expected, trace_id, time.time()),
        )
        return False

    @staticmethod
    def delete_dataset_case(conn: sqlite3.Connection, dataset_id: str, case_id: str) -> None:
        conn.execute("DELETE FROM dataset_cases WHERE id = ? AND dataset_id = ?", (case_id, dataset_id))
