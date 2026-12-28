"""What the pages about recorded runs read: the list with its trends, one
run, a conversation, and the agents."""

from __future__ import annotations

import json
import math
import sqlite3
import time
import unicodedata
from bisect import bisect_left
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any

from ._sql import _fts_query, _has_column, _loads, _meta

STALE_AFTER = 30.0
"""Seconds without a word from a running trace's process before it counts
as having stopped reporting (it writes at least every 5)."""
STALE_SILENT = 3600.0
"""The same for a trace that never said anything (an older recorder)."""

SORTS: dict[str, tuple[str, str]] = {
    "newest": ("started_at", "DESC"),
    "oldest": ("started_at", "ASC"),
    "slowest": ("duration_ms", "DESC"),
    "fastest": ("duration_ms", "ASC"),
    "costliest": ("cost_usd", "DESC"),
    "cheapest": ("cost_usd", "ASC"),
    "most-tokens": ("tokens_in + tokens_out", "DESC"),
    "fewest-tokens": ("tokens_in + tokens_out", "ASC"),
}
MENU = 200
"""Names offered in one filter menu, at most."""


class RunQueries:
    """Mixed into ``StudioStore``, which provides the connection."""

    def _read(self) -> AbstractContextManager[sqlite3.Connection]:
        raise NotImplementedError

    # ---- the list ------------------------------------------------------

    def projects(self) -> list[str]:
        with self._read() as conn:
            found = set(_projects(conn))
            found.update(r[0] for r in conn.execute("SELECT DISTINCT project FROM experiments").fetchall())
        return sorted(found)

    def list_traces(
        self,
        *,
        sort: str = "newest",
        limit: int = 50,
        offset: int = 0,
        edges: Callable[[float, float], Sequence[float]] | None = None,
        previous: float | None = None,
        **filters: Any,
    ) -> dict[str, Any]:
        """Root runs in ``sort`` order (see :data:`SORTS`), plus totals
        over every match. ``filters`` are those of :func:`_where`. An
        ``offset`` past the end gives the last page.

        With ``edges`` (called with when the first and the last match
        started, returns ascending times) it also returns ``trend``: the
        totals between each two of them. ``previous`` (a time before
        ``since``) also returns the totals from there up to ``since``."""
        with self._read() as conn:
            now = time.time()
            clause, args = _where(conn, {**filters, "since": previous if previous is not None else filters.get("since")},
                                  now)
            failed = _tool_errors(conn)
            # One user's or one conversation's runs are few: sorting them
            # beats walking every run in order ("+" keeps SQLite from it).
            few = "+" if "user_id = ?" in clause or "session_id = ?" in clause else ""
            found = conn.execute(
                f"SELECT started_at, status, duration_ms, cost_usd, {failed} FROM traces WHERE {clause}"
                f" ORDER BY {few}started_at", args,
            ).fetchall()
            before: list[Any] = []
            if previous is not None:
                cut = bisect_left(found, filters["since"], key=lambda r: r[0])
                before, found = found[:cut], found[cut:]
                clause, args = f"{clause} AND started_at >= ?", [*args, filters["since"]]
            total = len(found)
            offset = max(0, min(offset, (total - 1) // limit * limit)) if total else 0
            ids = [r[0] for r in conn.execute(
                f"SELECT rowid FROM traces WHERE {clause} ORDER BY {few}{_order(sort)} LIMIT ? OFFSET ?",
                (*args, limit, offset),
            ).fetchall()]
            marks = ", ".join("?" for _ in ids)
            rows = {r["row_id"]: r for r in conn.execute(
                f"SELECT rowid AS row_id, * FROM traces WHERE rowid IN ({marks})", ids).fetchall()}
            traces = [_trace_row(rows[i], now) for i in ids]
            scores = _scores_for(conn, [t["trace_id"] for t in traces])
        for t in traces:
            t["scores"] = scores.get(t["trace_id"], [])
        out: dict[str, Any] = {"traces": traces, "offset": offset, **_totals(found)}
        if previous is not None:
            out["previous"] = _totals(before)
        if edges is not None and found:
            times = edges(found[0][0], found[-1][0])
            cuts = [bisect_left(found, at, key=lambda r: r[0]) for at in times]
            out["trend"] = [
                {"start": times[i], "end": times[i + 1], **_totals(found[cuts[i]:cuts[i + 1]])}
                for i in range(len(times) - 1)
            ]
        return out

    def shapes(self, trace_ids: Sequence[str], limit: int = 20_000) -> dict[str, list[dict[str, Any]]]:
        """The steps of these runs without what they recorded, by run:
        enough to draw them. Runs past ``limit`` steps in all are left
        out, the longest first."""
        if not trace_ids:
            return {}
        marks = ", ".join("?" for _ in trace_ids)
        out: dict[str, list[dict[str, Any]]] = {}
        with self._read() as conn:
            sizes = conn.execute(
                f"SELECT trace_id, COUNT(*) FROM spans WHERE trace_id IN ({marks}) GROUP BY trace_id ORDER BY 2",
                list(trace_ids)).fetchall()
            for trace_id, count in sizes:
                limit -= count
                if limit < 0:
                    break
                out[trace_id] = [dict(r) for r in conn.execute(
                    "SELECT span_id, parent_id, name, kind, started_at, ended_at, status FROM spans"
                    " WHERE trace_id = ? ORDER BY started_at, rowid", (trace_id,)).fetchall()]
        return out

    def neighbours(self, trace_id: str, *, sort: str = "newest", **filters: Any) -> dict[str, Any]:
        """The runs around ``trace_id`` in the list with this ``sort``
        and these ``filters``: ``previous`` and ``next`` (trace ids or
        ``None``), its ``position`` (from 1; ``None`` once it no longer
        matches) and the ``total``. It has neighbours even when it no
        longer matches: scoring takes a run out of "not scored"."""
        expr, direction = SORTS[sort]
        if expr == "duration_ms":  # running: last, either way
            expr = f"COALESCE(duration_ms, {'-1' if direction == 'DESC' else '9e99'})"
        ahead, behind = (("<", ">") if direction == "DESC" else (">", "<"))
        flipped = "ASC" if direction == "DESC" else "DESC"
        with self._read() as conn:
            row = conn.execute(f"SELECT rowid, {expr} FROM traces WHERE trace_id = ?", (trace_id,)).fetchone()
            if row is None:
                return {"previous": None, "next": None, "position": None, "total": 0}
            row_id, value = row
            clause, args = _where(conn, filters, time.time())
            before = f"({expr} {behind}= ? AND ({expr} {behind} ? OR rowid < ?))"
            after = f"({expr} {ahead}= ? AND ({expr} {ahead} ? OR rowid > ?))"
            at = (value, value, row_id)

            def one(sql: str, *more: Any) -> Any:
                found = conn.execute(sql, (*args, *more)).fetchone()
                return None if found is None else found[0]

            base = f"FROM traces WHERE {clause}"
            total = one(f"SELECT COUNT(*) {base}")
            position = None
            if one(f"SELECT 1 {base} AND rowid = ?", row_id):
                position = one(f"SELECT COUNT(*) {base} AND {before}", *at) + 1
            return {
                "previous": one(f"SELECT trace_id {base} AND {before} ORDER BY {expr} {flipped}, rowid DESC LIMIT 1", *at),
                "next": one(f"SELECT trace_id {base} AND {after} ORDER BY {expr} {direction}, rowid LIMIT 1", *at),
                "position": position,
                "total": total,
            }

    def same_input(self, trace: Mapping[str, Any], limit: int = 5) -> list[dict[str, Any]]:
        """Other runs of the same agent given the same input, newest first."""
        if not trace.get("input"):
            return []
        with self._read() as conn:
            rows = conn.execute(
                "SELECT * FROM traces WHERE project = ? AND agent_key IS ? AND input = ? AND trace_id != ?"
                " ORDER BY started_at DESC LIMIT ?",
                (trace["project"], trace.get("agent_key"), trace["input"], trace["trace_id"], limit),
            ).fetchall()
        now = time.time()
        return [_trace_row(r, now) for r in rows]

    def reruns_of(self, trace_id: str, limit: int = 5) -> list[dict[str, Any]]:
        """The runs "Run again" made from this one, newest first."""
        with self._read() as conn:
            rows = conn.execute(
                "SELECT * FROM traces WHERE metadata LIKE '%studio.rerun_of%'"
                " AND json_extract(metadata, '$.\"studio.rerun_of\"') = ? ORDER BY started_at DESC LIMIT ?",
                (trace_id, limit),
            ).fetchall()
        now = time.time()
        return [_trace_row(r, now) for r in rows]

    def earlier_turns(self, trace: Mapping[str, Any]) -> int:
        """How many runs of its conversation came before this one."""
        with self._read() as conn:
            found = conn.execute(
                "SELECT COUNT(*) FROM traces WHERE session_id = ? AND +project = ? AND started_at < ?",
                (trace["session_id"], trace["project"], trace["started_at"]),
            ).fetchone()
        return int(found[0])

    def filter_options(self, project: str | None) -> dict[str, list[str]]:
        """The agents, users and models seen, for the filter menus: at
        most :data:`MENU` of each, in order."""
        with self._read() as conn:
            projects = [project] if project else _projects(conn)

            def distinct(column: str) -> list[str]:
                found: set[str] = set()
                for p in projects:
                    found.update(_distinct(conn, column, "project = ?", (p,), MENU))
                return sorted(found)[:MENU]

            return {"agents": distinct("agent_key"), "users": distinct("user_id"), "models": distinct("model")}

    # ---- one run -------------------------------------------------------

    def get_trace(self, trace_id: str, *, contents: bool = True) -> dict[str, Any] | None:
        """A run with its steps and scores. ``contents=False`` leaves out
        what each step recorded (see :meth:`span_contents`): a long
        run's messages are megabytes a page rarely shows."""
        with self._read() as conn:
            row = conn.execute("SELECT * FROM traces WHERE trace_id = ?", (trace_id,)).fetchone()
            if row is None:
                return None
            columns = "*" if contents else (
                "span_id, trace_id, parent_id, name, kind, run_id, started_at, ended_at, duration_ms, status,"
                " error, attributes")
            spans = conn.execute(
                f"SELECT {columns} FROM spans WHERE trace_id = ? ORDER BY started_at, rowid", (trace_id,)
            ).fetchall()
            scores = _scores_for(conn, [trace_id]).get(trace_id, [])
            turns = conn.execute(
                "SELECT COUNT(*) FROM traces WHERE session_id = ? AND +project = ?",
                (row["session_id"], row["project"]),
            ).fetchone()[0] if row["session_id"] else 0
        trace = _trace_row(row, time.time())
        trace["spans"] = [_span_row(r) for r in spans]
        trace["scores"] = scores
        trace["thread_runs"] = int(turns)
        return trace

    def span_contents(self, trace_id: str, span_ids: Collection[str]) -> dict[str, dict[str, Any]]:
        """What the named steps of a run recorded, by step."""
        out: dict[str, dict[str, Any]] = {}
        wanted = list(span_ids)
        with self._read() as conn:
            for i in range(0, len(wanted), 500):
                some = wanted[i:i + 500]
                for r in conn.execute(
                    f"SELECT span_id, content FROM spans WHERE trace_id = ?"
                    f" AND span_id IN ({', '.join('?' for _ in some)})", (trace_id, *some),
                ).fetchall():
                    out[r["span_id"]] = _loads(r["content"]) or {}
        return out

    # ---- a conversation ------------------------------------------------

    def thread_projects(self, session_id: str) -> list[dict[str, Any]]:
        """The projects with runs in this conversation, and how many."""
        with self._read() as conn:
            rows = conn.execute(
                "SELECT project, COUNT(*) AS runs, MAX(started_at) AS last FROM traces WHERE session_id = ?"
                " GROUP BY project ORDER BY project", (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_thread(
        self, session_id: str, project: str, *, limit: int = 50, offset: int = 0, around: str | None = None
    ) -> dict[str, Any]:
        """The runs of one conversation, oldest first, each with its full
        input and output and its tool calls. ``around`` picks the page
        that holds that run instead of ``offset``."""
        where, args = "session_id = ? AND +project = ?", (session_id, project)
        with self._read() as conn:
            now = time.time()
            sums = conn.execute(
                "SELECT COUNT(*) AS runs, SUM(cost_usd) AS cost, SUM(tokens_in + tokens_out) AS tokens,"
                " SUM(duration_ms) AS busy, MIN(started_at) AS first, MAX(started_at) AS last"
                f" FROM traces WHERE {where}", args,
            ).fetchone()
            total = int(sums["runs"])
            if around is not None:
                at = conn.execute(f"SELECT started_at, rowid FROM traces WHERE {where} AND trace_id = ?",
                                  (*args, around)).fetchone()
                if at is not None:
                    earlier = conn.execute(
                        f"SELECT COUNT(*) FROM traces WHERE {where} AND (started_at, rowid) < (?, ?)", (*args, *at)
                    ).fetchone()[0]
                    offset = earlier // limit * limit
            offset = max(0, min(offset, (total - 1) // limit * limit)) if total else 0
            rows = conn.execute(
                f"SELECT * FROM traces WHERE {where} ORDER BY started_at, rowid LIMIT ? OFFSET ?",
                (*args, limit, offset),
            ).fetchall()
            traces = [_trace_row(r, now) for r in rows]
            ids = [t["trace_id"] for t in traces]
            marks = ", ".join("?" for _ in ids)
            spans = conn.execute(
                f"SELECT * FROM spans WHERE trace_id IN ({marks}) AND (kind = 'tool' OR parent_id IS NULL)"
                " ORDER BY started_at, rowid", ids,
            ).fetchall()
            scores = _scores_for(conn, ids)
        by_trace: dict[str, list[dict[str, Any]]] = {}
        for r in spans:
            by_trace.setdefault(r["trace_id"], []).append(_span_row(r))
        for t in traces:
            steps = by_trace.get(t["trace_id"], [])
            root = next((s for s in steps if s["parent_id"] is None and s["kind"] != "event"), None)
            t["scores"] = scores.get(t["trace_id"], [])
            t["root"] = root["content"] if root is not None else {}
            t["tools"] = [s for s in steps if s["kind"] == "tool"]
        return {
            "session_id": session_id, "project": project, "traces": traces, "total": total, "offset": offset,
            "cost_usd": float(sums["cost"] or 0.0), "tokens": int(sums["tokens"] or 0),
            "duration_ms": sums["busy"], "first": sums["first"], "last": sums["last"],
        }

    # ---- agents --------------------------------------------------------

    def agent_labels(self) -> dict[str, str]:
        """What each agent is called, by key."""
        with self._read() as conn:
            return {r[0]: r[1] for r in conn.execute("SELECT agent_key, name FROM agents").fetchall()}

    @staticmethod
    def _tried(conn: sqlite3.Connection) -> set[tuple[str, str, int]]:
        """The versions that only ever ran as "Change and run again":
        ``(project, agent key, version)``. They are in nobody's code."""
        rows = conn.execute(
            "WITH tried AS (SELECT DISTINCT project, agent_key, agent_version FROM traces"
            " WHERE metadata LIKE '%\"studio.changed\"%' AND agent_version IS NOT NULL)"
            " SELECT * FROM tried v WHERE NOT EXISTS (SELECT 1 FROM traces t WHERE t.project = v.project"
            " AND t.agent_key = v.agent_key AND t.agent_version = v.agent_version"
            " AND COALESCE(t.metadata, '') NOT LIKE '%\"studio.changed\"%')"
        ).fetchall()
        return {(r[0], r[1], r[2]) for r in rows}

    def list_agents(self, project: str | None) -> list[dict[str, Any]]:
        clause, args = ("WHERE a.project = ?", [project]) if project else ("", [])
        week_ago = time.time() - 7 * 86400
        with self._read() as conn:
            rows = conn.execute(
                "SELECT a.*, (SELECT MAX(version) FROM agent_versions v"
                " WHERE v.project = a.project AND v.agent_key = a.agent_key) AS current"
                f" FROM agents a {clause} ORDER BY a.last_seen DESC", args,
            ).fetchall()
            tried = self._tried(conn)
            newest = {
                (p, key): next((v[0] for v in conn.execute(
                    "SELECT version FROM agent_versions WHERE project = ? AND agent_key = ? ORDER BY version DESC",
                    (p, key)) if (p, key, v[0]) not in tried), None)
                for p, key in {(p, key) for p, key, _ in tried}
            }
            week = {
                (p, r[0]): r[1]
                for p in {r["project"] for r in rows}
                for r in conn.execute(
                    "SELECT agent_key, COUNT(*) FROM traces WHERE project = ? AND started_at >= ?"
                    " AND experiment_id IS NULL GROUP BY agent_key", (p, week_ago),
                ).fetchall()
            }
        return [{**dict(r), "runs_week": week.get((r["project"], r["agent_key"]), 0),
                 "current": newest.get((r["project"], r["agent_key"])) or r["current"]} for r in rows]

    def agent_versions(self, project: str, agent_key: str) -> list[dict[str, Any]]:
        """Each version, newest first, with its run count and error rate
        (eval runs aside, as in the runs list) and its mean scores.
        ``scores`` maps a dataset (``None``: runs outside evals) to its
        score keys, each with ``mean`` and how many scores it is over:
        means over different datasets say nothing about each other."""
        with self._read() as conn:
            rows = conn.execute(
                "SELECT * FROM agent_versions WHERE project = ? AND agent_key = ? ORDER BY version DESC",
                (project, agent_key),
            ).fetchall()
            tried = self._tried(conn)
            runs = {
                r[0]: (r[1], r[2] or 0)
                for r in conn.execute(
                    "SELECT agent_version, COUNT(*), SUM(status = 'error') FROM traces"
                    " WHERE project = ? AND agent_key = ? AND experiment_id IS NULL GROUP BY agent_version",
                    (project, agent_key),
                ).fetchall()
            }
            means: dict[int, dict[str | None, dict[str, dict[str, Any]]]] = {}
            for r in conn.execute(
                "SELECT t.agent_version AS version, e.dataset AS dataset, s.key AS key, AVG(s.score) AS mean,"
                " COUNT(*) AS n FROM scores s JOIN traces t ON t.trace_id = s.trace_id"
                " LEFT JOIN experiments e ON e.id = t.experiment_id"
                " WHERE t.project = ? AND t.agent_key = ? AND s.score IS NOT NULL"
                " GROUP BY 1, 2, 3 ORDER BY n DESC, s.key",
                (project, agent_key),
            ).fetchall():
                by_dataset = means.setdefault(r["version"], {}).setdefault(r["dataset"], {})
                by_dataset[r["key"]] = {"mean": float(r["mean"]), "n": int(r["n"])}
        return [
            {
                **{k: r[k] for k in r.keys() if k != "definition"},
                "definition": _loads(r["definition"]),
                "runs": int(runs.get(r["version"], (0, 0))[0]),
                "errors": int(runs.get(r["version"], (0, 0))[1]),
                "scores": means.get(r["version"], {}),
                "tried": (project, agent_key, r["version"]) in tried,
            }
            for r in rows
        ]

    def version_definition(self, project: str, agent_key: str, version: int) -> dict[str, Any] | None:
        """One version's recorded definition (with its ``structure``)."""
        with self._read() as conn:
            row = conn.execute(
                "SELECT definition FROM agent_versions WHERE project = ? AND agent_key = ? AND version = ?",
                (project, agent_key, version),
            ).fetchone()
        result: dict[str, Any] | None = _loads(row["definition"]) if row is not None else None
        return result

    # ---- scores --------------------------------------------------------

    def score_keys(self, project: str | None) -> list[str]:
        """Score keys used lately, most used first (suggestions for the
        form)."""
        # CROSS JOIN: read the scores first, not every trace of the project.
        clause, args = ("CROSS JOIN traces t ON t.trace_id = s.trace_id WHERE t.project = ?", [project]) if project else (
            "", [])
        with self._read() as conn:
            rows = conn.execute(
                "SELECT s.key FROM (SELECT key, trace_id FROM scores ORDER BY id DESC LIMIT 2000) s"
                f" {clause} GROUP BY s.key ORDER BY COUNT(*) DESC, s.key LIMIT 50",
                args,
            ).fetchall()
        return [r[0] for r in rows]

    def score_trace(self, score_id: int) -> str | None:
        with self._read() as conn:
            row = conn.execute("SELECT trace_id FROM scores WHERE id = ?", (score_id,)).fetchone()
        return None if row is None else row[0]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _distinct(
    conn: sqlite3.Connection, column: str, where: str, args: Sequence[Any], limit: int
) -> list[str]:
    """The first values of ``column``, hopping from one to the next in
    its index: a file has far more runs than users or models."""
    return [r[0] for r in conn.execute(
        f"WITH RECURSIVE seen (x) AS (SELECT MIN({column}) FROM traces WHERE {where} UNION ALL"
        f" SELECT (SELECT MIN({column}) FROM traces WHERE {where} AND {column} > x) FROM seen WHERE x IS NOT NULL)"
        " SELECT x FROM seen WHERE x IS NOT NULL LIMIT ?",
        (*args, *args, limit),
    ).fetchall()]


def _projects(conn: sqlite3.Connection) -> list[str]:
    return _distinct(conn, "project", "1 = 1", (), 1000)


def _tool_errors(conn: sqlite3.Connection) -> str:
    return "tool_errors" if _has_column(conn, "traces", "tool_errors") else "0"


def _stale(conn: sqlite3.Connection, now: float) -> str:
    """SQL for: this trace says it's running but stopped reporting."""
    heard = "heartbeat_at" if _has_column(conn, "traces", "heartbeat_at") else "NULL"
    return (f"(status = 'running' AND COALESCE({heard} + {STALE_AFTER}, started_at + {STALE_SILENT}) < {now!r})")


def is_stale(trace: Mapping[str, Any], now: float) -> bool:
    """Whether ``trace`` says it's running but stopped reporting."""
    if trace.get("status") != "running":
        return False
    heard = trace.get("heartbeat_at")
    return bool((heard + STALE_AFTER if heard is not None else trace["started_at"] + STALE_SILENT) < now)


def _like(text: str) -> str:
    return "%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def _where(conn: sqlite3.Connection, filters: Mapping[str, Any], now: float) -> tuple[str, list[Any]]:
    """The WHERE clause for the runs list's filters: ``project``,
    ``search``, ``agent`` (key), ``user`` (an id, or part of one when no
    user has exactly that id), ``model``, ``session``, ``status``
    (``stopped``: running, but its process went quiet; ``tool-errors``:
    had tool calls that failed), ``version``, ``since``, ``until``, ``problems``, ``unscored`` and
    ``include_experiments``. Eval runs are left out unless that is set
    or ``session`` is: a conversation shows all its runs."""
    where: list[str] = []
    args: list[Any] = []

    def add(sql: str, *values: Any) -> None:
        where.append(sql)
        args.extend(values)

    project = filters.get("project")
    if project:
        add("project = ?", project)
    session = filters.get("session")
    if not filters.get("include_experiments") and not session:
        add("experiment_id IS NULL")
    for column, value in (("agent_key", filters.get("agent")), ("model", filters.get("model")),
                          ("session_id", session)):
        if value:
            add(f"{column} = ?", value)
    if user := filters.get("user"):
        projects = [project] if project else _projects(conn)
        exact = any(
            conn.execute("SELECT 1 FROM traces WHERE project = ? AND user_id = ? LIMIT 1", (p, user)).fetchone()
            for p in projects
        )
        add("user_id = ?" if exact else "user_id LIKE ? ESCAPE '\\'", user if exact else _like(user))
    status = filters.get("status")
    if status == "stopped":
        add(_stale(conn, now))
    elif status == "running":
        add(f"status = 'running' AND NOT {_stale(conn, now)}")
    elif status == "tool-errors":
        add(f"{_tool_errors(conn)} > 0")
    elif status:
        add("status = ?", status)
    if filters.get("version") is not None:
        add("agent_version = ?", filters["version"])
    if filters.get("since") is not None:
        add("started_at >= ?", filters["since"])
    if filters.get("until") is not None:
        add("started_at < ?", filters["until"])
    if filters.get("problems"):
        add(f"(status IN ('error', 'interrupted') OR {_tool_errors(conn)} > 0 OR {_stale(conn, now)})")
    if filters.get("unscored"):
        add("rowid NOT IN (SELECT t.rowid FROM scores s CROSS JOIN traces t ON t.trace_id = s.trace_id)")
    if search := filters.get("search"):
        _find(conn, search)
        add("rowid IN (SELECT id FROM temp.hits)")
    return " AND ".join(where) or "1 = 1", args


def _joined_script(char: str) -> bool:
    """Whether ``char`` is a letter of a script whose words run together
    or take prefixes (Chinese, Japanese, Thai, Arabic, ...): the index
    can't find a word inside such a run of letters by its start."""
    return char >= "\u0590" and unicodedata.category(char)[0] == "L"


def _find(conn: sqlite3.Connection, text: str) -> None:
    """Put the traces ``text`` finds in ``temp.hits``, once for every
    query on this connection: through the full-text index when the file
    has a complete one this SQLite can read, else by scanning the root
    input / output and everything any step recorded."""
    conn.execute("CREATE TEMP TABLE hits (id INTEGER PRIMARY KEY)")
    if _meta(conn, "search") == "fts5" and any(c.isalnum() for c in text):
        words = text.split()
        inside = [w for w in words if any(_joined_script(c) for c in w)]
        try:
            _find_indexed(conn, _fts_query(" ".join(w for w in words if w not in inside)), inside)
        except sqlite3.OperationalError:
            pass  # this SQLite has no FTS5
        else:
            return
    needle = _like(text)
    conn.execute(
        "INSERT OR IGNORE INTO temp.hits SELECT rowid FROM traces WHERE input LIKE ? ESCAPE '\\'"
        " OR output LIKE ? ESCAPE '\\' OR trace_id IN"
        " (SELECT trace_id FROM spans WHERE content LIKE ? ESCAPE '\\' OR name LIKE ? ESCAPE '\\')",
        [needle] * 4,
    )


def _find_indexed(conn: sqlite3.Connection, query: str | None, inside: Sequence[str]) -> None:
    """The index's part of :func:`_find`: ``query`` matches the start of
    words, and each part of ``inside`` anywhere in one, by looking
    through the index's list of words."""
    sources: list[str] = []
    args: list[Any] = []
    if query is not None:
        sources.append("SELECT rowid FROM search WHERE search MATCH ?")
        args.append(query)
    if inside:
        conn.execute("CREATE VIRTUAL TABLE temp.words USING fts5vocab(main, search, row)")
        conn.execute("CREATE VIRTUAL TABLE temp.places USING fts5vocab(main, search, instance)")
        for word in inside:
            # Split where the index splits: at anything but letters and digits.
            parts = "".join(c if unicodedata.category(c)[0] in "LN" else " " for c in word.lower()).split()
            for part in parts:
                sources.append("SELECT p.doc FROM temp.words w JOIN temp.places p ON p.term = w.term"
                               " WHERE instr(w.term, ?)")
                args.append(part)
    conn.execute(
        "INSERT OR IGNORE INTO temp.hits SELECT t.rowid FROM search_docs d JOIN traces t ON t.trace_id = d.trace_id"
        " WHERE " + " AND ".join(f"d.doc IN ({s})" for s in sources),
        args,
    )


def _order(sort: str) -> str:
    expr, direction = SORTS[sort]
    nulls = "duration_ms IS NULL, " if expr == "duration_ms" else ""
    return f"{nulls}{expr} {direction}, rowid"


def _totals(rows: Sequence[Any]) -> dict[str, Any]:
    """Totals over ``(started_at, status, duration_ms, cost_usd,
    tool_errors)`` rows: every one of them, so the median is the real
    one. ``p95_ms`` is the time the slowest 5% took at least."""
    durations = sorted(r[2] for r in rows if r[2] is not None)
    statuses = [r[1] for r in rows]
    n = len(durations)
    return {
        "total": len(rows),
        "errors": statuses.count("error"),
        "interrupted": statuses.count("interrupted"),
        "tool_errors": sum(1 for r in rows if r[4]),
        "cost_usd": math.fsum(r[3] or 0.0 for r in rows),
        "median_ms": (durations[(n - 1) // 2] + durations[n // 2]) / 2 if n else None,
        "p95_ms": durations[math.ceil(n * 0.95) - 1] if n else None,
    }


def _scores_for(conn: sqlite3.Connection, trace_ids: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    if not trace_ids:
        return {}
    marks = ", ".join("?" for _ in trace_ids)
    rows = conn.execute(
        f"SELECT * FROM scores WHERE trace_id IN ({marks}) ORDER BY created_at, id", tuple(trace_ids)
    ).fetchall()
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r["trace_id"], []).append(dict(r))
    return out


def _trace_row(row: sqlite3.Row, now: float) -> dict[str, Any]:
    out = {k: row[k] for k in row.keys() if k != "row_id"}
    out["tags"] = _loads(row["tags"]) or []
    out["metadata"] = _loads(row["metadata"]) or {}
    out["stopped"] = is_stale(out, now)
    return out


def _span_row(row: sqlite3.Row) -> dict[str, Any]:
    out = dict(row)
    out["attributes"] = _loads(row["attributes"]) or {}
    if "content" in out:
        out["content"] = _loads(row["content"]) or {}
    return out


def replace_page_score(conn: sqlite3.Connection, trace_id: str, key: str) -> None:
    """Drop the score the page gave ``trace_id`` for ``key`` before, so a
    second opinion replaces the first."""
    conn.execute("DELETE FROM scores WHERE trace_id = ? AND key = ? AND source = 'ui'", (trace_id, key))


def dumps_strict(value: Any) -> str:
    """``value`` as JSON any reader accepts: Python writes ``Infinity``
    and ``NaN``, which aren't JSON, so those become strings."""
    def clean(item: Any) -> Any:
        if isinstance(item, float) and not math.isfinite(item):
            return str(item)
        if isinstance(item, Mapping):
            return {k: clean(v) for k, v in item.items()}
        if isinstance(item, list | tuple):
            return [clean(v) for v in item]
        return item

    try:
        return json.dumps(value, indent=2, default=str, allow_nan=False)
    except ValueError:
        return json.dumps(clean(value), indent=2, default=str, allow_nan=False)


__all__ = ["SORTS", "RunQueries", "dumps_strict", "is_stale", "replace_page_score"]
