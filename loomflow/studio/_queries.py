"""What the Studio pages read: the queries, apart from the schema and the
writes (:mod:`loomflow.studio._store`)."""

from __future__ import annotations

import sqlite3
import statistics
import time
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any

from ._sql import _fts_query, _has_table, _loads, _meta


class StudioQueries:
    """Mixed into ``StudioStore``, which provides the connection."""

    def _read(self) -> AbstractContextManager[sqlite3.Connection]:
        raise NotImplementedError

    # ---- reads (the web app) -------------------------------------------

    def projects(self) -> list[str]:
        with self._read() as conn:
            rows = conn.execute(
                "SELECT project FROM traces UNION SELECT project FROM experiments ORDER BY 1"
            ).fetchall()
        return [r[0] for r in rows]

    def list_traces(
        self,
        *,
        project: str | None = None,
        search: str | None = None,
        agent: str | None = None,
        user: str | None = None,
        model: str | None = None,
        session: str | None = None,
        status: str | None = None,
        version: int | None = None,
        since: float | None = None,
        problems: bool = False,
        unscored: bool = False,
        include_experiments: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Root runs, newest first, plus totals over every match."""
        where: list[str] = ["1 = 1"]
        args: list[Any] = []
        if project:
            where.append("project = ?")
            args.append(project)
        if not include_experiments:
            where.append("experiment_id IS NULL")
        for column, value in (("agent_key", agent), ("user_id", user), ("model", model),
                              ("session_id", session), ("status", status)):
            if value:
                where.append(f"{column} = ?")
                args.append(value)
        if version is not None:
            where.append("agent_version = ?")
            args.append(version)
        if since is not None:
            where.append("started_at >= ?")
            args.append(since)
        if problems:
            where.append("status IN ('error', 'interrupted')")
        if unscored:
            where.append("NOT EXISTS (SELECT 1 FROM scores s WHERE s.trace_id = traces.trace_id)")
        with self._read() as conn:
            if search:
                sql, extra = self._search_filter(conn, search)
                where.append(sql)
                args.extend(extra)
            clause = " AND ".join(where)
            rows = conn.execute(
                f"SELECT * FROM traces WHERE {clause} ORDER BY started_at DESC LIMIT ? OFFSET ?",
                (*args, limit, offset),
            ).fetchall()
            stats = conn.execute(
                f"SELECT COUNT(*) AS n, SUM(status = 'error') AS errors,"
                f" SUM(status = 'interrupted') AS interrupted, SUM(cost_usd) AS cost"
                f" FROM traces WHERE {clause}",
                args,
            ).fetchone()
            durations = [
                r[0]
                for r in conn.execute(
                    f"SELECT duration_ms FROM traces WHERE {clause} AND duration_ms IS NOT NULL"
                    " ORDER BY started_at DESC LIMIT 1000",
                    args,
                ).fetchall()
            ]
            ids = [r["trace_id"] for r in rows]
            scores = self._scores_for(conn, ids)
        traces = [self._trace_row(r) for r in rows]
        for t in traces:
            t["scores"] = scores.get(t["trace_id"], [])
        return {
            "traces": traces,
            "total": int(stats["n"] or 0),
            "errors": int(stats["errors"] or 0),
            "interrupted": int(stats["interrupted"] or 0),
            "cost_usd": float(stats["cost"] or 0.0),
            "median_ms": statistics.median(durations) if durations else None,
        }

    def filter_options(self, project: str | None) -> dict[str, list[str]]:
        """Distinct agents, users and models seen, for the filter menus."""
        clause, args = ("WHERE project = ?", [project]) if project else ("", [])
        with self._read() as conn:
            def distinct(column: str) -> list[str]:
                extra = "AND" if clause else "WHERE"
                return [
                    r[0]
                    for r in conn.execute(
                        f"SELECT DISTINCT {column} FROM traces {clause} {extra} {column} IS NOT NULL"
                        f" ORDER BY {column} LIMIT 200",
                        args,
                    ).fetchall()
                ]
            return {"agents": distinct("agent_key"), "users": distinct("user_id"), "models": distinct("model")}

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        with self._read() as conn:
            row = conn.execute("SELECT * FROM traces WHERE trace_id = ?", (trace_id,)).fetchone()
            if row is None:
                return None
            spans = conn.execute(
                "SELECT * FROM spans WHERE trace_id = ? ORDER BY started_at, rowid", (trace_id,)
            ).fetchall()
            scores = self._scores_for(conn, [trace_id]).get(trace_id, [])
            turns = conn.execute(
                "SELECT COUNT(*) FROM traces WHERE session_id = ? AND project = ?",
                (row["session_id"], row["project"]),
            ).fetchone()[0] if row["session_id"] else 0
        trace = self._trace_row(row)
        trace["spans"] = [
            {
                **{k: r[k] for k in r.keys() if k not in ("attributes", "content")},
                "attributes": _loads(r["attributes"]) or {},
                "content": _loads(r["content"]) or {},
            }
            for r in spans
        ]
        trace["scores"] = scores
        trace["thread_runs"] = int(turns)
        return trace

    def list_agents(self, project: str | None) -> list[dict[str, Any]]:
        clause, args = ("WHERE a.project = ?", [project]) if project else ("", [])
        week_ago = time.time() - 7 * 86400
        with self._read() as conn:
            rows = conn.execute(
                "SELECT a.*, (SELECT MAX(version) FROM agent_versions v"
                " WHERE v.project = a.project AND v.agent_key = a.agent_key) AS current,"
                " (SELECT COUNT(*) FROM traces t WHERE t.project = a.project"
                " AND t.agent_key = a.agent_key AND t.experiment_id IS NULL"
                " AND t.started_at >= ?) AS runs_week"
                f" FROM agents a {clause} ORDER BY a.last_seen DESC",
                (week_ago, *args),
            ).fetchall()
        return [dict(r) for r in rows]

    def agent_versions(self, project: str, agent_key: str) -> list[dict[str, Any]]:
        """Each version with its run count and error rate (eval runs
        aside, as in the traces list) and its mean scores (eval runs
        included: they're often the best measure of a version)."""
        with self._read() as conn:
            rows = conn.execute(
                "SELECT * FROM agent_versions WHERE project = ? AND agent_key = ? ORDER BY version DESC",
                (project, agent_key),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                stats = conn.execute(
                    "SELECT COUNT(*) AS n, SUM(status = 'error') AS errors FROM traces"
                    " WHERE project = ? AND agent_key = ? AND agent_version = ?"
                    " AND experiment_id IS NULL",
                    (project, agent_key, r["version"]),
                ).fetchone()
                score_rows = conn.execute(
                    "SELECT s.key, AVG(s.score) AS mean, COUNT(s.score) AS n FROM scores s"
                    " JOIN traces t ON t.trace_id = s.trace_id"
                    " WHERE t.project = ? AND t.agent_key = ? AND t.agent_version = ?"
                    " AND s.score IS NOT NULL GROUP BY s.key ORDER BY n DESC",
                    (project, agent_key, r["version"]),
                ).fetchall()
                out.append({
                    **{k: r[k] for k in r.keys() if k != "definition"},
                    "definition": _loads(r["definition"]),
                    "runs": int(stats["n"] or 0),
                    "errors": int(stats["errors"] or 0),
                    "scores": {s["key"]: float(s["mean"]) for s in score_rows},
                })
        return out

    def version_definition(self, project: str, agent_key: str, version: int) -> dict[str, Any] | None:
        """One version's recorded definition (with its ``structure``)."""
        with self._read() as conn:
            row = conn.execute(
                "SELECT definition FROM agent_versions WHERE project = ? AND agent_key = ? AND version = ?",
                (project, agent_key, version),
            ).fetchone()
        result: dict[str, Any] | None = _loads(row["definition"]) if row is not None else None
        return result

    def list_experiments(self, project: str | None) -> list[dict[str, Any]]:
        clause, args = ("WHERE project = ?", [project]) if project else ("", [])
        with self._read() as conn:
            rows = conn.execute(
                "SELECT e.*, (SELECT COUNT(*) FROM experiment_cases c WHERE c.experiment_id = e.id) AS cases"
                f" FROM experiments e {clause} ORDER BY started_at DESC",
                args,
            ).fetchall()
        return [{**dict(r), "summary": _loads(r["summary"]), "metadata": _loads(r["metadata"])} for r in rows]

    def get_experiment(self, exp_id: str) -> dict[str, Any] | None:
        with self._read() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,)).fetchone()
            if row is None:
                return None
            cases = conn.execute(
                "SELECT * FROM experiment_cases WHERE experiment_id = ? ORDER BY position", (exp_id,)
            ).fetchall()
            durations = {
                r["trace_id"]: r["duration_ms"]
                for r in conn.execute(
                    "SELECT trace_id, duration_ms, cost_usd FROM traces WHERE experiment_id = ?", (exp_id,)
                ).fetchall()
            }
            costs = {
                r["trace_id"]: r["cost_usd"]
                for r in conn.execute(
                    "SELECT trace_id, cost_usd FROM traces WHERE experiment_id = ?", (exp_id,)
                ).fetchall()
            }
        exp = {
            **dict(row),
            "summary": _loads(row["summary"]) or {},
            "metadata": _loads(row["metadata"]) or {},
            "agent_definition": _loads(row["agent_definition"]),
        }
        exp["cases"] = [
            {
                **dict(c),
                "scores": _loads(c["scores"]) or {},
                "duration_ms": durations.get(c["trace_id"]),
                "cost_usd": costs.get(c["trace_id"]),
            }
            for c in cases
        ]
        return exp

    def average_cost(self, project: str, agent_key: str) -> float | None:
        """What one run of ``agent_key`` cost on average, over its last
        100 runs that cost anything (``None`` if none did)."""
        with self._read() as conn:
            row = conn.execute(
                "SELECT AVG(cost_usd) FROM (SELECT cost_usd FROM traces WHERE project = ? AND agent_key = ?"
                " AND cost_usd > 0 ORDER BY started_at DESC LIMIT 100)",
                (project, agent_key),
            ).fetchone()
        return None if row is None or row[0] is None else float(row[0])

    def previous_experiment(self, exp: Mapping[str, Any]) -> dict[str, Any] | None:
        """The run of the same dataset, in the same project, that
        started last before ``exp``."""
        with self._read() as conn:
            row = conn.execute(
                "SELECT id, name, started_at FROM experiments WHERE project = ? AND dataset = ? AND id != ?"
                " AND started_at < ? ORDER BY started_at DESC LIMIT 1",
                (exp["project"], exp["dataset"], exp["id"], exp["started_at"]),
            ).fetchone()
        return None if row is None else dict(row)

    def score_keys(self, project: str | None) -> list[str]:
        """Score keys in use, most used first (suggestions for the form)."""
        clause, args = ("WHERE t.project = ?", [project]) if project else ("", [])
        with self._read() as conn:
            rows = conn.execute(
                "SELECT s.key FROM scores s JOIN traces t ON t.trace_id = s.trace_id"
                f" {clause} GROUP BY s.key ORDER BY COUNT(*) DESC LIMIT 50",
                args,
            ).fetchall()
        return [r[0] for r in rows]

    def score_trace(self, score_id: int) -> str | None:
        with self._read() as conn:
            row = conn.execute("SELECT trace_id FROM scores WHERE id = ?", (score_id,)).fetchone()
        return None if row is None else row[0]

    def list_datasets(self, project: str | None) -> list[dict[str, Any]]:
        clause, args = ("WHERE d.project = ?", [project]) if project else ("", [])
        with self._read() as conn:
            if not _has_table(conn, "datasets"):
                return []
            rows = conn.execute(
                "SELECT d.*, (SELECT COUNT(*) FROM dataset_cases c WHERE c.dataset_id = d.id) AS cases,"
                " (SELECT MAX(created_at) FROM dataset_cases c WHERE c.dataset_id = d.id) AS updated_at"
                f" FROM datasets d {clause} ORDER BY d.name",
                args,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        """A dataset with its cases, oldest first; ``trace_exists`` says
        whether the run a case came from is still recorded."""
        with self._read() as conn:
            if not _has_table(conn, "datasets"):
                return None
            row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            if row is None:
                return None
            cases = conn.execute(
                "SELECT c.*, t.trace_id IS NOT NULL AS trace_exists FROM dataset_cases c"
                " LEFT JOIN traces t ON t.trace_id = c.trace_id"
                " WHERE c.dataset_id = ? ORDER BY c.created_at, c.rowid",
                (dataset_id,),
            ).fetchall()
        return {**dict(row), "cases": [dict(c) for c in cases]}

    def find_datasets(self, name: str, project: str | None = None) -> list[dict[str, Any]]:
        clause, args = ("AND project = ?", [project]) if project else ("", [])
        with self._read() as conn:
            if not _has_table(conn, "datasets"):
                return []
            rows = conn.execute(f"SELECT * FROM datasets WHERE name = ? {clause}", (name, *args)).fetchall()
        return [dict(r) for r in rows]

    # ---- helpers -------------------------------------------------------

    @staticmethod
    def _search_filter(conn: sqlite3.Connection, text: str) -> tuple[str, list[Any]]:
        """The WHERE clause for a search: the full-text index when the
        file has a complete one this SQLite can read, else a scan of
        the root input / output and everything any step recorded."""
        query = _fts_query(text)
        if query is not None and _meta(conn, "search") == "fts5":
            try:
                conn.execute("SELECT 1 FROM search LIMIT 0")
            except sqlite3.OperationalError:
                pass  # this SQLite has no FTS5
            else:
                return (
                    "trace_id IN (SELECT trace_id FROM search_docs WHERE doc IN"
                    " (SELECT rowid FROM search WHERE search MATCH ?))",
                    [query],
                )
        needle = f"%{text}%"
        return (
            "(input LIKE ? OR output LIKE ? OR trace_id IN"
            " (SELECT trace_id FROM spans WHERE content LIKE ? OR name LIKE ?))",
            [needle] * 4,
        )

    @staticmethod
    def _scores_for(conn: sqlite3.Connection, trace_ids: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
        if not trace_ids:
            return {}
        marks = ", ".join("?" for _ in trace_ids)
        rows = conn.execute(
            f"SELECT * FROM scores WHERE trace_id IN ({marks}) ORDER BY created_at", tuple(trace_ids)
        ).fetchall()
        out: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            out.setdefault(r["trace_id"], []).append(dict(r))
        return out

    @staticmethod
    def _trace_row(row: sqlite3.Row) -> dict[str, Any]:
        out = dict(row)
        out["tags"] = _loads(row["tags"]) or []
        out["metadata"] = _loads(row["metadata"]) or {}
        return out
