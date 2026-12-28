"""What the Studio pages read: experiments and datasets here, runs and
agents in :mod:`loomflow.studio._queries_runs`. The schema and the writes
are in :mod:`loomflow.studio._store`."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from contextlib import AbstractContextManager
from typing import Any

from ._queries_runs import RunQueries
from ._sql import _has_table, _loads


class StudioQueries(RunQueries):
    """Mixed into ``StudioStore``, which provides the connection."""

    def _read(self) -> AbstractContextManager[sqlite3.Connection]:
        raise NotImplementedError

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
