"""What the Studio pages read: experiments and datasets here, runs and
agents in :mod:`loomflow.studio._queries_runs`. The schema and the writes
are in :mod:`loomflow.studio._store`."""

from __future__ import annotations

import sqlite3
import statistics
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any

from ._outcomes import LONG_EXPECTED, case_runs, count_outcomes, score_means
from ._queries_runs import RunQueries
from ._sql import _has_column, _has_table, _loads


def _summed_up(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "runs_done": sum(len(case_runs(c)) for c in cases),
        "outcomes": count_outcomes(cases),
        "means": score_means(cases),
    }


class StudioQueries(RunQueries):
    """Mixed into ``StudioStore``, which provides the connection."""

    def _read(self) -> AbstractContextManager[sqlite3.Connection]:
        raise NotImplementedError

    def list_experiments(self, project: str | None) -> list[dict[str, Any]]:
        """Every experiment, newest first, summed up: ``cases`` and
        ``runs_done`` count what is recorded so far, ``outcomes`` how the
        cases did, ``means`` each metric's mean over them."""
        clause, args = ("WHERE project = ?", [project]) if project else ("", [])
        with self._read() as conn:
            rows = conn.execute(f"SELECT * FROM experiments {clause} ORDER BY started_at DESC", args).fetchall()
            # Of a case's runs only the scores and errors, not the answers.
            trials = (
                "(SELECT json_group_array(json_object('scores', json_extract(t.value, '$.scores'),"
                " 'error', json_extract(t.value, '$.error'))) FROM json_each(c.trials) t)"
                if _has_column(conn, "experiment_cases", "trials")
                else "NULL"
            )
            cases: dict[str, list[dict[str, Any]]] = {}
            for c in conn.execute(
                "SELECT c.experiment_id, c.scores, c.error,"
                f" CASE WHEN {'c.trials' if trials != 'NULL' else 'NULL'} IS NULL THEN NULL ELSE {trials} END AS trials"
                " FROM experiment_cases c JOIN experiments e ON e.id = c.experiment_id"
                f" {'WHERE e.project = ?' if project else ''} ORDER BY c.position",
                args,
            ).fetchall():
                cases.setdefault(c["experiment_id"], []).append(
                    {"scores": _loads(c["scores"]) or {}, "error": c["error"], "trials": _loads(c["trials"])}
                )
            return [
                {
                    **dict(r),
                    "summary": _loads(r["summary"]),
                    "metadata": _loads(r["metadata"]),
                    "cases": len(cases.get(r["id"], ())),
                    "activity": self._activity(conn, r["id"]) if r["ended_at"] is None else None,
                    **_summed_up(cases.get(r["id"], ())),
                }
                for r in rows
            ]

    @staticmethod
    def _activity(conn: sqlite3.Connection, exp_id: str) -> dict[str, Any]:
        """The last signs of life of an experiment that hasn't ended."""
        # The recorder keeps the newest trace's heartbeat going while a
        # judge scores a run that has ended.
        beat = "MAX(heartbeat_at)" if _has_column(conn, "traces", "heartbeat_at") else "NULL"
        row = conn.execute(
            "SELECT MAX(MAX(started_at), COALESCE(MAX(ended_at), 0)) AS last_at,"
            " SUM(status = 'running') AS running,"
            f" MAX(CASE WHEN status = 'running' THEN started_at END) AS running_since, {beat} AS heartbeat_at"
            " FROM traces WHERE experiment_id = ?",
            (exp_id,),
        ).fetchone()
        return dict(row)

    def get_experiment(self, exp_id: str) -> dict[str, Any] | None:
        """An experiment with its cases in order. Each case, and each of
        its ``trials``, has its run's ``duration_ms`` and ``cost_usd``;
        a case with trials has their means."""
        with self._read() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,)).fetchone()
            if row is None:
                return None
            rows = conn.execute(
                "SELECT * FROM experiment_cases WHERE experiment_id = ? ORDER BY position", (exp_id,)
            ).fetchall()
            measured = {
                r["trace_id"]: {"duration_ms": r["duration_ms"], "cost_usd": r["cost_usd"]}
                for r in conn.execute(
                    "SELECT trace_id, duration_ms, cost_usd FROM traces WHERE experiment_id = ?", (exp_id,)
                ).fetchall()
            }
            activity = self._activity(conn, exp_id) if row["ended_at"] is None else None
        nothing = {"duration_ms": None, "cost_usd": None}
        cases: list[dict[str, Any]] = []
        for r in rows:
            case = {**dict(r), "scores": _loads(r["scores"]) or {}, **measured.get(r["trace_id"], nothing)}
            # An older file has no trials column.
            case["trials"] = [
                {**t, **measured.get(t.get("trace_id"), nothing)} for t in _loads(case.get("trials")) or []
            ]
            for key in ("duration_ms", "cost_usd") if case["trials"] else ():
                values = [t[key] for t in case["trials"] if t[key] is not None]
                case[key] = statistics.fmean(values) if values else None
            cases.append(case)
        return {
            **dict(row),
            "summary": _loads(row["summary"]) or {},
            "metadata": _loads(row["metadata"]) or {},
            "agent_definition": _loads(row["agent_definition"]),
            "activity": activity,
            "cases": cases,
            **_summed_up(cases),
        }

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
        """The experiment to compare ``exp`` with: the last one before it
        on the same dataset, in the same project, that finished (else
        the last one)."""
        with self._read() as conn:
            rows = conn.execute(
                "SELECT id, name, started_at, ended_at, summary FROM experiments WHERE project = ? AND dataset = ?"
                " AND id != ? AND started_at < ? ORDER BY started_at DESC",
                (exp["project"], exp["dataset"], exp["id"], exp["started_at"]),
            ).fetchall()
        finished = (r for r in rows if r["ended_at"] is not None and "stopped" not in (_loads(r["summary"]) or {}))
        row = next(finished, rows[0] if rows else None)
        return None if row is None else {k: row[k] for k in ("id", "name", "started_at")}

    def list_datasets(self, project: str | None) -> list[dict[str, Any]]:
        clause, args = ("WHERE d.project = ?", [project]) if project else ("", [])
        with self._read() as conn:
            if not _has_table(conn, "datasets"):
                return []
            rows = conn.execute(
                "SELECT d.*, (SELECT COUNT(*) FROM dataset_cases c WHERE c.dataset_id = d.id) AS cases,"
                " (SELECT COUNT(*) FROM dataset_cases c WHERE c.dataset_id = d.id"
                f" AND (LENGTH(TRIM(c.expected)) > {LONG_EXPECTED} OR INSTR(TRIM(c.expected), CHAR(10)))) AS long_expected,"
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
