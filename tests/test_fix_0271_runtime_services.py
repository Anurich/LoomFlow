"""0.27.1: scheduler, eval dataset, journal and Studio file fixes."""

from __future__ import annotations

import logging
import os
import sqlite3
import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import anyio
import pytest

from loomflow import Agent, cli
from loomflow.eval import Case, Contains, Dataset, EvalHarness
from loomflow.runtime import SqliteRuntime
from loomflow.schedule import Scheduler
from loomflow.schedule.store import InMemoryScheduleStore, SqliteScheduleStore

pytestmark = pytest.mark.anyio


class _Flaky(InMemoryScheduleStore):
    """Fails ``failures`` times when a finished run is recorded."""

    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures

    async def replace(self, job: Any, *, rev: int) -> bool:
        if self.failures and job.fire is None and job.history:
            self.failures -= 1
            raise sqlite3.OperationalError("database is locked")
        return await super().replace(job, rev=rev)


@pytest.mark.parametrize("failures", [1, 10_000])
async def test_a_database_error_does_not_stop_the_scheduler(
    failures: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "loomflow.schedule.scheduler._RECORD_RETRY_S", (0.0, 0.0), raising=False
    )
    ran: list[str] = []

    class Recorder(Agent):
        async def run(self, prompt: str, **kwargs: Any) -> Any:
            ran.append(prompt)
            return await super().run(prompt, **kwargs)

    scheduler = Scheduler(
        {"a": Recorder("x", model="echo")}, store=_Flaky(failures), poll_interval=0.02
    )
    past = datetime.now(UTC) - timedelta(seconds=1)
    await scheduler.add("a", "one", id="one", at=past)
    async with anyio.create_task_group() as tg:
        tg.start_soon(scheduler.run)
        with anyio.fail_after(5):
            while "one" not in ran:  # noqa: ASYNC110
                await anyio.sleep(0.01)
            await anyio.sleep(0.1)
            await scheduler.add("a", "two", id="two", at=past)
            while "two" not in ran:  # noqa: ASYNC110 — it still polls
                await anyio.sleep(0.01)
        tg.cancel_scope.cancel()
    assert ran.count("one") == 1


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
async def test_one_unreadable_job_does_not_block_the_others(tmp_path: Path, backend: str) -> None:
    store: Any = (
        InMemoryScheduleStore() if backend == "memory" else SqliteScheduleStore(tmp_path / "s.db")
    )
    scheduler = Scheduler({"a": Agent("x", model="echo")}, store=store, max_concurrent=1)
    past = datetime.now(UTC) - timedelta(minutes=5)
    # More broken rows, all due earlier, than one poll looks at.
    for i in range(5):
        await scheduler.add("a", "x", id=f"bad{i}", at=past + timedelta(seconds=i))
    await scheduler.add("a", "good", id="good", at=past + timedelta(seconds=60))
    if backend == "memory":
        for key, row in store._rows.items():
            if key[1].startswith("bad"):
                store._rows[key] = ('{"v": "from the future"}', *row[1:])
    else:
        with sqlite3.connect(tmp_path / "s.db") as conn:
            conn.execute(
                """UPDATE schedule_jobs SET payload = '{"v": "from the future"}'
                   WHERE job_id LIKE 'bad%'"""
            )
    assert [r.job.id for r in await scheduler.run_due()] == ["good"]
    assert [j.id for j in await store.list()] == ["good"]


def test_jsonl_round_trips_unicode_line_separators(tmp_path: Path) -> None:
    text = "a\u2028b\u2029c\u0085d\r\ne"
    Dataset([Case(id="1", input=text), Case(id="2", input="x")]).to_jsonl(tmp_path / "d.jsonl")
    assert [c.input for c in Dataset.from_jsonl(tmp_path / "d.jsonl")] == [text, "x"]


async def test_an_eval_of_nothing_does_not_pass() -> None:
    report = await EvalHarness(Agent("x", model="echo"), metrics=[Contains()]).run(Dataset())
    assert not report.passed


def test_loom_eval_fails_when_nothing_was_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "evalmod0271.py").write_text(
        "from loomflow import Agent\nagent = Agent('x', model='echo')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    Dataset([Case(input="hi")]).to_jsonl(tmp_path / "d.jsonl")  # no ``expected``
    assert cli.main(["eval", str(tmp_path / "d.jsonl"), "--agent", "evalmod0271:agent"]) != 0
    assert "expected" in capsys.readouterr().err


def test_opening_a_very_large_journal_logs_a_reminder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("loomflow.runtime.journal._LARGE_JOURNAL_BYTES", 1000, raising=False)
    SqliteRuntime(tmp_path / "j.db")
    with caplog.at_level(logging.WARNING):
        SqliteRuntime(tmp_path / "j.db")
    assert "prune" in caplog.text


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_a_new_studio_file_is_private(tmp_path: Path) -> None:
    from loomflow.studio._store import StudioStore

    path = tmp_path / "studio.db"
    StudioStore(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_a_forked_worker_records_its_runs(tmp_path: Path) -> None:
    from loomflow.studio import _state
    from loomflow.studio._recorder import Recorder
    from loomflow.studio._store import StudioStore

    path = tmp_path / "studio.db"
    recorder = Recorder(_state.Settings(path=path, project="p"))
    try:
        trace = recorder.new_trace()
        recorder.start(trace)
        assert recorder.flush()
        pid = os.fork()
        if pid == 0:
            ok = False
            try:
                recorder.start(recorder.new_trace())
                ok = recorder.flush(3.0)
            finally:
                os._exit(0 if ok else 1)
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
        with StudioStore(path, readonly=True)._connect() as conn:
            assert conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0] == 2
    finally:
        recorder.close()
