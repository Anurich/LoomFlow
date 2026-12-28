"""Studio's recording under trouble: it never breaks a run, loses only
what can't be stored, shows a run while it goes on, counts every model
call once, and keeps what ``redact`` / ``capture_content`` hide out."""

from __future__ import annotations

import json
import multiprocessing
import os
import sqlite3
import subprocess
import sys
import textwrap
import time
import warnings
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import pytest

import loomflow.studio as studio
from loomflow import Agent, Workflow, tool
from loomflow.core.types import ModelChunk, ToolCall, Usage
from loomflow.eval import EvalHarness, LLMJudge
from loomflow.eval.dataset import Case, Dataset
from loomflow.model.scripted import ScriptedModel, ScriptedTurn
from loomflow.studio import _state, _writer
from loomflow.studio._store import SCHEMA_VERSION, StudioStore

pytestmark = pytest.mark.anyio

ONE = Usage(input_tokens=100, output_tokens=10, cached_input_tokens=7, cost_usd=0.001)


@pytest.fixture(autouse=True)
def _clean_studio(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in (studio.ENV_VAR, studio.PROJECT_ENV_VAR, studio.KEEP_DAYS_ENV_VAR):
        monkeypatch.delenv(name, raising=False)
    studio.disable()
    yield
    studio.disable()
    for recorder in _state.all_recorders():
        recorder.close()
    _state._recorders.clear()
    _state._warned.clear()


@tool
def echo(x: str) -> str:
    """Say it back."""
    return f"echo {x}"


def _say(text: str, usage: Usage = ONE) -> ScriptedTurn:
    return ScriptedTurn(text=text, usage=usage)


def _call(name: str, usage: Usage = ONE, *, id: str = "c1", **args: Any) -> ScriptedTurn:
    return ScriptedTurn(tool_calls=[ToolCall(id=id, tool=name, args=args)], usage=usage)


def _agent(turns: list[ScriptedTurn], **kwargs: Any) -> Agent:
    kwargs.setdefault("name", "a")
    kwargs.setdefault("auto_extract", False)
    kwargs.setdefault("model", ScriptedModel(turns))
    return Agent(kwargs.pop("instructions", "You help."), **kwargs)


def _rows(path: Path, sql: str, *args: Any) -> list[dict[str, Any]]:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, args)]
    finally:
        conn.close()


def _traces(path: Path) -> list[dict[str, Any]]:
    assert studio.flush()
    return _rows(path, "SELECT * FROM traces ORDER BY started_at")


def _spans(path: Path, kind: str | None = None) -> list[dict[str, Any]]:
    assert studio.flush()
    rows = _rows(path, "SELECT * FROM spans ORDER BY started_at, rowid")
    return [
        {**r, "content": json.loads(r["content"]), "attributes": json.loads(r["attributes"])}
        for r in rows if kind is None or r["kind"] == kind
    ]


def _everything(path: Path) -> str:
    """All text in the file, search index included."""
    assert studio.flush()
    conn = sqlite3.connect(path)
    try:
        return "\n".join(conn.iterdump())
    finally:
        conn.close()


async def _until(check: Callable[[], bool], timeout: float = 5.0) -> None:  # noqa: ASYNC109
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "it never happened"
        await anyio.sleep(0.02)


# ---------------------------------------------------------------------------
# Recording never breaks a run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("result", ["raises", "none"])
async def test_a_broken_redact_function_costs_the_text_not_the_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, result: str
) -> None:
    def redact(text: str) -> Any:
        if result == "raises":
            raise KeyError(text)
        return None

    db = tmp_path / "s.db"
    studio.enable(db, redact=redact)
    out = await _agent([_call("echo", x="SECRET-1"), _say("SECRET-2")], tools=[echo]).run("SECRET-3")
    assert out.output == "SECRET-2"
    assert (await Workflow.chain([lambda v: v + "!"], name="w").run("SECRET-4")).output == "SECRET-4!"
    assert "SECRET" not in _everything(db)
    assert "[not recorded: the redact function failed]" in _traces(db)[0]["input"]
    problems = [r for r in caplog.records if r.name == "loomflow.studio"]
    assert len(problems) == 1 and "SECRET" not in caplog.text


@pytest.mark.parametrize("bad", ["corrupt", "folder", "unwritable", "keep_days"])
async def test_a_bad_file_from_the_environment_never_breaks_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, bad: str
) -> None:
    path = tmp_path / "s.db"
    if bad == "corrupt":
        path.write_text("this is not a database" * 100)
    elif bad == "folder":
        path.mkdir()
    elif bad == "unwritable":
        (tmp_path / "file").write_text("x")
        path = tmp_path / "file" / "s.db"
    else:
        monkeypatch.setenv(studio.KEEP_DAYS_ENV_VAR, "soon")
    monkeypatch.setenv(studio.ENV_VAR, str(path))
    for _ in range(3):
        assert (await _agent([_say("fine")]).run("hi")).output == "fine"
    studio.flush()
    assert len([r for r in caplog.records if r.name == "loomflow.studio"]) == 1
    if bad != "keep_days":
        with pytest.raises((OSError, sqlite3.DatabaseError)):
            studio.enable(path)
        assert _state.get_global() is None


async def test_a_locked_file_neither_blocks_the_loop_nor_loses_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "s.db"
    StudioStore(db)
    lock = sqlite3.connect(db, isolation_level=None)
    lock.execute("BEGIN IMMEDIATE")
    monkeypatch.setenv(studio.ENV_VAR, str(db))
    began = time.monotonic()
    for i in range(3):
        await _agent([_say("ok")]).run(f"q{i}")
    assert time.monotonic() - began < 1.0
    assert not studio.flush(timeout=0.2)  # says so when it didn't
    lock.execute("ROLLBACK")
    lock.close()
    assert [t["input"] for t in _traces(db)] == ["q0", "q1", "q2"]


async def test_an_older_file_is_upgraded_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    opened: list[str] = []
    real = StudioStore.__init__

    def spy(self: StudioStore, *args: Any, **kwargs: Any) -> None:
        opened.append(threading.current_thread().name)
        real(self, *args, **kwargs)

    monkeypatch.setattr(StudioStore, "__init__", spy)
    monkeypatch.setenv(studio.ENV_VAR, str(tmp_path / "s.db"))
    await _agent([_say("ok")]).run("hi")
    assert studio.flush()
    assert opened == ["loomflow-studio-writer"]


# ---------------------------------------------------------------------------
# One bad record, one bad moment
# ---------------------------------------------------------------------------


async def test_one_bad_record_doesnt_take_others_with_it(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)

    async def odd() -> None:
        with studio.session(metadata={("a", "b"): 1, "big": 10**30, "nan": float("nan")}):  # type: ignore[dict-item]
            await _agent([_say("half \ud83d emoji")], name="odd").run("odd")

    async with anyio.create_task_group() as tg:
        for i in range(20):
            tg.start_soon(_agent([_say("ok")]).run, f"q{i}")
        tg.start_soon(odd)
    traces = _traces(db)
    assert len(traces) == 21 and {t["status"] for t in traces} == {"ok"}
    [trace] = [t for t in traces if t["name"] == "odd"]
    assert trace["output"] == "half � emoji"


async def test_a_record_that_cant_be_stored_is_dropped_alone(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)
    recorder = _state.active_recorder()
    assert recorder is not None
    recorder.submit(("score", {"key": None, "source": "api"}))  # NOT NULL fails
    studio.score("run_1", "fine", 1)
    assert studio.flush()
    assert [r["key"] for r in _rows(db, "SELECT key FROM scores")] == ["fine"]
    assert "couldn't write a record" in caplog.text


async def test_the_writer_outlives_a_file_it_cant_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)
    recorder = _state.active_recorder()
    assert recorder is not None
    real, fail = recorder.writer._open, [True]

    def opening() -> Any:
        if fail[0]:
            raise sqlite3.OperationalError("unable to open database file")
        return real()

    monkeypatch.setattr(recorder.writer, "_open", opening)
    await _agent([_say("ok")]).run("first")
    await anyio.sleep(0.1)
    fail[0] = False
    await _agent([_say("ok")]).run("second")
    assert [t["input"] for t in _traces(db)] == ["first", "second"]


async def test_a_full_disk_delays_records_and_a_deleted_file_is_made_again(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)
    await _agent([_say("ok")]).run("before")
    assert studio.flush()
    recorder = _state.active_recorder()
    assert recorder is not None and recorder.writer._conn is not None
    conn = recorder.writer._conn
    [pages] = conn.execute("PRAGMA page_count").fetchone()
    conn.execute(f"PRAGMA max_page_count = {pages}")
    await _agent([_say("y" * 30_000)]).run("while full")
    assert not studio.flush(timeout=0.3)
    conn.execute("PRAGMA max_page_count = 1000000")
    assert [t["input"] for t in _traces(db)] == ["before", "while full"]

    for suffix in ("", "-wal", "-shm"):
        Path(f"{db}{suffix}").unlink(missing_ok=True)  # noqa: ASYNC240
    await _agent([_say("ok")]).run("after")
    assert [t["input"] for t in _traces(db)] == ["after"]


async def test_paths_with_url_characters(tmp_path: Path) -> None:
    db = tmp_path / "100% of #1? files" / "s.db"
    studio.enable(db)
    await _agent([_say("ok")]).run("hi")
    assert studio.flush()
    assert len(StudioStore(db, readonly=True).list_traces()["traces"]) == 1


async def test_a_newer_file_gives_one_clear_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    db = tmp_path / "s.db"
    with StudioStore(db).write() as conn:
        conn.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(SCHEMA_VERSION + 1),))
    studio.enable(db)
    await _agent([_say("ok")]).run("hi")
    assert len(_traces(db)) == 1
    assert caplog.text.count("newer loomflow") == 1
    [meta] = _rows(db, "SELECT value FROM meta WHERE key = 'schema_version'")
    assert meta["value"] == str(SCHEMA_VERSION + 1)


# ---------------------------------------------------------------------------
# Live
# ---------------------------------------------------------------------------


async def test_steps_and_totals_are_written_while_a_run_goes_on(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)
    gate = anyio.Event()

    @tool
    async def wait() -> str:
        """Wait."""
        await gate.wait()
        return "done"

    @tool
    def bad() -> str:
        """Fail."""
        raise ValueError("no")

    agent = _agent([_call("bad"), _call("wait", id="c2"), _say("end")], tools=[wait, bad])
    async with anyio.create_task_group() as tg:
        tg.start_soon(agent.run, "go")

        def waiting() -> bool:
            return any(r["name"] == "wait" for r in _rows(db, "SELECT name FROM spans"))

        await _until(waiting)  # nobody flushed: the writer does it by itself
        [trace] = _rows(db, "SELECT * FROM traces")
        assert trace["status"] == "running" and trace["ended_at"] is None and trace["input"] == "go"
        assert (trace["tokens_in"], trace["cached_tokens"], trace["tool_errors"]) == (200, 14, 1)
        assert trace["cost_usd"] == pytest.approx(0.002)
        assert abs(trace["heartbeat_at"] - time.time()) < 5
        spans = _rows(db, "SELECT * FROM spans")
        assert trace["steps"] == len(spans)
        [step] = [s for s in spans if s["name"] == "wait"]
        assert (step["status"], step["ended_at"], step["duration_ms"]) == ("running", None, None)
        assert json.loads(step["content"])["args"] == {}
        assert {s["name"]: s["status"] for s in spans}["bad"] == "error"
        gate.set()
    [trace] = _traces(db)
    assert trace["status"] == "ok" and trace["tokens_in"] == 300
    assert all(s["ended_at"] is not None and s["status"] != "running" for s in _spans(db))
    assert trace["steps"] == len(_spans(db))


async def test_heartbeat_during_one_long_model_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_writer, "HEARTBEAT", 0.1)
    db = tmp_path / "s.db"
    studio.enable(db)
    gate = anyio.Event()

    class Slow(ScriptedModel):
        async def complete(self, messages: Any, **kwargs: Any) -> Any:
            await gate.wait()
            return await super().complete(messages, **kwargs)

    async with anyio.create_task_group() as tg:
        tg.start_soon(_agent([], model=Slow([_say("x")])).run, "go")
        beats: set[float] = set()

        def beating() -> bool:
            beats.update(r["heartbeat_at"] for r in _rows(db, "SELECT heartbeat_at FROM traces"))
            return len(beats) >= 3

        await _until(beating)
        gate.set()


async def test_an_eval_shows_life_while_its_judge_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_writer, "HEARTBEAT", 0.1)
    db = tmp_path / "s.db"
    studio.enable(db)
    gate = anyio.Event()

    class SlowJudge(ScriptedModel):
        async def complete(self, messages: Any, **kwargs: Any) -> Any:
            await gate.wait()
            return await super().complete(messages, **kwargs)

    harness = EvalHarness(_agent([_say("x")]), [LLMJudge(SlowJudge([_say("score: 1")]))])
    async with anyio.create_task_group() as tg:
        tg.start_soon(harness.run, Dataset([Case(input="q")]))
        await _until(lambda: [r["status"] for r in _rows(db, "SELECT status FROM traces")] == ["ok"])
        [ended] = _rows(db, "SELECT ended_at FROM traces")

        def alive() -> bool:
            [exp] = StudioStore(db, readonly=True).list_experiments(None)
            return bool(exp["activity"]["heartbeat_at"] > ended["ended_at"] + 0.3)

        await _until(alive)
        gate.set()


async def test_repeats_find_their_traces_whatever_is_redacted(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db, redact=lambda text: "x")
    await EvalHarness(_agent([], model=ScriptedModel([])), []).run(Dataset([Case(input="q")]), repeats=3)
    assert studio.flush()
    [case] = _rows(db, "SELECT trials FROM experiment_cases")
    assert len({t["trace_id"] for t in json.loads(case["trials"])} - {None}) == 3


def test_a_process_that_exits_marks_its_runs_as_stopped(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    code = f"""
        import sys, anyio, loomflow.studio as studio
        from loomflow import Agent, tool
        from loomflow.core.types import ToolCall
        from loomflow.model.scripted import ScriptedModel, ScriptedTurn
        studio.enable({str(db)!r})

        @tool
        async def leave() -> str:
            "Leave."
            sys.exit(0)

        turns = [ScriptedTurn(tool_calls=[ToolCall(id="c", tool="leave", args={{}})])]
        anyio.run(Agent("x", model=ScriptedModel(turns), tools=[leave], auto_extract=False).run, "go")
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=_env(), check=False, capture_output=True)
    [trace] = _rows(db, "SELECT * FROM traces")
    assert trace["status"] == "interrupted" and trace["interruption_reason"] == "process_exit"
    assert not _rows(db, "SELECT * FROM spans WHERE status = 'running' OR ended_at IS NULL")


def _env() -> dict[str, str]:
    root = str(Path(studio.__file__).parents[2])
    return {**os.environ, "PYTHONPATH": root}


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_forked_workers_record_after_the_parent_did(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)
    anyio.run(_agent([_say("ok")]).run, "parent")

    def work() -> None:
        async def runs() -> None:
            for i in range(5):
                await _agent([_say("ok")]).run(f"child {i}")

        anyio.run(runs)  # and no flush: the process just ends

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        workers = [multiprocessing.get_context("fork").Process(target=work) for _ in range(3)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(30)
    assert [w.exitcode for w in workers] == [0, 0, 0]
    assert len(_traces(db)) == 16


# ---------------------------------------------------------------------------
# Tokens and cost: every model call, once
# ---------------------------------------------------------------------------


def _totals(trace: dict[str, Any]) -> tuple[int, int, int, float]:
    return trace["tokens_in"], trace["tokens_out"], trace["cached_tokens"], round(trace["cost_usd"], 6)


async def test_a_failed_and_a_timed_out_run_keep_what_they_spent(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)

    class Fails(ScriptedModel):
        async def complete(self, messages: Any, **kwargs: Any) -> Any:
            if len(self.calls) == 1:
                raise RuntimeError("overloaded")
            return await super().complete(messages, **kwargs)

    with pytest.raises(RuntimeError):
        await _agent([], model=Fails([_call("echo", x="1")]), tools=[echo]).run("go")

    @tool
    async def hang(url: str) -> str:
        """Hang."""
        await anyio.sleep(30)
        return ""

    with pytest.raises(Exception, match="timeout"):
        await _agent([_call("hang", url="u")], tools=[hang], timeout=0.1).run("go")
    failed, timed_out = _traces(db)
    assert _totals(failed) == _totals(timed_out) == (100, 10, 7, 0.001)
    assert failed["status"] == "error" and failed["error"] == "RuntimeError: overloaded"
    assert timed_out["status"] == "error" and timed_out["error"].startswith("RunTimeout: ")
    spans = _spans(db)
    [model] = [s for s in spans if s["kind"] == "model" and s["status"] == "error"]
    assert [m["role"] for m in model["content"]["messages"]] == ["system", "user", "assistant", "tool"]
    assert "raise RuntimeError(\"overloaded\")" in model["content"]["traceback"]
    # Once, on the step where it happened.
    assert len([s for s in spans if "traceback" in s["content"]]) == 1
    [tool_step] = [s for s in spans if s["name"] == "hang"]
    assert tool_step["status"] == "interrupted" and tool_step["content"]["args"] == {"url": "u"}
    runs = [s for s in spans if s["kind"] == "agent"]
    assert [s["attributes"]["tokens_in"] for s in runs] == [100, 100]
    assert runs[1]["error"].startswith("RunTimeout: ")


async def test_an_agent_inside_a_plain_tool_counts(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)

    @tool
    async def ask(q: str) -> str:
        """Ask."""
        return (await _agent([_say("inner")], name="inner").run(q)).output

    result = await _agent([_call("ask", q="x"), _say("outer")], tools=[ask]).run("go")
    assert result.tokens_in == 200  # the result doesn't know of it
    [trace] = _traces(db)
    assert _totals(trace) == (300, 30, 21, 0.003)


async def test_a_run_that_outlives_its_trace_completes_it(tmp_path: Path) -> None:
    import asyncio

    db = tmp_path / "s.db"
    studio.enable(db)
    gate, tasks = anyio.Event(), []

    async def later() -> None:
        class Slow(ScriptedModel):
            async def complete(self, messages: Any, **kwargs: Any) -> Any:
                await gate.wait()
                return await super().complete(messages, **kwargs)

        await _agent([], model=Slow([_say("late")]), name="late").run("go")

    @tool
    async def start() -> str:
        """Start."""
        tasks.append(asyncio.create_task(later()))
        await anyio.sleep(0.01)
        return "started"

    await _agent([_call("start"), _say("end")], tools=[start]).run("go")
    [trace] = _traces(db)
    assert trace["status"] == "ok" and trace["tokens_in"] == 200
    assert {s["status"] for s in _spans(db) if s["name"] == "late"} == {"running"}
    gate.set()
    await tasks[0]
    assert _totals(_traces(db)[0]) == (300, 30, 21, 0.003)
    assert all(s["ended_at"] and s["status"] == "ok" for s in _spans(db))


async def test_resume_counts_the_first_part_in_its_own_trace_only(tmp_path: Path) -> None:
    from loomflow import Tuning
    from loomflow.runtime import SqliteRuntime

    db = tmp_path / "s.db"
    studio.enable(db)
    runtime = SqliteRuntime(tmp_path / "j.db")
    first = _agent([_call("echo", x="1"), _call("echo", id="c2", x="2")], tools=[echo], runtime=runtime,
                   max_turns=2, tuning=Tuning(checkpoint=True))
    assert (await first.run("go", session_id="s")).interrupted
    second = _agent([_say("end")], tools=[echo], runtime=runtime, tuning=Tuning(checkpoint=True))
    result = await second.resume("continue", session_id="s")
    assert result.tokens_in == 300
    one, two = _traces(db)
    assert _totals(one) == (200, 20, 14, 0.002)
    assert _totals(two) == (100, 10, 7, 0.001)


async def test_step_and_run_input_tokens_mean_the_same(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)
    result = await _agent([_say("x")]).run("go")
    [trace], [model] = _traces(db), _spans(db, "model")
    assert model["attributes"]["gen_ai.usage.input_tokens"] == trace["tokens_in"] == result.tokens_in == 100
    assert model["attributes"]["gen_ai.usage.cache_read.input_tokens"] == trace["cached_tokens"] == 7


async def test_helper_model_calls_are_steps_with_their_cost(tmp_path: Path) -> None:
    from loomflow import InMemoryMemory
    from loomflow.guardrails import ModerationGuard

    @tool
    def long() -> str:
        """Long."""
        return "word " * 500

    db = tmp_path / "s.db"
    studio.enable(db)
    agent = Agent(
        "You help.",
        name="a",
        model=ScriptedModel([_call("long"), _say("end"), _say("[]")]),
        tools=[long],
        memory=InMemoryMemory(),
        auto_extract=True,
        guardrails=[ModerationGuard(ScriptedModel([_say("score: 0")]), stages=("input",))],
        tool_result_summarizer=ScriptedModel([_say("short")]),
    )
    await agent.run("go")
    await agent.aclose()
    [trace] = _traces(db)
    models = _spans(db, "model")
    helpers = {s["name"] for s in models if not s["name"].startswith("chat")}
    assert helpers == {"moderation", "tool result summary", "fact extraction"}
    assert len(models) == 5
    assert _totals(trace) == (500, 50, 35, 0.005)
    assert trace["steps"] == len(_spans(db)) and trace["status"] == "ok"


async def test_a_judges_call_is_a_step_of_the_run_it_judged(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)
    judge = LLMJudge(ScriptedModel([_say("score: 1")]))
    report = await EvalHarness(_agent([_say("x")]), [judge]).run(Dataset([Case(input="q")]))
    assert report.cost_usd == pytest.approx(0.002)  # the run and its judge
    [trace] = _traces(db)
    [exp] = _rows(db, "SELECT summary FROM experiments")
    assert json.loads(exp["summary"])["cost_usd"] == pytest.approx(0.002)
    [step] = [s for s in _spans(db, "model") if s["name"] == "LLM judge llm_judge"]
    assert step["trace_id"] == trace["trace_id"] and step["content"]["reply"] == "score: 1"
    assert step["attributes"]["after_run"] is True and step["attributes"]["cost_usd"] == 0.001
    assert _totals(trace) == (100, 10, 7, 0.001)  # the run's own
    assert trace["steps"] == len(_spans(db))


# ---------------------------------------------------------------------------
# Tool calls
# ---------------------------------------------------------------------------


async def test_parallel_agents_with_the_same_call_ids(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)

    @tool
    async def slow(x: str) -> str:
        """Slow."""
        await anyio.sleep(0.02)
        return f"got {x}"

    def worker(name: str) -> Any:
        async def run(_: Any) -> str:
            return (await _agent([_call("slow", x=name), _say("k")], name=name, tools=[slow]).run("go")).output

        run.__name__ = name
        return run

    await Workflow.parallel([worker("w1"), worker("w2")], name="p").run("go")
    spans = {s["span_id"]: s for s in _spans(db)}
    found = {}
    for span in spans.values():
        if span["kind"] == "tool":
            parent = span
            while parent["kind"] != "agent":
                parent = spans[parent["parent_id"]]
            found[parent["name"]] = (span["content"]["args"], span["content"]["result"])
    assert found == {"w1": ({"x": "w1"}, "got w1"), "w2": ({"x": "w2"}, "got w2")}


async def test_blank_call_ids_and_calls_that_dont_parse(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)
    both = [ToolCall(id="", tool="echo", args={"x": "1"}), ToolCall(id="", tool="echo", args={"x": "2"})]
    broken = ToolCall(id="b", tool="echo", args={}, args_error="cut off")
    await _agent(
        [ScriptedTurn(tool_calls=both), ScriptedTurn(tool_calls=[broken]), _say("end")], tools=[echo]
    ).run("go")
    tools = _spans(db, "tool")
    assert {(s["content"]["args"].get("x"), s["content"]["result"]) for s in tools} == {
        ("1", "echo 1"), ("2", "echo 2"), (None, None),
    }
    assert not _spans(db, "event")
    assert _traces(db)[0]["tool_errors"] == 1


async def test_a_failing_tool_keeps_its_traceback(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)

    @tool
    def bad(n: int) -> str:
        """Fail."""
        raise ValueError(f"number {n}")

    turns = [_call("bad", id=f"c{n}", n=n) for n in range(4)]
    await _agent([*turns, _say("end")], tools=[bad]).run("go")
    for n, step in enumerate(_spans(db, "tool")):
        assert f"ValueError: number {n}" in step["content"]["traceback"]
        assert "raise ValueError(f\"number {n}\")" in step["content"]["traceback"]


# ---------------------------------------------------------------------------
# What redact and capture_content hide
# ---------------------------------------------------------------------------


async def _leaky_runs(db: Path) -> None:
    @tool
    def bad(who: dict[str, Any]) -> str:
        """Ask SECRET-doc."""
        raise ValueError("SECRET-error")

    with studio.session(tags=["SECRET-tag"], metadata={"SECRET-key": {"k": "SECRET-meta"}}):
        await Agent(
            "SECRET-line of the prompt.\nSECRET-more",
            model=ScriptedModel([_call("bad", who={"SECRET-arg": 1}), _say("SECRET-reply")]),
            tools=[bad],
            auto_extract=False,
        ).run("SECRET-input", user_id="SECRET-user", session_id="SECRET-session")

    def fails(_: Any) -> str:
        raise RuntimeError("SECRET-step")

    with pytest.raises(RuntimeError):
        await Workflow.chain([_agent([_say("SECRET-w")], name=None, instructions="SECRET-node"), fails],
                             name="w").run("SECRET-in")
    broken = _agent([], model=ScriptedModel([]))
    report = await EvalHarness(broken, []).run(Dataset([Case(input="SECRET-case", expected="SECRET-expected")]))
    assert report.results[0].error
    result = await _agent([_say("SECRET-x")]).run("SECRET-y")
    studio.score(result, "note", "SECRET-label", comment="SECRET-comment")


async def test_redact_reaches_everything(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db, redact=lambda text: text.replace("SECRET", "[x]"))
    await _leaky_runs(db)
    text = _everything(db)
    assert "SECRET" not in text
    for kept in ("[x]-input", "[x]-error", "[x]-tag", "[x]-key", "[x]-arg", "[x]-user", "[x]-session",
                 "[x]-more", "[x]-doc", "[x]-step", "[x]-case", "[x]-comment", "[x]-label"):
        assert kept in text, kept


async def test_without_content_only_what_you_attached_is_kept(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db, capture_content=False)
    await _leaky_runs(db)
    text = _everything(db)
    yours = {"tag", "key", "meta", "user", "session", "label", "comment"}
    import re

    assert set(re.findall(r"SECRET-(\w+)", text)) == yours
    trace = _traces(db)[1]
    assert trace["status"] == "error" and trace["error"] == "RuntimeError"
    assert _traces(db)[0]["name"].startswith("agent:")


async def test_instructions_make_versions_without_being_stored(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db, capture_content=False)
    for text in ("one", "two", "two"):
        await _agent([_say("x")], instructions=f"SECRET {text}").run("go")
    assert studio.flush()
    versions = _rows(db, "SELECT version, changes, definition FROM agent_versions ORDER BY version")
    assert [(v["version"], v["changes"]) for v in versions] == [(1, "First seen."), (2, "Instructions edited.")]
    assert "SECRET" not in versions[1]["definition"]


async def test_history_is_redacted_once(tmp_path: Path) -> None:
    seen: list[str] = []

    def redact(text: str) -> str:
        seen.append(text)
        return text

    studio.enable(tmp_path / "s.db", redact=redact)
    turns = [_call("echo", id=f"c{n}", x=f"unique {n}") for n in range(20)]
    await _agent([*turns, _say("end")], tools=[echo], max_turns=30).run("go")
    assert studio.flush()
    assert seen.count("echo unique 0") == 1


# ---------------------------------------------------------------------------
# How a run ended
# ---------------------------------------------------------------------------


async def test_paused_workflow(tmp_path: Path) -> None:
    from loomflow.workflow import InMemoryCheckpointer, pause

    def ask(_: Any) -> Any:
        return pause({"q": "ok?"})

    db = tmp_path / "s.db"
    studio.enable(db)
    flow = Workflow.chain([ask], name="p")
    checkpointer = InMemoryCheckpointer()
    await flow.run("in", session_id="s", checkpointer=checkpointer)
    [trace] = _traces(db)
    assert trace["status"] == "paused" and trace["error"] is None
    [step] = _spans(db, "step")
    assert step["status"] == "paused" and step["content"]["requests"][0]["payload"] == {"q": "ok?"}
    await flow.resume("yes", session_id="s", checkpointer=checkpointer)
    again = _traces(db)[1]
    assert (again["status"], again["input"]) == ("ok", "in")


async def test_a_run_waiting_for_approval_is_paused(tmp_path: Path) -> None:
    from loomflow import Mode, StandardPermissions
    from loomflow.runtime import SqliteRuntime
    from loomflow.workflow import pause_for_approval

    @tool(name="echo", destructive=True)
    def ask_first(x: str) -> str:
        """Ask first."""
        return x

    db = tmp_path / "s.db"
    studio.enable(db)
    agent = _agent([_call("echo", x="1")], tools=[ask_first], permissions=StandardPermissions(mode=Mode.DEFAULT),
                   runtime=SqliteRuntime(tmp_path / "j.db"), approval_handler=pause_for_approval)
    result = await agent.run("go", session_id="s")
    assert result.paused
    [trace] = _traces(db)
    assert trace["status"] == "paused" and trace["error"] is None and trace["tokens_in"] == 100
    # The first call comes back from the journal: shown, not paid again.
    agent = _agent([_say("end")], tools=[ask_first], permissions=StandardPermissions(mode=Mode.DEFAULT),
                   runtime=SqliteRuntime(tmp_path / "j.db"), approval_handler=pause_for_approval)
    assert (await agent.resume(session_id="s", answer=True)).output == "end"
    again = _traces(db)[1]
    assert again["status"] == "ok" and _totals(again) == (100, 10, 7, 0.001)


async def test_a_stream_closed_early_and_a_cancelled_run(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)
    async for event in _agent([_call("echo", x="1"), _say("end")], tools=[echo]).stream("go"):
        if event.kind.value == "tool_result":
            break

    @tool
    async def hang() -> str:
        """Hang."""
        await anyio.sleep(30)
        return ""

    async with anyio.create_task_group() as tg:
        tg.start_soon(_agent([_call("hang")], tools=[hang]).run, "go")
        await anyio.sleep(0.05)
        tg.cancel_scope.cancel()
    # Closing a generator is up to the loop: give it a moment.
    await _until(lambda: len(_traces(db)) == 2 and "running" not in {t["status"] for t in _traces(db)})
    assert [(t["status"], t["interruption_reason"], t["error"]) for t in _traces(db)] == [
        ("interrupted", "stream_closed", None), ("interrupted", "cancelled", None),
    ]


# ---------------------------------------------------------------------------
# What a developer needs
# ---------------------------------------------------------------------------


async def test_thinking_first_token_and_retries(tmp_path: Path) -> None:
    from loomflow import Tuning
    from loomflow.core.errors import TransientModelError
    from loomflow.governance.retry import RetryPolicy

    class Thinks:
        name = "thinks"
        tries = 0

        async def stream(self, messages: Any, **kwargs: Any) -> AsyncIterator[ModelChunk]:
            self.tries += 1
            if self.tries < 3:
                raise TransientModelError(f"try {self.tries}")
            yield ModelChunk(kind="thinking", text="let me ")
            yield ModelChunk(kind="thinking", text="think")
            yield ModelChunk(kind="text", text="42")
            yield ModelChunk(kind="finish", finish_reason="stop", usage=ONE)

    db = tmp_path / "s.db"
    studio.enable(db)
    policy = RetryPolicy(max_attempts=4, initial_delay_s=0.001, jitter=0)
    agent = _agent([], model=Thinks(), effort="high", tuning=Tuning(retry_policy=policy))
    assert (await agent.run("go")).output == "42"
    [step] = _spans(db, "model")
    assert step["content"]["reasoning"] == "let me think" and step["content"]["reply"] == "42"
    assert step["attributes"]["ttft_ms"] >= 0 and step["attributes"]["attempts"] == 3
    assert ["try 1" in e for e in step["content"]["retries"]] == [True, False]
    assert step["attributes"]["settings"]["effort"] == "high"


async def test_adapters_report_the_settings_they_send(tmp_path: Path) -> None:
    from loomflow.model.anthropic import AnthropicModel
    from loomflow.model.openai import OpenAIModel

    async def create(**kwargs: Any) -> Any:
        sent.append(kwargs)
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking="hmm", signature="s"),
                SimpleNamespace(type="text", text="hi"),
            ],
            usage=SimpleNamespace(input_tokens=5, output_tokens=2),
            stop_reason="end_turn",
        )

    async def chat(**kwargs: Any) -> Any:
        sent.append(kwargs)
        message = SimpleNamespace(content="hi", tool_calls=None, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)

    sent: list[dict[str, Any]] = []
    claude = AnthropicModel("claude-opus-4-5", client=SimpleNamespace(messages=SimpleNamespace(create=create)))
    gpt = OpenAIModel("gpt-4.1", client=SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=chat))))
    db = tmp_path / "s.db"
    studio.enable(db)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # gpt-4.1 has no effort setting
        await _agent([], model=claude, effort="low").run("go")
        await _agent([], model=gpt, effort="low").run("go")
    first, second = _spans(db, "model")
    assert first["attributes"]["settings"]["max_tokens"] == sent[0]["max_tokens"]
    assert first["content"]["reasoning"] == "hmm"
    assert "reasoning_effort" not in sent[1]
    assert "effort" not in second["attributes"].get("settings", {})


async def test_long_conversations_keep_both_ends(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)
    turns = [_call("echo", id=f"c{n}", x=str(n)) for n in range(60)]
    await _agent([*turns, _say("end")], tools=[echo], max_turns=100, instructions="THE PROMPT").run("FIRST")
    content = _spans(db, "model")[-1]["content"]
    messages = content["messages"]
    assert content["messages_total"] == 122 and content["messages_head"] == 2
    assert content["messages_omitted"] == 122 - len(messages)
    assert [m["content"] for m in messages[:2]] == ["THE PROMPT", "FIRST"]
    assert messages[-1]["content"] == "echo 59"


async def test_workflow_steps_have_inputs_and_branches_outputs(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)
    failures = [RuntimeError("flaky")]

    def split(text: str) -> list[int]:
        return [1, 2]

    def double(n: int) -> int:
        if failures:
            raise failures.pop()
        return n * 2

    flow = Workflow("w")
    flow.add_node("split", split)
    flow.add_map("double", double, retries=1, retry_backoff=0)
    flow.set_start("split")
    flow.add_edge("split", "double")
    await flow.run("in")
    steps = {s["name"]: s for s in _spans(db, "step")}
    assert steps["split"]["content"] == {"input": "in", "output": [1, 2]}
    assert (steps["double.1"]["content"]["input"], steps["double.1"]["content"]["output"]) == (2, 4)
    assert [s["attributes"].get("attempts") for s in steps.values()].count(2) == 1


# ---------------------------------------------------------------------------
# Versions and scores
# ---------------------------------------------------------------------------


def _described(text: str) -> Any:
    @tool(name="look")
    def look(q: str) -> str:
        return q

    look.description = text
    return look


async def test_a_changed_tool_description_is_a_new_version(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)
    for text in ("Look it up.", "Look it up.", "Find it."):
        await _agent([_say("x")], tools=[_described(text)]).run("go")
    assert studio.flush()
    versions = _rows(db, "SELECT * FROM agent_versions ORDER BY version")
    assert [v["changes"] for v in versions] == ["First seen.", "Tool changed: look."]
    [look] = json.loads(versions[1]["definition"])["tools"]
    assert look["description"] == "Find it." and look["parameters"]["properties"]["q"]["type"] == "string"


async def test_upgrading_studio_makes_no_new_versions(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)
    await _agent([_say("x")], tools=[_described("Look it up.")]).run("go")
    assert studio.flush()
    # As an older version stored it.
    with StudioStore(db).write() as conn:
        [row] = conn.execute("SELECT fingerprint, definition FROM agent_versions").fetchall()
        definition = json.loads(row["definition"])
        definition["tools"] = [{"name": "look", "destructive": False}]
        conn.execute("UPDATE agent_versions SET fingerprint = ?, definition = ?",
                     (row["fingerprint"].split(".")[0], json.dumps(definition)))
    await _agent([_say("x")], tools=[_described("Look it up.")]).run("go")
    assert studio.flush()
    [version] = _rows(db, "SELECT * FROM agent_versions")
    assert version["version"] == 1 and "Look it up." in version["definition"]


async def test_scores_that_arent_finite(tmp_path: Path) -> None:
    class Odd:
        name = "odd"

        async def score(self, case: Any, result: Any, events: Any) -> float:
            return float("nan")

    db = tmp_path / "s.db"
    studio.enable(db)
    result = await _agent([_say("x")]).run("go")
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            studio.score(result, "s", bad)
    await EvalHarness(_agent([_say("x")]), [Odd()]).run(Dataset([Case(input="q")]))
    assert studio.flush()
    rows = _rows(db, "SELECT key, score, value FROM scores")
    assert all(r["score"] is None for r in rows)
    for row in _rows(db, "SELECT scores FROM experiment_cases"):
        json.loads(row["scores"], parse_constant=lambda c: pytest.fail(f"{c} in JSON"))




# ---------------------------------------------------------------------------
# What the pages make of it
# ---------------------------------------------------------------------------


async def _open(app: Any, url: str) -> tuple[int, str]:
    path, _, query = url.partition("?")
    out: dict[str, Any] = {"body": b""}

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        out["status"] = message.get("status", out.get("status"))
        out["body"] += message.get("body", b"")

    scope = {"type": "http", "method": "GET", "path": path, "raw_path": path.encode(), "root_path": "",
             "query_string": query.encode(), "headers": [(b"host", b"127.0.0.1:7631")]}
    await app(scope, receive, send)
    return out["status"], out["body"].decode()


async def test_every_recorded_run_has_a_page_whose_steps_add_up(tmp_path: Path) -> None:
    from loomflow import InMemoryMemory, Mode, StandardPermissions, pause_for_approval
    from loomflow.guardrails import ModerationGuard
    from loomflow.runtime import SqliteRuntime
    from loomflow.studio import _pages_run
    from loomflow.studio.web import create_app
    from loomflow.workflow import InMemoryCheckpointer, pause

    db = tmp_path / "s.db"
    studio.enable(db, redact="pii")

    @tool(name="echo", destructive=True)
    def ask_first(x: str) -> str:
        """Ask first."""
        return x

    @tool
    async def inner(q: str) -> str:
        """An agent the caller's result knows nothing of."""
        return (await _agent([_say("inner")], name="inner").run(q)).output

    @tool
    def long() -> str:
        """Long."""
        return "word " * 500

    @tool
    async def hang() -> str:
        """Hang."""
        await anyio.sleep(30)
        return ""

    for answer in (None, True):  # paused for approval, then resumed: a replayed call
        turns = [_call("echo", x="1")] if answer is None else [_say("end")]
        agent = _agent(turns, tools=[ask_first], permissions=StandardPermissions(mode=Mode.DEFAULT),
                       runtime=SqliteRuntime(tmp_path / "j.db"), approval_handler=pause_for_approval)
        await (agent.run("go", session_id="s") if answer is None else agent.resume(session_id="s", answer=answer))
    await _agent([_call("inner", q="x"), _say("bob@example.com")], tools=[inner]).run("go")
    helped = Agent(
        "You help.", name="a", model=ScriptedModel([_call("long"), _say("end"), _say("[]")]), tools=[long],
        memory=InMemoryMemory(), auto_extract=True, tool_result_summarizer=ScriptedModel([_say("short")]),
        guardrails=[ModerationGuard(ScriptedModel([_say("score: 0")]), stages=("input",))],
    )
    await helped.run("go")
    await helped.aclose()
    with pytest.raises(Exception, match="timeout"):
        await _agent([_call("hang")], tools=[hang], timeout=0.1).run("go")
    await Workflow.chain([lambda _: pause({"q": "ok?"})], name="p").run(
        "in", session_id="w", checkpointer=InMemoryCheckpointer()
    )
    await EvalHarness(_agent([_say("x")]), [LLMJudge(ScriptedModel([_say("score: 1")]))]).run(
        Dataset([Case(input="q")])
    )

    traces, app, store = _traces(db), create_app(db), StudioStore(db, readonly=True)
    assert [t["status"] for t in traces] == ["paused", "ok", "ok", "ok", "error", "paused", "ok"]
    assert [t["tokens_in"] for t in traces] == [100, 100, 300, 500, 100, 0, 100]
    for row in traces:
        trace = store.get_trace(row["trace_id"])
        assert trace is not None
        ordered = _pages_run._ordered(trace["spans"])
        spent = _pages_run._spent(ordered)
        [root] = [s for s, depth in ordered if depth == 0]
        tokens, cost = spent[root["span_id"]]
        assert tokens == row["tokens_in"] + row["tokens_out"] and cost == pytest.approx(row["cost_usd"])
        page = f"/traces/{row['trace_id']}"
        for url in (page, f"{page}?view=all", *(f"{page}?span={s['span_id']}" for s in trace["spans"])):
            status, body = await _open(app, url)
            assert status == 200, (url, body[:300])
            assert "bob@example.com" not in body
    status, body = await _open(app, "/traces?status=paused")
    assert status == 200 and [t["trace_id"] in body for t in traces] == [
        t["status"] == "paused" for t in traces
    ]


async def test_a_run_survives_a_recorder_that_cannot_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from loomflow.studio._recorder import Recorder

    def broken(self: Any, state: Any) -> None:
        raise RuntimeError("broken on purpose")

    studio.enable(tmp_path / "studio.db")
    monkeypatch.setattr(Recorder, "finish", broken)
    agent = Agent("Help.", name="a", model=ScriptedModel([ScriptedTurn(text="done")]))
    assert (await agent.run("hi")).output == "done"
