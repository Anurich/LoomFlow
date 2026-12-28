"""``EvalHarness.run(repeats=)``: running each case several times."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import anyio
import pytest

import loomflow.studio as studio
from loomflow import Agent
from loomflow.cli import main
from loomflow.core.types import ModelChunk, Usage
from loomflow.eval import CaseResult, Contains, EvalHarness, TrialResult
from loomflow.eval.dataset import Case, Dataset
from loomflow.model.scripted import ScriptedModel, ScriptedTurn
from loomflow.studio import _state

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def _clean_studio(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(studio.ENV_VAR, raising=False)
    monkeypatch.delenv(studio.PROJECT_ENV_VAR, raising=False)
    studio.disable()
    yield
    studio.disable()
    for recorder in _state.all_recorders():
        recorder.close()
    _state._recorders.clear()


class Model(ScriptedModel):
    """Replies with each text in turn; an exception is raised."""

    def __init__(self, *replies: str | Exception, cost: float = 0.0) -> None:
        super().__init__([])
        self._replies = list(replies)
        self._cost = cost
        self.asked: list[str] = []

    async def before(self) -> None:
        """What a test's own model does first."""

    async def stream(self, messages: Any, **kwargs: Any) -> Any:
        await self.before()
        self.asked.append(str(messages[-1].content))
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        yield ModelChunk(kind="text", text=reply)
        usage = Usage(input_tokens=1, output_tokens=1, cost_usd=self._cost)
        yield ModelChunk(kind="finish", finish_reason="stop", usage=usage)


def _harness(model: Model, **kwargs: Any) -> EvalHarness:
    return EvalHarness(Agent("x", name="a", model=model, auto_extract=False), [Contains()], concurrency=1, **kwargs)


class _Length:
    name = "length"

    async def score(self, case: Case, result: Any, events: Any) -> float:
        return float(bool(result.output))


CASES = [Case(id="one", input="q1", expected="yes"), Case(id="two", input="q2", expected="yes")]


async def test_a_case_scores_the_mean_of_its_runs() -> None:
    model = Model("yes", "yes", "no", "yes", "yes", "yes", cost=0.01)
    report = await _harness(model).run(CASES, repeats=3)
    # Every case runs once before any runs a second time.
    assert model.asked == ["q1", "q2"] * 3
    one, two = report.results
    assert one.scores["contains"] == pytest.approx(2 / 3) and two.scores == {"contains": 1.0}
    assert one.trial_scores("contains") == [1.0, 0.0, 1.0]
    assert [t.output for t in one.trials] == ["yes", "no", "yes"] and one.output == "yes"
    assert all(isinstance(t, TrialResult) and t.run_id for t in one.trials)
    # No run sees what another left behind.
    assert len({t.user_id for r in report.results for t in r.trials}) == 6
    assert len({t.session_id for r in report.results for t in r.trials}) == 6
    assert one.cost_usd == pytest.approx(0.03) and report.cost_usd == pytest.approx(0.06)
    assert report.passed and (report.repeats, report.skipped_runs) == (3, 0)
    # A case counts once, by its mean.
    assert report.summary()["contains"] == {"mean": pytest.approx(5 / 6), "min": pytest.approx(2 / 3), "count": 2.0}
    report.assert_thresholds({"contains": 0.8})
    with pytest.raises(AssertionError, match=r"mean 0\.8333 < threshold 0\.90"):
        report.assert_thresholds({"contains": 0.9})
    saved = json.loads(report.to_json())
    assert saved["repeats"] == 3 and [t["scores"]["contains"] for t in saved["cases"][0]["trials"]] == [1, 0, 1]


async def test_once_is_as_it_was() -> None:
    report = await _harness(Model("yes", "no")).run(CASES)
    assert [r.trials for r in report.results] == [[], []] and report.repeats == 1
    assert report.results[0].trial_scores("contains") == [1.0] and report.results[0].trial_scores("nope") == []
    saved = json.loads(report.to_json())
    assert set(saved) == {"passed", "started_at", "finished_at", "metrics", "cost_usd", "skipped", "cases"}
    assert set(saved["cases"][0]) == set(CaseResult.model_fields) - {"trials"}


async def test_one_run_that_errors_fails_the_gate() -> None:
    model = Model("yes", "yes", RuntimeError("overloaded"), "yes")
    report = await _harness(model).run(CASES, repeats=2)
    one, two = report.results
    assert one.error == "1 of 2 runs: RuntimeError: overloaded" and one.scores == {"contains": 1.0}
    assert one.trials[1].error == "RuntimeError: overloaded" and one.trials[1].run_id is None
    assert two.error is None and not report.passed
    with pytest.raises(AssertionError, match="case one errored: 1 of 2 runs"):
        report.assert_thresholds({"contains": 0.5})


async def test_the_spending_cap_counts_every_run() -> None:
    model = Model(*["yes"] * 6, cost=0.01)
    report = await _harness(model).run(CASES, repeats=3, max_cost_usd=0.025)
    assert len(model.asked) == 3 and report.cost_usd == pytest.approx(0.03)
    assert [len(r.trials) for r in report.results] == [2, 1]
    assert report.skipped == [] and report.skipped_runs == 3 and not report.passed
    model = Model(*["yes"] * 6, cost=0.01)
    report = await _harness(model).run(CASES, repeats=3, max_cost_usd=0.005)
    assert report.skipped == ["two"] and report.skipped_runs == 5


async def test_the_timeout_is_for_one_run() -> None:
    class Slow(Model):
        waits = [0.2, 5, 0.2]

        async def before(self) -> None:
            await anyio.sleep(self.waits.pop(0))

    # Three runs take longer than the timeout together, one alone too.
    report = await _harness(Slow("yes", "yes")).run(CASES[:1], repeats=3, case_timeout=0.5)
    [case] = report.results
    assert [t.error is None for t in case.trials] == [True, False, True]
    assert "1 of 3 runs: TimeoutError" in str(case.error)


@pytest.mark.parametrize("repeats", [0, -1, 1.5, "2", True])
async def test_repeats_is_a_whole_number(repeats: Any) -> None:
    with pytest.raises(ValueError, match="repeats must be a whole number"):
        await _harness(Model()).run(CASES, repeats=repeats)


async def test_studio_keeps_every_run(tmp_path: Path) -> None:
    from loomflow.studio._store import StudioStore

    db = tmp_path / "s.db"
    studio.enable(db, project="p")
    model = Model("yes", "yes", RuntimeError("overloaded"), "no", "no", "yes")
    await _harness(model).run(Dataset(CASES, name="d"), repeats=3, experiment="three")
    await _harness(Model("yes", "yes")).run(Dataset(CASES, name="d"), experiment="once")
    assert studio.flush()
    store = StudioStore(db, readonly=True)
    once, three = store.list_experiments("p")
    assert three["metadata"]["repeats"] == 3 and three["runs_done"] == 6
    one, two = store.get_experiment(three["id"])["cases"]  # type: ignore[index]
    assert [t["output"] for t in one["trials"]] == ["yes", None, "no"] and one["scores"] == {"contains": 0.5}
    assert [t["scores"] for t in two["trials"]] == [{"contains": 1.0}, {"contains": 0.0}, {"contains": 1.0}]
    assert one["error"] == "1 of 3 runs: RuntimeError: overloaded" and two["error"] is None
    # Each opens its own trace, the one that raised too.
    traces = [t["trace_id"] for c in (one, two) for t in c["trials"]]
    assert len(set(traces)) == 6 and None not in traces
    raised = store.get_trace(one["trials"][1]["trace_id"])
    assert raised is not None and raised["status"] == "error"
    assert all(not c["trials"] for c in store.get_experiment(once["id"])["cases"])  # type: ignore[index]


async def test_a_cancelled_eval_says_so(tmp_path: Path) -> None:
    class Stuck(Model):
        async def before(self) -> None:
            if self.asked:
                await anyio.sleep(60)

    from loomflow.studio._store import StudioStore

    db = tmp_path / "s.db"
    studio.enable(db)
    with anyio.move_on_after(0.5):
        await _harness(Stuck("yes")).run(Dataset(CASES, name="d"))
    assert studio.flush()
    [exp] = StudioStore(db, readonly=True).list_experiments(None)
    assert exp["ended_at"] is not None and exp["summary"]["stopped"] == "Cancelled"
    assert exp["summary"]["metrics"]["contains"]["mean"] == 1.0  # what it had got so far


@pytest.mark.skipif(sys.platform == "win32", reason="sends itself SIGINT")
def test_ctrl_c_says_so(tmp_path: Path) -> None:
    from loomflow.studio._store import StudioStore

    script = """
import os, signal, sys
import anyio
import loomflow.studio as studio
from loomflow import Agent
from loomflow.eval import Contains, EvalHarness
from loomflow.eval.dataset import Case, Dataset
from loomflow.model.scripted import ScriptedModel
class Stuck(ScriptedModel):
    async def stream(self, messages, **kwargs):
        os.kill(os.getpid(), signal.SIGINT)
        await anyio.sleep(60)
        yield
signal.signal(signal.SIGINT, signal.default_int_handler)  # a background job ignores it
studio.enable(sys.argv[1])
harness = EvalHarness(Agent("x", model=Stuck([]), auto_extract=False), [Contains()])
anyio.run(harness.run, Dataset([Case(input="q", expected="a")], name="d"))
"""
    done = subprocess.run([sys.executable, "-c", script, str(tmp_path / "s.db")], capture_output=True, text=True, timeout=60)
    assert "KeyboardInterrupt" in done.stderr, done.stderr
    [exp] = StudioStore(tmp_path / "s.db", readonly=True).list_experiments(None)
    assert exp["ended_at"] is not None and exp["summary"]["stopped"] == "Cancelled"


async def test_the_online_scorer_scores_a_live_run_once() -> None:
    agent = Agent("x", model=ScriptedModel([ScriptedTurn(text="yes")]), auto_extract=False)
    harness = EvalHarness(agent, [Contains()])
    result = await harness._agent.run("q")
    async with harness.online(sample_rate=1.0) as scorer:
        assert await scorer.maybe_score("q", result, []) == {}  # Contains needs an expected answer
        labelled = EvalHarness(harness._agent, [_Length()]).online(sample_rate=1.0)
        assert await labelled.maybe_score("q", result, []) == {"length": 1.0}


def test_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("repeats_app")
    monkeypatch.setitem(sys.modules, "repeats_app", module)
    cases = tmp_path / "cases.jsonl"
    cases.write_text('{"id": "one", "input": "q1", "expected": "yes"}\n')

    def run(*args: str, replies: list[str]) -> tuple[int, dict[str, Any]]:
        module.agent = Agent("x", model=ScriptedModel([ScriptedTurn(text=r) for r in replies]),  # type: ignore[attr-defined]
                             auto_extract=False)
        code = main(["eval", str(cases), "--agent", "repeats_app:agent", *args])
        return code, json.loads(capsys.readouterr().out)

    code, out = run("--repeats", "4", "--metric", "contains", "--threshold", "contains=0.7",
                    replies=["yes", "no", "yes", "yes"])
    assert code == 0 and out["repeats"] == 4 and out["cases"] == {"one": [1.0, 0.0, 1.0, 1.0]}
    code, out = run("--metric", "contains", replies=["yes"])
    assert set(out) == {"passed", "metrics"}  # as before
    with pytest.raises(SystemExit):
        main(["eval", str(cases), "--agent", "repeats_app:agent", "--repeats", "0"])
