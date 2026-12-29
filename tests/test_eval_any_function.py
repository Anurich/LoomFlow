"""``EvalHarness`` / ``loom eval`` on what isn't an Agent: a Workflow,
or any function that takes the question and returns the answer."""

from __future__ import annotations

import functools
import json
import sys
import time
import types
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anyio
import pytest
from pydantic import BaseModel

import loomflow.studio as studio
from loomflow import Agent, Workflow, tool
from loomflow.cli import main
from loomflow.core.types import ToolCall
from loomflow.eval import Contains, EvalHarness, EvalReport, ToolSelectionAccuracy
from loomflow.eval.dataset import Case
from loomflow.memory import InMemoryMemory
from loomflow.model.scripted import ScriptedModel, ScriptedTurn
from loomflow.studio import _state
from loomflow.studio._store import StudioStore

pytestmark = pytest.mark.anyio

CASES = [Case(id="eve", input="eve?", expected="INV-5208"), Case(id="bob", input="bob?", expected="INV-1")]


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


async def answer(question: str) -> str:
    return "It is INV-5208." if "eve" in question else "No idea."


def answer_sync(question: str) -> str:
    return "It is INV-5208." if "eve" in question else "No idea."


class Assistant:
    """An agent from somewhere else: an object you call."""

    async def __call__(self, question: str) -> str:
        return await answer(question)


async def scores(target: Any, **kwargs: Any) -> dict[str, float | None]:
    report = await EvalHarness(target, [Contains()]).run(CASES, **kwargs)
    return {r.case_id: r.scores.get("contains") for r in report.results}


@pytest.mark.parametrize(
    "target",
    [
        answer,
        answer_sync,
        lambda q: answer(q),
        functools.partial(answer),
        Assistant(),
        Workflow.chain([answer], name="desk"),
        Workflow.chain([Workflow.chain([answer], name="inner")], name="outer"),
    ],
    ids=["async", "sync", "lambda", "partial", "object", "workflow", "nested workflow"],
)
async def test_runs_what_is_not_an_agent(target: Any) -> None:
    assert await scores(target) == {"eve": 1.0, "bob": 0.0}


async def test_an_agent_is_passed_through() -> None:
    agent = Agent("x", model=ScriptedModel([ScriptedTurn(text="INV-5208")]))
    assert EvalHarness(agent, [Contains()])._agent is agent


@dataclass
class Row:
    invoice: str


class Invoice(BaseModel):
    invoice: str


@pytest.mark.parametrize(
    ("value", "text"),
    [
        ({"invoice": "é1"}, '{"invoice": "é1"}'),
        (Row("a"), '{"invoice": "a"}'),
        (Invoice(invoice="a"), '{"invoice":"a"}'),
        (["a", 2], '["a", 2]'),
        (12, "12"),
        ("", ""),
    ],
)
async def test_the_answer_as_text(value: Any, text: str) -> None:
    async def fn(question: str) -> Any:
        return value

    report = await EvalHarness(fn, [Contains()]).run([CASES[0]])
    assert (report.results[0].output, report.results[0].error) == (text, None)


@pytest.mark.parametrize(("value", "what"), [(None, "None"), (object(), "a object")])
async def test_an_answer_that_is_no_answer_fails_the_case(value: Any, what: str) -> None:
    async def lookup(question: str) -> Any:
        return value

    report = await EvalHarness(lookup, [Contains()]).run([CASES[0]])
    assert not report.passed
    assert f"lookup returned {what}; it must return the answer" in (report.results[0].error or "")


async def test_a_function_that_raises_fails_only_its_case() -> None:
    async def fn(question: str) -> str:
        if "bob" in question:
            raise RuntimeError("no such customer")
        return "INV-5208"

    report = await EvalHarness(fn, [Contains()]).run(CASES)
    eve, bob = report.results
    assert eve.scores == {"contains": 1.0}
    assert "no such customer" in (bob.error or "")


class OtherLibraryAgent:
    async def run(self, prompt: str) -> str:
        return prompt


def no_question() -> str:
    return ""


def two_things(question: str, customer: str) -> str:
    return ""


@pytest.mark.parametrize(
    ("target", "message"),
    [
        (Assistant, "Assistant is a class"),
        (OtherLibraryAgent(), "OtherLibraryAgent has a run\\(\\) that isn't a LoomFlow Agent's"),
        (no_question, "no_question\\(\\) must take the question"),
        (two_things, "two_things\\(\\) must take the question"),
        ("app:agent", "can't run a str"),
        (None, "can't run a NoneType"),
    ],
)
def test_says_what_it_cannot_run_before_any_case(target: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        EvalHarness(target, [Contains()])


async def test_a_slow_sync_function_does_not_hold_up_the_others_and_times_out() -> None:
    def slow(question: str) -> str:
        time.sleep(1.5 if "bob" in question else 0)
        return "INV-5208"

    started = time.monotonic()
    report = await EvalHarness(slow, [Contains()]).run(CASES, case_timeout=0.3)
    assert time.monotonic() - started < 1.2
    eve, bob = report.results
    assert eve.scores == {"contains": 1.0}
    assert "TimeoutError" in (bob.error or "")


def _tool_agent(memory: Any = None) -> Agent:
    @tool
    def lookup(customer: str) -> str:
        """Look up an invoice."""
        return "INV-5208"

    turns = [
        ScriptedTurn(tool_calls=[ToolCall(id="1", tool="lookup", args={"customer": "eve"})]),
        ScriptedTurn(text="It is INV-5208."),
    ]
    return Agent("x", model=ScriptedModel(turns), tools=[lookup], name="desk", memory=memory)


async def test_tool_metrics_see_the_agents_inside_a_workflow() -> None:
    case = Case(id="eve", input="eve?", expected="INV-5208", expected_tools=["lookup"])
    workflow = Workflow.chain([_tool_agent()], name="flow")
    report = await EvalHarness(workflow, [Contains(), ToolSelectionAccuracy()]).run([case])
    assert report.results[0].scores == {"contains": 1.0, "tool_selection_accuracy": 1.0}


async def test_a_function_may_return_the_result_of_an_agent_it_ran() -> None:
    agent = _tool_agent()

    async def fn(question: str) -> Any:
        return await agent.run(question)

    report = await EvalHarness(fn, [Contains()]).run([CASES[0]])
    assert report.results[0].output == "It is INV-5208."
    assert report.results[0]._run_id


async def test_what_a_case_wrote_to_a_workflows_agent_is_erased() -> None:
    forgotten: list[str | None] = []

    class Memory(InMemoryMemory):
        async def forget(self, **kwargs: Any) -> Any:
            forgotten.append(kwargs.get("user_id"))
            return await super().forget(**kwargs)

    workflow = Workflow.chain([_tool_agent(Memory())], name="flow")
    report = await EvalHarness(workflow, [Contains()]).run([CASES[0]])
    assert forgotten == [report.results[0].user_id]


async def test_a_workflow_that_pauses_does_not_pass() -> None:
    from loomflow.workflow import InMemoryCheckpointer, pause

    async def ask(question: str) -> str:
        return str(await pause("ok?"))

    workflow = Workflow.chain([ask], name="w")

    async def with_checkpoint(question: str) -> Any:
        return await workflow.run(question, session_id="s", checkpointer=InMemoryCheckpointer())

    report: EvalReport = await EvalHarness(workflow, [Contains()]).run([CASES[0]])
    assert "checkpointer" in (report.results[0].error or "")
    report = await EvalHarness(with_checkpoint, [Contains()]).run([CASES[0]])
    assert (report.results[0].interrupted, report.results[0].error) == (True, "interrupted: paused")
    assert not report.passed


@pytest.mark.parametrize("repeats", [1, 3])
async def test_studio_keeps_a_run_with_its_scores_for_each_case(tmp_path: Path, repeats: int) -> None:
    db = tmp_path / "s.db"
    studio.enable(db)
    await EvalHarness(answer, [Contains()]).run(CASES, repeats=repeats)
    studio.flush()
    with StudioStore(db)._connect() as conn:
        exp = conn.execute("SELECT * FROM experiments").fetchone()
        rows = conn.execute("SELECT * FROM experiment_cases ORDER BY position").fetchall()
        kept = conn.execute(
            "SELECT t.case_key AS k, t.input AS i, t.output AS o, s.key AS m, s.score AS v, COUNT(*) AS n"
            " FROM traces t JOIN scores s ON s.trace_id = t.trace_id GROUP BY 1, 2, 3, 4, 5 ORDER BY v DESC"
        ).fetchall()
        orphans = conn.execute("SELECT COUNT(*) AS n FROM scores WHERE trace_id IS NULL").fetchone()["n"]
    assert exp["name"] == "answer"
    assert all(r["trace_id"] for r in rows)
    if repeats > 1:
        traces = [t["trace_id"] for r in rows for t in json.loads(r["trials"])]
        assert len(set(traces)) == len(CASES) * repeats
    assert [(r["m"], r["v"], r["n"]) for r in kept] == [("contains", 1.0, repeats), ("contains", 0.0, repeats)]
    assert "INV-5208" in kept[0]["o"]
    assert orphans == 0


async def test_studio_does_not_call_an_unknown_cost_zero(tmp_path: Path) -> None:
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    from loomflow.studio.web import create_app

    db = tmp_path / "s.db"
    studio.enable(db)
    await EvalHarness(answer, [Contains()]).run([CASES[0]])
    await EvalHarness(_tool_agent(), [Contains()]).run([CASES[0]])
    studio.flush()
    with StudioStore(db)._connect() as conn:
        ids = {r["kind"]: r["trace_id"] for r in conn.execute("SELECT kind, trace_id FROM traces")}
    with TestClient(create_app(db), base_url="http://127.0.0.1") as client:
        function = client.get(f"/traces/{ids['workflow']}").text
        agent = client.get(f"/traces/{ids['agent']}").text
    assert "$0" not in function
    assert "contains" in function
    assert "$0" in agent


# -- loom eval ---------------------------------------------------------------


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    module = types.ModuleType("someones_app")
    monkeypatch.setitem(sys.modules, "someones_app", module)
    dataset = tmp_path / "q.jsonl"
    dataset.write_text("".join(json.dumps(c.model_dump(mode="json", exclude_none=True)) + "\n" for c in CASES))

    def run(target: Any, *args: str) -> int:
        module.target = target  # type: ignore[attr-defined]
        return main(["eval", str(dataset), "--agent", "someones_app:target", "--metric", "contains", *args])

    yield run


def test_cli_tests_a_function(cli: Any, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli(answer, "--repeats", "2") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["cases"] == {"eve": [1.0, 1.0], "bob": [0.0, 0.0]}
    assert "errors" not in out


def test_cli_says_why_runs_failed(cli: Any, capsys: pytest.CaptureFixture[str]) -> None:
    async def fn(question: str) -> str:
        raise ConnectionError("model is down")

    assert cli(fn, "--repeats", "2") == 1
    out = json.loads(capsys.readouterr().out)
    assert out["errors"] == {k: "2 of 2 runs: ConnectionError: model is down" for k in ("eve", "bob")}


def test_cli_says_what_it_cannot_run(cli: Any, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli(no_question) == 1
    assert "--agent someones_app:target: no_question() must take the question" in capsys.readouterr().err


def test_cli_concurrency(cli: Any) -> None:
    now, most = 0, 0

    async def fn(question: str) -> str:
        nonlocal now, most
        now, most = now + 1, max(most, now + 1)
        await anyio.sleep(0.01)
        now -= 1
        return "x"

    cli(fn, "--repeats", "3", "--concurrency", "1")
    assert most == 1
    cli(fn, "--repeats", "3")
    assert most == 4
