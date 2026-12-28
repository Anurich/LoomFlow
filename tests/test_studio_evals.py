"""Studio's eval pages: experiments, comparisons, datasets, and what is
checked before an eval starts."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import anyio
import pytest

import loomflow.studio as studio
from loomflow import Agent, Mode, StandardPermissions, tool
from loomflow.architecture import Supervisor
from loomflow.core.types import ModelChunk, Usage
from loomflow.eval import Contains, EvalHarness
from loomflow.eval.dataset import Case, Dataset
from loomflow.model.scripted import ScriptedModel
from loomflow.studio import _outcomes as outcomes
from loomflow.studio._store import StudioStore
from loomflow.studio.web import create_app

from .test_studio import _clean_studio, _finished, _get, _token

__all__ = ["_clean_studio"]  # a fixture: every test here starts and ends with Studio off
pytestmark = pytest.mark.anyio

XSS = "<img src=x onerror=alert(1)>"


class Replies(ScriptedModel):
    """Answers by question; an exception is raised. A list answers in
    turn, and ``block`` is a question to wait at."""

    def __init__(self, answers: dict[str, Any], *, block: str | None = None, cost: float = 0.001) -> None:
        super().__init__([])
        self.answers = {k: list(v) if isinstance(v, list) else v for k, v in answers.items()}
        self.block = block
        self.cost = cost

    async def complete(self, messages: Any, **kwargs: Any) -> Any:
        question = str(messages[-1].content)
        if question == self.block:
            await anyio.sleep(60)
        answer = self.answers.get(question, "no idea")
        if isinstance(answer, list):
            answer = answer.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer, [], Usage(input_tokens=5, output_tokens=2, cost_usd=self.cost), "stop"

    async def stream(self, messages: Any, **kwargs: Any) -> Any:
        text, _, usage, reason = await self.complete(messages)
        yield ModelChunk(kind="text", text=text)
        yield ModelChunk(kind="finish", finish_reason=reason, usage=usage)


def _agent(answers: dict[str, Any] | None = None, *, block: str | None = None, **kwargs: Any) -> Agent:
    kwargs.setdefault("name", "support")
    return Agent("You help.", model=Replies(answers or {}, block=block), auto_extract=False, **kwargs)


def _cases(**expected: str) -> Dataset:
    return Dataset([Case(id=q, input=q, expected=a) for q, a in expected.items()], name="questions")


async def _eval(db: Path, answers: dict[str, Any], cases: Dataset, name: str, **kwargs: Any) -> str:
    """Record an experiment; its id."""
    before = set(_ids(db))
    await EvalHarness(_agent(answers), [Contains()], concurrency=1).run(cases, experiment=name, **kwargs)
    [new] = set(_ids(db)) - before
    return new


def _ids(db: Path) -> list[str]:
    assert studio.flush()
    return [e["id"] for e in StudioStore(db, readonly=True).list_experiments(None)] if db.exists() else []


def _text(body: str) -> str:
    """What the page's main part says."""
    main = body[body.index("<main"):]
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", main))


def _rows(body: str) -> list[str]:
    """The questions of the listed cases, in order."""
    return re.findall(r'<span class="ev-input">([^<]*)</span>', body)


# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------


async def test_the_list_works_while_an_eval_runs_and_after_it_was_cancelled(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db, project="p")
    app = create_app(db)
    cases = _cases(q1="yes", q2="yes", q3="yes")
    harness = EvalHarness(_agent({"q1": "yes"}, block="q2"), [Contains()], concurrency=1)

    async with anyio.create_task_group() as tg:
        tg.start_soon(harness.run, cases)
        for _ in range(500):
            studio.flush()
            status, _, body = await _get(app, "/experiments")
            if "1 of 3 cases" in _text(body):
                break
            await anyio.sleep(0.01)
        assert status == 200 and "running" in _text(body) and "1 of 1 passed" in _text(body)
        [exp_id] = _ids(db)
        _, _, body = await _get(app, f"/experiments/{exp_id}")
        assert "Running: 1 of 3 cases done." in body and "So far: 1 of 1 case passed" in _text(body)
        tg.cancel_scope.cancel()
    studio.flush()
    status, _, body = await _get(app, "/experiments")
    assert status == 200 and "stopped" in body and "after 1 of 3 cases" in _text(body)
    _, _, body = await _get(app, f"/experiments/{exp_id}")
    assert "Stopped: Cancelled. 2 of 3 cases didn't run." in body.replace("&#x27;", "'")
    # And the list goes on working when a later one finishes.
    await _eval(db, {"q1": "yes"}, cases, "later")
    status, _, body = await _get(app, "/experiments")
    assert status == 200 and "1 of 3 passed" in _text(body)


async def test_an_eval_whose_every_case_errored_failed(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db, project="p")
    boom = RuntimeError("401 bad key " + XSS)
    exp_id = await _eval(db, {"q1": boom, "q2": boom}, _cases(q1="a", q2="b"), "wrong key")
    app = create_app(db)
    status, _, body = await _get(app, "/experiments")
    assert status == 200 and "failed" in _text(body) and "Every case ended in an error" in body
    status, _, body = await _get(app, f"/experiments/{exp_id}")
    assert status == 200 and "The eval failed." in body and "0 of 2 cases passed, 2 errored." in _text(body)
    # The error is on the page without opening anything, and escaped.
    assert body.count("RuntimeError: 401 bad key") >= 2 and XSS not in body


def _exp(**changes: Any) -> dict[str, Any]:
    return {"started_at": 1000.0, "ended_at": None, "metadata": {"cases": 10}, "runs_done": 4, "summary": {}, **changes}


@pytest.mark.parametrize(
    ("exp", "alive", "key"),
    [
        (_exp(activity={"last_at": 1990.0, "running": 0}), None, "running"),
        (_exp(activity={"last_at": 1500.0, "running": 0}), None, "stopped"),  # quiet too long
        (_exp(activity={"last_at": 1500.0, "running": 1, "running_since": 1500.0, "heartbeat_at": 1995.0}), None, "running"),
        (_exp(activity={"last_at": 1999.0, "running": 1, "running_since": 1500.0, "heartbeat_at": 1900.0}), None, "stopped"),
        # Recorded by a version without heartbeats.
        (_exp(activity={"last_at": 1500.0, "running": 1, "running_since": 1500.0, "heartbeat_at": None}), None, "running"),
        (_exp(activity=None), True, "running"),
        (_exp(activity={"last_at": 1999.0}), False, "stopped"),
        (_exp(ended_at=1100.0), None, "finished"),
        (_exp(ended_at=1100.0, summary={"stopped": "Cancelled"}), None, "stopped"),
        (_exp(ended_at=1100.0, summary={"stopped": "Failed: ValueError: x"}), None, "failed"),
    ],
)
def test_experiment_states(exp: dict[str, Any], alive: bool | None, key: str) -> None:
    state = outcomes.experiment_state(exp, alive=alive, now=2000.0)
    assert (state.key, state.done, state.total) == (key, 4, 10)


# ---------------------------------------------------------------------------
# One experiment
# ---------------------------------------------------------------------------


async def test_an_experiment_opens_with_what_went_wrong(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db, project="p")
    long_answer = "word " * 400 + "THE END"
    exp_id = await _eval(db, {"good": "yes", "bad": long_answer, "broken": RuntimeError("overloaded")},
                         _cases(good="yes", bad="yes", broken="yes"), "first")
    app = create_app(db)
    _, _, body = await _get(app, f"/experiments/{exp_id}")
    assert "1 of 3 cases passed, 1 failed, 1 errored." in _text(body)
    assert _rows(body) == ["broken", "bad", "good"]  # worst first
    assert "THE END" in body  # the whole answer, not its start
    for show, rows in (("problems", ["broken", "bad"]), ("errored", ["broken"]), ("nonsense", ["broken", "bad", "good"])):
        _, _, body = await _get(app, f"/experiments/{exp_id}?show={show}")
        assert _rows(body) == rows, show


async def test_every_run_of_a_case_is_on_its_page(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db, project="p")
    exp_id = await _eval(db, {"steady": "yes", "shaky": ["yes", "nope", "yes", "never", "yes"]},
                         _cases(steady="yes", shaky="yes"), "five", repeats=5)
    app = create_app(db)
    _, _, body = await _get(app, f"/experiments/{exp_id}")
    text = _text(body)
    assert "1 of 2 cases passed every time, 1 passed some of the time." in text
    assert "passed 3 of 5" in text and "passed 5 of 5" in text and "(0 to 1)" in text  # and the spread
    assert "nope" in body and "never" in body
    exp = StudioStore(db, readonly=True).get_experiment(exp_id)
    assert exp is not None
    for case in exp["cases"]:
        assert len(case["trials"]) == 5
        for trial in case["trials"]:
            assert f'href="/traces/{trial["trace_id"]}"' in body
    _, _, body = await _get(app, f"/experiments/{exp_id}?show=sometimes")
    assert _rows(body) == ["shaky"]


async def test_deleting_an_experiment_deletes_its_runs(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db, project="p")
    await _agent({"alone": "zebra"}).run("alone")
    gone = await _eval(db, {"q1": "walrus", "q2": "walrus"}, _cases(q1="a", q2="b"), "gone", repeats=2)
    kept = await _eval(db, {"q1": "yes"}, _cases(q1="yes"), "kept")
    app = create_app(db)
    status, _, body = await _get(app, f"/experiments/{gone}/delete")
    assert status == 200 and "the 4 recorded runs" in _text(body)
    token = _token(body)
    assert (await _get(app, f"/experiments/{gone}/delete", "POST", form={"token": "wrong"}))[0] == 403
    assert (await _get(create_app(db, read_only=True), f"/experiments/{gone}/delete"))[0] == 404
    status, headers, _ = await _get(app, f"/experiments/{gone}/delete", "POST", form={"token": token})
    assert status == 303 and headers["location"] == "/experiments?deleted=1"
    store = StudioStore(db, readonly=True)
    assert [e["id"] for e in store.list_experiments(None)] == [kept]
    assert store.list_traces(search="walrus", include_experiments=True)["traces"] == []
    with sqlite3.connect(db) as conn:
        traces = {r[0] for r in conn.execute("SELECT trace_id FROM traces")}
        assert len(traces) == 2  # the one outside evals, and the other eval's
        for table in ("spans", "scores"):
            assert {r[0] for r in conn.execute(f"SELECT DISTINCT trace_id FROM {table}")} <= traces
        assert conn.execute("SELECT count(*) FROM experiment_cases").fetchone()[0] == 1
    assert (await _get(app, f"/experiments/{gone}"))[0] == 404


# ---------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------


async def test_comparing_lists_the_worst_changes_first(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db, project="p")
    a = await _eval(db, {"same": "yes", "up": "no", "down": "It is yes, within 30 days", "breaks": "yes", "left": "yes"},
                    _cases(same="yes", up="yes", down="yes", breaks="yes", left="yes"), "old")
    b = await _eval(db, {"same": "yes", "up": "yes", "down": "It is no, within 14 days", "breaks": RuntimeError(XSS), "new": "yes"},
                    _cases(same="yes", up="yes", down="yes", breaks="yes", new="yes"), "new prompt")
    app = create_app(db)
    base = f"/experiments/compare?a={a}&b={b}"
    status, _, body = await _get(app, base)
    text = _text(body)
    assert status == 200 and _rows(body) == ["breaks", "down", "up", "left", "new", "same"]
    assert "new prompt did better on 1 case and worse on 2. 1 scored the same." in text
    # What isn't on both sides is said, not dropped.
    assert "1 case ran only in old and 1 case ran only in new prompt." in text
    assert XSS not in body
    # The words that differ are marked, in both answers.
    down = body[body.index(">down</span>"):body.index(">up</span>")]
    marked = re.findall(r"<mark>([^<]*)</mark>", down)
    assert [w.strip() for w in marked] == ["yes,", "30", "no,", "14"]
    exps = [StudioStore(db, readonly=True).get_experiment(x) for x in (a, b)]
    for exp in exps:
        assert exp is not None
        trace = next(c["trace_id"] for c in exp["cases"] if c["input"] == "down")
        assert f'href="/traces/{trace}"' in down
    assert "contains" in down and "cost per run" in down.replace("cost</td>", "cost per run") and "$0.0010" in down
    for show, rows in (("changed", ["breaks", "down", "up"]), ("regressed", ["breaks", "down"]), ("improved", ["up"]),
                       ("single", ["left", "new"])):
        assert _rows((await _get(app, f"{base}&show={show}"))[2]) == rows, show


async def test_comparing_says_when_a_case_was_edited(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db, project="p")
    a = await _eval(db, {"q": "yes"}, Dataset([Case(id="c", input="q", expected="yes")], name="d"), "old")
    b = await _eval(db, {"q": "yes"}, Dataset([Case(id="c", input="q", expected="no")], name="d"), "new")
    _, _, body = await _get(create_app(db), f"/experiments/compare?a={a}&b={b}")
    assert "Expected answer in old" in body and "Expected answer in new" in body


def _case(scores: dict[str, float] | None = None, error: str | None = None, key: str = "k", **rest: Any) -> dict[str, Any]:
    return {"case_key": key, "position": 0, "scores": scores or {}, "error": error, **rest}


def test_what_counts_as_a_change() -> None:
    change = outcomes.change_of
    assert change(_case({"x": 1}), _case({"x": 1})) == ("same", 0.0)
    assert change(_case({"x": 0.2}), _case({"x": 0.9}))[0] == "better"
    assert change(_case({"x": 1, "y": 0}), _case({"x": 0, "y": 1}))[0] == "mixed"
    assert change(_case({"x": 0}), _case(error="boom"))[0] == "worse"  # no answer is worse than a wrong one
    assert change(_case(error="a"), _case(error="b"))[0] == "same"
    assert change(_case({"x": 1}), _case({"y": 0}))[0] == "same"  # no score in common


def test_case_outcomes() -> None:
    def runs(*trials: dict[str, Any]) -> tuple[str, int, int]:
        found = outcomes.case_outcome(_case(trials=list(trials)))
        return found.kind, found.passed, found.runs

    good, bad, broken = _case({"x": 1}), _case({"x": 0.4, "y": 1}), _case(error="boom")
    assert runs(good, good) == ("passed", 2, 2)
    assert runs(good, broken) == ("sometimes", 1, 2)
    assert runs(bad, broken) == ("errored", 0, 2)
    assert outcomes.case_outcome(bad).kind == "failed" and outcomes.case_outcome(_case()).kind == "unscored"


def test_marking_words() -> None:
    assert outcomes.word_diff("a b", "a b").note == "same"
    assert outcomes.word_diff("one two three four five", "six seven eight nine ten").note == "all"
    assert outcomes.word_diff("w " * 2000, "v " * 2000).note == "long"
    diff = outcomes.word_diff("keep\nthe  old one", "keep\nthe  new one")
    assert "".join(t for t, _ in diff.a) == "keep\nthe  old one"  # nothing lost, spaces included
    assert [t.strip() for t, differs in diff.b if differs] == ["new"]


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


async def _made(app: Any, name: str, jsonl: str = "", project: str = "p") -> tuple[str, str]:
    """Make a dataset on the page: ``(its path, a form token)``."""
    _, _, body = await _get(app, "/datasets/new")
    token = _token(body)
    status, headers, body = await _get(app, "/datasets", "POST",
                                       form={"token": token, "name": name, "project": project, "jsonl": jsonl})
    assert status == 303, body
    return headers["location"].partition("?")[0], token


async def test_keeping_a_dataset_by_hand(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db, project="p")
    exp_id = await _eval(db, {}, Dataset([Case(input="q")], name="tea"), "before")
    app = create_app(db)
    base, token = await _made(app, "tea")

    async def post(path: str, **form: str) -> tuple[int, str]:
        status, headers, body = await _get(app, base + path, "POST", form={"token": token, **form})
        if status == 303:
            status, _, body = await _get(app, headers["location"])
        return status, body

    def cases() -> list[tuple[str, str | None]]:
        return [(c.input, c.expected) for c in studio.dataset("tea", project="p", path=db)]

    status, body = await post("/cases", input="Which tea? " + XSS, expected="green")
    assert status == 200 and "Added the case." in body and XSS not in body
    case_id = studio.dataset("tea", project="p", path=db)[0].id
    status, body = await post("/cases", case=case_id, input="Which tea?", expected="")
    assert "Saved." in body and cases() == [("Which tea?", None)]
    assert studio.dataset("tea", project="p", path=db)[0].id == case_id  # so later evals still compare with earlier ones
    assert (await post("/cases", case="gone", input="x"))[0] == 404 and (await post("/cases", input=" "))[0] == 400
    # Renaming takes the experiments along, and never merges two datasets.
    await _made(app, "coffee")
    status, body = await post("/rename", name="coffee")
    assert status == 400 and "already a dataset named coffee" in body
    status, body = await post("/rename", name="teas")
    assert status == 200 and StudioStore(db, readonly=True).get_experiment(exp_id)["dataset"] == "teas"  # type: ignore[index]
    # Deleting asks first, and keeps the experiments.
    _, _, body = await _get(app, base + "/delete")
    assert "Delete teas?" in body and "its 1 case" in _text(body)
    status, headers, _ = await _get(app, base + "/delete", "POST", form={"token": token})
    assert status == 303 and (await _get(app, base))[0] == 404 and _ids(db) == [exp_id]


async def test_pasting_a_dataset(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    StudioStore(db).writer().close()
    app = create_app(db)
    lines = '{"id": "1", "input": "a", "expected": "b"}\r\n\r\n{"id": "2", "input": "c"}'
    base, token = await _made(app, "one", lines)
    other, _ = await _made(app, "two", lines)  # the same ids in another dataset
    for path, name in ((base, "one"), (other, "two")):
        for text, said in ((lines, "Updated 2 cases."), ('{"input": "new"}', "Added 1 case.")):
            _, headers, _ = await _get(app, path + "/import", "POST", form={"token": token, "jsonl": text})
            assert said in (await _get(app, headers["location"]))[2]
        assert [c.input for c in studio.dataset(name, project="p", path=db)] == ["a", "c", "new"]
    for text, said in (
        ('{"input": "ok"}\n{"inptu": "typo"}', 'Line 2 has no "input" text'),
        ("not json", "Line 1 isn't valid JSON"),
        ("\n\n", "There are no cases"),
        ('{"input": "ok", "expected": 5}', 'Line 1: "expected" is wrong'),
    ):
        status, _, body = await _get(app, base + "/import", "POST", form={"token": token, "jsonl": text})
        assert status == 400 and "Nothing was added." in body, text
        assert said in body.replace("&quot;", '"').replace("&#x27;", "'"), text
        assert len(studio.dataset("one", project="p", path=db)) == 3
    # What was pasted is still there to correct.
    _, _, body = await _get(app, base + "/import", "POST", form={"token": token, "jsonl": "{oops " + XSS})
    assert "{oops &lt;img" in body and XSS not in body


async def test_adding_the_same_run_twice_updates_its_case(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db, project="p")
    await _agent({"q": "wrong"}).run("q")
    studio.flush()
    with sqlite3.connect(db) as conn:
        [(trace_id,)] = conn.execute("SELECT trace_id FROM traces").fetchall()
    app = create_app(db)
    token = _token((await _get(app, f"/traces/{trace_id}"))[2])
    for expected, said in (("first", "Added to"), ("second", "This run was already there")):
        _, headers, _ = await _get(app, f"/traces/{trace_id}/datasets", "POST",
                                   form={"token": token, "dataset": "d", "input": "q", "expected": expected})
        assert said in (await _get(app, headers["location"]))[2]
    assert [c.expected for c in studio.dataset("d", project="p", path=db)] == ["second"]


# ---------------------------------------------------------------------------
# Before an eval starts
# ---------------------------------------------------------------------------


@tool
def look_up(order: str) -> str:
    """Look up an order."""
    return order


@tool(destructive=True)
def refund(order: str) -> str:
    """Refund an order."""
    return order


def _team(**kwargs: Any) -> Agent:
    worker = _agent(name="refunder", tools=[refund], **kwargs)
    return _agent(name="lead", architecture=Supervisor(workers={"refunder": worker}))


@pytest.mark.parametrize(
    ("make", "asks"),
    [
        (lambda: _agent(tools=[look_up]), False),
        (lambda: _agent(tools=[look_up, refund]), True),
        (_team, True),  # only the agent under it has the tool
        (lambda: _team(permissions=StandardPermissions(mode=Mode.DEFAULT)), None),
    ],
)
async def test_destructive_tools_need_a_tick(tmp_path: Path, make: Any, asks: bool | None) -> None:
    db = tmp_path / "s.db"
    StudioStore(db).writer().close()
    agent = make()
    app = create_app(db, agents=[agent])
    base, _ = await _made(app, "d", '{"input": "q", "expected": "a"}')
    _, _, body = await _get(app, "/evals/new")
    if asks is not False:
        assert "refund" in body and "marked destructive" in body
    if asks is None:
        # What happens to a refused tool is said; it can't do harm.
        from loomflow.studio._evals import abilities

        found = await abilities(agent)
        asks = found.needs_ok
        assert [t.name for t in found.tools] == ["refund"]
        assert asks == (found.tools[0].check != "refused")
    form = {"token": _token(body), "agent": agent.name, "dataset": base.rsplit("/", 1)[1], "metrics": "contains",
            "repeats": "3"}
    status, headers, body = await _get(app, "/evals", "POST", form=form)
    if asks:
        assert status == 200 and "Check before you start" in body and "refund may be called for real" in _text(body)
        assert "in each of the 3 runs" in _text(body) and _ids(db) == []
        # Sent on without the tick: still nothing runs.
        status, _, body = await _get(app, "/evals", "POST", form={**form, "checked": "1"})
        assert status == 400 and _ids(db) == []
        # The page passes on everything that was picked.
        sent = dict(re.findall(r'<input type="hidden" name="(\w+)" value="([^"]*)"', body))
        assert sent["repeats"] == "3" and sent["metrics"] == "contains"
        status, headers, _ = await _get(app, "/evals", "POST", form={**sent, "tools_ok": "1"})
    assert status == 303
    exp = await _finished(db, headers["location"].rsplit("/", 1)[1])
    assert exp["metadata"]["repeats"] == 3 and len(exp["cases"][0]["trials"]) == 3


async def test_tools_that_cant_be_listed_need_a_tick_too(tmp_path: Path) -> None:
    from loomflow.studio._evals import abilities

    class Down:
        async def list_tools(self, *, query: str | None = None) -> list[Any]:
            raise ConnectionError("server is down")

    agent = _agent()
    agent._tool_host = Down()  # type: ignore[assignment]
    found = await abilities(agent)
    assert found.needs_ok and "server is down" in str(found.agents[0].problem)


async def test_a_long_expected_answer_is_pointed_out(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    StudioStore(db).writer().close()
    app = create_app(db, agents=[_agent()])
    base, _ = await _made(app, "d", json.dumps({"input": "q", "expected": "You can return it within 30 days. " * 5}))
    dataset = base.rsplit("/", 1)[1]
    assert "Shorten it to the few words" in (await _get(app, base))[2]
    _, _, body = await _get(app, f"/evals/new?dataset={dataset}")
    form = {"token": _token(body), "agent": "support", "dataset": dataset, "metrics": "contains"}
    status, _, body = await _get(app, "/evals", "POST", form=form)
    assert status == 200 and "use the LLM judge" in body and 'name="tools_ok"' not in body
    status, headers, _ = await _get(app, "/evals", "POST", form={**form, "checked": "1"})
    assert status == 303  # it's a warning: starting anyway is fine
    await _finished(db, headers["location"].rsplit("/", 1)[1])


@pytest.mark.parametrize("repeats", ["0", "51", "-1", "many", "1.5"])
async def test_runs_per_case_are_checked(tmp_path: Path, repeats: str) -> None:
    db = tmp_path / "s.db"
    StudioStore(db).writer().close()
    app = create_app(db, agents=[_agent()])
    base, token = await _made(app, "d", '{"input": "q", "expected": "a"}')
    form = {"token": token, "agent": "support", "dataset": base.rsplit("/", 1)[1], "metrics": "contains"}
    status, _, body = await _get(app, "/evals", "POST", form={**form, "repeats": repeats})
    assert status == 400 and "whole number from 1 to 50" in body


async def test_the_form_says_how_many_runs_and_what_they_cost(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db, project="p")
    await _agent({"q": "a"}).run("q")
    studio.flush()
    app = create_app(db, agents=[_agent()])
    await _made(app, "d", '{"input": "q", "expected": "a"}\n{"input": "r", "expected": "a"}')
    _, _, body = await _get(app, "/evals/new?repeats=5")
    assert "2 cases × 5 runs each = 10 runs" in _text(body)


# ---------------------------------------------------------------------------
# Empty, old and read-only files
# ---------------------------------------------------------------------------


async def test_empty_pages_teach_the_next_step(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    StudioStore(db).writer().close()
    app = create_app(db, agents=[_agent()])
    _, _, body = await _get(app, "/experiments")
    assert "No experiments yet" in body and 'href="/datasets/new"' in body and 'href="/evals/new"' in body
    _, _, body = await _get(app, "/evals/new")
    assert "First, some questions to ask" in body and 'href="/datasets/new"' in body
    _, _, body = await _get(app, "/datasets")
    assert "No datasets yet" in body and 'href="/datasets/new"' in body
    shut = create_app(db, read_only=True)
    _, _, body = await _get(shut, "/datasets")
    assert "read-only" in body and 'href="/datasets/new"' not in body and "<form" not in body
    assert (await _get(shut, "/datasets/new"))[0] == 404


async def test_the_pages_open_a_file_an_older_loomflow_wrote(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db, project="p")
    a = await _eval(db, {"q1": "yes"}, _cases(q1="yes", q2="yes"), "a")
    b = await _eval(db, {"q2": "yes"}, _cases(q1="yes", q2="yes"), "b")
    studio.disable()
    with sqlite3.connect(db) as conn:
        conn.execute("ALTER TABLE experiment_cases DROP COLUMN trials")
        for (sql,) in conn.execute("SELECT sql FROM sqlite_master WHERE type = 'index' AND sql LIKE '%heartbeat_at%'").fetchall():
            conn.execute(f"DROP INDEX {sql.split()[2]}")
        if any(r[1] == "heartbeat_at" for r in conn.execute("PRAGMA table_info(traces)")):
            conn.execute("ALTER TABLE traces DROP COLUMN heartbeat_at")
        conn.execute("UPDATE experiments SET ended_at = NULL WHERE id = ?", (b,))
    app = create_app(db, read_only=True)
    for path in ("/experiments", f"/experiments/{a}", f"/experiments/{b}", f"/experiments/compare?a={a}&b={b}"):
        assert (await _get(app, path))[0] == 200, path
