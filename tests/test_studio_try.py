"""Running agents from Studio: evals under the guard, "Run again",
"Change and run again" and the "Try it" chat."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import loomflow.studio as studio
from loomflow import Agent, tool
from loomflow.architecture import Supervisor
from loomflow.core.types import ToolCall, Usage
from loomflow.eval import Contains, EvalHarness
from loomflow.eval.dataset import Case, Dataset
from loomflow.memory import InMemoryMemory
from loomflow.model.scripted import ScriptedModel, ScriptedTurn
from loomflow.studio.web import create_app

from .test_studio import _clean_studio, _dataset, _finished, _get, _token, _traces

__all__ = ["_clean_studio"]
pytestmark = pytest.mark.anyio

ran: list[str] = []


@pytest.fixture(autouse=True)
def _fresh() -> None:
    ran.clear()


@tool
def look(path: str) -> str:
    """List a folder."""
    ran.append(f"look {path}")
    return "a, b"


@tool(destructive=True)
def wipe(path: str) -> str:
    """Delete a folder."""
    ran.append(f"wipe {path}")
    return f"deleted {path}"


def call(name: str, **args: Any) -> ToolCall:
    return ToolCall(tool=name, args=args)


def model(*turns: str | ToolCall | list[ToolCall], cost: float = 0.0) -> ScriptedModel:
    """A scripted model: a reply is text, a tool call or several."""
    usage = Usage(input_tokens=5, output_tokens=2, cost_usd=cost)
    return ScriptedModel([
        ScriptedTurn(text=t, usage=usage) if isinstance(t, str)
        else ScriptedTurn(tool_calls=t if isinstance(t, list) else [t], usage=usage)
        for t in turns
    ])


def team(boss: ScriptedModel, worker: Agent, **kwargs: Any) -> Agent:
    return Agent("You lead.", name="boss", model=boss, architecture=Supervisor(workers={"w": worker}),
                 auto_extract=False, **kwargs)


# ---------------------------------------------------------------------------
# Evals
# ---------------------------------------------------------------------------


async def test_an_evals_limit_stops_a_worker_midway(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    dataset_id = await _dataset(db)
    worker = Agent("w", name="w", tools=[look], auto_extract=False, max_turns=50,
                   model=model(*[call("look", path=str(i)) for i in range(20)], "done", cost=1.0))
    app = create_app(db, agents=[team(model(call("delegate", worker="w", instructions="go"), "refunded", cost=1.0), worker)])
    _, _, body = await _get(app, "/evals/new")
    _, headers, _ = await _get(app, "/evals", "POST", form={
        "token": _token(body), "agent": "boss", "dataset": dataset_id, "metrics": "contains",
        "max_cost_usd": "3", "concurrency": "1"})
    exp = await _finished(db, headers["location"].rsplit("/", 1)[1])
    assert len(ran) == 2, "the worker's 20 calls would have cost $20"
    assert exp["cases"][0]["error"].startswith("Stopped: the eval reached its spending limit")
    assert exp["summary"]["stopped"] == "Spending cap of $3 reached" and exp["summary"]["cost_usd"] == 3.0


async def test_evals_keep_the_redaction_the_agents_module_chose(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    dataset_id = await _dataset(db)
    studio.enable(tmp_path / "elsewhere.db", redact=lambda text: text.replace("4471", "[order]"))
    app = create_app(db, agents=[Agent("x", name="x", model=model("refunded", "duplicate"), auto_extract=False)])
    _, _, body = await _get(app, "/evals/new")
    _, headers, _ = await _get(app, "/evals", "POST", form={
        "token": _token(body), "agent": "x", "dataset": dataset_id, "metrics": "contains"})
    await _finished(db, headers["location"].rsplit("/", 1)[1])
    assert sorted(t["input"] for t in _traces(db)) == ["Refund order [order]", "Why twice?"]


async def test_an_eval_erases_what_workers_with_their_own_memory_kept() -> None:
    own = InMemoryMemory()
    worker = Agent("w", name="w", model=model("noted"), memory=own, auto_extract=False)
    boss = team(model(call("delegate", worker="w", instructions="remember 4471"), "ok"), worker)
    report = await EvalHarness(boss, [Contains()]).run(Dataset([Case(input="q", expected="ok")]))
    assert report.passed
    assert own._episodes == {}
