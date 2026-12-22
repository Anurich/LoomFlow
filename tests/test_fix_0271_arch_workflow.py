"""0.27.1 workflow fixes: steps that return coroutines, route keys, START as
a target, in-place reducers, write order, joins at a loop head, ambient
settings of nested workflows, and what ``as_tool`` reports."""

from __future__ import annotations

import operator
from collections.abc import AsyncIterator
from typing import Any

import anyio
import anyio.lowlevel
import pytest

from loomflow import Agent, BudgetConfig, InMemoryMemory, StandardBudget, Workflow, tool
from loomflow.core.context import (
    _ambient_memory_var,
    _ambient_response_tone_var,
    get_run_context,
)
from loomflow.core.types import Message, ModelChunk, ToolCall, Usage
from loomflow.workflow import END, START

pytestmark = pytest.mark.anyio


class PaidModel:
    """Replays ``turns`` (text, or a tool call); each call costs $1."""

    name = "paid"

    def __init__(self, *turns: str | ToolCall) -> None:
        self.turns = list(turns)
        self.seen: list[list[Message]] = []

    async def complete(self, messages: list[Message], **_: Any) -> Any:
        self.seen.append(list(messages))
        turn = self.turns.pop(0)
        usage = Usage(input_tokens=10, output_tokens=10, cost_usd=1.0)
        if isinstance(turn, ToolCall):
            return "", [turn], usage, "tool_use"
        return turn, [], usage, "stop"

    async def stream(self, messages: list[Message], **_: Any) -> AsyncIterator[ModelChunk]:
        text, calls, usage, reason = await self.complete(messages)
        yield ModelChunk(kind="text", text=text)
        for call in calls:
            yield ModelChunk(kind="tool_call", tool_call=call)
        yield ModelChunk(kind="finish", usage=usage, finish_reason=reason)


async def _shout(value: Any) -> str:
    await anyio.lowlevel.checkpoint()
    return f"{value}!"


class _AsyncCallable:
    async def __call__(self, value: Any) -> str:
        return await _shout(value)


@pytest.mark.parametrize("step", [lambda v: _shout(v), _AsyncCallable()])
async def test_a_step_that_returns_a_coroutine_is_awaited(step: Any) -> None:
    wf = Workflow("w")
    wf.add_node("only", step)
    wf.set_start("only")
    assert (await wf.run("hi")).output == "hi!"


async def test_an_async_merge_is_awaited() -> None:
    async def merge(results: list[str]) -> str:
        return "+".join(results)

    wf = Workflow.parallel([_shout, _shout], merge=merge)
    assert (await wf.run("a")).output == "a!+a!"


@pytest.mark.parametrize("at_start", [True, False])
@pytest.mark.parametrize(
    ("fn", "routes"),
    [
        (lambda v: v > 1, {True: "yes", False: "no"}),
        (lambda v: v - 1, {1: "yes", 0: "no"}),
    ],
)
async def test_bool_and_int_route_keys_match(at_start: bool, fn: Any, routes: Any) -> None:
    wf = Workflow("w")
    wf.add_node("first", lambda v: v)
    wf.add_node("yes", lambda v: "yes")
    wf.add_node("no", lambda v: "no")
    if not at_start:
        wf.set_start("first")
    wf.add_router(START if at_start else "first", fn, routes)
    assert (await wf.run(2)).output == "yes"
    assert (await wf.run(1)).output == "no"


def test_start_is_refused_as_a_target() -> None:
    wf = Workflow("w")
    wf.add_node("a", lambda v: v)
    wf.set_start("a")
    with pytest.raises(ValueError, match="START"):
        wf.add_edge("a", START)
    with pytest.raises(ValueError, match="START"):
        wf.add_router("a", lambda v: "x", {"x": START})
    with pytest.raises(ValueError, match="START"):
        wf.add_router("a", lambda v: "x", {"x": END}, default=START)


def _extend(old: list[int], new: list[int]) -> list[int]:
    old += new
    return old


async def test_a_reducer_that_works_in_place_adds_each_write_once() -> None:
    def writer(n: int) -> Any:
        async def node(value: Any, state: Any) -> int:
            state["log"] = [n]
            assert state["log"].count(n) == 1
            return n

        return node

    wf = Workflow("w", reducers={"log": _extend})
    wf.add_node("start", lambda v: v)
    for n in (1, 2, 3):
        wf.add_node(f"n{n}", writer(n))
        wf.add_edge("start", f"n{n}")
    wf.set_start("start")
    given = [0]
    result = await wf.run("x", state={"log": given})
    assert result.state["log"] == [0, 1, 2, 3]
    assert given == [0]


@pytest.mark.parametrize("slow", ["c", "e1"])
async def test_state_writes_follow_the_graph_not_the_clock(slow: str) -> None:
    def node(name: str) -> Any:
        async def run(value: Any, state: Any) -> str:
            await anyio.sleep(0.05 if name == slow else 0)
            state["log"] = [name]
            return name

        return run

    wf = Workflow("w", reducers={"log": operator.add})
    for name in ("s", "c", "d", "e1", "e2", "e3"):
        wf.add_node(name, node(name))
    wf.set_start("s")
    for src, dst in (("s", "c"), ("c", "d"), ("s", "e1"), ("e1", "e2"), ("e2", "e3")):
        wf.add_edge(src, dst)
    result = await wf.run("x", state={"log": []})
    assert result.state["log"] == ["s", "c", "e1", "d", "e2", "e3"]


@pytest.mark.parametrize("slow", ["a", "b"])
async def test_a_loop_head_joins_every_branch_that_loops_back(slow: str) -> None:
    inputs: list[Any] = []

    async def boss(value: Any) -> str:
        inputs.append(value)
        return f"r{len(inputs)}"

    def worker(name: str) -> Any:
        async def run(value: str) -> str:
            await anyio.sleep(0.03 if name == slow else 0)
            return f"{name}:{value}"

        return run

    wf = Workflow("w")
    wf.add_node("boss", boss)
    wf.set_start("boss")
    for name in ("a", "b"):
        wf.add_node(name, worker(name))
        wf.add_edge("boss", name)
        wf.add_router(
            name, lambda v: "again" if v.endswith(("r1", "r2")) else "done",
            {"again": "boss", "done": END},
        )
    await wf.run("q")
    assert inputs == ["q", ["a:r1", "b:r1"], ["a:r2", "b:r2"]]


async def test_a_nested_workflow_keeps_the_outer_memory_and_tone() -> None:
    seen: list[Any] = []

    async def look(value: Any) -> Any:
        seen.append((_ambient_memory_var.get(), _ambient_response_tone_var.get()))
        return value

    memory = InMemoryMemory()
    inner = Workflow.chain([look], name="inner")
    await Workflow.chain([inner], name="outer", memory=memory, response_tone="concise").run("x")
    own = InMemoryMemory()
    inner = Workflow.chain([look], name="inner", memory=own)
    await Workflow.chain([inner], name="outer", memory=memory, response_tone="concise").run("x")
    assert seen[0][0] is memory and seen[1][0] is own
    assert [tone for _, tone in seen] == ["concise", "concise"]


def _call(name: str, **args: Any) -> ToolCall:
    return ToolCall(tool=name, args=args)


async def test_as_tool_counts_the_workflows_spend_on_the_caller() -> None:
    node = Agent("n", model=PaidModel("draft"))
    budget = StandardBudget(BudgetConfig(max_cost_usd=2.5))
    caller = Agent(
        "c",
        model=PaidModel(_call("flow", input="x"), "never reached?", "no"),
        tools=[Workflow.chain([node], name="flow").as_tool()],
        budget=budget,
    )
    result = await caller.run("go")
    assert result.cost_usd == 3.0
    # $1 + the node's $1 + $1: the next call would be over.
    assert (await budget.allows_step()).blocked


async def test_as_tool_does_not_charge_a_shared_budget_twice() -> None:
    budget = StandardBudget(BudgetConfig(max_cost_usd=3.5))
    node = Agent("n", model=PaidModel("draft"), budget=budget)
    caller = Agent(
        "c",
        model=PaidModel(_call("flow", input="x"), "done"),
        tools=[Workflow.chain([node], name="flow").as_tool()],
        budget=budget,
    )
    result = await caller.run("go")
    assert (result.output, result.cost_usd) == ("done", 3.0)
    assert not (await budget.allows_step()).blocked


async def test_as_tool_marks_an_interrupted_workflow() -> None:
    @tool
    async def noop() -> str:
        """Nothing."""
        return str(get_run_context().user_id)

    node = Agent("n", model=PaidModel(_call("noop"), "x"), tools=[noop], max_turns=1)
    model = PaidModel(_call("flow", input="x"), "done")
    caller = Agent("c", model=model, tools=[Workflow.chain([node], name="flow").as_tool()])
    await caller.run("go")
    assert model.seen[1][-1].content.startswith("[interrupted: ")
    assert "max_turns" in model.seen[1][-1].content
