"""0.28.0: architectures built from one-shot calls (Plan-and-Execute, ReWOO,
Tree of Thoughts, Router) send the agent's own instructions, memory and
conversation; and ReWOO's tool handling matches ReAct's."""

from __future__ import annotations

import json
import warnings
from collections.abc import AsyncIterator, Callable
from typing import Any

import anyio
import pytest
from pydantic import BaseModel

from loomflow import Agent, InMemoryMemory, Tuning, tool
from loomflow.architecture import (
    PlanAndExecute,
    ReWOO,
    Router,
    RouterRoute,
    TreeOfThoughts,
)
from loomflow.core.types import Message, ModelChunk, Role, Usage
from loomflow.security.permissions import AllowAll

pytestmark = pytest.mark.anyio

RULE = "Never give medical advice."


class FnModel:
    """Answers with ``fn(messages)``, keeping what each call was sent."""

    name = "fn"

    def __init__(self, fn: Callable[[list[Message]], str]) -> None:
        self.fn = fn
        self.seen: list[list[Message]] = []

    async def complete(self, messages: list[Message], **_: Any) -> Any:
        self.seen.append(list(messages))
        return self.fn(messages), [], Usage(input_tokens=1, output_tokens=1), "stop"

    async def stream(self, messages: list[Message], **_: Any) -> AsyncIterator[ModelChunk]:
        text, _calls, usage, reason = await self.complete(messages)
        yield ModelChunk(kind="text", text=text)
        yield ModelChunk(kind="finish", usage=usage, finish_reason=reason)


def _system(messages: list[Message]) -> list[str]:
    return [m.content for m in messages if m.role == Role.SYSTEM]


@tool
async def fetch(url: str) -> str:
    """Fetch a page."""
    return f"page {url}"


def _reply(messages: list[Message]) -> str:
    role = _system(messages)[-1]
    if "JSON array of step objects" in role:
        return '[{"id": "E1", "tool": "fetch", "args": {"url": "a"}}]'
    if "JSON list of strings" in role:
        return '["look it up"]'
    if "numbered list" in role:
        return "1. think"
    if "score:" in role:
        return "score: 1.0"
    if "routing classifier" in role:
        return "route: only\nconfidence: 0.9"
    return "ANSWER"


def _specialist() -> Agent:
    return Agent("s", model=FnModel(lambda m: "specialist"))


ARCHITECTURES: list[tuple[str, Callable[[], Any], str]] = [
    ("plan", lambda: PlanAndExecute(), "JSON list of strings"),
    ("rewoo", lambda: ReWOO(), "JSON array of step objects"),
    ("tot", lambda: TreeOfThoughts(branch_factor=1, max_depth=1), "numbered list"),
    (
        "router",
        lambda: Router(routes=[RouterRoute("only", _specialist(), "all")]),
        "routing classifier",
    ),
]
_IDS = [name for name, _, _ in ARCHITECTURES]


@pytest.mark.parametrize(("name", "build", "role"), ARCHITECTURES, ids=_IDS)
async def test_instructions_reach_the_model(name: str, build: Any, role: str) -> None:
    model = FnModel(_reply)
    agent = Agent(RULE, model=model, architecture=build(), tools=[fetch] if name == "rewoo" else [])
    await agent.run("my head hurts")
    calls = [c for c in model.seen if "You evaluate" not in _system(c)[-1]]
    assert calls
    for messages in calls:
        systems = _system(messages)
        assert systems[0].startswith(RULE)
        assert len(systems) > 1  # the role prompt has the last word
    assert role in _system(calls[0])[-1]


@pytest.mark.parametrize(("name", "build", "role"), ARCHITECTURES, ids=_IDS)
async def test_the_conversation_reaches_the_model(name: str, build: Any, role: str) -> None:
    model = FnModel(_reply)
    memory = InMemoryMemory()
    agent = Agent(
        RULE, model=model, memory=memory, architecture=build(),
        tools=[fetch] if name == "rewoo" else [],
    )
    await agent.run("my dog is called Rex", session_id="s", user_id="u")
    model.seen.clear()
    await agent.run("what is it called?", session_id="s", user_id="u")
    first = model.seen[0]
    assert any(m.role == Role.USER and "Rex" in m.content for m in first[:-1])
    assert "what is it called?" in first[-1].content


@pytest.mark.parametrize("build", [PlanAndExecute, ReWOO])
async def test_only_the_final_call_gets_the_output_schema(build: Any) -> None:
    class Out(BaseModel):
        city: str

    def reply(messages: list[Message]) -> str:
        text = _reply(messages)
        return '{"city": "Oslo"}' if text == "ANSWER" else text

    model = FnModel(reply)
    agent = Agent(RULE, model=model, architecture=build(), tools=[fetch] if build is ReWOO else [])
    result = await agent.run("where?", output_schema=Out)
    assert result.parsed == Out(city="Oslo")
    systems = ["\n".join(_system(m)) for m in model.seen]
    assert all(RULE in s for s in systems)
    assert "STRUCTURED OUTPUT REQUIRED" not in systems[0]
    assert "STRUCTURED OUTPUT REQUIRED" in systems[-1]


async def test_tool_transcripts_in_the_history_are_left_out() -> None:
    """Providers refuse tool calls in a request that offers no tools."""
    from loomflow import ScriptedModel, ScriptedTurn
    from loomflow.core.types import ToolCall

    memory = InMemoryMemory()
    first = Agent(
        RULE,
        model=ScriptedModel(
            [
                ScriptedTurn(tool_calls=[ToolCall(tool="fetch", args={"url": "a"})]),
                ScriptedTurn(text="it says Rex"),
            ]
        ),
        memory=memory, tools=[fetch], persist_tool_transcripts=True,
    )
    await first.run("read a", session_id="s")
    model = FnModel(_reply)
    await Agent(RULE, model=model, memory=memory, architecture=PlanAndExecute()).run(
        "and?", session_id="s"
    )
    for messages in model.seen:
        assert not any(m.role == Role.TOOL or m.tool_calls for m in messages)
        assert any("it says Rex" in m.content for m in messages)


async def test_plan_and_execute_warns_that_tools_are_not_used() -> None:
    agent = Agent("x", model=FnModel(_reply), architecture=PlanAndExecute(), tools=[fetch])
    with pytest.warns(UserWarning, match="never calls tools: fetch"):
        await agent.run("go")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        await agent.run("go")  # once


@pytest.mark.parametrize("build", [PlanAndExecute, ReWOO])
async def test_an_empty_plan_is_not_a_finished_answer(build: Any) -> None:
    result = await Agent("x", model=FnModel(lambda m: "[]"), architecture=build()).run("hi")
    assert (result.interrupted, result.interruption_reason) == (True, "empty_plan")


@pytest.mark.parametrize("failing", ["numbered list", "score:"])
async def test_tree_of_thoughts_raises_the_model_error_itself(failing: str) -> None:
    def reply(messages: list[Message]) -> str:
        if failing in _system(messages)[-1]:
            raise ConnectionError("down")
        return _reply(messages)

    agent = Agent("x", model=FnModel(reply), architecture=TreeOfThoughts(max_depth=1))
    with pytest.raises(ConnectionError, match="down"):
        await agent.run("go")


# --- ReWOO's tool calls -----------------------------------------------------


def _rewoo(plan: list[dict[str, Any]], tools: list[Any], **kwargs: Any) -> tuple[Agent, FnModel]:
    def reply(messages: list[Message]) -> str:
        return json.dumps(plan) if "step objects" in _system(messages)[-1] else messages[-1].content

    model = FnModel(reply)
    return Agent("x", model=model, tools=tools, architecture=ReWOO(), **kwargs), model


async def test_rewoo_planner_sees_the_tool_arguments() -> None:
    agent, model = _rewoo([], [fetch])
    await agent.run("go")
    assert '"url"' in _system(model.seen[0])[-1]


@pytest.mark.parametrize("ref", ["{{fetch_it}}", "{{ fetch_it }}", "{fetch_it}", "#fetch_it"])
async def test_rewoo_resolves_any_step_id(ref: str) -> None:
    agent, _ = _rewoo(
        [
            {"id": "fetch_it", "tool": "fetch", "args": {"url": "a"}},
            {"id": "s2", "tool": "fetch", "args": {"url": f"<{ref}>"}},
        ],
        [fetch],
    )
    assert "page <page a>" in (await agent.run("go")).output


async def test_rewoo_leaves_other_braces_alone() -> None:
    agent, _ = _rewoo([{"id": "s1", "tool": "fetch", "args": {"url": "{{name}} #tag {x}"}}], [fetch])
    assert "page {{name}} #tag {x}" in (await agent.run("go")).output


def _tracked(destructive: bool) -> tuple[Any, list[str], list[int]]:
    order: list[str] = []
    peak = [0, 0]

    @tool(destructive=destructive)
    async def write(name: str) -> str:
        """Write."""
        peak[0] += 1
        peak[1] = max(peak)
        await anyio.sleep(0.01)
        order.append(name)
        peak[0] -= 1
        return name

    return write, order, peak


@pytest.mark.parametrize("destructive", [True, False])
async def test_rewoo_runs_writes_one_at_a_time_in_plan_order(destructive: bool) -> None:
    write, order, peak = _tracked(destructive)
    names = [f"E{i}" for i in range(9, 13)]
    agent, _ = _rewoo(
        [{"id": n, "tool": "write", "args": {"name": n}} for n in names],
        [write],
        permissions=AllowAll(),
        tuning=Tuning(parallel_tool_calls=destructive),
    )
    await agent.run("go")
    assert order == names
    assert peak[1] == 1


async def test_rewoo_still_reads_in_parallel() -> None:
    read, _, peak = _tracked(False)
    agent, _ = _rewoo([{"id": n, "tool": "write", "args": {"name": n}} for n in ("E1", "E2")], [read])
    await agent.run("go")
    assert peak[1] == 2


async def test_rewoo_honours_the_tools_own_timeout() -> None:
    @tool(timeout=0.02)
    async def slow() -> str:
        """Slow."""
        await anyio.sleep(1)
        return "late"

    agent, _ = _rewoo([{"id": "E1", "tool": "slow", "args": {}}], [slow])
    assert "timed out after 0.02s" in (await agent.run("go")).output


async def test_rewoo_passes_structured_results_as_json() -> None:
    @tool
    async def row() -> dict[str, Any]:
        """A row."""
        return {"ok": True, "items": None}

    agent, _ = _rewoo([{"id": "E1", "tool": "row", "args": {}}], [row])
    assert '{"ok": true, "items": null}' in (await agent.run("go")).output


async def test_rewoo_raises_a_failed_dispatch_as_itself() -> None:
    class Broken(AllowAll):
        async def check(self, *a: Any, **k: Any) -> Any:
            raise ConnectionError("policy store down")

    class NotAllowAll:
        check = Broken.check

    agent, _ = _rewoo(
        [{"id": n, "tool": "fetch", "args": {"url": n}} for n in ("E1", "E2")],
        [fetch],
        permissions=NotAllowAll(),
    )
    with pytest.raises(ConnectionError, match="policy store down"):
        await agent.run("go")
