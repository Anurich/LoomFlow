"""Workflow: pause for a person, shared state, map over a list,
streaming from inside a node, the retry filter, per-branch
checkpoints, and the smaller fixes that came with them."""

from __future__ import annotations

import operator
import os
import warnings
from typing import Any

import anyio
import pytest

from loomflow import Agent, ScriptedModel, ScriptedTurn
from loomflow.core.types import EventKind
from loomflow.observability import InMemoryTelemetry
from loomflow.workflow import (
    END,
    InMemoryCheckpointer,
    NonRetryableError,
    PostgresCheckpointer,
    SqliteCheckpointer,
    Workflow,
    WorkflowBusyError,
    WorkflowCheckpointError,
    WorkflowError,
    WorkflowLimitError,
    WorkflowPauseError,
    WorkflowRoutingError,
    WorkflowState,
    pause,
)

pytestmark = pytest.mark.anyio


def _agent(text: str) -> Agent:
    return Agent("be terse", model=ScriptedModel([ScriptedTurn(text=text)]), auto_extract=False)


# ---------------------------------------------------------------------------
# pause / resume
# ---------------------------------------------------------------------------


async def test_a_node_pauses_and_resume_hands_it_the_answer() -> None:
    runs = {"draft": 0, "approve": 0, "send": 0}

    async def draft(text: str) -> str:
        runs["draft"] += 1
        return f"draft of {text}"

    async def approve(text: str) -> str:
        runs["approve"] += 1
        verdict = pause({"draft": text, "question": "send it?"})
        return text if verdict == "yes" else "cancelled"

    async def send(text: str) -> str:
        runs["send"] += 1
        return f"sent: {text}"

    wf = Workflow.chain([draft, approve, send], name="mail")
    store = InMemoryCheckpointer()

    first = await wf.run("hello", session_id="s", checkpointer=store)
    assert first.paused and not first.interrupted
    assert first.output == "draft of hello"  # the last completed node
    assert [(r.id, r.node, r.payload) for r in first.requests] == [
        ("approve", "approve", {"draft": "draft of hello", "question": "send it?"})
    ]
    assert first.visited == ["draft"] and runs["send"] == 0
    assert store.keys(), "a paused run keeps its checkpoint"

    done = await wf.resume("yes", session_id="s", checkpointer=store)
    assert done.output == "sent: draft of hello"
    assert not done.paused and done.resumed
    assert done.visited == ["draft", "approve", "send"]
    assert runs == {"draft": 1, "approve": 2, "send": 1}  # the paused node reran from its top
    assert store.keys() == []


async def test_a_paused_run_survives_a_restart(tmp_path: Any) -> None:
    async def ask(value: str) -> str:
        return f"{value}:{pause('name?')}"

    def build() -> Workflow:
        return Workflow.chain([ask], name="w")

    first_store = SqliteCheckpointer(tmp_path / "ck.db")
    paused = await build().run("hi", session_id="s", checkpointer=first_store)
    assert paused.paused
    await first_store.aclose()

    second_store = SqliteCheckpointer(tmp_path / "ck.db")  # "another process"
    done = await build().resume("Ada", session_id="s", checkpointer=second_store)
    assert done.output == "hi:Ada"
    await second_store.aclose()


async def test_resume_without_an_answer_reports_the_requests_and_runs_nothing() -> None:
    calls = {"n": 0}

    async def ask(value: str) -> str:
        calls["n"] += 1
        return str(pause("?"))

    wf = Workflow.chain([ask], name="w")
    store = InMemoryCheckpointer()
    await wf.run("x", session_id="s", checkpointer=store)
    again = await wf.resume(session_id="s", checkpointer=store)
    assert again.paused and [r.payload for r in again.requests] == ["?"]
    assert calls["n"] == 1
    # run() with the same input behaves the same way
    third = await wf.run("x", session_id="s", checkpointer=store)
    assert third.paused and calls["n"] == 1


async def test_a_node_that_pauses_twice_gets_its_answers_in_order() -> None:
    async def form(_value: str) -> str:
        name = pause("name?")
        age = pause("age?")
        return f"{name} is {age}"

    wf = Workflow.chain([form], name="w")
    store = InMemoryCheckpointer()
    first = await wf.run("x", session_id="s", checkpointer=store)
    assert first.requests[0].payload == "name?"
    second = await wf.resume("Ada", session_id="s", checkpointer=store)
    assert second.paused and second.requests[0].payload == "age?"
    done = await wf.resume(36, session_id="s", checkpointer=store)
    assert done.output == "Ada is 36"


async def test_none_is_a_valid_answer() -> None:
    async def ask(_value: str) -> str:
        return repr(pause("?"))

    wf = Workflow.chain([ask], name="w")
    store = InMemoryCheckpointer()
    await wf.run("x", session_id="s", checkpointer=store)
    assert (await wf.resume(None, session_id="s", checkpointer=store)).output == "None"


async def test_a_join_waits_for_a_paused_branch_and_siblings_finish() -> None:
    seen: list[Any] = []

    async def start(value: str) -> str:
        return value

    async def human(value: str) -> str:
        return f"human:{pause('ok?')}"

    async def machine(value: str) -> str:
        await anyio.sleep(0.02)
        return "machine"

    async def join(values: Any) -> Any:
        seen.append(values)
        return values

    wf = Workflow("j")
    for name, fn in [("start", start), ("human", human), ("machine", machine), ("join", join)]:
        wf.add_node(name, fn)
    wf.set_start("start")
    wf.add_edge("start", "human")
    wf.add_edge("start", "machine")
    wf.add_edge("human", "join")
    wf.add_edge("machine", "join")
    wf.add_edge("join", END)
    store = InMemoryCheckpointer()

    first = await wf.run("x", session_id="s", checkpointer=store)
    assert first.paused and "machine" in first.visited and seen == []
    done = await wf.resume("yes", session_id="s", checkpointer=store)
    assert done.output == ["human:yes", "machine"] and seen == [["human:yes", "machine"]]
    assert done.visited.count("machine") == 1


async def test_two_paused_nodes_are_answered_by_id() -> None:
    async def start(value: str) -> str:
        return value

    async def legal(_value: str) -> str:
        return f"legal:{pause('legal?')}"

    async def finance(_value: str) -> str:
        return f"finance:{pause('finance?')}"

    wf = Workflow("two")
    for name, fn in [("start", start), ("legal", legal), ("finance", finance)]:
        wf.add_node(name, fn)
    wf.add_node("join", lambda values: values, join="list")
    wf.set_start("start")
    wf.add_edge("start", "legal")
    wf.add_edge("start", "finance")
    wf.add_edge("legal", "join")
    wf.add_edge("finance", "join")
    store = InMemoryCheckpointer()

    first = await wf.run("x", session_id="s", checkpointer=store)
    assert sorted(r.id for r in first.requests) == ["finance", "legal"]
    with pytest.raises(WorkflowPauseError, match="waiting for 2 answers"):
        await wf.resume("yes", session_id="s", checkpointer=store)
    half = await wf.resume({"legal": "ok"}, session_id="s", checkpointer=store)
    assert half.paused and [r.id for r in half.requests] == ["finance"]
    done = await wf.resume({"finance": "ok"}, session_id="s", checkpointer=store)
    assert done.output == ["legal:ok", "finance:ok"]


async def test_pause_needs_a_checkpointer_and_a_workflow() -> None:
    async def ask(_value: str) -> str:
        return str(pause("?"))

    with pytest.raises(WorkflowPauseError, match="no checkpointer"):
        await Workflow.chain([ask]).run("x")
    with pytest.raises(WorkflowPauseError, match="inside a node"):
        pause("?")


async def test_resume_errors_are_specific() -> None:
    async def ok(value: str) -> str:
        return value

    store = InMemoryCheckpointer()
    wf = Workflow.chain([ok], name="w")
    with pytest.raises(WorkflowPauseError, match="nothing to resume"):
        await wf.resume("x", session_id="none", checkpointer=store)

    boom = {"on": True}

    async def flaky(value: str) -> str:
        if boom["on"]:
            raise RuntimeError("down")
        return value

    wf2 = Workflow.chain([ok, flaky], name="w2")
    with pytest.raises(RuntimeError):
        await wf2.run("x", session_id="s", checkpointer=store)
    with pytest.raises(WorkflowPauseError, match="not waiting for an answer"):
        await wf2.resume("an answer", session_id="s", checkpointer=store)
    boom["on"] = False
    assert (await wf2.resume(session_id="s", checkpointer=store)).output == "x"


async def test_resume_refuses_a_changed_graph() -> None:
    async def ask(_value: str) -> str:
        return str(pause("?"))

    async def extra(value: str) -> str:
        return value

    store = InMemoryCheckpointer()
    await Workflow.chain([ask], name="w").run("x", session_id="s", checkpointer=store)
    with pytest.raises(WorkflowCheckpointError, match="different graph"):
        await Workflow.chain([ask, extra], name="w").resume(
            "a", session_id="s", checkpointer=store
        )


async def test_a_pause_is_not_caught_by_except_exception_or_retried() -> None:
    attempts = {"n": 0}

    async def ask(_value: str) -> str:
        attempts["n"] += 1
        try:
            return str(pause("?"))
        except Exception:  # noqa: BLE001 — the point of the test
            return "swallowed"

    wf = Workflow("w")
    wf.add_node("ask", ask, retries=3, retry_backoff=0)
    wf.set_start("ask")
    store = InMemoryCheckpointer()
    first = await wf.run("x", session_id="s", checkpointer=store)
    assert first.paused and attempts["n"] == 1


async def test_pause_events_and_studio_safe_payloads() -> None:
    async def ask(_value: str) -> str:
        return str(pause({"q": 1}))

    wf = Workflow.chain([ask], name="w")
    kinds = [
        ev.kind
        async for ev in wf.stream("x", session_id="s", checkpointer=InMemoryCheckpointer())
    ]
    assert kinds == [
        EventKind.WORKFLOW_STARTED,
        EventKind.WORKFLOW_STEP_STARTED,
        EventKind.WORKFLOW_STEP_PAUSED,
        EventKind.WORKFLOW_COMPLETED,
    ]


async def test_a_pause_does_not_fail_the_step_span() -> None:
    async def ask(_value: str) -> str:
        return str(pause("?"))

    tel = InMemoryTelemetry()
    wf = Workflow.chain([ask], name="w", telemetry=tel)
    await wf.run("x", session_id="s", checkpointer=InMemoryCheckpointer())
    spans = tel.spans()
    assert spans and all(span.exception is None and not span.cancelled for span in spans)


# ---------------------------------------------------------------------------
# shared state
# ---------------------------------------------------------------------------


async def test_nodes_share_state_and_the_result_carries_it() -> None:
    async def research(question: str, state: WorkflowState) -> str:
        state["question"] = question
        return "findings"

    async def write(findings: str, state: WorkflowState) -> str:
        return f"{state['question']} -> {findings}"

    result = await Workflow.chain([research, write]).run("why?")
    assert result.output == "why? -> findings"
    assert result.state == {"question": "why?"}


async def test_reducers_merge_parallel_writes_and_initial_state_is_per_run() -> None:
    async def start(value: str) -> str:
        return value

    def branch(tag: str) -> Any:
        async def _branch(_value: str, state: WorkflowState) -> str:
            state["notes"] = [tag]
            return tag

        _branch.__name__ = tag
        return _branch

    wf = Workflow("s", state={"notes": []}, reducers={"notes": operator.add})
    wf.add_node("start", start)
    wf.add_node("a", branch("a"))
    wf.add_node("b", branch("b"))
    wf.set_start("start")
    wf.add_edge("start", "a")
    wf.add_edge("start", "b")
    first = await wf.run("x")
    assert sorted(first.state["notes"]) == ["a", "b"]
    second = await wf.run("x", state={"extra": 1})
    assert sorted(second.state["notes"]) == ["a", "b"] and second.state["extra"] == 1


async def test_a_router_reads_state_and_cannot_write_it() -> None:
    async def count(value: int, state: WorkflowState) -> int:
        state["rounds"] = state.get("rounds", 0) + 1
        return value + 1

    wf = Workflow("loop")
    wf.add_node("count", count)
    wf.set_start("count")
    wf.add_router(
        "count",
        lambda _value, state: "again" if state["rounds"] < 3 else "done",
        {"again": "count", "done": END},
    )
    result = await wf.run(0)
    assert result.output == 3 and result.state == {"rounds": 3}

    def bad_router(_value: int, state: WorkflowState) -> str:
        state["x"] = 1
        return "done"

    wf2 = Workflow("bad")
    wf2.add_node("count", count)
    wf2.set_start("count")
    wf2.add_router("count", bad_router, {"done": END})
    with pytest.raises(WorkflowError, match="not write"):
        await wf2.run(0)


async def test_a_failed_attempt_leaves_no_state_behind() -> None:
    attempts = {"n": 0}

    async def flaky(_value: str, state: WorkflowState) -> str:
        attempts["n"] += 1
        state["log"] = [f"attempt {attempts['n']}"]
        if attempts["n"] == 1:
            raise RuntimeError("once")
        return "ok"

    wf = Workflow("s", reducers={"log": operator.add})
    wf.add_node("flaky", flaky, retries=1, retry_backoff=0)
    wf.set_start("flaky")
    assert (await wf.run("x")).state == {"log": ["attempt 2"]}


async def test_state_is_checkpointed_and_restored() -> None:
    boom = {"on": True}

    async def first(value: str, state: WorkflowState) -> str:
        state["seen"] = value
        return value

    async def second(value: str, state: WorkflowState) -> str:
        if boom["on"]:
            raise RuntimeError("down")
        return f"{value}/{state['seen']}"

    wf = Workflow.chain([first, second], name="w")
    store = InMemoryCheckpointer()
    with pytest.raises(RuntimeError):
        await wf.run("x", session_id="s", checkpointer=store)
    boom["on"] = False
    done = await wf.resume(session_id="s", checkpointer=store)
    assert done.output == "x/x" and done.state == {"seen": "x"}


async def test_unstorable_state_fails_at_the_write() -> None:
    async def node(_value: str, state: WorkflowState) -> str:
        state["handle"] = object()
        return "x"

    with pytest.raises(WorkflowCheckpointError, match="state\\['handle'\\]"):
        await Workflow.chain([node], name="w").run(
            "x", session_id="s", checkpointer=InMemoryCheckpointer()
        )


async def test_a_node_whose_only_parameter_is_called_state_still_gets_the_input() -> None:
    async def node(state: str) -> str:
        return state.upper()

    assert (await Workflow.chain([node]).run("x")).output == "X"


async def test_sync_nodes_get_state_too() -> None:
    def node(value: str, state: WorkflowState) -> str:
        state["v"] = value
        return value

    assert (await Workflow.chain([node]).run("x")).state == {"v": "x"}


# ---------------------------------------------------------------------------
# map
# ---------------------------------------------------------------------------


async def test_map_runs_every_item_and_keeps_order() -> None:
    running = {"now": 0, "peak": 0}

    async def work(item: int) -> int:
        running["now"] += 1
        running["peak"] = max(running["peak"], running["now"])
        await anyio.sleep(0.01 * (5 - item))
        running["now"] -= 1
        return item * 10

    result = await Workflow.map(work, max_concurrency=2).run([1, 2, 3, 4])
    assert result.output == [10, 20, 30, 40]
    assert running["peak"] == 2
    assert result.visited == ["map"]


async def test_add_map_sits_in_a_graph_and_takes_agents() -> None:
    wf = Workflow("g")
    wf.add_node("split", lambda text: text.split(","))
    wf.add_map("each", lambda item: item.strip().upper())
    wf.add_node("combine", lambda items: "+".join(items))
    wf.set_start("split")
    wf.add_edge("split", "each")
    wf.add_edge("each", "combine")
    assert (await wf.run("a, b ,c")).output == "A+B+C"

    agents = Workflow.map(_agent("summary"))
    assert (await agents.run(["one"])).output == ["summary"]


async def test_map_rejects_a_non_list_and_handles_an_empty_one() -> None:
    wf = Workflow.map(lambda x: x)
    with pytest.raises(WorkflowError, match="needs a list"):
        await wf.run("not a list")
    assert (await wf.run([])).output == []


async def test_map_failure_modes() -> None:
    async def work(item: int) -> int:
        if item == 2:
            raise ValueError("two")
        return item

    with pytest.raises(ValueError, match="two"):
        await Workflow.map(work).run([1, 2, 3])
    result = await Workflow.map(work, return_exceptions=True).run([1, 2, 3])
    assert result.output[0] == 1 and isinstance(result.output[1], ValueError)


async def test_map_redoes_only_the_unfinished_items_after_a_crash() -> None:
    calls: dict[int, int] = {}
    boom = {"on": True}

    async def work(item: int) -> int:
        calls[item] = calls.get(item, 0) + 1
        if item == 3:
            await anyio.sleep(0.05)
            if boom["on"]:
                raise RuntimeError("down")
        return item * 2

    wf = Workflow.map(work, name="m")
    store = InMemoryCheckpointer()
    with pytest.raises(RuntimeError):
        await wf.run([1, 2, 3], session_id="s", checkpointer=store)
    boom["on"] = False
    done = await wf.resume(session_id="s", checkpointer=store)
    assert done.output == [2, 4, 6]
    assert calls == {1: 1, 2: 1, 3: 2}


async def test_parallel_redoes_only_the_unfinished_branch_after_a_crash() -> None:
    calls = {"fast": 0, "slow": 0}
    boom = {"on": True}

    async def fast(_value: str) -> int:
        calls["fast"] += 1
        return 1

    async def slow(_value: str) -> int:
        calls["slow"] += 1
        await anyio.sleep(0.05)
        if boom["on"]:
            raise RuntimeError("down")
        return 2

    wf = Workflow.parallel([fast, slow], name="p")
    store = InMemoryCheckpointer()
    with pytest.raises(RuntimeError):
        await wf.run("x", session_id="s", checkpointer=store)
    boom["on"] = False
    done = await wf.run("x", session_id="s", checkpointer=store)
    assert done.output == [1, 2] and calls == {"fast": 1, "slow": 2}


async def test_a_map_item_can_pause_and_its_siblings_are_kept() -> None:
    calls: dict[str, int] = {}

    async def review(item: str) -> str:
        calls[item] = calls.get(item, 0) + 1
        if item == "risky":
            return f"{item}:{pause({'item': item})}"
        return f"{item}:auto"

    wf = Workflow.map(review, name="m")
    store = InMemoryCheckpointer()
    first = await wf.run(["safe", "risky"], session_id="s", checkpointer=store)
    assert first.paused and [(r.id, r.node) for r in first.requests] == [("map/1", "map")]
    done = await wf.resume("approved", session_id="s", checkpointer=store)
    assert done.output == ["safe:auto", "risky:approved"]
    assert calls == {"safe": 1, "risky": 2}


async def test_branch_state_writes_apply_in_branch_order_and_survive_a_resume() -> None:
    boom = {"on": True}

    async def work(item: str, state: WorkflowState) -> str:
        if item == "b":
            await anyio.sleep(0.03)
            if boom["on"]:
                raise RuntimeError("down")
        else:
            await anyio.sleep(0.01 if item == "a" else 0)
        state["order"] = [item]
        return item

    wf = Workflow.map(work, name="m", reducers={"order": operator.add})
    store = InMemoryCheckpointer()
    with pytest.raises(RuntimeError):
        await wf.run(["a", "b", "c"], session_id="s", checkpointer=store)
    boom["on"] = False
    done = await wf.resume(session_id="s", checkpointer=store)
    assert done.state == {"order": ["a", "b", "c"]}


# ---------------------------------------------------------------------------
# streaming from inside a node
# ---------------------------------------------------------------------------


async def test_nested_streams_agent_events_tagged_with_their_node() -> None:
    wf = Workflow.chain([_agent("hello there")], name="w")
    plain = [ev async for ev in wf.stream("hi")]
    assert all(ev.kind.value.startswith("workflow") for ev in plain)

    wf2 = Workflow("w2")
    wf2.add_node("writer", _agent("hello there"))
    wf2.set_start("writer")
    events = [ev async for ev in wf2.stream("hi", nested=True)]
    inner = [ev for ev in events if "workflow_node" in ev.payload]
    assert inner and {ev.payload["workflow_node"] for ev in inner} == {"writer"}
    assert EventKind.MODEL_CHUNK in {ev.kind for ev in inner}
    kinds = [ev.kind for ev in events]
    assert kinds.index(EventKind.WORKFLOW_STEP_STARTED) < kinds.index(EventKind.MODEL_CHUNK)
    assert kinds[-1] == EventKind.WORKFLOW_COMPLETED


async def test_nested_streams_through_a_nested_workflow_and_keeps_the_result() -> None:
    inner = Workflow("inner")
    inner.add_node("writer", _agent("inner answer"))
    inner.set_start("writer")
    outer = Workflow("outer")
    outer.add_node("sub", inner)
    outer.set_start("sub")
    events = [ev async for ev in outer.stream("hi", nested=True)]
    tags = {ev.payload.get("workflow_node") for ev in events}
    assert "sub" in tags and "sub/writer" in tags
    final = events[-1]
    assert final.kind == EventKind.WORKFLOW_COMPLETED and "workflow_node" not in final.payload
    assert final.payload["output"] == "inner answer"


async def test_an_agent_node_gets_a_joins_texts_as_paragraphs() -> None:
    model = ScriptedModel([ScriptedTurn(text="ok")])
    agent = Agent("be terse", model=model, auto_extract=False)
    wf = Workflow("j")
    wf.add_node("start", lambda v: v)
    wf.add_node("a", lambda v: "first finding")
    wf.add_node("b", lambda v: "second finding")
    wf.add_node("writer", agent)
    wf.set_start("start")
    wf.add_edge("start", "a")
    wf.add_edge("start", "b")
    wf.add_edge("a", "writer")
    wf.add_edge("b", "writer")
    await wf.run("x")
    sent = str(model.calls[0])
    assert "first finding\\n\\nsecond finding" in sent or "first finding\n\nsecond finding" in sent
    assert "['first finding'" not in sent


# ---------------------------------------------------------------------------
# retries
# ---------------------------------------------------------------------------


async def test_a_bug_is_not_retried_but_an_outage_is() -> None:
    attempts = {"bug": 0, "outage": 0}

    async def bug(_value: str) -> str:
        attempts["bug"] += 1
        raise TypeError("a bug")

    async def outage(_value: str) -> str:
        attempts["outage"] += 1
        raise ConnectionError("down")

    for name, fn in [("bug", bug), ("outage", outage)]:
        wf = Workflow(name)
        wf.add_node(name, fn, retries=2, retry_backoff=0)
        wf.set_start(name)
        with pytest.raises((TypeError, ConnectionError)):
            await wf.run("x")
    assert attempts == {"bug": 1, "outage": 3}


async def test_non_retryable_error_and_retry_on() -> None:
    attempts = {"n": 0}

    async def declined(_value: str) -> str:
        attempts["n"] += 1
        raise NonRetryableError("card declined")

    wf = Workflow("w")
    wf.add_node("pay", declined, retries=5, retry_backoff=0, retry_on=Exception)
    wf.set_start("pay")
    with pytest.raises(NonRetryableError):
        await wf.run("x")
    assert attempts["n"] == 1

    seen = {"value": 0, "key": 0}

    async def value_error(_value: str) -> str:
        seen["value"] += 1
        raise ValueError("v")

    async def key_error(_value: str) -> str:
        seen["key"] += 1
        raise KeyError("k")

    for name, fn in [("value", value_error), ("key", key_error)]:
        wf = Workflow(name)
        wf.add_node(name, fn, retries=1, retry_backoff=0, retry_on=(KeyError,))
        wf.set_start(name)
        with pytest.raises((ValueError, KeyError)):
            await wf.run("x")
    assert seen == {"value": 1, "key": 2}

    typed = {"n": 0}

    async def type_error(_value: str) -> str:
        typed["n"] += 1
        raise TypeError("t")

    wf = Workflow("p")
    wf.add_node("t", type_error, retries=1, retry_backoff=0, retry_on=lambda exc: True)
    wf.set_start("t")
    with pytest.raises(TypeError):
        await wf.run("x")
    assert typed["n"] == 2
    with pytest.raises(TypeError, match="retry_on"):
        Workflow("bad").add_node("n", type_error, retries=1, retry_on="nope")  # type: ignore[arg-type]


async def test_shortcut_constructors_take_a_retry_policy() -> None:
    attempts = {"n": 0}

    async def flaky(value: str) -> str:
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise RuntimeError("once")
        return value

    assert (await Workflow.chain([flaky], retries=1, retry_backoff=0).run("x")).output == "x"
    attempts["n"] = 0
    routed = Workflow.route(lambda _v: "a", {"a": flaky}, retries=1, retry_backoff=0)
    assert (await routed.run("x")).output == "x"
    attempts["n"] = 0
    fan = Workflow.parallel([flaky], retries=1, retry_backoff=0)
    assert (await fan.run("x")).output == ["x"]


# ---------------------------------------------------------------------------
# routers, joins, limits
# ---------------------------------------------------------------------------


async def test_a_failed_router_does_not_rerun_the_node_before_it() -> None:
    calls = {"work": 0}
    down = {"on": True}

    async def work(_value: str) -> str:
        calls["work"] += 1
        return "done"

    def router(_value: str) -> str:
        if down["on"]:
            raise RuntimeError("router down")
        return "end"

    wf = Workflow("r")
    wf.add_node("work", work)
    wf.set_start("work")
    wf.add_router("work", router, {"end": END})
    store = InMemoryCheckpointer()
    with pytest.raises(RuntimeError, match="router down"):
        await wf.run("x", session_id="s", checkpointer=store)
    down["on"] = False
    done = await wf.run("x", session_id="s", checkpointer=store)
    assert done.resumed and done.output == "done" and calls["work"] == 1


async def test_router_timeout_and_typed_errors() -> None:
    async def slow_router(_value: str) -> str:
        await anyio.sleep(5)
        return "end"

    wf = Workflow("r")
    wf.add_node("n", lambda v: v)
    wf.set_start("n")
    wf.add_router("n", slow_router, {"end": END}, timeout=0.02)
    with pytest.raises(TimeoutError, match="router on 'n'"):
        await wf.run("x")

    wf2 = Workflow("r2")
    wf2.add_node("n", lambda v: v)
    wf2.set_start("n")
    wf2.add_router("n", lambda _v: "nowhere", {"end": END})
    with pytest.raises(WorkflowRoutingError):
        await wf2.run("x")
    with pytest.raises(RuntimeError):  # still a RuntimeError, as before
        await wf2.run("x")

    loop = Workflow("loop", max_visits_per_node=2)
    loop.add_node("n", lambda v: v)
    loop.set_start("n")
    loop.add_edge("n", "n")
    with pytest.raises(WorkflowLimitError):
        await loop.run("x")


async def test_a_router_has_its_own_span() -> None:
    tel = InMemoryTelemetry()
    wf = Workflow("r", telemetry=tel)
    wf.add_node("n", lambda v: v)
    wf.set_start("n")
    wf.add_router("n", lambda _v: "end", {"end": END})
    await wf.run("x")
    assert "loom.workflow.router" in [span.name for span in tel.spans()]


async def test_join_list_always_delivers_a_list() -> None:
    seen: list[Any] = []

    def join(values: Any) -> Any:
        seen.append(values)
        return values

    wf = Workflow("j")
    wf.add_node("only", lambda v: "one")
    wf.add_node("join", join, join="list")
    wf.set_start("only")
    wf.add_edge("only", "join")
    await wf.run("x")
    assert seen == [["one"]]
    with pytest.raises(ValueError, match="join must be"):
        Workflow("bad").add_node("n", join, join="any")


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------


async def test_a_different_input_on_an_unfinished_session_warns() -> None:
    boom = {"on": True}

    async def first(value: str) -> str:
        return value

    async def second(value: str) -> str:
        if boom["on"]:
            raise RuntimeError("down")
        return value

    wf = Workflow.chain([first, second], name="w")
    store = InMemoryCheckpointer()
    with pytest.raises(RuntimeError):
        await wf.run("order-1", session_id="s", checkpointer=store)
    boom["on"] = False
    with pytest.warns(UserWarning, match="different input"):
        result = await wf.run("order-1 ", session_id="s", checkpointer=store)
    assert not result.resumed


async def test_resume_needs_no_input() -> None:
    boom = {"on": True}
    calls = {"first": 0}

    async def first(value: str) -> str:
        calls["first"] += 1
        return value + "!"

    async def second(value: str) -> str:
        if boom["on"]:
            raise RuntimeError("down")
        return value

    wf = Workflow.chain([first, second], name="w")
    store = InMemoryCheckpointer()
    with pytest.raises(RuntimeError):
        await wf.run("order-1", session_id="s", checkpointer=store)
    boom["on"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        done = await wf.resume(session_id="s", checkpointer=store)
    assert done.output == "order-1!" and done.resumed and calls["first"] == 1


async def test_a_loops_checkpoint_does_not_grow_with_every_step() -> None:
    sizes: list[int] = []

    class Spy(InMemoryCheckpointer):
        async def save(self, key: str, state: bytes) -> None:
            sizes.append(len(state))
            await super().save(key, state)

    steps = {"n": 0}

    async def body(_value: str) -> str:
        steps["n"] += 1
        return "y" * 10_000

    wf = Workflow("loop")
    wf.add_node("body", body)
    wf.set_start("body")
    wf.add_router(
        "body", lambda _v: "again" if steps["n"] < 20 else "end", {"again": "body", "end": END}
    )
    await wf.run("x", session_id="s", checkpointer=Spy())
    assert sizes[0] < 12_000, "one copy of the output, not three"
    assert sizes[-1] < 13_000, "only the latest output of a looping node is kept"


async def test_a_resumed_loop_marks_earlier_visits_superseded() -> None:
    steps = {"n": 0}
    boom = {"on": True}

    async def body(_value: Any) -> int:
        steps["n"] += 1
        if steps["n"] == 3 and boom["on"]:
            raise RuntimeError("down")
        return steps["n"]

    wf = Workflow("loop")
    wf.add_node("body", body)
    wf.set_start("body")
    wf.add_router(
        "body", lambda value: "again" if value < 4 else "end", {"again": "body", "end": END}
    )
    store = InMemoryCheckpointer()
    with pytest.raises(RuntimeError):
        await wf.run("x", session_id="s", checkpointer=store)
    boom["on"] = False
    steps["n"] = 2
    events = [ev async for ev in wf.resume_stream(session_id="s", checkpointer=store)]
    replayed = [ev.payload for ev in events if ev.payload.get("replayed")]
    assert [p.get("superseded", False) for p in replayed] == [True, False]
    assert replayed[1]["output"] == 2
    done = [ev for ev in events if ev.kind == EventKind.WORKFLOW_COMPLETED][0]
    assert done.payload["output"] == 4


async def test_two_runs_on_one_checkpoint_at_once_are_refused() -> None:
    gate = anyio.Event()

    async def wait(value: str) -> str:
        await gate.wait()
        return value

    wf = Workflow.chain([wait], name="w")
    store = InMemoryCheckpointer()
    results: list[Any] = []

    async def first() -> None:
        results.append(await wf.run("x", session_id="s", checkpointer=store))

    async with anyio.create_task_group() as tg:
        tg.start_soon(first)
        await anyio.sleep(0.01)
        with pytest.raises(WorkflowBusyError):
            await wf.run("x", session_id="s", checkpointer=store)
        gate.set()
    assert results[0].output == "x"
    # and the claim is released afterwards
    gate2 = anyio.Event()
    gate2.set()
    assert (await wf.run("x", session_id="s", checkpointer=store)).output == "x"


def test_run_sync() -> None:
    wf = Workflow.chain([lambda v: v.upper()])
    assert wf.run_sync("x").output == "X"


async def test_run_sync_refuses_a_running_loop() -> None:
    with pytest.raises(RuntimeError, match="run_sync"):
        Workflow.chain([lambda v: v]).run_sync("x")


def test_postgres_checkpointer_validates_its_table_name() -> None:
    with pytest.raises(ValueError, match="plain SQL identifier"):
        PostgresCheckpointer(object(), table="x; DROP TABLE y")
    assert "loomflow_workflow_checkpoints" in PostgresCheckpointer(object()).schema_sql()[0]


async def test_postgres_checkpointer_live() -> None:
    dsn = os.environ.get("JEEVES_TEST_PG_DSN")
    if not dsn:
        pytest.skip("JEEVES_TEST_PG_DSN not set")
    store = await PostgresCheckpointer.connect(dsn, table="loomflow_wf_ckpt_test")
    try:
        await store.init_schema()
        await store.init_schema()
        await store.delete("k")
        assert await store.load("k") is None
        await store.save("k", b"one")
        await store.save("k", b"two\x00\xff")
        assert await store.load("k") == b"two\x00\xff"
        assert "k" in await store.keys()

        async def ask(value: str) -> str:
            return f"{value}:{pause('?')}"

        wf = Workflow.chain([ask], name="pg")
        await wf.clear_checkpoint(store, session_id="s")
        assert (await wf.run("hi", session_id="s", checkpointer=store)).paused
        assert (await wf.resume("ok", session_id="s", checkpointer=store)).output == "hi:ok"
        await store.delete("k")
        assert await store.load("k") is None
    finally:
        await store.aclose()


# ---------------------------------------------------------------------------
# found in review
# ---------------------------------------------------------------------------


async def test_a_consumer_that_stops_at_the_pause_event_can_still_resume(tmp_path: Any) -> None:
    from contextlib import aclosing

    async def ask(value: str) -> str:
        return f"{value}:{pause('?')}"

    wf = Workflow.chain([ask], name="w")
    store = SqliteCheckpointer(tmp_path / "ck.db")
    async with aclosing(wf.stream("x", session_id="s", checkpointer=store)) as events:
        async for event in events:
            if event.kind == EventKind.WORKFLOW_STEP_PAUSED:
                break
    assert (await wf.resume("yes", session_id="s", checkpointer=store)).output == "x:yes"
    await store.aclose()


async def test_a_retried_map_item_keeps_one_attempts_writes_and_its_answers() -> None:
    attempts: dict[str, int] = {}

    async def work(item: str, state: WorkflowState) -> str:
        attempts[item] = attempts.get(item, 0) + 1
        state["log"] = [f"{item}-try{attempts[item]}"]
        if attempts[item] == 1:
            raise RuntimeError("once")
        return item

    wf = Workflow.map(work, retries=1, retry_backoff=0, reducers={"log": operator.add})
    assert (await wf.run(["a"])).state == {"log": ["a-try2"]}

    tries = {"n": 0}

    async def ask(item: str) -> str:
        answer = pause({"q": item})
        tries["n"] += 1
        if tries["n"] == 1:
            raise RuntimeError("after the answer, once")
        return f"{item}:{answer}"

    wf2 = Workflow.map(ask, retries=1, retry_backoff=0, name="m2")
    store = InMemoryCheckpointer()
    assert (await wf2.run(["a"], session_id="s", checkpointer=store)).paused
    done = await wf2.resume("yes", session_id="s", checkpointer=store)
    assert not done.paused and done.output == ["a:yes"]


async def test_a_wrong_route_key_reruns_the_classifier_on_the_next_attempt() -> None:
    labels = iter(["Billing!!", "billing"])
    calls = {"n": 0}

    async def classify(_text: str) -> str:
        calls["n"] += 1
        return next(labels)

    wf = Workflow.route(classify, {"billing": lambda text: f"billing handled {text}"}, name="r")
    store = InMemoryCheckpointer()
    with pytest.raises(WorkflowRoutingError):
        await wf.run("help", session_id="s", checkpointer=store)
    done = await wf.run("help", session_id="s", checkpointer=store)
    assert done.output == "billing handled help" and calls["n"] == 2


async def test_parallel_with_a_checkpointer_still_takes_unstorable_branch_results() -> None:
    async def weird(_value: str) -> Any:
        return object()

    async def plain(_value: str) -> int:
        return 1

    wf = Workflow.parallel([weird, plain], merge=len, name="p")
    done = await wf.run("x", session_id="s", checkpointer=InMemoryCheckpointer())
    assert done.output == 2


async def test_a_timed_out_sync_attempt_cannot_write_state_late() -> None:
    import time

    attempts = {"n": 0}

    def slow_then_fast(_value: str, state: WorkflowState) -> str:
        attempts["n"] += 1
        mine = attempts["n"]
        if mine == 1:
            time.sleep(0.15)
            state["written_by_attempt1"] = True
            return "late"
        state["who"] = "attempt2"
        return "ok"

    wf = Workflow("z")
    wf.add_node("n", slow_then_fast, timeout=0.05, retries=1, retry_backoff=0.2)
    wf.set_start("n")
    result = await wf.run("x")
    assert result.output == "ok" and result.state == {"who": "attempt2"}


async def test_changing_a_state_value_in_place_does_not_leak() -> None:
    attempts = {"n": 0}

    async def node(_value: str, state: WorkflowState) -> str:
        state["notes"].append(f"try{attempts['n']}")
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("once")
        return "ok"

    wf = Workflow("m", state={"notes": []})
    wf.add_node("n", node, retries=1, retry_backoff=0)
    wf.set_start("n")
    assert (await wf.run("x")).state == {"notes": []}


# ---------------------------------------------------------------------------
# the limits of the first cut
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("slow", ["b", "c"])
async def test_sibling_state_writes_follow_the_graph_not_the_clock(slow: str) -> None:
    def branch(tag: str) -> Any:
        async def _branch(_value: str, state: WorkflowState) -> str:
            await anyio.sleep(0.03 if tag == slow else 0)
            state["log"] = [tag]
            state["last"] = tag
            return tag

        return _branch

    wf = Workflow("s", reducers={"log": operator.add})
    wf.add_node("a", lambda v: v)
    wf.add_node("b", branch("b"))
    wf.add_node("c", branch("c"))
    wf.set_start("a")
    wf.add_edge("a", "b")
    wf.add_edge("a", "c")
    result = await wf.run("x")
    assert result.state == {"log": ["b", "c"], "last": "c"}


async def test_state_order_survives_a_restart_between_siblings() -> None:
    boom = {"on": True}

    async def b(_value: str, state: WorkflowState) -> str:
        await anyio.sleep(0.03)
        if boom["on"]:
            raise RuntimeError("down")
        state["log"] = ["b"]
        return "b"

    async def c(_value: str, state: WorkflowState) -> str:
        state["log"] = ["c"]
        return "c"

    wf = Workflow("s", reducers={"log": operator.add})
    wf.add_node("a", lambda v: v)
    wf.add_node("b", b)
    wf.add_node("c", c)
    wf.set_start("a")
    wf.add_edge("a", "b")
    wf.add_edge("a", "c")
    store = InMemoryCheckpointer()
    with pytest.raises(RuntimeError):
        await wf.run("x", session_id="s", checkpointer=store)
    boom["on"] = False
    assert (await wf.resume(session_id="s", checkpointer=store)).state == {"log": ["b", "c"]}


async def test_loop_state_accumulates_in_iteration_order() -> None:
    async def body(value: int, state: WorkflowState) -> int:
        state["seen"] = [value]
        return value + 1

    wf = Workflow("loop", reducers={"seen": operator.add})
    wf.add_node("body", body)
    wf.set_start("body")
    wf.add_router("body", lambda v: "again" if v < 4 else "end", {"again": "body", "end": END})
    assert (await wf.run(0)).state == {"seen": [0, 1, 2, 3]}


async def test_pause_from_a_task_the_node_started_itself() -> None:
    async def node(value: str) -> str:
        answers: list[Any] = []

        async def child() -> None:
            answers.append(pause("from a child task"))

        async with anyio.create_task_group() as tg:
            tg.start_soon(child)
        return f"{value}:{answers[0]}"

    wf = Workflow.chain([node], name="w")
    store = InMemoryCheckpointer()
    first = await wf.run("x", session_id="s", checkpointer=store)
    assert first.paused and first.requests[0].payload == "from a child task"
    assert (await wf.resume("ok", session_id="s", checkpointer=store)).output == "x:ok"


async def test_a_failed_map_item_survives_a_checkpoint() -> None:
    from loomflow.workflow import WorkflowStoredError

    boom = {"on": True}

    async def work(item: int) -> int:
        if item == 2:
            raise ValueError("two")
        return item

    async def after(items: list[Any]) -> list[Any]:
        if boom["on"]:
            raise RuntimeError("down")
        return items

    wf = Workflow("m")
    wf.add_map("each", work, return_exceptions=True)
    wf.add_node("after", after)
    wf.set_start("each")
    wf.add_edge("each", "after")
    store = InMemoryCheckpointer()
    with pytest.raises(RuntimeError):
        await wf.run([1, 2, 3], session_id="s", checkpointer=store)
    boom["on"] = False
    done = await wf.resume(session_id="s", checkpointer=store)
    assert done.output[0] == 1 and done.output[2] == 3
    failed = done.output[1]
    assert isinstance(failed, Exception) and isinstance(failed, WorkflowStoredError)
    assert (failed.type, failed.message, str(failed)) == ("ValueError", "two", "ValueError: two")

    # and a run that never stops still ends (its output is storable now)
    plain = Workflow.map(work, return_exceptions=True, name="m2")
    out = (await plain.run([1, 2], session_id="t", checkpointer=store)).output
    assert out[0] == 1 and isinstance(out[1], ValueError)


async def test_a_nodes_iterations_run_in_order_when_a_branch_is_slow_or_paused() -> None:
    """``head`` fans out to a slow branch and a loop; ``join`` sits
    below both. Its iterations must not swap, paused or not."""

    def build(pausing: bool) -> Workflow:
        async def slow(value: int) -> str:
            if pausing:
                return f"S{value}:{pause('go?')}"
            await anyio.sleep(0.05)
            return f"S{value}:yes"

        async def join(value: Any, state: WorkflowState) -> str:
            state["joined"] = [value]
            return f"J({value})"

        wf = Workflow("w", reducers={"joined": operator.add})
        wf.add_node("head", lambda v: v)
        wf.add_node("slow", slow)
        wf.add_node("count", lambda v: v + 1)
        wf.add_node("join", join)
        wf.set_start("head")
        wf.add_edge("head", "slow")
        wf.add_edge("head", "count")
        wf.add_edge("slow", "join")
        wf.add_router("count", lambda v: "again" if v < 2 else "out", {"again": "count", "out": "join"})
        return wf

    plain = await build(False).run(0)
    store = InMemoryCheckpointer()
    wf = build(True)
    first = await wf.run(0, session_id="s", checkpointer=store)
    assert first.paused
    paused = await wf.resume("yes", session_id="s", checkpointer=store)
    assert paused.per_step == plain.per_step
    assert paused.state == plain.state
    assert paused.output == plain.output


async def test_a_burst_of_finished_map_items_is_not_one_save_each() -> None:
    saves = {"n": 0}

    class Spy(InMemoryCheckpointer):
        async def save(self, key: str, state: bytes) -> None:
            saves["n"] += 1
            await super().save(key, state)

    wf = Workflow.map(lambda item: item, name="m")
    await wf.run(list(range(200)), session_id="s", checkpointer=Spy())
    assert saves["n"] < 50


async def test_strict_pause_does_not_apply_an_answer_to_another_question() -> None:
    asked = iter(["delete a.txt", "delete EVERYTHING", "delete EVERYTHING"])

    async def node(_value: str) -> str:
        question = next(asked)
        return f"{question} -> {pause(question, strict=True)}"

    wf = Workflow.chain([node], name="w")
    store = InMemoryCheckpointer()
    first = await wf.run("x", session_id="s", checkpointer=store)
    assert first.requests[0].payload == "delete a.txt"
    second = await wf.resume("allow", session_id="s", checkpointer=store)
    assert second.paused and second.requests[0].payload == "delete EVERYTHING"
    done = await wf.resume("deny", session_id="s", checkpointer=store)
    assert done.output == "delete EVERYTHING -> deny"


async def test_an_agents_tool_approval_pauses_the_workflow() -> None:
    from loomflow import Mode, StandardPermissions
    from loomflow.core.types import ToolCall
    from loomflow.workflow import pause_for_approval

    ran: list[str] = []

    def delete_file(path: str) -> str:
        """Delete a file."""
        ran.append(path)
        return f"deleted {path}"

    call = ScriptedTurn(
        tool_calls=[ToolCall(tool="delete_file", args={"path": "old.log"}, destructive=True)]
    )
    # The agent node runs twice (it pauses, then reruns from its top),
    # so the model plans the call twice before it can finish.
    turns = [call, call, ScriptedTurn(text="done")]
    agent = Agent(
        "ops",
        model=ScriptedModel(list(turns)),
        tools=[delete_file],
        permissions=StandardPermissions(mode=Mode.DEFAULT),
        approval_handler=pause_for_approval,
        auto_extract=False,
    )

    wf = Workflow("ops")
    wf.add_node("agent", agent)
    wf.set_start("agent")
    store = InMemoryCheckpointer()
    first = await wf.run("clean up", session_id="s", checkpointer=store)
    assert first.paused and ran == []
    assert first.requests[0].payload == {
        "kind": "tool_approval",
        "tool": "delete_file",
        "args": {"path": "old.log"},
    }
    done = await wf.resume("allow", session_id="s", checkpointer=store)
    assert done.output == "done" and ran == ["old.log"]

    # a denial reaches the agent as a denied tool call
    agent2 = Agent(
        "ops",
        model=ScriptedModel(list(turns)),
        tools=[delete_file],
        permissions=StandardPermissions(mode=Mode.DEFAULT),
        approval_handler=pause_for_approval,
        auto_extract=False,
    )
    wf2 = Workflow("ops2")
    wf2.add_node("agent", agent2)
    wf2.set_start("agent")
    ran.clear()
    assert (await wf2.run("clean up", session_id="s", checkpointer=store)).paused
    denied = await wf2.resume({"action": "deny", "reason": "not today"}, session_id="s", checkpointer=store)
    assert not denied.paused and ran == []
