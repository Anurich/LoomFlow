"""0.27.1 team fixes: budget gates, send_message, delegation cycles,
anonymous worker sessions, failing contributors, best-attempt results."""

from __future__ import annotations

import warnings
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import anyio
import pytest
from pydantic import BaseModel

from loomflow import Agent, BudgetConfig, StandardBudget, tool
from loomflow.architecture import (
    ActorCritic,
    BlackboardArchitecture,
    MultiAgentDebate,
    Reflexion,
    Router,
    RouterRoute,
    SelfRefine,
    Supervisor,
)
from loomflow.architecture.swarm import Handoff
from loomflow.core.context import get_run_context
from loomflow.core.types import Message, ModelChunk, ToolCall, Usage
from loomflow.governance.rate_limit import TokenBucketRateLimiter
from loomflow.graph import build_graph
from loomflow.runtime import SqliteRuntime
from loomflow.security.permissions import StandardPermissions
from loomflow.team import Team

pytestmark = pytest.mark.anyio

Turn = str | ToolCall | Exception


class PaidModel:
    """Replays ``turns`` (the last one for ever); each call costs $1."""

    name = "paid"

    def __init__(self, *turns: Turn) -> None:
        self.turns = list(turns)
        self.seen: list[list[Message]] = []
        self.sessions: list[str | None] = []
        self.tools: list[Any] = []

    async def complete(self, messages: list[Message], **kwargs: Any) -> Any:
        self.seen.append(list(messages))
        self.tools = list(kwargs.get("tools") or [])
        self.sessions.append(get_run_context().session_id)
        turn = self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]
        if isinstance(turn, Exception):
            raise turn
        usage = Usage(input_tokens=10, output_tokens=10, cost_usd=1.0)
        if isinstance(turn, ToolCall):
            return "", [turn], usage, "tool_use"
        return turn, [], usage, "stop"

    async def stream(self, messages: list[Message], **kwargs: Any) -> AsyncIterator[ModelChunk]:
        text, calls, usage, reason = await self.complete(messages, **kwargs)
        yield ModelChunk(kind="text", text=text)
        for call in calls:
            yield ModelChunk(kind="tool_call", tool_call=call)
        yield ModelChunk(kind="finish", usage=usage, finish_reason=reason)


def _agent(*turns: Turn, **kwargs: Any) -> Agent:
    return Agent(kwargs.pop("instructions", "x"), model=PaidModel(*turns), **kwargs)


def _call(name: str, **args: Any) -> ToolCall:
    return ToolCall(tool=name, args=args)


def _cap(usd: float) -> StandardBudget:
    return StandardBudget(BudgetConfig(max_cost_usd=usd))


@tool
async def noop() -> str:
    """Nothing."""
    return "ok"


def _cut_short() -> Agent:
    """Stops at its turn cap."""
    return _agent(_call("noop"), tools=[noop], max_turns=1)


# --- budget and rate limits ---------------------------------------------------


async def test_router_stops_when_the_budget_is_spent() -> None:
    specialist = _agent("answer")
    team = _agent(
        "route: s\nconfidence: 1", budget=_cap(2),
        architecture=Router(routes=[RouterRoute("s", specialist, "all")]),
    )
    results = [await team.run("q") for _ in range(4)]
    assert results[0].output == "answer"
    assert sum(r.cost_usd for r in results) == 2.0
    assert all(r.interrupted for r in results[1:])


async def test_router_checks_the_budget_before_the_specialist() -> None:
    specialist = _agent("answer")
    team = _agent(
        "route: s\nconfidence: 1", budget=_cap(1),
        architecture=Router(routes=[RouterRoute("s", specialist, "all")]),
    )
    result = await team.run("q")
    assert (result.cost_usd, result.interrupted) == (1.0, True)


async def test_router_is_rate_limited_once_per_run() -> None:
    class Counting(TokenBucketRateLimiter):
        calls = 0

        async def acquire(self, **kwargs: Any) -> None:
            self.calls += 1

    limiter = Counting(100, 100)
    team = _agent(
        "route: s\nconfidence: 1", rate_limiter=limiter,
        architecture=Router(routes=[RouterRoute("s", _agent("a"), "all")]),
    )
    await team.run("q")
    assert limiter.calls == 1


async def test_router_prompt_may_contain_json_braces() -> None:
    team = _agent(
        "route: s\nconfidence: 1",
        architecture=Router(
            routes=[RouterRoute("s", _agent("a"), "all")],
            classifier_prompt='Never answer {"json": 1}. Routes: {route_descriptions}',
        ),
    )
    assert (await team.run("q")).output == "a"


async def test_debate_checks_the_budget_first() -> None:
    budget = _cap(1)
    await budget.consume(tokens_in=1, tokens_out=1, cost_usd=1)
    team = _agent(
        "x", budget=budget, architecture=MultiAgentDebate(debaters=[_agent("a"), _agent("b")])
    )
    result = await team.run("q")
    assert (result.cost_usd, result.interrupted) == (0.0, True)


@pytest.mark.parametrize("cap", [2, 4])
async def test_debate_out_of_budget_keeps_the_best_answer_so_far(cap: int) -> None:
    team = _agent(
        "x", budget=_cap(cap),
        architecture=MultiAgentDebate(
            debaters=[_agent("Final answer: 4"), _agent("Final answer: 4")],
            judge=_agent("verdict"), rounds=1, convergence_check=False,
        ),
    )
    result = await team.run("q")
    assert (result.output, result.interrupted) == ("Final answer: 4", True)
    assert result.cost_usd == cap


async def test_debate_with_an_interrupted_judge_falls_back_to_the_vote() -> None:
    team = _agent(
        "x",
        architecture=MultiAgentDebate(
            debaters=[_agent("Final answer: 4"), _agent("Final answer: 4")],
            judge=_cut_short(), rounds=1, convergence_check=False,
        ),
    )
    result = await team.run("q")
    assert (result.output, result.interrupted) == ("Final answer: 4", True)


# --- send_message ---------------------------------------------------------------


def _follow_up(worker: Agent, *after: Turn, **kwargs: Any) -> tuple[Agent, PaidModel]:
    model = PaidModel()
    team = Team.supervisor({"w": worker}, model=model, **kwargs)
    worker_id = next(iter(team._worker_registry))
    model.turns = [
        _call("delegate", worker="w", instructions="draft"),
        _call("send_message", to=worker_id, content="shorter"),
        *after,
    ]
    return team, model


async def test_forward_after_a_follow_up_sends_the_newer_reply() -> None:
    team, _ = _follow_up(_agent("v1", "v2"), _call("forward_message", worker="w"), "done")
    assert (await team.run("go")).output == "v2"


async def test_send_message_is_charged_to_the_coordinators_budget() -> None:
    budget = _cap(5)
    team, _ = _follow_up(_agent("v1", "v2"), "done", budget=budget)
    result = await team.run("go")
    assert result.cost_usd == 5.0  # 3 coordinator calls, 2 worker calls
    assert (await budget.allows_step()).blocked


async def test_send_message_marks_an_interrupted_reply() -> None:
    worker = _agent("v1", _call("noop"), tools=[noop], max_turns=1)
    team, model = _follow_up(worker, "done")
    await team.run("go")
    assert model.seen[2][-1].content.startswith("[interrupted: max_turns")


async def test_send_message_respects_the_delegation_depth() -> None:
    inner, model = _follow_up(_agent("v1"), "done", max_delegation_depth=1)
    boss = Team.supervisor(
        {"inner": inner},
        model=PaidModel(_call("delegate", worker="inner", instructions="x"), "ok"),
        max_delegation_depth=1,
    )
    await boss.run("go")
    assert "delegation depth limit" in model.seen[2][-1].content


# --- worker sessions --------------------------------------------------------------


async def test_workers_that_delegate_in_a_circle_get_an_error_not_a_hang() -> None:
    outer = PaidModel(
        _call("delegate", worker="b", instructions="1"),
        _call("delegate", worker="b", instructions="2"),
        "done a",
    )
    inner = PaidModel(_call("delegate", worker="a", instructions="3"), "done b")
    b = Team.supervisor({"a": _agent("placeholder")}, model=inner, instructions="b")
    a = Team.supervisor({"b": b}, model=outer, instructions="a")
    # Close the circle: b's worker "a" is the team that delegates to b.
    b.architecture._workers["a"] = a  # type: ignore[attr-defined]
    with anyio.fail_after(3):
        result = await a.run("go", user_id="u")
    assert result.output == "done a"
    assert "already running further up this chain" in outer.seen[2][-1].content


async def test_anonymous_callers_never_share_a_worker_session() -> None:
    worker = _agent("ok")
    team = Team.supervisor(
        {"w": worker},
        model=PaidModel(*[_call("delegate", worker="w", instructions="x"), "done"] * 4, "done"),
    )
    sessions = worker._model.sessions
    await team.run("one", session_id="s1")
    await team.run("two", session_id="s2")
    await team.run("three")
    await team.run("one again", session_id="s1")
    s1, s2, fresh, again = sessions
    assert len({s1, s2, fresh}) == 3
    assert s1 == again


@pytest.mark.parametrize(("keep", "shared"), [(True, False), ("user", True)])
async def test_a_worker_remembers_per_chat_or_per_user(keep: Any, shared: bool) -> None:
    """A worker told something in one chat used to know it in all of
    that user's chats. ``"user"`` asks for that."""
    worker = _agent("ok")
    team = Team.supervisor(
        {"w": worker},
        model=PaidModel(*[_call("delegate", worker="w", instructions="x"), "done"] * 4, "done"),
        persistent_subagents=keep,
    )
    for user, session in (("alice", "s1"), ("alice", "s2"), ("bob", "s1"), ("alice", "s1")):
        await team.run("go", user_id=user, session_id=session)
    first, second, other, again = worker._model.sessions
    assert first == again
    assert (first == second) is shared
    assert other not in (first, second)


async def test_continuing_a_chat_by_its_generated_id_keeps_the_worker() -> None:
    worker = _agent("ok")
    team = Team.supervisor(
        {"w": worker},
        model=PaidModel(*[_call("delegate", worker="w", instructions="x"), "done"] * 2, "done"),
    )
    result = await team.run("go", user_id="alice")
    await team.run("and then?", user_id="alice", session_id=result.session_id)
    first, second = worker._model.sessions
    assert first == second


def test_persistent_subagents_rejects_other_values() -> None:
    with pytest.raises(ValueError, match="persistent_subagents"):
        Team.supervisor({"w": _agent("ok")}, model="echo", persistent_subagents="chat")  # type: ignore[arg-type]


# --- blackboard ---------------------------------------------------------------------


def _board(agents: dict[str, Agent], coordinator: PaidModel, **kwargs: Any) -> Agent:
    return _agent(
        "x",
        architecture=BlackboardArchitecture(
            agents=agents, coordinator=Agent("c", model=coordinator), **kwargs
        ),
    )


def _pick(name: str) -> str:
    return f'{{"terminate": false, "next_agent": "{name}", "instruction": "go"}}'


async def test_blackboard_survives_a_failing_contributor() -> None:
    coordinator = PaidModel(_pick("bad"), _pick("good"), '{"terminate": true}')
    team = _board({"bad": _agent(ConnectionError("down")), "good": _agent("found")}, coordinator)
    assert (await team.run("q")).output == "found"
    assert "'bad' failed: ConnectionError: down" in coordinator.seen[1][-1].content


async def test_blackboard_raises_when_every_contributor_fails() -> None:
    team = _board({"bad": _agent(ConnectionError("down"))}, PaidModel(_pick("bad")), max_rounds=2)
    with pytest.raises(ConnectionError, match="down"):
        await team.run("q")


async def test_blackboard_marks_interrupted_work() -> None:
    coordinator = PaidModel(_pick("w"), '{"terminate": true}')
    team = _board({"w": _cut_short()}, coordinator, decider=_cut_short())
    result = await team.run("q")
    assert "[interrupted: max_turns" in coordinator.seen[1][-1].content
    assert result.interrupted
    assert str(result.interruption_reason).startswith("decider:max_turns")


async def test_blackboard_prompt_may_contain_json_braces() -> None:
    team = _board(
        {"w": _agent("found")}, PaidModel(_pick("w"), '{"terminate": true}'),
        coordinator_instructions='Reply {"terminate": true}. Agents: {agents}',
    )
    assert (await team.run("q")).output == "found"


# --- the best attempt wins ------------------------------------------------------------


async def test_reflexion_returns_the_best_attempt() -> None:
    scores = PaidModel("score: 0.3", "lesson", "score: 0.7", "lesson", "score: 0.2")
    agent = _agent(
        "first", "second", "third",
        architecture=Reflexion(evaluator_model=scores, reflector_model=scores),
    )
    result = await agent.run("q")
    assert (result.output, result.turns) == ("second", 8)


async def test_reflexion_reruns_tools_on_a_durable_runtime(tmp_path: Path) -> None:
    ran: list[int] = []

    @tool
    async def measure() -> int:
        """Measure."""
        ran.append(1)
        return len(ran)

    scores = PaidModel("score: 0.1", "measure again", "score: 1.0")
    model = PaidModel(_call("measure"), "one", _call("measure"), "two")
    agent = Agent(
        "x", model=model, tools=[measure], max_turns=2, runtime=SqliteRuntime(tmp_path / "j.db"),
        architecture=Reflexion(evaluator_model=scores, reflector_model=scores),
    )
    assert (await agent.run("q")).output == "two"
    assert len(ran) == 2
    assert model.seen[-1][-1].content == "2"


async def test_actor_critic_returns_the_best_draft() -> None:
    verdict = '{{"score": {}, "issues": ["x"], "summary": ""}}'.format
    agent = _agent(
        "x",
        architecture=ActorCritic(
            actor=_agent("d1", "d2", "d3"),
            critic=_agent(verdict(0.3), verdict(0.8), verdict(0.4)),
            max_rounds=3,
        ),
    )
    assert (await agent.run("q")).output == "d2"


# --- definitions ------------------------------------------------------------------------


async def test_a_typed_handoff_shows_nested_fields() -> None:
    class Address(BaseModel):
        city: str

    class Transfer(BaseModel):
        address: Address

    model = PaidModel("done")
    team = Team.swarm(
        agents={"a": Agent("a", model=model), "b": Handoff(_agent("b"), input_type=Transfer)},
        entry_agent="a", model="echo",
    )
    await team.run("q")
    (schema,) = [t.input_schema for t in model.tools if "b" in t.name]
    ref = schema["properties"]["address"]["$ref"]
    assert "city" in schema["$defs"][ref.rsplit("/", 1)[-1]]["properties"]


@tool(destructive=True)
async def wipe() -> str:
    """Wipe."""
    return "gone"


def _builders() -> list[Callable[..., Agent]]:
    def router(worker: Agent, **kwargs: Any) -> Agent:
        return Team.router([RouterRoute("ops", worker, "ops")], model="echo", **kwargs)

    def supervisor(worker: Agent, **kwargs: Any) -> Agent:
        return Team.supervisor({"ops": worker}, model="echo", **kwargs)

    return [router, supervisor]


@pytest.mark.parametrize("build", _builders())
def test_a_guarded_team_warns_about_an_unguarded_worker(build: Callable[..., Agent]) -> None:
    async def approve(call: Any, user_id: Any = None) -> bool:
        return True

    with pytest.warns(UserWarning, match=r"ops \(wipe\)") as caught:
        build(_agent("x", tools=[wipe]), permissions=StandardPermissions())
    assert len(caught) == 1 and caught[0].filename == __file__
    with pytest.warns(UserWarning, match=r"ops \(wipe\)"):
        build(_agent("x", tools=[wipe]), approval_handler=approve)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        build(_agent("x", tools=[wipe]))  # nothing guarded: nothing implied
        build(_agent("x", tools=[noop]), permissions=StandardPermissions())
        build(
            _agent("x", tools=[wipe], permissions=StandardPermissions()),
            permissions=StandardPermissions(),
        )


@pytest.mark.parametrize("wrap", [SelfRefine, Reflexion])
async def test_wrapped_teams_show_their_workers(wrap: Any) -> None:
    arch = wrap(base=Supervisor(workers={"w": _agent("x", instructions="the worker")}))
    assert list(arch.declared_workers()) == ["w"]
    graph = await build_graph(_agent("x", architecture=arch))
    assert any("the worker" in n.label for n in graph.nodes)
    assert any(e.label == "delegate: w" for e in graph.edges)
