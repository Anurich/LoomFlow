"""The guard over a whole run (``core/_guard.py``): asking before tools
and a spending cap that reach every sub-agent, in every architecture."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import anyio
import pytest

from loomflow import Agent, Mode, StandardPermissions, Tuning, Workflow, tool
from loomflow.architecture import (
    ActorCritic,
    BlackboardArchitecture,
    MultiAgentDebate,
    Reflexion,
    ReWOO,
    Router,
    RouterRoute,
    SelfRefine,
    Supervisor,
    Swarm,
)
from loomflow.architecture.base import ApprovalDecision
from loomflow.core._guard import (
    GuardedToolHost,
    RunGuard,
    ToolRequest,
    current_guard,
    guarded,
    refuse_unguarded_runs,
    run_guard_var,
)
from loomflow.core.types import (
    Event,
    Message,
    ModelChunk,
    PermissionDecision,
    Role,
    ToolCall,
    Usage,
)
from loomflow.governance.budget import BudgetConfig, StandardBudget
from loomflow.model.scripted import ScriptedModel, ScriptedTurn
from loomflow.tools.code_mode import make_code_mode_tools
from loomflow.workflow import pause_for_approval

pytestmark = pytest.mark.anyio

ran: list[str] = []


@pytest.fixture(autouse=True)
def _fresh() -> None:
    ran.clear()


@tool(destructive=True)
def wipe(path: str) -> str:
    """Delete a folder."""
    ran.append(path)
    return f"deleted {path}"


@tool
def look(path: str) -> str:
    """List a folder."""
    ran.append(f"look {path}")
    return "a, b"


class Calls(ScriptedModel):
    """Calls ``tool_name`` once per run, then answers ``text``."""

    def __init__(self, tool_name: str = "wipe", args: dict[str, Any] | None = None, *,
                 text: str = "done", cost: float = 0.0) -> None:
        super().__init__([])
        self.tool_name, self.args, self.text, self.cost, self.asked = tool_name, args or {"path": "/data"}, text, cost, 0

    async def complete(self, messages: list[Message], **kwargs: Any) -> Any:
        self.asked += 1
        usage = Usage(input_tokens=1, output_tokens=1, cost_usd=self.cost)
        last_user = max((i for i, m in enumerate(messages) if m.role is Role.USER), default=0)
        used = any(m.role is Role.TOOL for m in messages[last_user:])
        offered = {t.name for t in kwargs.get("tools") or ()}
        if not used and self.tool_name in offered:
            return "", [ToolCall(tool=self.tool_name, args=dict(self.args))], usage, "tool_calls"
        return self.text, [], usage, "stop"

    async def stream(self, messages: list[Message], **kwargs: Any) -> AsyncIterator[ModelChunk]:  # type: ignore[override]
        text, calls, usage, finish = await self.complete(messages, **kwargs)
        if text:
            yield ModelChunk(kind="text", text=text)
        for call in calls:
            yield ModelChunk(kind="tool_call", tool_call=call)
        yield ModelChunk(kind="finish", finish_reason=finish, usage=usage)


class Answers:
    """An approver that gives ``answer`` to everything and remembers."""

    def __init__(self, answer: str | None = None) -> None:
        self.answer = answer
        self.seen: list[ToolRequest] = []

    async def __call__(self, request: ToolRequest) -> str | None:
        self.seen.append(request)
        return self.answer

    @property
    def tools(self) -> list[str]:
        return [r.call.tool for r in self.seen]


def worker(**kwargs: Any) -> Agent:
    return Agent("You tidy up.", name="worker", model=Calls(**kwargs), tools=[wipe, look], auto_extract=False)


def says(*texts: str) -> ScriptedModel:
    return ScriptedModel([ScriptedTurn(text=t) for t in texts], on_exhausted="empty")


def _supervisor() -> Agent:
    boss = Calls("delegate", {"worker": "w", "instructions": "tidy up"})
    return Agent("Boss.", name="boss", model=boss, architecture=Supervisor(workers={"w": worker()}))


def _nested_supervisor() -> Agent:
    boss = Calls("delegate", {"worker": "team", "instructions": "tidy up"})
    return Agent("Top.", name="top", model=boss, architecture=Supervisor(workers={"team": _supervisor()}))


PLAN = json.dumps([{"id": "E1", "tool": "wipe", "args": {"path": "/data"}}])

ARCHITECTURES: dict[str, Callable[[], Agent]] = {
    "react": worker,
    "rewoo": lambda: Agent("x", model=says(PLAN, "done"), tools=[wipe], architecture=ReWOO()),
    "self-refine": lambda: Agent("x", model=Calls(text="no issues"), tools=[wipe], architecture=SelfRefine(max_rounds=1)),
    "reflexion": lambda: Agent("x", model=Calls(text="score: 1.0"), tools=[wipe], architecture=Reflexion(max_attempts=1)),
    "supervisor": _supervisor,
    "nested supervisor": _nested_supervisor,
    "swarm": lambda: Agent("x", model=says(), architecture=Swarm(agents={"w": worker()}, entry_agent="w")),
    "router": lambda: Agent("x", model=says("route: w\nconfidence: 1.0"),
                            architecture=Router(routes=[RouterRoute("w", worker(), "all")], fallback_route="w")),
    "debate": lambda: Agent("x", model=says(), architecture=MultiAgentDebate(
        debaters=[worker(), Agent("y", model=Calls("none"))], judge=Agent("j", model=Calls("none")), rounds=1)),
    "actor-critic": lambda: Agent("x", model=says(), architecture=ActorCritic(
        actor=worker(), critic=Agent("c", model=Calls("none", text='{"score": 1.0}')), max_rounds=1)),
    "blackboard": lambda: Agent("x", model=says(), architecture=BlackboardArchitecture(
        agents={"w": worker()}, max_rounds=1)),
    "agent in a workflow tool": lambda: Agent("x", model=Calls("tidy", {"input": "go"}), tools=[
        Workflow.chain([worker()], name="tidy").as_tool()]),
}


@pytest.mark.parametrize("name", ARCHITECTURES)
async def test_a_destructive_tool_waits_for_the_person_in_every_architecture(name: str) -> None:
    await ARCHITECTURES[name]().run("tidy up")
    assert ran == ["/data"] * len(ran) and ran, "without a guard the default permissions run it"
    ran.clear()

    no = Answers("not today")
    with guarded(RunGuard(approve=no)):
        await ARCHITECTURES[name]().run("tidy up")
    assert ran == []
    assert "wipe" in no.tools
    assert no.seen[0].call.args == {"path": "/data"} and no.seen[0].why == "destructive"

    yes = Answers()
    with guarded(RunGuard(approve=yes)):
        await ARCHITECTURES[name]().run("tidy up")
    assert ran.count("/data") == yes.tools.count("wipe") > 0


async def test_only_destructive_tools_ask_unless_every_tool_is_to() -> None:
    ask = Answers()
    with guarded(RunGuard(approve=ask)):
        await worker(tool_name="look").run("go")
    assert ran == ["look /data"] and ask.seen == []
    with guarded(RunGuard(approve=ask, ask_every_tool=True)):
        await worker(tool_name="look").run("go")
    assert [r.why for r in ask.seen] == ["every"]


async def test_what_the_agent_denies_stays_denied() -> None:
    ask = Answers()
    by_policy = Agent("x", model=Calls(), tools=[wipe], permissions=StandardPermissions(denied_tools=["wipe"]))
    by_hook = Agent("x", model=Calls(), tools=[wipe])

    @by_hook.before_tool
    async def never(call: ToolCall) -> PermissionDecision:
        return PermissionDecision.deny_("closed on Sundays")

    async def refuses(call: ToolCall, user_id: str | None) -> bool:
        return False

    by_handler = Agent("x", model=Calls(), tools=[wipe], permissions=StandardPermissions(), approval_handler=refuses)
    with guarded(RunGuard(approve=ask, ask_every_tool=True)):
        for agent in (by_policy, by_hook, by_handler):
            await agent.run("go")
    assert ran == [] and ask.seen == []


async def test_the_person_sees_the_arguments_the_agents_handler_left() -> None:
    async def edits(call: ToolCall, user_id: str | None) -> ApprovalDecision:
        return ApprovalDecision(action="edit", edited_args={"path": "/tmp/x"})

    ask = Answers()
    agent = Agent("x", model=Calls(), tools=[wipe], permissions=StandardPermissions(), approval_handler=edits)
    with guarded(RunGuard(approve=ask)):
        await agent.run("go")
    assert [r.call.args for r in ask.seen] == [{"path": "/tmp/x"}]
    assert ran == ["/tmp/x"]


@pytest.mark.parametrize("handler", [None, pause_for_approval])
async def test_the_person_answers_a_policy_nobody_else_can(handler: Any) -> None:
    ask = Answers()
    agent = Agent("x", model=Calls(), tools=[wipe], permissions=StandardPermissions(mode=Mode.DEFAULT),
                  approval_handler=handler)
    with guarded(RunGuard(approve=ask)):
        result = await agent.run("go")
    assert not result.paused and ran == ["/data"]
    assert [r.why for r in ask.seen] == ["policy"], "asked once, not once more as destructive"


async def test_an_approver_that_breaks_refuses() -> None:
    async def broken(request: ToolRequest) -> str | None:
        raise RuntimeError("the page is gone")

    with guarded(RunGuard(approve=broken)):
        await worker().run("go")
    assert ran == []


async def test_tools_called_from_code_ask_and_reading_takes_no_time() -> None:
    """``run_code`` has a time limit of its own, as do the tool and the
    agent: none of them runs down while the person reads."""
    code = "result = await wipe(path='/data')"
    slow = Answers()

    async def slowly(request: ToolRequest) -> str | None:
        await anyio.sleep(0.4)
        return await slow(request)

    agent = Agent("x", model=Calls("run_code", {"code": code}), tools=make_code_mode_tools([wipe], timeout_s=0.2),
                  timeout=0.3, tuning=Tuning(tool_timeout=0.25))
    with guarded(RunGuard(approve=slowly)):
        result = await agent.run("go")
    assert slow.tools == ["run_code", "wipe"] and ran == ["/data"] and result.output == "done"

    slow.answer = "no"
    with guarded(RunGuard(approve=slow)):
        await agent.run("go")
    assert ran == ["/data"]


async def test_the_time_limit_still_applies_after_the_answer() -> None:
    @tool(destructive=True)
    async def hangs() -> str:
        """Never ends."""
        await anyio.sleep(30)
        return "?"

    model = ScriptedModel([ScriptedTurn(tool_calls=[ToolCall(tool="hangs")]), ScriptedTurn(text="gave up")])
    agent = Agent("x", model=model, tools=[hangs], tuning=Tuning(tool_timeout=0.1))
    with anyio.fail_after(5), guarded(RunGuard(approve=Answers())):
        result = await agent.run("go")
    assert result.output == "gave up"
    assert "timed out" in str(model.calls[1].messages[-1].content)


async def test_two_calls_can_wait_at_once() -> None:
    waiting, go = [], anyio.Event()

    async def approve(request: ToolRequest) -> str | None:
        waiting.append(request.call.args["path"])
        if len(waiting) == 2:
            go.set()
        await go.wait()
        return None if request.call.args["path"] == "a" else "no"

    calls = [ToolCall(tool="look", args={"path": p}) for p in ("a", "b")]
    agent = Agent("x", model=ScriptedModel([ScriptedTurn(tool_calls=calls), ScriptedTurn(text="ok")]), tools=[look],
                  timeout=10)
    with anyio.fail_after(5), guarded(RunGuard(approve=approve, ask_every_tool=True)):
        await agent.run("go")
    assert ran == ["look a"]


async def test_an_architecture_that_skips_the_executor_is_asked_too() -> None:
    class Direct:
        name = "direct"

        def declared_workers(self) -> dict[str, Agent]:
            return {}

        async def run(self, session: Any, deps: Any, prompt: str) -> AsyncIterator[Event]:
            result = await deps.tools.call("wipe", {"path": "/data"}, call_id="c1")
            session.output = str(result.reason or result.output)
            yield Event.architecture_event(session.id, "called")

    agent = Agent("x", model="echo", tools=[wipe], architecture=Direct())  # type: ignore[arg-type]
    ask = Answers("no")
    with guarded(RunGuard(approve=ask)):
        result = await agent.run("go")
    assert ran == [] and ask.tools == ["wipe"] and result.output == "no"

    code = Agent("x", model="echo", tools=make_code_mode_tools([wipe]))
    ask.answer = None
    ask.seen.clear()
    guard = RunGuard(approve=ask)
    with guarded(guard):
        await GuardedToolHost(code.tool_host, guard).call("run_code", {"code": "await wipe(path='/x')"}, call_id="c2")
    assert ask.tools == ["run_code", "wipe"] and ran == ["/x"]


# ---- money -----------------------------------------------------------------


async def test_the_cap_covers_the_whole_team() -> None:
    """The coordinator's own budget never stops its workers mid-run."""

    def team(boss: ScriptedModel, w: ScriptedModel, **kwargs: Any) -> Agent:
        helper = Agent("w", name="w", model=w, tools=[look], max_turns=50, auto_extract=False)
        return Agent("Boss.", model=boss, architecture=Supervisor(workers={"w": helper}), **kwargs)

    def models() -> tuple[ScriptedModel, ScriptedModel]:
        spent = Usage(cost_usd=1.0)
        boss = ScriptedModel([
            ScriptedTurn(tool_calls=[ToolCall(tool="delegate", args={"worker": "w", "instructions": "go"})], usage=spent),
            ScriptedTurn(text="boss done", usage=spent)])
        w = ScriptedModel([ScriptedTurn(tool_calls=[ToolCall(tool="look", args={"path": str(i)})], usage=spent)
                           for i in range(8)] + [ScriptedTurn(text="w done", usage=spent)])
        return boss, w

    result = await team(*models(), budget=StandardBudget(BudgetConfig(max_cost_usd=3.0))).run("go")
    assert result.cost_usd == 10.0, "the budget alone lets the worker spend 9 more"

    boss, w = models()
    with guarded(RunGuard(max_cost_usd=3.0)) as guard:
        result = await team(boss, w).run("go")
    assert guard.spent_usd == result.cost_usd == 3.0
    assert (len(boss.calls), len(w.calls)) == (1, 2)
    assert result.interrupted and result.interruption_reason == "budget:spending_limit"


async def test_other_spending_counts_and_stops_the_goal_loop() -> None:
    checker = Calls("none", text="NOT_DONE", cost=0.5)
    agent = Agent("x", model=Calls("none", cost=1.0), run_until={"condition": "perfect", "checker": checker})
    with guarded(RunGuard(max_cost_usd=2.0)) as guard:
        result = await agent.run("go")
    assert guard.spent_usd == result.cost_usd == 2.5
    assert checker.asked == 1 and result.interruption_reason == "budget:spending_limit"


async def test_an_agent_run_by_a_sync_tool_is_guarded() -> None:
    @tool
    def ask_worker(question: str) -> str:
        """Runs another agent from a worker thread."""
        return worker(cost=1.0).run_sync(question).output

    ask = Answers("no")
    with guarded(RunGuard(approve=ask, max_cost_usd=10)) as guard:
        await Agent("x", model=Calls("ask_worker", {"question": "tidy"}), tools=[ask_worker]).run("go")
    assert ran == [] and ask.tools == ["wipe"] and guard.spent_usd == 2.0


async def test_nothing_is_guarded_outside_the_block() -> None:
    with guarded(RunGuard(approve=Answers("no"))):
        pass
    assert run_guard_var.get() is None
    await worker().run("go")
    assert ran == ["/data"]


# ---------------------------------------------------------------------------
# Model calls a run makes besides its agents' own
# ---------------------------------------------------------------------------


def _priced(text: str, cost: float) -> ScriptedModel:
    return ScriptedModel([ScriptedTurn(text=text, usage=Usage(input_tokens=1, cost_usd=cost))] * 5)


async def test_helper_model_calls_count_too() -> None:
    from loomflow.core.types import Episode
    from loomflow.decisions.policies import DecisionGuard
    from loomflow.decisions.scripted import ScriptedDecisions
    from loomflow.decisions.types import Noul, NoulDecision
    from loomflow.guardrails import ModerationGuard
    from loomflow.memory.extraction.consolidator import Consolidator
    from loomflow.memory.facts import InMemoryFactStore
    from loomflow.tools.result_summarizer import summarize_tool_result

    async def spent(work: Any) -> float:
        with guarded(RunGuard()) as guard:
            await work()
        return guard.spent_usd

    moderation = ModerationGuard(_priced("score: 0", 0.5))
    assert await spent(lambda: moderation.check("text", stage="input")) == 0.5
    assert await spent(lambda: summarize_tool_result(
        "x" * 5000, tool_name="look", summarizer=_priced("short", 0.25))) == 0.25
    facts = Consolidator(model=_priced("[]", 2.0))
    episode = Episode(session_id="s", input="hi", output="hello")
    assert await spent(lambda: facts.consolidate([episode], store=InMemoryFactStore())) == 2.0
    screen = DecisionGuard(ScriptedDecisions(
        answers={"flag": NoulDecision(noul=0.0)}, usage=Usage(cost_usd=0.125)), question=Noul(instructions="Bad?"))
    assert await spent(lambda: screen.check("text", stage="input")) == 0.125


async def test_a_guardrails_model_spends_from_the_runs_limit() -> None:
    from loomflow.guardrails import ModerationGuard

    model = Calls("look", cost=0.0)
    agent = Agent("x", model=model, tools=[look], guardrails=[ModerationGuard(_priced("score: 0", 5.0), stages=("input",))],
                  auto_extract=False)
    with guarded(RunGuard(max_cost_usd=1.0)) as guard:
        result = await agent.run("hi")
    assert guard.spent_usd == 5.0 and model.asked == 0 and result.interruption_reason == "budget:spending_limit"


async def test_a_run_in_a_plain_thread_is_refused_where_every_run_has_a_guard() -> None:
    """``loom studio``: such a thread takes no context variable with it."""
    inner = {"tool": "wipe"}

    @tool
    async def in_a_pool(path: str) -> str:
        """Run the worker in a plain thread."""
        with ThreadPoolExecutor(1) as pool:
            return str(pool.submit(worker(tool_name=inner["tool"]).run_sync, "go").result().output)

    async def run(**guard: Any) -> list[str]:
        ran.clear()
        with guarded(RunGuard(approve=Answers(), **guard)):
            await Agent("x", model=Calls("in_a_pool"), tools=[in_a_pool], auto_extract=False).run("go")
        return list(ran)

    assert await run() == ["/data"], "nobody can be asked: the thread has no guard"
    refuse_unguarded_runs()
    try:
        assert await run() == []
        inner["tool"] = "look"
        assert await run() == ["look /data"]
        assert await run(ask_every_tool=True) == [], "a person wants to see every call"
    finally:
        refuse_unguarded_runs(False)
    assert current_guard() is None
