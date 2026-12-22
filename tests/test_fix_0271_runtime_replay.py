"""0.28.0: journaled results replay only for the same request, and
``Agent.resume`` continues the interrupted task."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import anyio
import pytest

from loomflow import Agent, RunContext, tool
from loomflow.agent.api import Tuning
from loomflow.architecture import MultiAgentDebate
from loomflow.core.types import Message, ModelChunk, Role, ToolCall, Usage
from loomflow.runtime import SqliteRuntime
from loomflow.security import StandardPermissions
from loomflow.workflow import pause_for_approval

pytestmark = pytest.mark.anyio

Reply = tuple[str, list[tuple[str, dict[str, Any]]]]


class FnModel:
    """A model whose reply is computed from the messages it is sent."""

    name = "fn"

    def __init__(self, fn: Callable[[list[Message]], Reply]) -> None:
        self.fn = fn
        self.seen: list[list[Message]] = []

    async def complete(self, messages: list[Message], **_: Any) -> Any:
        self.seen.append(list(messages))
        text, calls = self.fn(messages)
        return (
            text,
            [ToolCall(tool=t, args=a) for t, a in calls],
            Usage(input_tokens=1, output_tokens=1),
            "stop",
        )

    async def stream(self, messages: list[Message], **kwargs: Any) -> AsyncIterator[ModelChunk]:
        text, calls, usage, finish = await self.complete(messages, **kwargs)
        if text:
            yield ModelChunk(kind="text", text=text)
        for call in calls:
            yield ModelChunk(kind="tool_call", tool_call=call)
        yield ModelChunk(kind="finish", usage=usage, finish_reason=finish)


def _this_run(messages: list[Message]) -> list[str]:
    """The tool results since the last user message."""
    last = max(i for i, m in enumerate(messages) if m.role == Role.USER)
    return [str(m.content) for m in messages[last:] if m.role == Role.TOOL]


class World:
    """An agent that refunds ann and says so; its second model call
    fails while ``down`` is set. Every agent is a fresh process's: new
    memory, new runtime on the same file."""

    def __init__(self, db: Path) -> None:
        self.db = db
        self.refunds: list[str] = []
        self.down = True

    def agent(self, **kwargs: Any) -> Agent:
        @tool
        async def refund(customer: str) -> str:
            """Refund a customer."""
            self.refunds.append(customer)
            return f"refund-{len(self.refunds)}"

        def reply(messages: list[Message]) -> Reply:
            done = _this_run(messages)
            if not done:
                return "", [("refund", {"customer": "ann"})]
            if self.down:
                raise RuntimeError("model down")
            return done[-1], []

        self.model = FnModel(reply)
        return Agent(
            "x", model=self.model, tools=[refund], runtime=SqliteRuntime(self.db), **kwargs
        )

    async def crash(self, prompt: str = "refund ann", **kwargs: Any) -> None:
        with pytest.raises(RuntimeError, match="model down"):
            await self.agent().run(prompt, session_id="s", **kwargs)
        self.down = False


async def test_a_new_prompt_never_sees_a_failed_runs_results(tmp_path: Path) -> None:
    world = World(tmp_path / "j.db")
    await world.crash()
    out = await world.agent().run("refund ann again, for the other order", session_id="s")
    assert world.refunds == ["ann", "ann"]
    assert out.output == "refund-2"


async def test_the_same_prompt_after_a_crash_replays_what_finished(tmp_path: Path) -> None:
    world = World(tmp_path / "j.db")
    await world.crash()
    out = await world.agent().run("refund ann", session_id="s")
    assert (world.refunds, out.output) == (["ann"], "refund-1")
    # It finished: the same prompt again is a new request.
    out = await world.agent().run("refund ann", session_id="s")
    assert (world.refunds, out.output) == (["ann", "ann"], "refund-2")


async def test_the_same_prompt_does_not_replay_across_a_later_finished_run(tmp_path: Path) -> None:
    world = World(tmp_path / "j.db")
    await world.crash()
    await world.agent().run("refund ann for order 2", session_id="s")
    await world.agent().run("refund ann", session_id="s")
    assert len(world.refunds) == 3


async def test_a_different_idempotency_key_is_a_different_request(tmp_path: Path) -> None:
    world = World(tmp_path / "j.db")
    await world.crash(idempotency_key="order-1")
    out = await world.agent().run("refund ann", session_id="s", idempotency_key="order-2")
    assert (world.refunds, out.output) == (["ann", "ann"], "refund-2")
    out = await world.agent().run("refund ann", session_id="s", idempotency_key="order-1")
    assert (len(world.refunds), out.output) == (2, "refund-1")


async def test_a_journal_from_0_27_0_is_never_replayed_wrongly(tmp_path: Path) -> None:
    """0.27.0 kept a crashed run's steps without saying for which prompt."""
    world = World(tmp_path / "j.db")
    await world.crash()
    # Write the journal the way 0.27.0 did: unprefixed keys, no record.
    import sqlite3

    with sqlite3.connect(world.db) as conn:
        for table in ("journal_steps", "journal_streams"):
            conn.execute(
                f"UPDATE {table} SET step_name = substr(step_name, 1, instr(step_name, '#') - 1) "
                "WHERE instr(step_name, '#') > 0"
            )
        conn.execute("DELETE FROM journal_steps WHERE step_name LIKE '\\_\\_%' ESCAPE '\\'")
        conn.execute(
            "INSERT INTO journal_steps (session_id, step_name, value, created_at) "
            "SELECT session_id, '__last_run_epoch__', '0', created_at FROM journal_steps LIMIT 1"
        )
    out = await world.agent().run("refund ann for order 2", session_id="s")
    assert (world.refunds, out.output) == (["ann", "ann"], "refund-2")


async def test_a_finished_debate_is_not_replayed(tmp_path: Path) -> None:
    """The host model never runs a journaled step of its own here."""
    asked: list[str] = []

    @tool
    async def look() -> str:
        """Look something up."""
        asked.append("x")
        return "seen"

    def host() -> Agent:
        runtime = SqliteRuntime(tmp_path / "j.db")

        def reply(messages: list[Message]) -> Reply:
            return ("done", []) if _this_run(messages) else ("", [("look", {})])

        def member() -> Agent:
            return Agent("d", model=FnModel(reply), tools=[look], runtime=runtime)

        judge = Agent("j", model=FnModel(lambda _: ("verdict", [])), runtime=runtime)
        return Agent(
            "h",
            model="echo",
            runtime=runtime,
            architecture=MultiAgentDebate(
                debaters=[member(), member()], judge=judge, rounds=1, convergence_check=False
            ),
        )

    await host().run("go", session_id="s")
    first = len(asked)
    await host().run("something else", session_id="s")
    assert len(asked) == 2 * first


_TWO = """
import sys, anyio
from pathlib import Path
sys.path.insert(0, {tests!r})
from test_fix_0271_runtime_replay import FnModel, _this_run
from loomflow import Agent, tool
from loomflow.runtime import SqliteRuntime

here = Path({here!r})
me, prompt = sys.argv[1], sys.argv[2]

@tool
async def ticket() -> str:
    "Open a ticket."
    return "ticket-by-" + me

@tool
async def hold() -> str:
    "Wait for the other process."
    (here / ("holding-" + me)).touch()
    while me == "a" and not (here / "b-done").exists():
        await anyio.sleep(0.02)
    return "held"

def reply(messages):
    got = _this_run(messages)
    return [("", [("ticket", {{}})]), ("", [("hold", {{}})])][len(got)] if len(got) < 2 else (got[0], [])

agent = Agent("x", model=FnModel(reply), tools=[ticket, hold], runtime=SqliteRuntime(here / "j.db"))
print(anyio.run(lambda: agent.run(prompt, session_id="s")).output, flush=True)
"""


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX process probing")
@pytest.mark.parametrize("prompt_b", ["another prompt", "same prompt"])
async def test_two_processes_on_one_session_do_not_share_results(
    tmp_path: Path, prompt_b: str
) -> None:
    script = tmp_path / "two.py"
    script.write_text(textwrap.dedent(_TWO.format(tests=str(Path(__file__).parent), here=str(tmp_path))))

    def start(me: str, prompt: str) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [sys.executable, str(script), me, prompt], stdout=subprocess.PIPE, text=True
        )

    a = start("a", "same prompt")
    try:
        with anyio.fail_after(30):
            while not (tmp_path / "holding-a").exists():  # noqa: ASYNC110 — another process
                await anyio.sleep(0.02)
        out_b, _ = await anyio.to_thread.run_sync(lambda: start("b", prompt_b).communicate(timeout=30))
        (tmp_path / "b-done").touch()
        out_a, _ = await anyio.to_thread.run_sync(lambda: a.communicate(timeout=30))
    finally:
        a.kill()
    assert (out_a.strip(), out_b.strip()) == ("ticket-by-a", "ticket-by-b")


_MACHINES = """
import loomflow.runtime.journaled as journaled
journaled._machine = lambda: sys.argv[3]
journaled._HEARTBEAT_S, journaled._HEARTBEAT_DEAD_S, journaled._HEARTBEAT_POLL_S = 0.1, 1.5, 0.05
"""


@pytest.mark.skipif(os.name == "nt", reason="needs SIGKILL")
@pytest.mark.parametrize("killed", [False, True])
async def test_another_machine_continues_a_dead_run_and_leaves_a_live_one(
    tmp_path: Path, killed: bool
) -> None:
    """A process id says nothing on another machine, so the same prompt
    there used to take over a run that was still going."""
    code = textwrap.dedent(_TWO.format(tests=str(Path(__file__).parent), here=str(tmp_path)))
    script = tmp_path / "two.py"
    script.write_text(code.replace("agent = Agent(", _MACHINES + "agent = Agent("))

    def start(me: str) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [sys.executable, str(script), me, "refund ann", f"machine-{me}"],
            stdout=subprocess.PIPE,
            text=True,
        )

    a = start("a")
    try:
        with anyio.fail_after(30):
            while not (tmp_path / "holding-a").exists():  # noqa: ASYNC110 — another process
                await anyio.sleep(0.02)
        if killed:
            a.kill()
            a.wait()
        out_b, _ = await anyio.to_thread.run_sync(lambda: start("b").communicate(timeout=30))
        (tmp_path / "b-done").touch()
        if killed:
            # A retry after a crash: the ticket isn't opened again.
            assert out_b.strip() == "ticket-by-a"
        else:
            out_a, _ = await anyio.to_thread.run_sync(lambda: a.communicate(timeout=30))
            assert (out_a.strip(), out_b.strip()) == ("ticket-by-a", "ticket-by-b")
    finally:
        a.kill()


async def test_another_machine_continues_a_failed_run_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that ended with an error says so: nobody waits for its
    heartbeat to stop."""
    from loomflow.runtime import journaled

    world = World(tmp_path / "j.db")
    await world.crash()
    monkeypatch.setattr(journaled, "_machine", lambda: "elsewhere")
    with anyio.fail_after(5):  # the wait is 15 s
        result = await world.agent().run("refund ann", session_id="s")
    assert result.output == "refund-1" and world.refunds == ["ann"]


async def test_a_run_keeps_its_own_exception(tmp_path: Path) -> None:
    """The heartbeat's task group must not wrap what the run raises."""
    world = World(tmp_path / "j.db")
    with pytest.raises(RuntimeError, match="model down"):
        await world.agent().run("refund ann", session_id="s")
    with anyio.move_on_after(0.2) as scope:
        async with SqliteRuntime(tmp_path / "k.db").session("s"):
            await anyio.sleep(5)
    assert scope.cancelled_caught


# ---------------------------------------------------------------------------
# resume()
# ---------------------------------------------------------------------------


CHECKPOINTS = Tuning(checkpoint=True)


async def test_resume_after_a_mid_run_crash_continues_the_real_task(tmp_path: Path) -> None:
    world = World(tmp_path / "j.db")
    with pytest.raises(RuntimeError, match="model down"):
        await world.agent(tuning=CHECKPOINTS).run("refund ann", session_id="s")
    world.down = False
    agent = world.agent(tuning=CHECKPOINTS)
    metas = await agent.list_checkpoints("s")
    assert [m.turn for m in metas] == [1, 0]  # the user's message, then turn 1
    agent = world.agent(tuning=CHECKPOINTS)
    world.model.fn = lambda messages: ("ok", [])
    out = await agent.resume(session_id="s")
    sent = [str(m.content) for m in world.model.seen[0]]
    assert "refund ann" in sent and "refund-1" in sent
    assert (out.output, world.refunds) == ("ok", ["ann"])


async def test_resume_without_a_checkpoint_runs_the_last_prompt_again(tmp_path: Path) -> None:
    world = World(tmp_path / "j.db")
    await world.crash()
    out = await world.agent().resume(session_id="s")
    assert [m.content for m in world.model.seen[-1] if m.role == Role.USER] == ["refund ann"]
    assert (out.output, world.refunds) == ("refund-1", ["ann"])


@pytest.mark.parametrize("durable", [True, False])
async def test_resume_with_nothing_to_resume_says_so(tmp_path: Path, durable: bool) -> None:
    model = FnModel(lambda _: ("answered", []))
    runtime: dict[str, Any] = {"runtime": SqliteRuntime(tmp_path / "j.db")} if durable else {}
    with pytest.raises(Exception, match="nothing to resume"):
        await Agent("x", model=model, **runtime).resume(session_id="never")
    assert model.seen == []


async def test_a_resumed_run_that_finishes_is_finished_for_its_own_prompt(tmp_path: Path) -> None:
    world = World(tmp_path / "j.db")
    await world.crash()
    await world.agent().resume("carry on", session_id="s")
    await world.agent().run("refund ann", session_id="s")
    assert len(world.refunds) == 2


async def test_resume_reads_the_user_from_the_context(tmp_path: Path) -> None:
    world = World(tmp_path / "j.db")
    world.down = False
    await world.agent(tuning=CHECKPOINTS).run("refund ann", session_id="s", user_id="ann")
    agent = world.agent(tuning=CHECKPOINTS)
    world.model.fn = lambda _: ("ok", [])
    await agent.resume("and now?", session_id="s", context=RunContext(user_id="ann"))
    assert "refund-1" in [str(m.content) for m in world.model.seen[0]]


async def test_a_run_resumed_from_a_checkpoint_can_pause_for_approval(tmp_path: Path) -> None:
    paid: list[int] = []

    @tool(destructive=True)
    async def pay(amount: int) -> str:
        """Pay."""
        paid.append(amount)
        return "paid"

    def reply(messages: list[Message]) -> Reply:
        if not any(m.content == "now pay" for m in messages):
            return "ready", []
        return ("done", []) if _this_run(messages) else ("", [("pay", {"amount": 5})])

    def agent() -> Agent:
        return Agent(
            "x",
            model=FnModel(reply),
            tools=[pay],
            runtime=SqliteRuntime(tmp_path / "j.db"),
            permissions=StandardPermissions(),
            approval_handler=pause_for_approval,
            tuning=CHECKPOINTS,
        )

    await agent().run("get ready", session_id="s")
    paused = await agent().resume("now pay", session_id="s")
    assert paused.paused and [r.tool for r in paused.requests] == ["pay"] and paid == []
    done = await agent().resume(session_id="s", answer="allow")
    assert (done.output, done.paused, paid) == ("done", False, [5])


async def test_concurrent_recovery_runs_the_replay_once(tmp_path: Path) -> None:
    """Two retries of one crashed run at once: one continues it, and
    the other is a run of its own."""
    world = World(tmp_path / "j.db")
    await world.crash()
    outputs: list[str] = []

    def retry() -> None:
        agent = world.agent()

        async def go() -> None:
            outputs.append((await agent.run("refund ann", session_id="s")).output)

        anyio.run(go)

    threads = [threading.Thread(target=retry) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        await anyio.to_thread.run_sync(t.join)
    # Never one result handed to both while both were going, and never
    # a lost one; if the first finished before the second began, the
    # second is a new request.
    assert sorted(outputs) == ["refund-1", "refund-2"]
    assert len(world.refunds) == 2
