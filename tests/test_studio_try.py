"""Running agents from Studio: evals under the guard, "Run again",
"Change and run again" and the "Try it" chat."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from pathlib import Path
from typing import Any

import anyio
import pytest

import loomflow.studio as studio
from loomflow import (
    Agent,
    Mode,
    StandardPermissions,
    Tuning,
    Workflow,
    get_run_context,
    pause_for_approval,
    tool,
)
from loomflow.architecture import Supervisor
from loomflow.core.errors import AuthenticationError, ConfigError, RateLimitError
from loomflow.core.types import ToolCall, Usage
from loomflow.eval import Contains, EvalHarness
from loomflow.eval.dataset import Case, Dataset
from loomflow.memory import InMemoryMemory
from loomflow.model.scripted import ScriptedModel, ScriptedTurn
from loomflow.studio import _evals
from loomflow.studio._recorder import Recorder
from loomflow.studio.web import create_app

from .test_studio import _clean_studio, _dataset, _finished, _get, _spans, _token, _traces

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


async def test_an_eval_runs_only_the_destructive_tools_you_were_shown(tmp_path: Path) -> None:
    """An agent inside a tool can have some that the check page can't know."""
    db = tmp_path / "s.db"
    dataset_id = await _dataset(db)

    @tool(destructive=True)
    def tidy(path: str) -> str:
        """Tidy a folder."""
        ran.append(f"tidy {path}")
        return "tidied"

    turns = [t for _ in range(2) for t in (call("wipe", path="/data"), "done")]
    inside = Workflow.chain([Agent("w", name="w", model=model(*turns), tools=[wipe], auto_extract=False)], name="sub")
    turns = [t for _ in range(2) for t in (call("tidy", path="/tmp"), call("sub", input="go"), "refunded")]
    app = create_app(db, agents=[solo(*turns, tools=[tidy, inside.as_tool()], auto_extract=False)])
    _, _, body = await _get(app, "/evals/new")
    form = {"token": _token(body), "agent": "solo", "dataset": dataset_id, "metrics": "contains", "concurrency": "1"}
    status, _, body = await _get(app, "/evals", "POST", form=form)
    assert status != 303 and "tidy" in body and "wipe" not in body and ran == []
    status, headers, _ = await _get(app, "/evals", "POST", form={**form, "checked": "1", "tools_ok": "1"})
    assert status == 303
    await _finished(db, headers["location"].rsplit("/", 1)[1])
    assert ran == ["tidy /tmp", "tidy /tmp"]


# ---------------------------------------------------------------------------
# The chat
# ---------------------------------------------------------------------------


class Page:
    """A browser tab on one app."""

    def __init__(self, app: Any) -> None:
        self.app, self.token, self.at, self.body, self.status = app, "", "", "", 0

    async def get(self, path: str) -> str:
        self.status, _, self.body = await _get(self.app, path)
        self.at = path
        if 'name="token"' in self.body:
            self.token = _token(self.body)
        return self.body

    async def post(self, path: str, **form: Any) -> str:
        headers = form.pop("headers", None)
        self.status, sent, self.body = await _get(
            self.app, path, "POST", form={"token": self.token, **form}, headers=headers)
        if self.status == 303:
            self.status, self.at = 303, sent["location"]
        return self.at

    async def until(self, what: str, path: str | None = None, *, gone: bool = False) -> str:
        """The page once it says ``what`` (or no longer does)."""
        with anyio.fail_after(5):
            while (what in await self.get(path or self.at)) is gone:  # noqa: ASYNC110
                await anyio.sleep(0.01)
        return self.body

    async def done(self) -> str:
        """The page once nothing runs."""
        return await self.until("data-live", gone=True)

    def approval(self, nth: int = 0) -> str:
        return re.findall(r'action="(/try/\w+/approvals/\w+)"', self.body)[nth * 2]


async def _try(app: Any, agent: str, message: str = "go", **form: Any) -> Page:
    page = Page(app)
    await page.get(f"/try?agent={agent}")
    await page.post("/try", agent=agent, message=message, **{"limit": "1", **form})
    assert page.status == 303, page.body
    return page


def _live(app: Any) -> Any:
    """The app's :class:`~loomflow.studio._live.Live`."""
    return next(c.cell_contents for c in app.__closure__ if type(c.cell_contents).__name__ == "Live")


def solo(*turns: Any, tools: Any = (look, wipe), **kwargs: Any) -> Agent:
    cost = kwargs.pop("cost", 0.0)
    return Agent("You help.", name="solo", model=model(*turns, cost=cost), tools=list(tools), **kwargs)


async def test_a_chat_from_the_first_message_to_the_recorded_runs(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    app = create_app(db, agents=[solo(call("look", path="/<b>"), "**two** files", "and a third")])
    page = Page(app)
    # No file yet, and the agent never ran: it can still be reached.
    assert 'href="/try?agent=solo"' in await page.get("/traces")
    body = await page.get("/try?agent=solo")
    assert "Waits for your OK each time: <span class=\"mono\">wipe</span>" in body and "really written" in body
    page = await _try(app, "solo", "what's in <i>there</i>?")
    body = await page.done()
    assert "what&#x27;s in &lt;i&gt;there&lt;/i&gt;?" in body and "<i>there" not in body
    assert "<strong>two</strong> files" in body and "/&lt;b&gt;" in body and ran == ["look /<b>"]
    await page.post(page.at + "/messages", message="more?", turn="1")
    assert "and a third" in await page.done()
    runs = _traces(db)
    assert [r["input"] for r in runs] == ["what's in <i>there</i>?", "more?"]
    assert len({r["session_id"] for r in runs}) == 1 and runs[0]["user_id"].startswith("__studio__:")
    assert f'/traces/{runs[1]["trace_id"]}' in page.body
    assert (await _get(app, f"/traces/{runs[1]['trace_id']}"))[0] == 200


async def test_a_destructive_tool_of_a_worker_waits_for_an_answer(tmp_path: Path) -> None:
    nasty = "/a\u202egnp.exe"
    worker = Agent("w", name="w", tools=[look, wipe], auto_extract=False,
                   model=model([call("look", path="1"), call("wipe", path=nasty)], "w done"))
    app = create_app(tmp_path / "s.db", agents=[team(model(call("delegate", worker="w", instructions="go"), "all done"), worker)])
    page = await _try(app, "boss")
    body = await page.until("wants to run")
    assert "<strong>w</strong> wants to run" in body and "marked destructive" in body
    assert "/a\\u202egnp.exe" in body and "\u202e" not in body, "what doesn't show is written out"
    assert ran == ["look 1"]
    await page.post(page.approval(), decision="approve")
    assert "all done" in await page.done()
    assert ran == ["look 1", f"wipe {nasty}"] and "You approved" in page.body


async def test_refusing_tells_the_agent_why(tmp_path: Path) -> None:
    agent = solo(call("wipe", path="x"), "ok, I won't")
    page = await _try(create_app(tmp_path / "s.db", agents=[agent]), "solo")
    await page.until("wants to run")
    await page.post(page.approval(), decision="refuse", reason="not that one")
    assert "ok, I won&#x27;t" in await page.done() and ran == []
    assert "not that one" in str(agent.model.calls[-1].messages)  # type: ignore[attr-defined]


async def test_asking_about_every_tool_and_then_no_more(tmp_path: Path) -> None:
    agent = solo(call("look", path="1"), call("look", path="2"), call("wipe", path="3"), "done")
    page = await _try(create_app(tmp_path / "s.db", agents=[agent]), "solo", ask_all="1")
    body = await page.until("wants to run")
    assert "You asked to approve every tool call" in body and ran == []
    await page.post(page.approval(), decision="approve_rest")
    body = await page.until("marked destructive")
    assert ran == ["look 1", "look 2"], "a destructive one still asks"
    await page.post(page.approval(), decision="approve")
    assert "done" in await page.done() and ran[-1] == "wipe 3"


async def test_answers_that_come_twice_or_too_late(tmp_path: Path) -> None:
    app = create_app(tmp_path / "s.db", agents=[solo(call("wipe", path="x"), "done")])
    page = await _try(app, "solo")
    chat = page.at
    await page.until("wants to run")
    ask = page.approval()
    # Nonsense, a made-up call, and a made-up conversation.
    await page.post(ask, decision="maybe")
    assert page.status == 400
    await page.post(ask[:-4] + "0000", decision="approve")
    assert page.status == 404
    await page.post("/try/abc/approvals/def", decision="approve")
    assert page.status == 404 and ran == []
    # Two tabs: both approve, then one refuses.
    await page.post(ask, decision="approve")
    assert page.status == 303
    await page.post(ask, decision="approve")
    assert page.status == 303
    await page.post(ask, decision="refuse")
    assert page.status == 409 and "already approved, so it ran" in page.body
    await page.done()
    assert ran == ["wipe x"] and page.at == chat


async def test_stopping_while_it_waits_for_an_answer(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    app = create_app(db, agents=[solo(call("wipe", path="x"), "done", "second")])
    page = await _try(app, "solo")
    chat = page.at
    await page.until("wants to run")
    ask = page.approval()
    await page.post(chat + "/stop", turn="7")  # a click meant for another message
    assert "wants to run" in await page.get(chat)
    await page.post(chat + "/stop", turn="1")
    assert "You stopped it." in await page.done() and "wants to run" not in page.body
    await page.post(ask, decision="approve")
    assert page.status == 409 and "stopped before you answered" in page.body and ran == []
    await page.post(chat + "/stop", turn="1")
    assert page.status == 303, "stopping twice is harmless"
    assert _traces(db)[0]["status"] != "ok"
    # The conversation goes on.
    await page.post(chat + "/messages", message="again", turn="1")
    assert page.status == 303
    await page.done()
    assert "#t-2" not in page.body and 'id="t-2"' in page.body


async def test_two_tabs_send_one_message(tmp_path: Path) -> None:
    app = create_app(tmp_path / "s.db", agents=[solo(call("wipe", path="x"), "done", "second")])
    page = await _try(app, "solo")
    chat = page.at
    await page.until("wants to run")
    await page.post(chat + "/messages", message="keep <me>", turn="1")
    assert page.status == 409 and "still working" in page.body and "keep &lt;me&gt;</textarea>" in page.body
    await page.get(chat)
    await page.post(page.approval(), decision="approve")
    page.at = chat
    await page.done()
    await page.post(chat + "/messages", message="keep me", turn="0")
    assert page.status == 409 and "another tab" in page.body and "keep me</textarea>" in page.body
    assert page.body.count('class="turn panel"') == 1
    await page.post(chat + "/messages", message="  ", turn="1")
    assert page.status == 400


async def test_what_you_type_outlives_a_page_without_scripts(tmp_path: Path) -> None:
    app = create_app(tmp_path / "s.db", agents=[solo(call("look", path="1"), call("wipe", path="x"), "done")])
    page = await _try(app, "solo", ask_all="1")
    body = await page.until("wants to run")
    # It doesn't reload while you may be writing why not, and the message
    # box (which a reload would empty) is away while the run goes.
    assert 'http-equiv="refresh"' not in body and "Look again" in body
    assert "<noscript><style>.try-composer{display:none}" in body and 'data-live="1"' in body
    parts = re.findall(r'data-part="(\w+)"', body)
    box = body.index('id="try-say"')
    assert parts == ["spent", "turns", "now", "asks", "send"]
    assert body.index('data-part="asks"') < box < body.index('data-part="send"'), "the script swaps parts, never the box"
    await page.post(page.at + "/stop", turn="1")
    assert "<noscript>" not in await page.done()


async def test_a_messages_spending_limit_covers_the_team(tmp_path: Path) -> None:
    worker = Agent("w", name="w", tools=[look], auto_extract=False, max_turns=50,
                   model=model(*[call("look", path=str(i)) for i in range(20)], "done", cost=1.0))
    app = create_app(tmp_path / "s.db", agents=[
        team(model(call("delegate", worker="w", instructions="go"), "done", cost=1.0), worker)])
    page = await _try(app, "boss", limit="$3")
    body = await page.done()
    assert "Stopped at its spending limit of $3.00" in body and len(ran) == 2
    for wrong in ("0", "-1", "nan", "inf", "lots"):
        await page.post("/try", agent="boss", message="keep this", limit=wrong)
        assert page.status == 400 and "amount above 0" in page.body and "keep this" in page.body


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------


def _users(memory: InMemoryMemory) -> set[str | None]:
    return {ep.user_id for ep in memory._episodes.values()}


async def test_a_throwaway_user_is_erased_and_a_real_one_never(tmp_path: Path) -> None:
    memory, own = InMemoryMemory(), InMemoryMemory()
    worker = Agent("w", name="w", model=model("noted", "noted"), memory=own, auto_extract=False)
    boss = team(model(call("delegate", worker="w", instructions="go"), "1", call("delegate", worker="w", instructions="go"), "2"),
                worker, memory=memory)
    app = create_app(tmp_path / "s.db", agents=[boss])
    page = await _try(app, "boss")
    chat = page.at
    await page.done()
    assert len(_users(memory)) == 1 and _users(own) == _users(memory)
    await page.post(chat + "/end")
    assert page.at == "/try?agent=boss"
    with anyio.fail_after(5):
        while memory._episodes or own._episodes:  # noqa: ASYNC110
            await anyio.sleep(0.01)
    await page.get(chat)
    assert page.status == 404 and "/threads/studio_" in page.body
    page = await _try(app, "boss", user="alice")
    assert "<strong>alice</strong>, whose memory is really written" in await page.done()
    await page.post(page.at + "/end")
    await _live(app).aclose()
    assert _users(memory) == {"alice"} == _users(own)
    # Nobody can have Studio erase a user by naming one like its own.
    await page.post("/try", agent="boss", message="x", user="__studio__:x")
    assert page.status == 400


async def test_old_conversations_make_room_and_runs_are_limited(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from loomflow.studio import _live as live_module

    monkeypatch.setattr(live_module, "MAX_KEPT", 2)
    monkeypatch.setattr(live_module, "MAX_RUNNING", 2)
    app = create_app(tmp_path / "s.db", agents=[solo("a", "b", *[call("wipe", path="x")] * 2)])
    first = await _try(app, "solo")
    await first.done()
    second = await _try(app, "solo")
    await second.done()
    third, fourth = await _try(app, "solo"), await _try(app, "solo")
    await first.get(first.at)
    assert first.status == 404
    await third.until("wants to run")
    await fourth.until("wants to run")
    await fourth.post("/try", agent="solo", message="my words", limit="1")
    assert fourth.status == 409 and "my words" in fourth.body
    await _live(app).aclose()


# ---------------------------------------------------------------------------
# What goes wrong
# ---------------------------------------------------------------------------


class Broken(ScriptedModel):
    def __init__(self, error: Exception) -> None:
        super().__init__([])
        self.error = error

    async def complete(self, *args: Any, **kwargs: Any) -> Any:
        raise self.error

    async def stream(self, *args: Any, **kwargs: Any) -> Any:
        raise self.error
        yield


@pytest.mark.parametrize(("error", "says", "hint"), [
    (AuthenticationError("401 bad key"), "refused the API key", "terminal it was started in"),
    (ConfigError("OPENAI_API_KEY is not set"), "OPENAI_API_KEY is not set", "terminal it was started in"),
    (RateLimitError("429"), "limiting how fast", "Wait a little"),
    (ImportError("No module named 'x'"), "No module named", "Install the missing package"),
    (RuntimeError("<script>x"), "RuntimeError: &lt;script&gt;x", ""),
])
async def test_a_run_that_fails_says_why(tmp_path: Path, error: Exception, says: str, hint: str) -> None:
    from loomflow.governance.retry import RetryPolicy

    agent = Agent("x", name="x", model=Broken(error), auto_extract=False, tuning=Tuning(retry_policy=RetryPolicy.disabled()))
    page = await _try(create_app(tmp_path / "s.db", agents=[agent]), "x")
    body = await page.done()
    assert says in body and hint in body and "Open run" in body


async def test_a_tool_that_needs_metadata_is_explained(tmp_path: Path) -> None:
    @tool
    def tenant() -> str:
        """Who's asking."""
        about = get_run_context().metadata
        return str(about.get("tenant_id")) + about["region"]

    page = await _try(create_app(tmp_path / "s.db", agents=[solo(call("tenant"), "hm", tools=[tenant])]), "solo")
    body = await page.done()
    assert "looked for metadata this run doesn" in body and "tenant_id" in body and "region" in body


async def test_an_agent_that_pauses_for_a_person_elsewhere(tmp_path: Path) -> None:
    # Its own handler pauses the run for someone to answer later: here
    # the person at the page answers instead.
    agent = solo(call("wipe", path="x"), "done", permissions=StandardPermissions(mode=Mode.DEFAULT),
                 approval_handler=pause_for_approval)
    page = await _try(create_app(tmp_path / "s.db", agents=[agent]), "solo")
    body = await page.until("wants to run")
    assert "permissions say to ask" in body
    await page.post(page.approval(), decision="approve")
    assert "done" in await page.done() and ran == ["wipe x"]


async def test_studio_stopping_during_a_run(tmp_path: Path) -> None:
    db, memory = tmp_path / "s.db", InMemoryMemory()
    app = create_app(db, agents=[solo("first", call("wipe", path="x"), "done", memory=memory, auto_extract=False)])
    page = await _try(app, "solo")
    chat = page.at
    await page.done()
    await page.post(chat + "/messages", message="wipe it", turn="1")
    page.at = chat
    await page.until("wants to run")
    sent: list[Any] = []
    messages = [{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}]

    async def receive() -> Any:
        return messages.pop(0)

    async def send(message: Any) -> None:
        sent.append(message["type"])

    with anyio.fail_after(5):
        await app({"type": "lifespan"}, receive, send)
    assert sent[-1] == "lifespan.shutdown.complete" and ran == [] and memory._episodes == {}
    runs = _traces(db)
    assert len(runs) == 2 and runs[1]["ended_at"] is not None and runs[1]["status"] != "running"
    # A tab left open, after Studio started again.
    await page.get(chat)
    assert page.status == 404 and "has ended" in page.body
    await page.post("/try", agent="solo", message="x", limit="1")
    assert page.status == 409, "nothing starts while it stops"


async def test_stop_ends_an_agent_that_a_blocking_tool_runs(tmp_path: Path) -> None:
    inner = Agent("i", name="inner", tools=[wipe], auto_extract=False,
                  model=model(call("wipe", path="x"), call("wipe", path="y"), "done"))
    finished = threading.Event()

    @tool
    def ask_inner() -> str:
        """Run another agent, the blocking way."""
        try:
            return str(asyncio.run(inner.run("go")).output)
        finally:
            finished.set()

    app = create_app(tmp_path / "s.db", agents=[solo(call("ask_inner"), "done", tools=[ask_inner])])
    page = await _try(app, "solo")
    await page.until("<strong>inner</strong> wants to run")
    await page.post(page.at + "/stop", turn="1")
    await page.done()
    assert await anyio.to_thread.run_sync(finished.wait, 5)
    assert ran == [] and len(inner.model.calls) == 1  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Run again
# ---------------------------------------------------------------------------


async def _recorded(db: Path, agent: Agent, *messages: str, **run: Any) -> list[str]:
    studio.enable(db, project="shop")
    for message in messages:
        await agent.run(message, **run)
    studio.flush()
    studio.disable()
    return [t["trace_id"] for t in _traces(db)]


async def test_running_a_recorded_run_again(tmp_path: Path) -> None:
    db, memory = tmp_path / "s.db", InMemoryMemory()
    long = "x" * 5000 + "end"
    agent = solo("old 1", "old 2", call("look", path="1"), "new", memory=memory, auto_extract=False)
    ids = await _recorded(db, agent, "hello", long, user_id="jean", session_id="c1")
    app = create_app(db, agents=[agent])
    page = Page(app)
    assert f'href="/traces/{ids[1]}/rerun"' in await page.get(f"/traces/{ids[1]}")
    body = await page.get(f"/traces/{ids[1]}/rerun")
    assert "message 2 of a conversation" in body and "ran for the user jean" in body and "isn&#x27;t the version" not in body
    assert long in body and "<textarea id=\"r-message\"" not in body
    assert re.search(r'name="ask_all" value="1" checked', body)
    # The message comes from the recording, whatever a form says.
    await page.post(f"/traces/{ids[1]}/rerun", message="forged", ask_all="1", limit="1",
                    instructions="You help.", model=agent.model.name)
    body = await page.until("wants to run")
    assert "forged" not in body
    await page.post(page.approval(), decision="approve")
    body = await page.done()
    new = _traces(db)[2]
    assert new["project"] == "shop" and new["session_id"] != "c1" and new["user_id"].startswith("__studio__:")
    assert json.loads(new["metadata"])["studio.rerun_of"] == ids[1] and "studio.changed" not in new["metadata"]
    assert f'/compare?a={ids[1]}&amp;b={new["trace_id"]}' in body and "on a dataset" not in body
    assert _users(memory) == {"jean"}, "the throwaway user is gone, the real one isn't"
    assert (await _get(app, f"/compare?a={ids[1]}&b={new['trace_id']}"))[0] == 200
    assert "Run again 1 time" in await page.get(f"/traces/{ids[1]}")
    assert "an earlier run</a> run again" in await page.get(f"/traces/{new['trace_id']}")


async def test_it_says_what_differs_from_the_recorded_run(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    [first] = await _recorded(db, Agent("Old words.", name="solo", model=model("a"), auto_extract=False), "y" * 40_000)
    page = Page(create_app(db, agents=[solo("b")]))
    body = await page.get(f"/traces/{first}/rerun")
    assert "isn&#x27;t the version that made this run (v1)" in body
    assert "Tools added: look, wipe. Instructions edited." in body
    assert "first 32,000 characters" in body and '<textarea id="r-message"' in body and "more characters]" not in body
    await page.post(f"/traces/{first}/rerun", message="shorter", limit="1", instructions="You help.", model="scripted")
    await page.done()
    assert _traces(db)[1]["input"] == "shorter"


async def test_text_that_wasnt_recorded_or_was_redacted_can_be_put_back(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    studio.enable(db, project="shop", capture_content=False)
    await solo("a").run("secret")
    studio.flush()
    page = Page(create_app(db, agents=[solo("b")]))
    trace_id = _traces(db)[0]["trace_id"]
    assert "wasn&#x27;t recorded" in await page.get(f"/traces/{trace_id}/rerun")
    await page.post(f"/traces/{trace_id}/rerun", message="", limit="1")
    assert page.status == 400 and "Write the message" in page.body
    studio.enable(db, project="shop", redact=lambda text: text.replace("4471", "[order]"))
    await solo("a").run("order 4471")
    studio.flush()
    trace_id = _traces(db)[1]["trace_id"]
    body = await page.get(f"/traces/{trace_id}/rerun")
    assert "removes private text" in body and "order [order]</textarea>" in body


async def test_only_loaded_agents_run_again(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    [first] = await _recorded(db, solo("a"), "hi")
    other = create_app(db, agents=[Agent("x", name="other", model="echo")])
    page = Page(other)
    assert "/rerun" not in await page.get(f"/traces/{first}")
    assert "isn&#x27;t loaded" in await page.get(f"/traces/{first}/rerun") or "isn't loaded" in page.body
    await page.get("/try?agent=other")
    await page.post(f"/traces/{first}/rerun", instructions="os.system('x')", model="echo", agent="os:system")
    assert page.status == 404
    await page.post("/try", agent="os:system", message="x")
    assert page.status == 404
    await page.post("/traces/nothere/rerun")
    assert page.status == 404
    for app in (create_app(db), create_app(db, agents=[solo("b")], read_only=True)):
        assert "/rerun" not in (await _get(app, f"/traces/{first}"))[2]
        for path in (f"/traces/{first}/rerun", "/try", "/try/abc"):
            status, _, body = await _get(app, path)
            assert status == 200 and "<form" not in body and ("--agent" in body or "read-only" in body)
        assert (await _get(app, "/try", "POST", form={"agent": "solo", "message": "x"}))[0] in (403, 405)


# ---------------------------------------------------------------------------
# Change and run again
# ---------------------------------------------------------------------------


async def test_changing_the_instructions_and_comparing(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    dataset_id = await _dataset(db)
    agent = solo("old", "new", "refunded", "duplicate", auto_extract=False)
    before = dict(vars(agent))
    [first] = await _recorded(db, agent, "hi")
    app = create_app(db, agents=[agent])
    page = Page(app)
    assert "You help.</textarea>" in await page.get(f"/traces/{first}/rerun?change=1")
    await page.post(f"/traces/{first}/rerun", instructions="You help.\r\nBe <brief>.", model="scripted", limit="1")
    body = await page.done()
    assert "You help.\nBe &lt;brief&gt;.</textarea>" in body and "Nothing was saved to your code" in body
    assert vars(agent) == before
    asked = agent.model.calls  # type: ignore[attr-defined]
    assert asked[1].messages[0].content.startswith("You help.\nBe <brief>.")
    new = _traces(db)[1]
    assert json.loads(new["metadata"])["studio.changed"] == "instructions" and new["agent_version"] == 2
    # The version nobody's code has isn't called the current one.
    agents = await page.get("/agents/solo")
    assert agents.count(">current<") == 1 and "only tried in Studio" in agents
    assert agents.index("only tried in Studio") < agents.index(">current<"), "v2, then v1"
    # On a dataset.
    again = re.search(r'action="(/try/\w+/evaluate)"', body)
    assert again is not None
    await page.post(again[1])
    assert page.at.startswith("/evals/new?agent=changed")
    assert "solo (your instructions)" in await page.get(page.at)
    key = page.at.split("agent=")[1].replace("%3A", ":")
    await page.post("/evals", agent=key, dataset=dataset_id, metrics="contains", concurrency="1", tools_ok="1")
    exp = await _finished(db, page.at.rsplit("/", 1)[1])
    assert [c["output"] for c in exp["cases"]] == ["refunded", "duplicate"]
    assert asked[2].messages[0].content.startswith("You help.\nBe <brief>.")
    assert json.loads(_traces(db)[-1]["metadata"])["studio.changed"] == "instructions"


async def test_changing_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    db = tmp_path / "s.db"
    agent = solo("old")
    [first] = await _recorded(db, agent, "hi")
    page = Page(create_app(db, agents=[agent]))
    await page.get(f"/traces/{first}/rerun")
    for wrong, says in (("no-such-model", "unknown model"), ("gpt-4o", "OPENAI_API_KEY")):
        await page.post(f"/traces/{first}/rerun", instructions="Mine", model=wrong, limit="1")
        assert page.status == 400 and says in page.body and "Mine</textarea>" in page.body
        assert '<details class="try-change" open>' in page.body
    await page.post(f"/traces/{first}/rerun", instructions="You help.", model="echo", limit="1")
    body = await page.done()
    assert 'Model: <span class="mono">scripted</span> to <span class="mono">echo' in body
    assert len(agent.model.calls) == 1  # type: ignore[attr-defined]


async def test_an_agent_without_a_name_cant_be_changed(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    agent = Agent("You help.", model=model("old", "new"))
    [first] = await _recorded(db, agent, "hi")
    page = Page(create_app(db, agents=[agent]))
    body = await page.get(f"/traces/{first}/rerun?change=1")
    assert "needs the agent to have a name" in body and 'name="instructions"' not in body
    await page.post(f"/traces/{first}/rerun", instructions="Other", model="echo", limit="1")
    await page.done()
    assert _traces(db)[1]["agent_key"] == _traces(db)[0]["agent_key"] and _traces(db)[1]["output"] == "new"


# ---------------------------------------------------------------------------
# Only this page's own forms
# ---------------------------------------------------------------------------


async def test_other_sites_cannot_run_anything(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    agent = solo("old", call("wipe", path="x"), "done")
    [first] = await _recorded(db, agent, "hi")
    app = create_app(db, agents=[agent])
    page = await _try(app, "solo")
    chat = page.at
    await page.until("wants to run")
    ask = page.approval()
    runs = len(_traces(db))
    posts = {
        "/try": {"agent": "solo", "message": "x"}, chat + "/messages": {"message": "x", "turn": "1"},
        chat + "/stop": {"turn": "1"}, chat + "/end": {}, chat + "/evaluate": {}, ask: {"decision": "approve"},
        f"/traces/{first}/rerun": {"message": "x"},
    }
    for path, form in posts.items():
        for attack in (
            {"form": form},
            {"form": {**form, "token": "wrong"}},
            {"form": {**form, "token": page.token}, "headers": {"origin": "https://evil.example", "host": "localhost"}},
            {"form": {**form, "token": page.token}, "headers": {"sec-fetch-site": "cross-site"}},
            {"form": {**form, "token": page.token}, "headers": {"host": "evil.example"}},
        ):
            status, _, _ = await _get(app, path, "POST", **attack)  # type: ignore[arg-type]
            assert status in (403, 421), (path, attack)
    assert "wants to run" in await page.get(chat) and ran == [] and len(_traces(db)) == runs
    # Reading never changes anything.
    for path in (ask, chat + "/stop", chat + "/end"):
        assert (await _get(app, path))[0] == 404
    assert "wants to run" in await page.get(chat)
    await _live(app).aclose()


async def test_a_mounted_studio_runs_agents_under_its_prefix(tmp_path: Path) -> None:
    app = create_app(tmp_path / "s.db", agents=[solo("done")])

    async def mounted(scope: Any, receive: Any, send: Any) -> None:
        await app({**scope, "root_path": "/studio", "path": "/studio" + scope["path"]}, receive, send)

    _, _, body = await _get(mounted, "/try?agent=solo")
    assert 'action="/studio/try"' in body
    status, headers, _ = await _get(mounted, "/try", "POST", form={"token": _token(body), "agent": "solo", "message": "x"})
    assert status == 303 and headers["location"].startswith("/studio/try/")
    await _live(app).aclose()


async def test_a_stopped_tool_that_goes_on_is_said_to(tmp_path: Path) -> None:
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    @tool
    def crunch() -> str:
        """Blocks."""
        started.set()
        release.wait(5)
        finished.set()
        return "crunched"

    page = await _try(create_app(tmp_path / "s.db", agents=[solo(call("crunch"), "done", tools=[crunch])]), "solo")
    assert await anyio.to_thread.run_sync(started.wait, 5)
    await page.post(page.at + "/stop", turn="1")
    body = await page.done()
    assert not finished.is_set()
    assert "crunch was running when you stopped" in body and "may still finish" in body
    assert "didn&#x27;t work" not in body and "didn't work" not in body and "cut off" in body
    release.set()
    assert await anyio.to_thread.run_sync(finished.wait, 5)


async def test_what_waited_and_what_was_refused_is_recorded(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    worker = Agent("w", name="w", tools=[wipe], auto_extract=False,
                   model=model([call("wipe", path="a"), call("wipe", path="b")], "w done"))
    app = create_app(db, agents=[team(model(call("delegate", worker="w", instructions="go"), "all done"), worker)])
    page = await _try(app, "boss")
    await page.until("/approvals/")
    trace_id = _live(app).conversations[page.at[5:]].last.trace_id
    # The run's own page says what it waits for.
    with anyio.fail_after(8):
        while "waiting for approval" not in (await _get(app, f"/traces/{trace_id}"))[2]:  # noqa: ASYNC110
            await anyio.sleep(0.05)
    await anyio.sleep(0.15)
    first = page.approval()
    await page.post(first, decision="approve")
    await page.until(first, gone=True)
    await page.until("/approvals/")
    await anyio.sleep(0.15)
    await page.post(page.approval(), decision="refuse", reason="keep b")
    assert "after waiting" in await page.done()
    steps = {s["content"]["args"]["path"]: s for s in _spans(db, trace_id) if s["name"] == "wipe"}
    assert steps["a"]["status"] == "ok" and steps["a"]["attributes"]["loom.approval"] == "approved"
    assert steps["b"]["status"] == "denied" and "keep b" in steps["b"]["content"]["reason"]
    assert steps["b"]["attributes"]["loom.approval"] == "declined"
    assert all(s["attributes"]["loom.approval.waited_ms"] >= 150 for s in steps.values())
    body = (await _get(app, f"/traces/{trace_id}?span={steps['a']['span_id']}"))[2]
    assert "Waited for approval" in body and 'class="bar waited"' in body


# ---------------------------------------------------------------------------
# Found by a safety review
# ---------------------------------------------------------------------------


async def test_a_throwaway_user_is_erased_from_an_agent_inside_a_tool(tmp_path: Path) -> None:
    own = InMemoryMemory()
    inside = Agent("w", name="w", model=model("noted"), memory=own, auto_extract=False)
    agent = solo(call("sub", input="remember 4471"), "done", tools=[Workflow.chain([inside], name="sub").as_tool()])
    app = create_app(tmp_path / "s.db", agents=[agent])
    page = await _try(app, "solo")
    await page.done()
    assert _users(own) and all(str(u).startswith("__studio__") for u in _users(own))
    await page.post(f"{page.at}/end")
    with anyio.fail_after(5):
        while _users(own):  # noqa: ASYNC110
            await anyio.sleep(0.01)


async def test_a_late_stop_leaves_a_finished_run_as_it_ended(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The run is over, and only its recording is still being saved."""
    db, memory = tmp_path / "s.db", InMemoryMemory()
    agent = solo("one", "two", memory=memory, auto_extract=False)
    [trace_id] = await _recorded(db, agent, "remember 4471")
    before = _users(memory)
    app = create_app(db, agents=[agent])
    saving, go_on, flush = threading.Event(), threading.Event(), Recorder.flush

    def slow(self: Recorder, *args: Any, **kwargs: Any) -> Any:
        saving.set()
        go_on.wait(5)
        return flush(self, *args, **kwargs)

    page = Page(app)
    await page.get(f"/traces/{trace_id}/rerun")
    monkeypatch.setattr(Recorder, "flush", slow)
    await page.post(f"/traces/{trace_id}/rerun", message="remember 4471", limit="1")
    with anyio.fail_after(5):
        while not saving.is_set():  # noqa: ASYNC110
            await anyio.sleep(0.01)
    [conversation] = _live(app).conversations.values()
    assert _live(app).stop(conversation.last) is False
    go_on.set()
    await conversation.last.task
    assert (conversation.last.status, conversation.last.output) == ("ok", "two")
    assert _users(memory) == before


@pytest.mark.parametrize("name", [
    "litellm/huggingface/https://evil.example/v1", "litellm/huggingface/HTTPS:/evil.example", "ollama///evil.example",
])
async def test_a_model_name_cant_hold_an_address(tmp_path: Path, name: str) -> None:
    db = tmp_path / "s.db"
    agent = solo("one", "two")
    [trace_id] = await _recorded(db, agent, "hello")
    page = Page(create_app(db, agents=[agent]))
    await page.get(f"/traces/{trace_id}/rerun")
    await page.post(f"/traces/{trace_id}/rerun", message="hello", limit="1", model=name, instructions="You help.")
    assert page.status == 400 and "web address" in page.body
    with pytest.raises(ValueError, match="web address"):
        _evals.build_metrics(["judge"], name)
    assert _evals.check_model_name("litellm/openrouter/meta/llama-3:free") == "litellm/openrouter/meta/llama-3:free"
