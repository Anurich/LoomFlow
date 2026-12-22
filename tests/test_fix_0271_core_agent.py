"""0.28.0 regressions: structured-output retries, run_sync, and which
models count as network adapters."""

from __future__ import annotations

import asyncio
import gc
import json
import threading
import warnings
from collections.abc import AsyncIterator, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from pydantic import BaseModel

from loomflow import Agent, OutputValidationError, tool
from loomflow.core.types import Episode, Message, ModelChunk, Role, ToolCall, Usage
from loomflow.guardrails import GuardVerdict
from loomflow.memory.backends.inmemory import InMemoryMemory
from loomflow.memory.extraction.auto_extract import AutoExtractMemory
from loomflow.model.openai import OpenAIModel
from loomflow.model.retrying import RetryingModel

pytestmark = pytest.mark.anyio


class Note(BaseModel):
    n: int
    note: str = ""


class Scripted:
    """Replies ``(text, tool_calls, finish_reason)`` in order."""

    name = "fake"

    def __init__(self, *turns: tuple[str, list[ToolCall], str]) -> None:
        self.turns = list(turns)
        self.calls = 0

    async def complete(self, messages: Any, **_: Any) -> Any:
        self.calls += 1
        text, calls, finish = self.turns.pop(0)
        return text, calls, Usage(input_tokens=1, output_tokens=1), finish

    async def stream(self, messages: Any, **kwargs: Any) -> AsyncIterator[ModelChunk]:
        text, calls, usage, finish = await self.complete(messages, **kwargs)
        yield ModelChunk(kind="text", text=text)
        for call in calls:
            yield ModelChunk(kind="tool_call", tool_call=call)
        yield ModelChunk(kind="finish", finish_reason=finish, usage=usage)


def says(text: str, finish: str = "stop") -> tuple[str, list[ToolCall], str]:
    return text, [], finish


class Guard:
    name = "nosecret"
    stages = frozenset({"output"})

    def __init__(self, mask: bool = False) -> None:
        self.mask = mask

    async def check(self, text: str, *, stage: str, context: Any = None) -> GuardVerdict:
        if "SECRET" not in text:
            return GuardVerdict(action="allow")
        if self.mask:
            return GuardVerdict(action="annotate", transformed=text.replace("SECRET", "***"))
        return GuardVerdict(action="block", reason="secret")


async def _run(agent: Agent, streaming: bool, **kwargs: Any) -> tuple[Any, str]:
    """The result, and everything the caller could see on the way."""
    if not streaming:
        result = await agent.run("go", **kwargs)
        return result.model_dump(), result.model_dump_json()
    seen = []
    result = None
    async for event in agent.stream("go", **kwargs):
        seen.append(event.model_dump_json())
        if event.kind == "completed":
            result = event.payload["result"]
    return result, "".join(seen)


# ---------------------------------------------------------------------------
# Output guardrails see every retry (1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("streaming", [False, True])
async def test_guard_blocks_a_validation_retry(streaming: bool) -> None:
    memory = InMemoryMemory()
    model = Scripted(says("oops"), says('{"n": 1, "note": "SECRET"}'))
    agent = Agent("x", model=model, memory=memory, guardrails=[Guard()])  # type: ignore[arg-type]
    result, seen = await _run(agent, streaming, output_schema=Note)
    assert "SECRET" not in seen
    assert result["output"] == "Blocked by nosecret: secret"
    assert result["interrupted"] is True
    assert result["interruption_reason"] == "guardrail:nosecret"
    assert result["parsed"] is None
    episodes: list[Episode] = await memory.recall("go", limit=5)
    assert [e.output for e in episodes] == ["Blocked by nosecret: secret"]


@pytest.mark.parametrize("streaming", [False, True])
async def test_guard_rewrites_a_validation_retry(streaming: bool) -> None:
    model = Scripted(says("oops"), says('{"n": 1, "note": "SECRET"}'))
    agent = Agent("x", model=model, guardrails=[Guard(mask=True)])  # type: ignore[arg-type]
    result, seen = await _run(agent, streaming, output_schema=Note)
    assert "SECRET" not in seen
    assert json.loads(result["output"]) == {"n": 1, "note": "***"}


async def test_failed_validation_does_not_leak_past_the_guard() -> None:
    model = Scripted(says("oops"), says("still SECRET"))
    agent = Agent("x", model=model, guardrails=[Guard(mask=True)])  # type: ignore[arg-type]
    with pytest.raises(OutputValidationError) as err:
        await agent.run("go", output_schema=Note)
    assert err.value.raw == "still ***"


# ---------------------------------------------------------------------------
# The retry's own stop reason (15); no retries past a limit (17)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("streaming", [False, True])
async def test_finish_reason_is_the_retrys(streaming: bool) -> None:
    model = Scripted(says('{"n":', "length"), says('{"n": 1}'))
    result, _ = await _run(Agent("x", model=model), streaming, output_schema=Note)  # type: ignore[arg-type]
    assert result["finish_reason"] == "stop"


async def test_no_retry_calls_after_max_turns() -> None:
    @tool
    def ping() -> str:
        """Ping."""
        return "pong"

    turns = [("", [ToolCall(id=f"c{i}", tool="ping", args={})], "tool_calls") for i in range(2)]
    model = Scripted(*turns, says('{"n": 1}'))
    agent = Agent("x", model=model, tools=[ping], max_turns=2)  # type: ignore[arg-type]
    with pytest.raises(OutputValidationError, match="max_turns"):
        await agent.run("go", output_schema=Note)
    assert model.calls == 2


# ---------------------------------------------------------------------------
# Subclasses of the network adapters (18)
# ---------------------------------------------------------------------------


async def test_adapter_subclass_gets_the_adapter_defaults() -> None:
    class MyGateway(OpenAIModel):
        pass

    agent = Agent("x", model=MyGateway("gpt-4o", client=object()))
    assert isinstance(agent._wrapped_model, RetryingModel)
    assert isinstance(agent._wrapped_memory, AutoExtractMemory)


# ---------------------------------------------------------------------------
# run_sync: one event loop per call (2, 16)
# ---------------------------------------------------------------------------


class _Server:
    """A keep-alive chat-completions endpoint on localhost."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["content-length"]))
                outer.requests.append(json.loads(body))
                reply = json.dumps({
                    "id": "x", "object": "chat.completion", "created": 1, "model": "m",
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": "hi"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"


@pytest.fixture
def server() -> Iterator[_Server]:
    pytest.importorskip("openai")
    server = _Server()
    yield server
    server.http.shutdown()
    server.http.server_close()


def test_run_sync_works_repeatedly_on_one_openai_model(server: _Server) -> None:
    from loomflow.governance.retry import RetryPolicy

    model = OpenAIModel("gpt-4o", api_key="k", base_url=server.url)
    agent = Agent("x", model=model, auto_extract=False, retry_policy=RetryPolicy.disabled())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResourceWarning)
        for _ in range(5):
            assert agent.run_sync("hello").output == "hi"
            gc.collect()
    assert len(server.requests) == 5
    # Pools of closed loops aren't kept.
    assert len(model._clients._by_loop) == 1


def test_dropping_a_used_model_doesnt_touch_its_closed_loop(server: _Server) -> None:
    model: OpenAIModel | None = OpenAIModel("gpt-4o", api_key="k", base_url=server.url)
    errors: list[Any] = []

    async def use(m: OpenAIModel) -> None:
        await m.complete([Message(role=Role.USER, content="hi")])

    async def drop() -> None:
        nonlocal model
        asyncio.get_running_loop().set_exception_handler(lambda _, ctx: errors.append(ctx))
        model = None
        for _ in range(3):
            gc.collect()
            await asyncio.sleep(0.01)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResourceWarning)
        assert model is not None
        asyncio.run(use(model))
        asyncio.run(drop())
    assert errors == []


def test_one_loop_reuses_one_client_and_a_passed_client_is_kept(server: _Server) -> None:
    async def clients(model: OpenAIModel) -> list[Any]:
        return [model._client_for_loop() for _ in range(2)]

    own = OpenAIModel("gpt-4o", api_key="k", base_url=server.url)
    first = asyncio.run(clients(own))
    second = asyncio.run(clients(own))
    assert first == [own._client] * 2
    assert second[0] is second[1] and second[0] is not first[0]
    assert (second[0].api_key, str(second[0].base_url), second[0].max_retries) == (
        "k", str(own._client.base_url), 0,
    )
    mine = object()
    given = OpenAIModel("gpt-4o", client=mine)
    assert asyncio.run(clients(given)) + asyncio.run(clients(given)) == [mine] * 4


@pytest.mark.parametrize("fails", [False, True])
def test_run_sync_finishes_fact_extraction(fails: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    done: list[str] = []

    async def extract(self: Any, episode: Episode) -> None:
        await asyncio.sleep(0.05)
        done.append(episode.input)

    monkeypatch.setattr(AutoExtractMemory, "_maybe_extract", extract)
    agent = Agent("x", model=Scripted(says("ok")), auto_extract=True)  # type: ignore[arg-type]
    if fails:
        run = agent.run

        async def run_then_fail(*args: Any, **kwargs: Any) -> Any:
            await run(*args, **kwargs)
            raise RuntimeError("late failure")

        monkeypatch.setattr(agent, "run", run_then_fail)
        with pytest.raises(RuntimeError, match="late failure"):
            agent.run_sync("remember me")
    else:
        agent.run_sync("remember me")
    assert done == ["remember me"]
