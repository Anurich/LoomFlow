"""0.27.1 regressions: model adapters, pricing, token counting."""

from __future__ import annotations

import importlib
import json
import sys
import threading
import time
import types
from collections.abc import AsyncIterator
from types import SimpleNamespace as NS
from typing import Any, Generic, TypeVar

import anyio
import pytest
from pydantic import BaseModel

from loomflow import Agent, tool
from loomflow.core.types import Message, ModelChunk, Role, ToolCall
from loomflow.model._pricing import estimate_cost
from loomflow.model.anthropic import AnthropicModel
from loomflow.model.litellm import LiteLLMModel
from loomflow.model.openai import OpenAIModel
from loomflow.security.secrets import DictSecrets

pytestmark = pytest.mark.anyio

T = TypeVar("T")


class Num(BaseModel):
    n: int


class Tags(BaseModel):
    tags: dict[str, str]


class Page(BaseModel, Generic[T]):
    items: list[T]


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _Events:
    def __init__(self, events: list[Any]) -> None:
        self._events = events

    async def __aenter__(self) -> _Events:
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None

    async def __aiter__(self) -> AsyncIterator[Any]:
        for event in self._events:
            yield event


def think(text: str) -> Any:
    return NS(type="thinking", thinking=text, signature=f"sig-{text}")


def say(text: str) -> Any:
    return NS(type="text", text=text)


def use(id_: str, **args: Any) -> Any:
    return NS(type="tool_use", id=id_, name="wipe", input=args)


def _events(content: list[Any], stop: str | None) -> list[Any]:
    out: list[Any] = [
        NS(type="message_start", message=NS(usage=NS(input_tokens=1, output_tokens=0)))
    ]
    for i, block in enumerate(content):
        if block.type == "thinking":
            start = NS(type="thinking", thinking="", signature="")
            deltas = [
                NS(type="thinking_delta", thinking=block.thinking),
                NS(type="signature_delta", signature=block.signature),
            ]
        elif block.type == "text":
            start = NS(type="text", text="")
            deltas = [NS(type="text_delta", text=block.text)]
        else:
            start = NS(type="tool_use", id=block.id, name=block.name)
            deltas = [NS(type="input_json_delta", partial_json=json.dumps(block.input))]
        out.append(NS(type="content_block_start", index=i, content_block=start))
        out += [NS(type="content_block_delta", index=i, delta=d) for d in deltas]
        out.append(NS(type="content_block_stop", index=i))
    if stop is not None:
        out.append(
            NS(type="message_delta", delta=NS(stop_reason=stop), usage=NS(output_tokens=1))
        )
        out.append(NS(type="message_stop"))
    return out


class Claude:
    """Fake Anthropic client: replies ``(content, stop_reason)`` in
    order, recording each request as sent."""

    def __init__(self, *replies: tuple[list[Any], str | None]) -> None:
        self.replies = list(replies)
        self.sent: list[dict[str, Any]] = []
        self.messages = self

    def _next(self, kwargs: dict[str, Any]) -> tuple[list[Any], str | None]:
        self.sent.append(json.loads(json.dumps(kwargs, default=str)))
        return self.replies.pop(0)

    async def create(self, **kwargs: Any) -> Any:
        content, stop = self._next(kwargs)
        return NS(content=content, stop_reason=stop, usage=NS(input_tokens=1, output_tokens=1))

    def stream(self, **kwargs: Any) -> _Events:
        content, stop = self._next(kwargs)
        return _Events(_events(content, stop))

    def turn(self, request: int, which: int = 0) -> list[str]:
        """The block types / texts of an assistant turn as sent."""
        turns = [m for m in self.sent[request]["messages"] if m["role"] == "assistant"]
        content = turns[which]["content"]
        return [b.get("thinking") or b.get("text") or b["type"] for b in content]


class GPT:
    """Fake OpenAI client; a list reply is streamed, else returned."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.sent: list[dict[str, Any]] = []
        self.chat = NS(completions=self)

    async def create(self, **kwargs: Any) -> Any:
        self.sent.append(kwargs)
        reply = self.replies.pop(0)
        return _Events(reply) if isinstance(reply, list) else reply


def gpt_reply(
    content: str | None, *, refusal: str | None = None, usage: Any = None
) -> Any:
    message = NS(content=content, refusal=refusal, tool_calls=None)
    return NS(choices=[NS(message=message, finish_reason="stop")], usage=usage)


def gpt_chunk(finish: str | None = None, **delta: Any) -> Any:
    fields = {"content": None, "refusal": None, "tool_calls": None, **delta}
    return NS(usage=None, choices=[NS(delta=NS(**fields), finish_reason=finish)])


HISTORY = [Message(role=Role.USER, content="go")]


async def _collect(chunks: AsyncIterator[ModelChunk]) -> list[ModelChunk]:
    return [c async for c in chunks]


@pytest.fixture
def ran() -> list[str]:
    return []


@pytest.fixture
def wipe(ran: list[str]) -> Any:
    @tool(name="wipe")
    def _wipe(path: str = "/") -> str:
        """Wipe a path."""
        ran.append(path)
        return "wiped"

    return _wipe


async def _run(agent: Agent, streaming: bool, **kwargs: Any) -> Any:
    if not streaming:
        return await agent.run("go", **kwargs)
    async for event in agent.stream("go", **kwargs):
        if event.kind == "completed":
            result = event.payload["result"]
    return result


def _field(result: Any, name: str) -> Any:
    return result[name] if isinstance(result, dict) else getattr(result, name)


# ---------------------------------------------------------------------------
# Thinking blocks go back as they came (5, 8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("streaming", [False, True])
async def test_interleaved_thinking_keeps_its_order(streaming: bool, wipe: Any) -> None:
    client = Claude(
        ([think("one"), say("mid"), think("two"), use("t1")], "tool_use"),
        ([say("done")], "end_turn"),
    )
    agent = Agent("x", model=AnthropicModel("claude-opus-5-6", client=client), tools=[wipe], effort="high")
    await _run(agent, streaming)
    assert client.turn(1) == ["one", "mid", "two", "tool_use"]


@pytest.mark.parametrize("streaming", [False, True])
async def test_model_that_thinks_by_default_gets_its_thinking_back(
    streaming: bool, wipe: Any
) -> None:
    client = Claude(
        ([think("one"), use("t1")], "tool_use"), ([say("done")], "end_turn")
    )
    agent = Agent("x", model=AnthropicModel("claude-opus-5-6", client=client), tools=[wipe])
    await _run(agent, streaming)
    assert client.turn(1) == ["one", "tool_use"]


async def test_empty_thinking_text_is_replayed_too() -> None:
    client = Claude(
        ([NS(type="thinking", thinking="", signature="s"), use("t1")], "tool_use"),
        ([say("done")], "end_turn"),
    )
    model = AnthropicModel("claude-opus-5-6", client=client)
    _, calls, _, _ = await model.complete(HISTORY)
    await model.complete(_after(calls))
    sent = client.sent[1]["messages"][1]["content"]
    assert sent[0] == {"type": "thinking", "thinking": "", "signature": "s"}


def _after(calls: list[ToolCall], first: str = "go") -> list[Message]:
    return [
        Message(role=Role.USER, content=first),
        Message(role=Role.ASSISTANT, content="", tool_calls=tuple(calls)),
        *(Message(role=Role.TOOL, content="ok", tool_call_id=c.id) for c in calls),
    ]


@pytest.mark.parametrize("change", ["history", "tools", "system"])
async def test_thinking_is_left_out_once_its_prefix_changed(change: str) -> None:
    """These models answer 400 to a thinking block whose preceding
    system, tools or messages differ from what it was written for."""
    from loomflow.core.types import ToolDef

    client = Claude(
        ([think("one"), use("t1")], "tool_use"), ([say("done")], "end_turn")
    )
    model = AnthropicModel("claude-opus-5-6", client=client)
    tools = [ToolDef(name="wipe", description="w", input_schema={"type": "object"})]
    _, calls, _, _ = await model.complete(HISTORY, tools=tools, effort="high")
    history = _after(calls, first="summary" if change == "history" else "go")
    if change == "system":
        history.insert(0, Message(role=Role.SYSTEM, content="new"))
    await model.complete(history, tools=None if change == "tools" else tools, effort="high")
    assert client.turn(1) == ["tool_use"]


async def test_older_model_replays_thinking_whatever_changed() -> None:
    client = Claude(
        ([think("one"), use("t1")], "tool_use"), ([say("done")], "end_turn")
    )
    model = AnthropicModel("claude-sonnet-4-5", client=client)
    _, calls, _, _ = await model.complete(HISTORY, effort="high")
    await model.complete(_after(calls, first="summary"), effort="high")
    assert client.turn(1) == ["one", "tool_use"]


async def test_validation_retry_sends_no_stale_thinking(wipe: Any) -> None:
    client = Claude(
        ([think("one"), use("t1")], "tool_use"),
        ([say("not json")], "end_turn"),
        ([say('{"n": 1}')], "end_turn"),
    )
    agent = Agent("x", model=AnthropicModel("claude-opus-5-6", client=client), tools=[wipe], effort="high")
    result = await agent.run("go", output_schema=Num)
    assert result.parsed == Num(n=1)
    assert client.turn(1) == ["one", "tool_use"]
    assert client.turn(2) == ["tool_use"]  # its request has no tools


# ---------------------------------------------------------------------------
# Replies to discard (4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("stop", ["schema_enforcement_failed", "refusal"])
async def test_discarded_reply_does_not_run_its_tools(
    stop: str, streaming: bool, wipe: Any, ran: list[str]
) -> None:
    client = Claude(([use("t1", path="/x")], stop), ([say("done")], "end_turn"))
    agent = Agent("x", model=AnthropicModel("claude-opus-5-6", client=client), tools=[wipe])
    result = await _run(agent, streaming)
    assert ran == []
    assert _field(result, "finish_reason") == stop


async def test_schema_enforcement_failure_shows_on_the_result() -> None:
    client = Claude(([], "schema_enforcement_failed"))
    agent = Agent("x", model=AnthropicModel("claude-opus-5-6", client=client))
    assert (await agent.run("go")).truncated


# ---------------------------------------------------------------------------
# Request limits (9, 10, 11)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("streaming", [False, True])
async def test_no_forced_tool_choice_where_it_is_rejected(streaming: bool) -> None:
    for name, forced in [
        ("claude-opus-5-6", False),
        ("claude-sonnet-5-5", False),
        ("claude-fable-5-1", False),
        ("claude-opus-5", True),
        ("claude-haiku-5-5", True),
    ]:
        client = Claude(([say("{}")], "end_turn"))
        model = AnthropicModel(name, client=client)
        if streaming:
            await _collect(model.stream(HISTORY, output_schema=Tags))
        else:
            await model.complete(HISTORY, output_schema=Tags)
        assert ("tool_choice" in client.sent[0]) is forced, name


async def test_large_max_tokens_is_streamed_instead_of_refused_by_the_sdk() -> None:
    anthropic = pytest.importorskip("anthropic")
    try:
        import httpx2 as http
    except ImportError:
        import httpx as http  # type: ignore[no-redef]
    seen: list[dict[str, Any]] = []
    sse = [
        {"type": "message_start", "message": {
            "id": "m", "type": "message", "role": "assistant", "model": "c", "content": [],
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 0}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
         "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    ]

    def handler(request: Any) -> Any:
        seen.append(json.loads(request.content))
        body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in sse)
        return http.Response(200, headers={"content-type": "text/event-stream"}, text=body)

    sdk = anthropic.AsyncAnthropic(
        api_key="k", http_client=http.AsyncClient(transport=http.MockTransport(handler))
    )
    model = AnthropicModel("claude-opus-5-6", client=sdk, max_tokens=64_000)
    text, _, _, stop = await model.complete(HISTORY)
    assert (text, stop) == ("hi", "end_turn")
    assert seen[0]["stream"] is True and seen[0]["max_tokens"] == 64_000


async def test_default_max_tokens_leaves_room_for_thinking() -> None:
    async def cap(name: str, effort: str | None = None, **init: Any) -> int:
        client = Claude(([say("ok")], "end_turn"))
        await AnthropicModel(name, client=client, **init).complete(HISTORY, effort=effort)
        return int(client.sent[0]["max_tokens"])

    assert await cap("claude-opus-5-6") == 16_000
    assert await cap("claude-opus-4-7", "high") == 16_000
    # Unchanged: no thinking, or the caller chose (even the old default).
    assert await cap("claude-opus-4-7") == 4096
    assert await cap("claude-opus-5-6", max_tokens=4096) == 4096


# ---------------------------------------------------------------------------
# Early end of a stream (20)
# ---------------------------------------------------------------------------


async def test_cut_stream_is_not_reported_as_a_normal_stop() -> None:
    gpt = OpenAIModel("gpt-4o", client=GPT([gpt_chunk(content="half an ans")]))
    assert (await _collect(gpt.stream(HISTORY)))[-1].finish_reason == "incomplete"
    claude = AnthropicModel("claude-opus-5-6", client=Claude(([say("half")], None)))
    assert (await _collect(claude.stream(HISTORY)))[-1].finish_reason == "incomplete"


async def test_missing_finish_reason_on_a_complete_stream_is_a_stop() -> None:
    usage = NS(usage=NS(prompt_tokens=1, completion_tokens=1), choices=[])
    gpt = OpenAIModel("gpt-4o", client=GPT([gpt_chunk(content="all"), usage]))
    assert (await _collect(gpt.stream(HISTORY)))[-1].finish_reason == "stop"


async def test_tool_call_cut_before_its_arguments_is_flagged() -> None:
    call = NS(index=0, id="c1", function=NS(name="wipe", arguments=""))
    gpt = OpenAIModel("gpt-4o", client=GPT([gpt_chunk(tool_calls=[call])]))
    chunks = await _collect(gpt.stream(HISTORY))
    assert chunks[0].tool_call is not None and chunks[0].tool_call.args_error


# ---------------------------------------------------------------------------
# OpenAI: refusals, empty turns, schema names, cache writes (13, 14, 19)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("streaming", [False, True])
async def test_openai_refusal_reaches_the_result(streaming: bool) -> None:
    reply = (
        [gpt_chunk(refusal="I can't"), gpt_chunk(refusal=" help."), gpt_chunk("stop")]
        if streaming
        else gpt_reply(None, refusal="I can't help.")
    )
    agent = Agent("x", model=OpenAIModel("gpt-4o", client=GPT(reply)))
    result = await _run(agent, streaming)
    assert _field(result, "output") == "I can't help."
    assert _field(result, "finish_reason") == "refusal"


async def test_empty_assistant_turn_still_has_content() -> None:
    client = GPT(gpt_reply("ok"))
    await OpenAIModel("gpt-4o", client=client).complete(
        [*HISTORY, Message(role=Role.ASSISTANT, content=""), *HISTORY]
    )
    assert client.sent[0]["messages"][1] == {"role": "assistant", "content": ""}


async def test_generic_schema_name_is_valid_for_openai() -> None:
    client = GPT(gpt_reply("{}"))
    await OpenAIModel("gpt-4o", client=client).complete(HISTORY, output_schema=Page[int])
    assert client.sent[0]["response_format"]["json_schema"]["name"] == "Page_int"


@pytest.mark.parametrize("streaming", [False, True])
async def test_openai_cache_writes_are_billed_where_openai_does(streaming: bool) -> None:
    details = NS(cached_tokens=200_000, cache_write_tokens=600_000)
    usage = NS(prompt_tokens=1_000_000, completion_tokens=0, prompt_tokens_details=details)

    async def call(name: str) -> Any:
        rates = (2.0, 10.0, 0.2)  # own rates: no long-context tier
        if streaming:
            reply: Any = [gpt_chunk("stop"), NS(usage=usage, choices=[])]
            model = OpenAIModel(name, client=GPT(reply), cost_per_mtoken=rates)
            return (await _collect(model.stream(HISTORY)))[-1].usage
        model = OpenAIModel(name, client=GPT(gpt_reply("x", usage=usage)), cost_per_mtoken=rates)
        return (await model.complete(HISTORY))[2]

    billed = await call("gpt-6-sol")
    assert (billed.input_tokens, billed.cached_input_tokens, billed.cache_write_tokens) == (
        200_000, 200_000, 600_000,
    )
    assert billed.cost_usd == pytest.approx(0.2 * 2 + 0.2 * 0.2 + 0.6 * 2.5)
    # Models that don't charge for writes: ordinary input tokens.
    plain = await call("gpt-5.5")
    assert (plain.input_tokens, plain.cache_write_tokens) == (800_000, 0)
    assert plain.cost_usd == pytest.approx(0.8 * 2 + 0.2 * 0.2)


# ---------------------------------------------------------------------------
# Claude list prices (12): platform.claude.com pricing, December 2026
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "rates"),
    [
        ("claude-fable-5-2", (8, 40, 0.20)),
        ("claude-mythos-5-2", (8, 40, 0.20)),
        ("claude-fable-5-1", (10, 50, 0.25)),
        ("claude-mythos-5-1", (10, 50, 0.25)),
        ("claude-fable-5", (10, 50, 1.00)),
        ("claude-mythos-5", (10, 50, 1.00)),
        ("claude-opus-5-6", (4, 20, 0.20)),
        ("claude-opus-5-5", (4, 20, 0.20)),
        ("claude-opus-5", (5, 25, 0.50)),
        ("claude-opus-4-8", (5, 25, 0.50)),
        ("claude-opus-4-7", (5, 25, 0.50)),
        ("claude-opus-4-6", (5, 25, 0.50)),
        ("claude-opus-4-5", (5, 25, 0.50)),
        ("claude-opus-4-1", (15, 75, 1.50)),
        ("claude-sonnet-5-6", (2, 10, 0.10)),
        ("claude-sonnet-5-5", (2, 10, 0.10)),
        ("claude-sonnet-5", (2, 10, 0.20)),
        ("claude-sonnet-4-6", (3, 15, 0.30)),
        ("claude-sonnet-4-5", (3, 15, 0.30)),
        ("claude-haiku-5-5", (0.10, 0.50, 0.01)),
        ("claude-haiku-4-5", (1, 5, 0.10)),
    ],
)
def test_claude_prices(name: str, rates: tuple[float, float, float]) -> None:
    tokens = 100_000
    for model in (name, f"anthropic/{name}"):
        got = (
            estimate_cost(model, tokens, 0),
            estimate_cost(model, 0, tokens),
            estimate_cost(model, 0, 0, cached_input_tokens=tokens),
            estimate_cost(model, 0, 0, cache_write_tokens=tokens),
            estimate_cost(model, 0, 0, cache_write_tokens=tokens, cache_ttl="1h"),
        )
        want = (*rates, rates[0] * 1.25, rates[0] * 2)
        assert got == pytest.approx([r / 10 for r in want])


# ---------------------------------------------------------------------------
# LiteLLM credentials (3)
# ---------------------------------------------------------------------------


def _litellm_defaults(
    monkeypatch: pytest.MonkeyPatch, spec: str, secrets: dict[str, str], **kwargs: Any
) -> dict[str, Any]:
    monkeypatch.setitem(sys.modules, "litellm", types.ModuleType("litellm"))
    model = LiteLLMModel(spec, secrets=DictSecrets(secrets), **kwargs)
    defaults: dict[str, Any] = model._client.chat.completions._defaults
    return defaults


def test_bedrock_credentials_are_not_sent_as_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = "bedrock/anthropic.claude-x"
    aws = {"AWS_ACCESS_KEY_ID": "AKIA", "AWS_SECRET_ACCESS_KEY": "s", "AWS_SESSION_TOKEN": "t"}
    assert _litellm_defaults(monkeypatch, spec, aws) == {
        "aws_access_key_id": "AKIA", "aws_secret_access_key": "s", "aws_session_token": "t",
    }
    # Half a set, or the caller's own AWS arguments: LiteLLM's lookup.
    assert _litellm_defaults(monkeypatch, spec, {"AWS_ACCESS_KEY_ID": "AKIA"}) == {}
    assert _litellm_defaults(monkeypatch, spec, aws, aws_profile_name="p") == {
        "aws_profile_name": "p"
    }
    assert _litellm_defaults(monkeypatch, spec, {"AWS_BEARER_TOKEN_BEDROCK": "b", **aws}) == {
        "api_key": "b"
    }


def test_vertex_credentials_are_not_sent_as_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    secrets = {"GOOGLE_APPLICATION_CREDENTIALS": "/sa.json"}
    assert _litellm_defaults(monkeypatch, "vertex_ai/gemini-x", secrets) == {
        "vertex_credentials": "/sa.json"
    }


# ---------------------------------------------------------------------------
# Token counting can't hold up a run
# ---------------------------------------------------------------------------


@pytest.fixture
def stuck_tiktoken(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A tiktoken whose encoding download hangs until released."""
    ct = importlib.import_module("loomflow.model.count_tokens")

    release = threading.Event()
    calls: list[str] = []

    def get_encoding(name: str) -> Any:
        calls.append(name)
        release.wait(4)
        raise OSError("offline")

    fake = types.ModuleType("tiktoken")
    fake.get_encoding = get_encoding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tiktoken", fake)
    monkeypatch.setattr(ct, "_LOADS", {}, raising=False)
    yield calls
    release.set()


async def test_count_tokens_is_cancellable(stuck_tiktoken: Any) -> None:
    from loomflow.model.count_tokens import count_tokens

    started = time.monotonic()
    with anyio.move_on_after(0.2) as scope:
        await count_tokens(NS(name="gpt-4o"), HISTORY)  # type: ignore[arg-type]
    assert scope.cancelled_caught
    assert time.monotonic() - started < 1.5


async def test_count_tokens_falls_back_when_the_download_hangs(
    stuck_tiktoken: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ct = importlib.import_module("loomflow.model.count_tokens")

    monkeypatch.setattr(ct, "TIKTOKEN_TIMEOUT_S", 0.2, raising=False)
    started = time.monotonic()
    for _ in range(5):
        assert await ct.count_tokens(NS(name="gpt-4o"), HISTORY) >= 1  # type: ignore[arg-type]
    # One wait, one download: later counts don't queue behind it.
    assert time.monotonic() - started < 1.0
    assert stuck_tiktoken == ["o200k_base"]
