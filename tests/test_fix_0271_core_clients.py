"""0.27.1: every HTTP client loomflow builds works on more than one
event loop, which is what repeated ``run_sync`` calls need."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Awaitable, Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from loomflow.core.types import Message, Role


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive: the connection is reused

    def _reply(self) -> None:
        self.rfile.read(int(self.headers.get("content-length") or 0))
        vector = [0.1, 0.2]
        body = {
            # OpenAI embeddings
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": vector}],
            # Cohere
            "id": "x",
            "response_type": "embeddings_by_type",
            "texts": ["hi"],
            "embeddings": {"float": [vector]},
            # Anthropic
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": [{"type": "text", "text": "hi"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1, "prompt_tokens": 1, "total_tokens": 1},
            # A2A card
            "name": "remote",
            "description": "a remote agent",
        }
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = _reply  # noqa: N815

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def _on_new_loops(call: Callable[[], Awaitable[Any]]) -> None:
    async def twice() -> None:
        await call()
        await call()

    for _ in range(3):
        asyncio.run(twice())


@pytest.mark.filterwarnings("ignore::ResourceWarning")
def test_openai_embedder(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")
    from loomflow.embeddings.openai import OpenAIEmbedder

    monkeypatch.setenv("OPENAI_BASE_URL", f"{url}/v1")
    embedder = OpenAIEmbedder(api_key="k")
    _on_new_loops(lambda: embedder.embed("hi"))
    _on_new_loops(lambda: embedder.embed_batch(["hi"]))


@pytest.mark.filterwarnings("ignore::ResourceWarning")
def test_cohere_embedder(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("cohere")
    from loomflow.embeddings.cohere import CohereEmbedder

    monkeypatch.setenv("CO_API_URL", url)
    embedder = CohereEmbedder(api_key="k")
    _on_new_loops(lambda: embedder.embed("hi"))


@pytest.mark.filterwarnings("ignore::ResourceWarning")
def test_anthropic_model(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("anthropic")
    from loomflow.model.anthropic import AnthropicModel

    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    model = AnthropicModel("claude-opus-5-6", api_key="k")
    _on_new_loops(lambda: model.complete([Message(role=Role.USER, content="hi")]))


@pytest.mark.filterwarnings("ignore::ResourceWarning")
def test_a2a_client(url: str) -> None:
    pytest.importorskip("httpx")
    from loomflow.a2a import A2AClient

    client = A2AClient(url)
    _on_new_loops(client.fetch_card)
    asyncio.run(client.aclose())


def test_a_client_the_caller_passed_is_used_on_every_loop() -> None:
    from loomflow.embeddings.openai import OpenAIEmbedder

    class Fake:
        calls = 0

        @property
        def embeddings(self) -> Fake:
            return self

        async def create(self, **_: Any) -> Any:
            self.calls += 1
            return type("R", (), {"data": [type("E", (), {"embedding": [1.0]})()]})()

    fake = Fake()
    embedder = OpenAIEmbedder(client=fake)
    _on_new_loops(lambda: embedder.embed("hi"))
    assert fake.calls == 6


@pytest.mark.filterwarnings("ignore::ResourceWarning")
def test_jev_model(url: str) -> None:
    pytest.importorskip("typesafe_sdk")
    from loomflow.core.errors import LoomError
    from loomflow.decisions.jev import JevModel

    model = JevModel(api_key="k", base_url=url, max_retries=0)

    async def call() -> None:
        try:
            await model.list_models()
        except LoomError as exc:  # the fake reply is not a model list
            assert "Event loop is closed" not in repr(exc.__cause__)

    _on_new_loops(call)
