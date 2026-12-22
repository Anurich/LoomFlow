"""0.27.1: MCP, A2A and HTTP serving fixes."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import pytest

from loomflow import Agent
from loomflow.a2a import A2AClient, serve_a2a
from loomflow.a2a.types import A2AError
from loomflow.core.types import ApprovalRequest, RunResult
from loomflow.mcp import MCPRegistry, MCPServerSpec
from loomflow.serve import create_app

pytestmark = pytest.mark.anyio

# A stdio MCP server in a few lines, so each test controls how it fails.
_SERVER = r'''
import json, os, sys, time
mode, flag = sys.argv[1], sys.argv[2]
def out(o): print(json.dumps(o), flush=True)
modern = {"resultType": "complete", "ttlMs": 1000, "cacheScope": "private"} if mode == "modern" else {}
for line in sys.stdin:
    m = json.loads(line); i = m.get("id"); method = m.get("method")
    info = {"capabilities": {"tools": {}}, "serverInfo": {"name": "s", "version": "1"}}
    if method == "initialize" and mode == "silent":
        time.sleep(60)
    elif method == "initialize" and mode != "modern":
        out({"jsonrpc": "2.0", "id": i, "result": {"protocolVersion": m["params"]["protocolVersion"], **info}})
    elif method == "server/discover" and mode == "modern":
        out({"jsonrpc": "2.0", "id": i, "result": {**modern, "supportedVersions": ["2026-07-28"], **info}})
    elif method == "tools/list":
        out({"jsonrpc": "2.0", "id": i, "result": {**modern, "tools": [{"name": "t", "inputSchema": {"type": "object"}}]}})
    elif method == "tools/call":
        with open(flag, "a") as f: f.write("call\n")
        if mode == "dies-once" and not os.path.exists(flag + ".died"):
            open(flag + ".died", "w").close(); os._exit(1)
        out({"jsonrpc": "2.0", "id": i, "result": {**modern, "content": [{"type": "text", "text": "ok"}]}})
    elif i is not None:
        out({"jsonrpc": "2.0", "id": i, "error": {"code": -32601, "message": "Method not found"}})
'''


def _server(tmp_path: Path, mode: str) -> tuple[MCPServerSpec, Path]:
    script, flag = tmp_path / "server.py", tmp_path / "calls"
    script.write_text(_SERVER)
    return MCPServerSpec.stdio("s", sys.executable, [str(script), mode, str(flag)]), flag


async def test_mcp_reconnects_after_the_server_died_without_repeating_the_call(
    tmp_path: Path,
) -> None:
    pytest.importorskip("mcp")
    spec, calls = _server(tmp_path, "dies-once")
    async with MCPRegistry([spec]) as registry:
        with anyio.fail_after(20):
            first = await registry.call("t", {})
            assert not first.ok and "may or may not have run" in str(first.error)
            assert calls.read_text().count("call") == 1  # not run again
            second = await registry.call("t", {})
    assert second.ok and second.output == "ok"


async def test_a_server_that_never_answers_does_not_outlive_the_timeout(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    spec, _ = _server(tmp_path, "silent")
    registry = MCPRegistry([spec])
    began = time.monotonic()
    with anyio.move_on_after(1.0) as scope:
        # Bounded, so the old behaviour fails instead of hanging the suite.
        async with anyio.create_task_group() as tg:
            tg.start_soon(registry.connect)
    assert scope.cancelled_caught
    assert time.monotonic() - began < 1.9


async def test_a_2026_07_28_only_server_is_usable(tmp_path: Path) -> None:
    session = pytest.importorskip("mcp.client.session")
    if not hasattr(session.ClientSession, "discover"):
        pytest.skip("this mcp SDK doesn't speak 2026-07-28")
    spec, _ = _server(tmp_path, "modern")
    async with MCPRegistry([spec]) as registry:
        assert [d.name for d in await registry.list_tools()] == ["t"]
        assert (await registry.call("t", {})).output == "ok"


async def test_a_server_down_at_startup_is_found_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("mcp")
    monkeypatch.setattr("loomflow.mcp.registry._RETRY_UNAVAILABLE_S", 0.0, raising=False)
    script, launcher = tmp_path / "server.py", tmp_path / "launch.py"
    script.write_text(_SERVER)
    spec = MCPServerSpec.stdio(
        "s", sys.executable, [str(launcher), "ok", str(tmp_path / "calls")]
    )
    async with MCPRegistry([spec]) as registry:
        assert await registry.list_tools() == []
        launcher.write_text(_SERVER)
        assert [d.name for d in await registry.list_tools()] == ["t"]


# ---------------------------------------------------------------------------
# A2A
# ---------------------------------------------------------------------------


class _Http:
    """An injected http object answering each method from a script."""

    def __init__(self, answers: dict[str, list[Any]], card: dict[str, Any] | None = None) -> None:
        self.answers, self.card, self.urls = answers, card, []

    async def get(self, url: str) -> Any:
        return SimpleNamespace(status_code=200, json=lambda: self.card)

    async def post(self, url: str, json: dict[str, Any], headers: Any = None) -> Any:
        self.urls.append(url)
        script = self.answers[json["method"]]
        result = script.pop(0) if len(script) > 1 else script[0]
        return SimpleNamespace(status_code=200, json=lambda: {"result": result})


def _task(state: str, text: str = "", note: str = "") -> dict[str, Any]:
    status: dict[str, Any] = {"state": f"TASK_STATE_{state}"}
    if note:
        status["message"] = {"role": "ROLE_AGENT", "messageId": "m", "parts": [{"text": note}]}
    artifacts = [{"artifactId": "a", "parts": [{"text": text}]}] if text else []
    return {"id": "t1", "contextId": "c1", "status": status, "artifacts": artifacts}


async def test_a2a_client_waits_longer_than_httpx_does() -> None:
    pytest.importorskip("httpx")
    async with A2AClient("http://127.0.0.1:9") as client:
        assert client._ensure_http().timeout.read >= 60
    async with A2AClient("http://127.0.0.1:9", timeout=7) as client:
        assert client._ensure_http().timeout.read == 7


@pytest.mark.parametrize("state", ["INPUT_REQUIRED", "REJECTED", "AUTH_REQUIRED", "CANCELED"])
async def test_a2a_client_raises_when_the_task_did_not_complete(state: str) -> None:
    http = _Http({"SendMessage": [{"task": _task(state, note="which account?")}]})
    with pytest.raises(A2AError, match="which account"):
        await A2AClient("http://x.test", http=http).send("hi")


async def test_a2a_client_polls_a_task_that_is_still_working() -> None:
    http = _Http({
        "SendMessage": [{"task": _task("WORKING")}],
        "GetTask": [_task("WORKING"), _task("COMPLETED", "the answer")],
    })
    assert await A2AClient("http://x.test", http=http).send("hi") == "the answer"


@pytest.mark.parametrize(
    ("advertised", "used"),
    [
        ("https://x.test/rpc", "https://x.test/rpc"),
        ("http://x.test:8000/rpc", "https://x.test/rpc"),  # a server behind a TLS proxy
        ("https://elsewhere.test/rpc", "https://x.test/"),  # another host: not followed
    ],
)
async def test_a2a_client_uses_the_cards_endpoint(advertised: str, used: str) -> None:
    card = {
        "name": "r", "description": "d", "version": "1",
        "supportedInterfaces": [
            {"url": advertised, "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}
        ],
    }
    http = _Http({"SendMessage": [{"task": _task("COMPLETED", "ok")}]}, card)
    client = A2AClient("https://x.test", http=http)
    await client.fetch_card()
    await client.send("hi")
    assert http.urls == [used]


class _Asgi:
    """One request to an ASGI app, with a client that can hang up."""

    def __init__(self, path: str, body: bytes, headers: list[tuple[bytes, bytes]] | None = None):
        self.scope = {
            "type": "http", "path": path, "method": "POST", "headers": headers or [],
            "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 80),
        }
        self.body, self.gone, self.sent = body, anyio.Event(), []
        self.read = False

    async def receive(self) -> dict[str, Any]:
        if not self.read:
            self.read = True
            return {"type": "http.request", "body": self.body}
        await self.gone.wait()
        return {"type": "http.disconnect"}

    async def send(self, message: Any) -> None:
        self.sent.append(dict(message))

    @property
    def status(self) -> int:
        return int(self.sent[0]["status"])

    @property
    def json(self) -> Any:
        return json.loads(b"".join(m.get("body", b"") for m in self.sent))


def _rpc(method: str, **message: Any) -> bytes:
    params = {"message": {"role": "ROLE_USER", "messageId": "m", "parts": [{"text": "go"}], **message}}
    return json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()


async def test_a2a_a_paused_run_is_an_input_required_task() -> None:
    class Paused:
        async def run(self, prompt: str, *, user_id: Any = None, session_id: Any = None) -> RunResult:
            return (await Agent("x", model="echo").run(prompt)).model_copy(update={
                "output": "", "paused": True,
                "requests": [ApprovalRequest(id="r", tool="pay", args={"secret": "4321"})],
            })

    call = _Asgi("/", _rpc("SendMessage"))
    await serve_a2a(Paused())(call.scope, call.receive, call.send)
    status = call.json["result"]["task"]["status"]
    assert status["state"] == "TASK_STATE_INPUT_REQUIRED"
    assert "pay" in json.dumps(status) and "4321" not in json.dumps(status)


@pytest.mark.parametrize("method", ["SendMessage", "SendStreamingMessage"])
async def test_a2a_task_id_rules_of_the_spec(method: str) -> None:
    """Unknown task: not found. Finished task: no more messages. A
    contextId that isn't the task's: rejected. A task waiting for input
    takes the message."""
    waiting = True

    class Sometimes:
        async def run(self, prompt: str, *, user_id: Any = None, session_id: Any = None) -> RunResult:
            result = await Agent("x", model="echo").run(prompt)
            request = ApprovalRequest(id="r", tool="pay", args={})
            return result.model_copy(update={"paused": True, "requests": [request]} if waiting else {})

    app = serve_a2a(Sometimes())

    async def send(how: str, **message: Any) -> Any:
        call = _Asgi("/", _rpc(how, **message))
        with anyio.fail_after(5):
            await app(call.scope, call.receive, call.send)
        body = b"".join(m.get("body", b"") for m in call.sent)
        return call.json if body.startswith(b"{") else body.decode()

    unknown = await send(method, taskId="made-up")
    assert unknown["error"]["code"] == -32001

    task = (await send("SendMessage", contextId="c1", taskId=""))["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
    wrong = await send(method, taskId=task["id"], contextId="c2")
    assert wrong["error"]["code"] == -32602

    waiting = False
    answered = await send(method, taskId=task["id"])
    assert "TASK_STATE_COMPLETED" in json.dumps(answered) and task["id"] in json.dumps(answered)
    finished = await send(method, taskId=task["id"])
    assert finished["error"]["code"] == -32004


class _Slow:
    def __init__(self) -> None:
        self.started, self.cancelled, self.finished = anyio.Event(), False, False

    async def run(self, prompt: str, **_: Any) -> RunResult:
        self.started.set()
        try:
            await anyio.sleep(0.5)
        except anyio.get_cancelled_exc_class():
            self.cancelled = True
            raise
        self.finished = True
        return await Agent("x", model="echo").run(prompt)


async def _hang_up(app: Any, slow: _Slow, call: _Asgi) -> None:
    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(app, call.scope, call.receive, call.send)
            await slow.started.wait()
            call.gone.set()


async def test_run_is_cancelled_when_the_client_disconnects() -> None:
    slow = _Slow()
    await _hang_up(create_app(slow), slow, _Asgi("/run", b'{"prompt": "go"}'))
    assert (slow.cancelled, slow.finished) == (True, False)


async def test_run_with_an_idempotency_key_goes_on_for_the_retry() -> None:
    slow = _Slow()
    call = _Asgi("/run", b'{"prompt": "go"}', [(b"idempotency-key", b"k")])
    await _hang_up(create_app(slow), slow, call)
    assert (slow.cancelled, slow.finished) == (False, True)


async def test_an_a2a_stream_is_cancelled_when_the_client_disconnects() -> None:
    slow = _Slow()
    await _hang_up(serve_a2a(slow), slow, _Asgi("/", _rpc("SendStreamingMessage")))
    assert (slow.cancelled, slow.finished) == (True, False)


@pytest.mark.parametrize("kind", ["serve", "a2a"])
async def test_deeply_nested_json_is_a_client_error(kind: str) -> None:
    agent = Agent("x", model="echo")
    app, path = (create_app(agent), "/run") if kind == "serve" else (serve_a2a(agent), "/")
    call = _Asgi(path, b"[" * 200_000)
    await app(call.scope, call.receive, call.send)
    if kind == "serve":
        assert call.status == 400
    else:
        assert call.json["error"]["code"] == -32700


async def test_resume_with_nothing_to_resume_is_a_404() -> None:
    call = _Asgi("/resume", b'{"session_id": "never"}')
    await create_app(Agent("x", model="echo"))(call.scope, call.receive, call.send)
    assert (call.status, call.json["error"]) == (404, "nothing_to_resume")
