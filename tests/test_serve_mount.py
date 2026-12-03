"""``create_app`` mounted under a prefix inside another ASGI app.

Starlette (and FastAPI) pass a mounted app the full path, with the
mount prefix in ``root_path`` (``path="/agent/run"``,
``root_path="/agent"``). Older versions stripped the prefix from
``path`` themselves. The app must route on the path below its mount
point either way; it used to route on the full path and answer 404.
"""

from __future__ import annotations

import json
from typing import Any

import anyio
import pytest

from loomflow import Agent
from loomflow.serve import bearer_token_auth, create_app
from loomflow.serve.app import ASGIApp
from loomflow.serve.auth import AuthRequest, Identity

pytestmark = pytest.mark.anyio


async def _request(
    app: ASGIApp,
    method: str,
    path: str,
    *,
    root_path: str = "",
    json_body: Any = None,
    headers: list[tuple[bytes, bytes]] | None = None,
) -> tuple[int, Any]:
    body = json.dumps(json_body).encode() if json_body is not None else b""
    scope: dict[str, Any] = {
        "type": "http",
        "http_version": "1.1",
        "method": method,
        "path": path,
        "raw_path": path.encode(),
        "root_path": root_path,
        "query_string": b"",
        "headers": headers or [],
        "scheme": "http",
    }
    incoming = [{"type": "http.request", "body": body, "more_body": False}]
    never = anyio.Event()
    status: list[int] = []
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        if incoming:
            return incoming.pop(0)
        await never.wait()
        return {"type": "http.disconnect"}  # pragma: no cover

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.start":
            status.append(int(message["status"]))
        elif message["type"] == "http.response.body":
            chunks.append(bytes(message.get("body", b"")))

    with anyio.fail_after(10):
        await app(scope, receive, send)
    return status[0], json.loads(b"".join(chunks) or b"null")


def _agent() -> Agent:
    return Agent("You echo.", model="echo")


async def test_routes_below_the_mount_point_when_path_includes_the_prefix() -> None:
    app = create_app(_agent())
    status, body = await _request(app, "POST", "/agent/run", root_path="/agent", json_body={"prompt": "hi"})
    assert status == 200, body
    assert body["output"] == "Echo: hi"
    assert (await _request(app, "GET", "/agent/health", root_path="/agent"))[0] == 200


async def test_still_routes_when_the_mounting_app_already_stripped_the_prefix() -> None:
    app = create_app(_agent())
    status, body = await _request(app, "POST", "/run", root_path="/agent", json_body={"prompt": "hi"})
    assert status == 200, body
    assert body["output"] == "Echo: hi"


async def test_unknown_routes_and_lookalike_prefixes_still_404() -> None:
    app = create_app(_agent())
    # Under the mount, but not a route.
    assert (await _request(app, "POST", "/agent/nope", root_path="/agent"))[0] == 404
    # "/agentx/run" doesn't start with the mount point "/agent/": not stripped.
    assert (await _request(app, "POST", "/agentx/run", root_path="/agent", json_body={"prompt": "hi"}))[0] == 404


async def test_auth_on_a_mounted_app() -> None:
    app = create_app(_agent(), auth=bearer_token_auth({"tok-a": "alice"}))
    # /health stays open under the mount point.
    assert (await _request(app, "GET", "/agent/health", root_path="/agent"))[0] == 200
    status, body = await _request(app, "POST", "/agent/run", root_path="/agent", json_body={"prompt": "hi"})
    assert status == 401, body
    status, body = await _request(
        app,
        "POST",
        "/agent/run",
        root_path="/agent",
        json_body={"prompt": "hi"},
        headers=[(b"authorization", b"Bearer tok-a")],
    )
    assert status == 200, body


async def test_auth_hooks_see_the_route_path() -> None:
    seen: list[str] = []

    async def hook(request: AuthRequest) -> Identity | None:
        seen.append(request.path)
        return "u1"  # an Identity is the user id

    app = create_app(_agent(), auth=hook)
    status, _ = await _request(app, "POST", "/agent/run", root_path="/agent", json_body={"prompt": "hi"})
    assert status == 200
    assert seen == ["/run"]


async def test_mounted_in_a_real_starlette_app() -> None:
    pytest.importorskip("starlette")
    httpx = pytest.importorskip("httpx")
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Mount, Route

    async def status_route(request: Any) -> JSONResponse:
        return JSONResponse({"ok": True})

    outer = Starlette(routes=[Route("/status", status_route), Mount("/agent", app=create_app(_agent()))])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=outer), base_url="http://test") as client:
        r = await client.post("/agent/run", json={"prompt": "hi"})
        assert r.status_code == 200, r.text
        assert r.json()["output"] == "Echo: hi"
        assert (await client.get("/agent/health")).status_code == 200
        assert (await client.get("/status")).json() == {"ok": True}
