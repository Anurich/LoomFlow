"""``serve_a2a`` and the Studio web app under a URL prefix.

Two ways an app ends up below a prefix, and both pass the prefix in
``root_path`` with the full path in ``path``:

- mounted in Starlette or FastAPI (``Mount("/a2a", app)``);
- behind a proxy that strips a prefix, with ``uvicorn --root-path /p``
  (uvicorn 0.40 puts the prefix back in front of ``path``).

The apps routed on the full path and answered 404 on every route. Studio
also wrote root-relative links and redirects (``/traces``), which leave
the prefix. ``create_app`` from ``loomflow.serve`` is covered by
``test_serve_mount.py``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from loomflow import Agent, studio
from loomflow.a2a import serve_a2a
from loomflow.studio import _state

httpx = pytest.importorskip("httpx")
pytest.importorskip("starlette")
from starlette.applications import Starlette  # noqa: E402
from starlette.routing import Mount  # noqa: E402

pytestmark = pytest.mark.anyio

MSG = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "message/send",
    "params": {"message": {"role": "user", "messageId": "m1", "kind": "message",
                           "parts": [{"kind": "text", "text": "hi"}]}},
}
ATTR_URL = re.compile(r'\s(?:href|src|action)="(/[^"]*)"')


@pytest.fixture(autouse=True)
def _clean_studio(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(studio.ENV_VAR, raising=False)
    monkeypatch.delenv(studio.PROJECT_ENV_VAR, raising=False)
    studio.disable()
    yield
    studio.disable()
    for recorder in _state.all_recorders():
        recorder.close()
    _state._recorders.clear()


def _client(app: Any, root_path: str = "") -> Any:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, root_path=root_path), base_url="http://test")


# ---------------------------------------------------------------------------
# serve_a2a
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("make", "root_path", "prefix"),
    [
        pytest.param(lambda a: Starlette(routes=[Mount("/a2a", app=a)]), "", "/a2a", id="Mount /a2a"),
        pytest.param(lambda a: Starlette(routes=[Mount("/x", app=Starlette(routes=[Mount("/a2a", app=a)]))]),
                     "", "/x/a2a", id="nested Mount /x/a2a"),
        pytest.param(lambda a: a, "/p", "/p", id="proxy root_path /p"),
    ],
)
async def test_a2a_under_a_prefix(make: Any, root_path: str, prefix: str) -> None:
    app = make(serve_a2a(Agent("You echo.", model="echo")))
    async with _client(app, root_path) as client:
        card = await client.get(f"{prefix}/.well-known/agent-card.json")
        assert card.status_code == 200, card.text
        assert card.json()["url"] == f"http://test{prefix}/"  # where clients can reach it
        assert (await client.get(f"{prefix}/.well-known/agent.json")).status_code == 200
        sent = await client.post(f"{prefix}/", json=MSG)
        assert sent.status_code == 200, sent.text
        assert "Echo: hi" in sent.text
        assert (await client.get(f"{prefix}/")).status_code == 405


# ---------------------------------------------------------------------------
# Studio
# ---------------------------------------------------------------------------


async def _recorded_db(tmp_path: Path) -> tuple[Path, str]:
    db = tmp_path / "studio.db"
    studio.enable(db, project="web")
    # Text from a run that looks like a link must stay text, not gain the prefix.
    await Agent("You echo.", model="echo", name="echo").run('see <a href="/evil">this</a> and src="/evil2"')
    assert studio.flush()
    studio.disable()
    trace_id = (await _first_trace_id(db))
    return db, trace_id


async def _first_trace_id(db: Path) -> str:
    import sqlite3

    with sqlite3.connect(db) as conn:
        return str(conn.execute("SELECT trace_id FROM traces").fetchone()[0])


def _links(body: str) -> list[str]:
    return ATTR_URL.findall(body)


@pytest.mark.parametrize(
    ("make", "root_path", "prefix"),
    [
        pytest.param(lambda a: Starlette(routes=[Mount("/studio", app=a)]), "", "/studio", id="Mount /studio"),
        pytest.param(lambda a: Starlette(routes=[Mount("/x", app=Starlette(routes=[Mount("/studio", app=a)]))]),
                     "", "/x/studio", id="nested Mount /x/studio"),
        pytest.param(lambda a: a, "/p", "/p", id="proxy root_path /p"),
    ],
)
async def test_studio_under_a_prefix(tmp_path: Path, make: Any, root_path: str, prefix: str) -> None:
    from loomflow.studio.web import create_app

    db, trace_id = await _recorded_db(tmp_path)
    app = make(create_app(db, allowed_hosts=["test"]))
    async with _client(app, root_path) as client:
        front = await client.get(f"{prefix}/")
        assert front.status_code == 302 and front.headers["location"] == f"{prefix}/traces"

        for path in ("/traces", f"/traces/{trace_id}", "/agents", "/experiments", "/datasets", "/health"):
            page = await client.get(f"{prefix}{path}")
            assert page.status_code == 200, (path, page.text[:200])
            links = _links(page.text)
            assert all(link.startswith(f"{prefix}/") for link in links), (path, links)
        assert (await client.get(f"{prefix}/static/studio.css")).status_code == 200

        trace = (await client.get(f"{prefix}/traces/{trace_id}")).text
        assert "/static/studio.css" in trace and f'href="{prefix}/static/studio.css"' in trace
        # The run's own text: escaped, and not rewritten.
        assert "href=&quot;/evil&quot;" in trace and "src=&quot;/evil2&quot;" in trace
        assert f"{prefix}/evil" not in trace

        # A form posts under the prefix and redirects back under it.
        token = re.search(r'name="token" value="([^"]+)"', trace)
        action = next(a for a in _links(trace) if a.endswith("/scores"))
        assert token is not None and action == f"{prefix}/traces/{trace_id}/scores"
        saved = await client.post(action, data={"token": token[1], "key": "review", "verdict": "good"},
                                  headers={"origin": "http://test"})
        assert saved.status_code == 303 and saved.headers["location"] == f"{prefix}/traces/{trace_id}?saved=score"
        assert "Score saved." in (await client.get(saved.headers["location"])).text

        # A redirect a handler builds from a fixed path gets the prefix too.
        gone = await client.post(f"{prefix}/scores/999999/delete", data={"token": token[1]},
                                 headers={"origin": "http://test"})
        assert gone.status_code == 303 and gone.headers["location"] == f"{prefix}/traces"


async def test_studio_at_the_root_keeps_its_links(tmp_path: Path) -> None:
    from loomflow.studio.web import create_app

    db, trace_id = await _recorded_db(tmp_path)
    async with _client(create_app(db, allowed_hosts=["test"])) as client:
        assert (await client.get("/")).headers["location"] == "/traces"
        page = (await client.get(f"/traces/{trace_id}")).text
        assert 'href="/static/studio.css"' in page and 'href="/traces' in page
        assert "href=&quot;/evil&quot;" in page
