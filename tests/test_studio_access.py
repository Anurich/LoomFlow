"""Who may use Studio: its token, and what it doesn't do without one
when other computers can reach it."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from loomflow import Agent
from loomflow.cli import main
from loomflow.model.scripted import ScriptedModel
from loomflow.studio import _access
from loomflow.studio.web import create_app

from .test_studio import _clean_studio, _dataset, _get

__all__ = ["_clean_studio"]
pytestmark = pytest.mark.anyio

TOKEN = "correct horse battery"


async def _log_in(app: Any, access: str = TOKEN, next: str = "/traces?q=a", **headers: str) -> Any:  # noqa: A002
    return await _get(app, "/login", "POST", form={"access": access, "next": next}, headers=headers)


def _agent() -> Agent:
    return Agent("x", name="billing", model=ScriptedModel([]))


async def test_a_token_guards_every_page_until_you_log_in(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    dataset_id = await _dataset(db)
    app = create_app(db, agents=[_agent()], access_token=TOKEN)
    for path in ("/", "/traces", f"/datasets/{dataset_id}.jsonl", "/evals/new", "/static/studio.js", "/nowhere"):
        status, headers, body = await _get(app, path)
        assert status == 401 and "Token" in body and "refunds" not in body and TOKEN not in body, path
    status, _, body = await _get(app, "/evals", "POST", form={"agent": "billing"})
    assert status == 401
    assert (await _get(app, "/health"))[2] == '{"ok": true}'
    assert (await _get(app, "/static/studio.css"))[0] == 200

    status, headers, body = await _log_in(app, "correct horse batterx")
    assert status == 401 and "isn&#x27;t the token" in body and "set-cookie" not in headers
    status, headers, _ = await _log_in(app)
    assert status == 303 and headers["location"] == "/traces?q=a"
    cookie = headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and "Path=/;" in cookie and "Secure" not in cookie
    assert TOKEN not in cookie
    mine = {"cookie": "other=1; " + cookie.split(";")[0]}
    status, headers, body = await _get(app, f"/datasets/{dataset_id}", headers=mine)
    assert status == 200 and "refunds" in body and headers["cache-control"] == "no-store"
    assert (await _get(app, "/traces", headers={"cookie": "loomflow_studio=made-up"}))[0] == 401
    # The cookie is no substitute for a form's own token.
    assert (await _get(app, f"/datasets/{dataset_id}/delete", "POST", form={}, headers=mine))[0] == 403


async def test_wrong_tokens_have_to_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app(tmp_path / "s.db", access_token=TOKEN)
    clock = [1000.0]
    monkeypatch.setattr(_access.time, "monotonic", lambda: clock[0])
    assert [(await _log_in(app, "nope"))[0] for _ in range(4)] == [401, 401, 401, 429]
    status, _, body = await _log_in(app)
    assert status == 429 and "Wait 1 second," in body, "even the right one waits"
    waits = []
    for _ in range(8):
        clock[0] += 61
        await _log_in(app, "nope")
        waits.append(int((await _log_in(app))[2].split("Wait ")[1].split()[0]))
    assert waits == [2, 4, 8, 16, 32, 60, 60, 60]
    clock[0] += 61
    assert (await _log_in(app))[0] == 303


async def test_a_session_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app(tmp_path / "s.db", access_token=TOKEN)
    clock = [1000.0]
    monkeypatch.setattr(_access.time, "monotonic", lambda: clock[0])
    cookie = {"cookie": (await _log_in(app))[1]["set-cookie"].split(";")[0]}
    assert (await _get(app, "/traces", headers=cookie))[0] == 200
    clock[0] += _access.SESSION_SECONDS + 1
    assert (await _get(app, "/traces", headers=cookie))[0] == 401
    # Nor does it work on another Studio with the same token.
    clock[0] = 1000.0
    assert (await _get(create_app(tmp_path / "s.db", access_token=TOKEN), "/traces", headers=cookie))[0] == 401


@pytest.mark.parametrize("there", ["https://evil.example", "//evil.example", "/\\evil.example", "/a\r\nx: y", "evil", ""])
async def test_logging_in_never_leads_to_another_site(tmp_path: Path, there: str) -> None:
    _, headers, _ = await _log_in(create_app(tmp_path / "s.db", access_token=TOKEN), next=there)
    assert headers["location"] == "/traces"


async def test_another_site_cannot_log_you_in(tmp_path: Path) -> None:
    app = create_app(tmp_path / "s.db", access_token=TOKEN)
    assert (await _log_in(app, origin="https://evil.example", host="localhost:7600"))[0] == 403
    assert (await _log_in(app, **{"sec-fetch-site": "cross-site"}))[0] == 403
    assert (await _log_in(app, host="evil.example"))[0] == 421


async def test_the_cookie_of_a_mounted_app_stays_under_it(tmp_path: Path) -> None:
    app = create_app(tmp_path / "s.db", access_token=TOKEN)

    async def mounted(scope: Any, receive: Any, send: Any) -> None:
        await app({**scope, "root_path": "/studio", "path": "/studio" + scope["path"], "scheme": "https"}, receive, send)

    _, _, body = await _get(mounted, "/traces")
    assert 'action="/studio/login"' in body and 'name="next" value="/traces"' in body
    _, headers, _ = await _log_in(mounted)
    assert headers["location"] == "/studio/traces?q=a"
    assert "Path=/studio;" in headers["set-cookie"] and headers["set-cookie"].endswith("; Secure")


@pytest.mark.parametrize("token", ["", "short"])
def test_a_token_worth_guessing_is_refused(tmp_path: Path, token: str) -> None:
    with pytest.raises(ValueError, match="at least 12 characters"):
        create_app(tmp_path / "s.db", access_token=token)


async def test_agents_dont_run_for_the_network_without_a_token(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    await _dataset(db)
    for host in ("0.0.0.0", "192.168.1.5", "studio.example.com"):
        app = create_app(db, agents=["no_such_module:agent"], host=host)  # not even imported
        _, _, body = await _get(app, "/evals/new")
        assert "without a token" in body and "--token" in body and "<form" not in body
        assert (await _get(app, "/evals", "POST", form={"agent": "billing"}))[0] == 403
    for kwargs in ({"host": "0.0.0.0", "access_token": TOKEN}, {"host": "127.0.0.1"}, {"host": "localhost"}, {}):
        app = create_app(db, agents=[_agent()], **kwargs)
        cookie = {}
        if "access_token" in kwargs:
            cookie = {"cookie": (await _log_in(app))[1]["set-cookie"].split(";")[0]}
        assert "without a token" not in (await _get(app, "/evals/new", headers=cookie))[2]


def test_the_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    uvicorn = types.ModuleType("uvicorn")
    uvicorn.run = lambda app, **kwargs: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    (tmp_path / "access_probe.py").write_text("from loomflow import Agent\nagent = Agent('x', name='x', model='echo')\n")
    (tmp_path / "access_bad.py").write_text("\nraise RuntimeError('no database')\n")
    run = ["studio", "--agent", "access_probe:agent"]

    def said(*more: str) -> str:
        assert main([*run, *more]) == 0
        return capsys.readouterr().err

    assert "can run from the page: access_probe:agent" in said()
    assert "Not running agents" in said("--host", "0.0.0.0")
    # A proxy on this computer that others reach by name.
    assert "as studio.example.com" in said("--allow-host", "studio.example.com", "--root-path", "/studio")
    assert "can run from the page" in said("--allow-host", "shop.localhost")
    assert "There's no token" in said("--root-path", "/studio") and "There's no token" not in said()
    with_token = said("--host", "0.0.0.0", "--token", TOKEN)
    assert "can run from the page" in with_token and "token once" in with_token and TOKEN not in with_token
    monkeypatch.setenv(_access.TOKEN_ENV, TOKEN)
    assert "token once" in said() and "can run from the page" in said("--host", "0.0.0.0")
    assert main([*run, "--token", "short"]) == 1
    assert "12 characters" in capsys.readouterr().err
    assert main(["studio", "--agent", "access_bad:agent"]) == 1
    message = capsys.readouterr().err
    assert "couldn't load access_bad:agent: RuntimeError: no database" in message and "access_bad.py, line 2" in message


@pytest.mark.parametrize("other", [
    'prefs={"theme":"dark"}', "sidebar[open]=1", "a=hello world", "name=Jos\u00e9", "loomflow_studio=old", "novalue", "",
])
def test_other_cookies_on_the_host_dont_lock_you_out(other: str) -> None:
    access = _access.Access(TOKEN)
    session = access.enter("127.0.0.1", TOKEN)
    ours = f"loomflow_studio={session}"
    for header in (f"{other}; {ours}", f"{ours}; {other}"):
        assert access.allows({"cookie": header}, "loomflow_studio")
    assert not access.allows({"cookie": other}, "loomflow_studio")
    assert not access.allows({"cookie": f"x{ours}"}, "loomflow_studio")
