"""``loom studio --root-path``: Studio behind a proxy that strips a prefix.

The proxy receives ``/studio/traces`` and forwards ``/traces``. uvicorn's
``root_path`` tells Studio the prefix, so its links, stylesheet, form
actions and redirects point under ``/studio``. Without the option,
``loom studio`` behind such a proxy wrote links to the root, outside the
prefix, and the page lost its styling and links.
"""

from __future__ import annotations

import re
import socket
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest

import loomflow
from loomflow.cli import main

ATTR_URL = re.compile(r'\s(?:href|src|action)="(/[^"]*)"')


@pytest.fixture
def fake_uvicorn(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    captured: dict[str, Any] = {"opened": []}
    module = types.ModuleType("uvicorn")

    def run(app: Any, **kwargs: Any) -> None:
        captured["app"] = app
        captured.update(kwargs)

    module.run = run  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "uvicorn", module)
    monkeypatch.setattr("webbrowser.open", captured["opened"].append)
    return captured


@pytest.mark.parametrize(
    ("given", "root"),
    [("/studio", "/studio"), ("studio", "/studio"), ("/studio/", "/studio"), ("/tools/studio", "/tools/studio"),
     ("/", "")],
)
def test_root_path_reaches_uvicorn(tmp_path: Path, fake_uvicorn: dict[str, Any], given: str, root: str) -> None:
    assert main(["studio", "--db", str(tmp_path / "s.db"), "--root-path", given]) == 0
    assert fake_uvicorn["root_path"] == root


def test_no_root_path_by_default(tmp_path: Path, fake_uvicorn: dict[str, Any]) -> None:
    assert main(["studio", "--db", str(tmp_path / "s.db"), "--open"]) == 0
    assert fake_uvicorn.get("root_path", "") == ""
    assert fake_uvicorn["opened"] == ["http://127.0.0.1:7600"]


@pytest.mark.parametrize("given", ["/st udio", "/studio?x=1", "/stüdio", "/studio#top"])
def test_a_root_path_that_isnt_a_url_path_is_refused(
    tmp_path: Path, fake_uvicorn: dict[str, Any], capsys: pytest.CaptureFixture[str], given: str
) -> None:
    assert main(["studio", "--db", str(tmp_path / "s.db"), "--root-path", given]) == 1
    assert "--root-path" in capsys.readouterr().err
    assert "app" not in fake_uvicorn  # the server didn't start


def test_the_message_says_to_open_it_through_the_proxy(
    tmp_path: Path, fake_uvicorn: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["studio", "--db", str(tmp_path / "s.db"), "--root-path", "/studio", "--open"]) == 0
    err = capsys.readouterr().err
    assert "/studio" in err and "proxy" in err
    # Its own address isn't the one to open: the links on it point under /studio.
    assert fake_uvicorn["opened"] == []


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_a_real_loom_studio_process_under_a_root_path(tmp_path: Path) -> None:
    pytest.importorskip("uvicorn")
    httpx = pytest.importorskip("httpx")
    port = _free_port()
    env = {"PYTHONPATH": str(Path(loomflow.__file__).parents[1]), "PATH": "", "OPENAI_API_KEY": ""}
    proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; from loomflow.cli import main; sys.exit(main())",
         "studio", "--db", str(tmp_path / "s.db"), "--port", str(port), "--root-path", "/studio"],
        cwd=tmp_path, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 20
        while True:
            try:
                httpx.get(f"{base}/health", timeout=2)
                break
            except httpx.HTTPError:
                if proc.poll() is not None or time.time() > deadline:
                    raise AssertionError(proc.stderr.read().decode() if proc.stderr else "no answer") from None
                time.sleep(0.1)
        # What the proxy forwards for /studio/ and /studio/traces.
        front = httpx.get(f"{base}/")
        assert front.status_code == 302 and front.headers["location"] == "/studio/traces"
        page = httpx.get(f"{base}/traces")
        assert page.status_code == 200
        links = ATTR_URL.findall(page.text)
        assert links and all(link.startswith("/studio/") for link in links), links
        assert httpx.get(f"{base}/static/studio.css").status_code == 200
    finally:
        proc.terminate()
        proc.wait(10)
