"""Found by a review of the new Studio: a hook that ran a user's own
code, line breaks a browser changes, half characters, a slow line of
Markdown, and a list read while runs are being written."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pytest

import loomflow.studio as studio
from loomflow import Agent, Workflow
from loomflow.model.scripted import ScriptedModel, ScriptedTurn
from loomflow.studio import _markdown, _store
from loomflow.studio._store import StudioStore
from loomflow.studio.web import create_app
from loomflow.workflow import step

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def _clean_studio(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in (studio.ENV_VAR, studio.PROJECT_ENV_VAR, studio.KEEP_DAYS_ENV_VAR):
        monkeypatch.delenv(name, raising=False)
    studio.disable()
    yield
    studio.disable()


class AttrDict(dict[str, Any]):
    """The common dict with attribute access: a missing one is a KeyError."""

    def __getattr__(self, name: str) -> Any:
        return self[name]


async def _request(app: Any, path: str, form: dict[str, str] | None = None) -> tuple[int, str]:
    path, _, query = path.partition("?")
    body = urlencode(form or {}).encode()
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": body}

    async def send(message: Any) -> None:
        sent.append(message)

    await app({
        "type": "http", "method": "GET" if form is None else "POST", "path": path, "query_string": query.encode(),
        "headers": [(b"host", b"localhost"), (b"content-type", b"application/x-www-form-urlencoded")],
    }, receive, send)
    return sent[0]["status"], sent[1]["body"].decode("utf-8")


def _token(page: str) -> str:
    found = re.search(r'name="token" value="([^"]+)"', page)
    assert found is not None
    return found[1]


@pytest.mark.parametrize("recorded", [False, True])
async def test_a_step_may_return_an_object_whose_attributes_raise(tmp_path: Path, recorded: bool) -> None:
    if recorded:
        studio.enable(tmp_path / "studio.db")

    @step
    async def inner(value: Any) -> Any:
        return AttrDict(n=value["n"] + 1)

    async def outer(value: Any) -> Any:
        return AttrDict(n=(await inner(value))["n"] + 1)

    result = await Workflow.chain([outer, outer]).run({"n": 1})
    assert result.output == {"n": 5}
    branches = await Workflow.parallel([outer, outer]).run({"n": 1})
    assert branches.output is not None


async def _case_db(tmp_path: Path, expected: str) -> tuple[Path, str]:
    db = tmp_path / "studio.db"
    with StudioStore(db).write() as conn:
        dataset = StudioStore.add_dataset_case(
            conn, project="p", dataset="d", input="How?", expected=expected, trace_id=None)
    return db, dataset


async def test_saving_a_case_unchanged_keeps_its_line_breaks(tmp_path: Path) -> None:
    expected = "Steps:\n1. open\n2. pay"
    db, dataset = await _case_db(tmp_path, expected)
    app = create_app(db)
    case = StudioStore(db, readonly=True).get_dataset(dataset)["cases"][0]  # type: ignore[index]
    _, page = await _request(app, f"/datasets/{dataset}")
    action = f"/datasets/{dataset}/cases"
    status, _ = await _request(app, action, {  # as a browser sends a text box
        "token": _token(page), "case": case["id"], "input": "How?", "expected": expected.replace("\n", "\r\n")})
    assert status == 303
    stored = StudioStore(db, readonly=True).get_dataset(dataset)["cases"][0]  # type: ignore[index]
    assert stored["expected"] == expected


async def test_half_an_emoji_in_recorded_json_opens(tmp_path: Path) -> None:
    db = tmp_path / "studio.db"
    studio.enable(db)
    reply = json.dumps({"title": "ok \ud83d"})  # stored escaped, so the file takes it
    await Agent("Help.", name="a", model=ScriptedModel([ScriptedTurn(text=reply)])).run("hi")
    studio.flush()
    app = create_app(db)
    trace = StudioStore(db, readonly=True).list_traces()["traces"][0]["trace_id"]
    spans = StudioStore(db, readonly=True).get_trace(trace)["spans"]  # type: ignore[index]
    for path in ("", "?view=whole", *(f"?span={s['span_id']}" for s in spans)):
        status, _ = await _request(app, f"/traces/{trace}{path}")
        assert status == 200, path


def test_pasted_cases_lose_half_characters() -> None:
    from loomflow.studio._evals import read_cases

    case = read_cases('{"input": "a \\ud83d", "expected": "b", "metadata": {"k": ["\\ud83d"]}}')[0]
    (case.input + str(case.metadata)).encode("utf-8")


def test_a_line_of_spaces_after_a_fence_is_quick() -> None:
    line = "```" + " " * 60_000 + "`"
    started = time.perf_counter()
    _markdown.render(line)
    assert time.perf_counter() - started < 1.0
    assert "<pre>x</pre>" in _markdown.render("```  python title\nx\n```")


async def test_a_page_reads_one_moment_of_the_file(tmp_path: Path) -> None:
    """A live run's row is replaced (it gets a new rowid) while a page
    makes several queries: they have to see the same rows."""
    db = tmp_path / "studio.db"
    studio.enable(db)
    await Agent("Help.", name="a", model=ScriptedModel([ScriptedTurn(text="ok")])).run("hi")
    studio.flush()
    store = StudioStore(db, readonly=True)
    with store._read() as conn:
        before = conn.execute("SELECT rowid, output FROM traces").fetchall()
        with sqlite3.connect(db) as other:
            other.execute("UPDATE traces SET rowid = rowid + 100, output = 'later'")
        assert [tuple(r) for r in conn.execute("SELECT rowid, output FROM traces")] == [tuple(r) for r in before]
    with store._read() as conn:
        assert conn.execute("SELECT output FROM traces").fetchone()[0] == "later"


async def test_a_page_opened_while_the_file_is_being_made(tmp_path: Path) -> None:
    db = tmp_path / "studio.db"
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA journal_mode=WAL")  # the first step: a file with no tables
    conn.close()
    assert db.stat().st_size > 0
    status, page = await _request(create_app(db), "/traces")
    assert status == 200 and "No runs yet" in page


def test_a_new_file_gets_all_its_tables_or_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A page that reads while the file is being made never sees half of them."""
    monkeypatch.setattr(_store, "_SCHEMA", "CREATE TABLE one (x); CREATE TABLE one (x)")  # stops midway
    db = tmp_path / "studio.db"
    with pytest.raises(sqlite3.OperationalError):
        StudioStore(db)
    monkeypatch.undo()
    assert StudioStore(db, readonly=True).is_blank()
    assert StudioStore(db).list_traces()["traces"] == []
