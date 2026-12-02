"""Regression tests for the library bugs found by the 0.25.0 docs audit.

1. ``ToolResult.duration_ms`` is filled in for every executed call.
2. The ``tool_call`` event and audit entry carry ``destructive=True``
   for a tool declared destructive.
3. ``LocalDiskWorkspace``: another author can mark a question
   answered, and a non-owner gets ``PermissionError``.
4. Workspace ``prune`` counts an edit after the last citation as
   activity.
5. An outer ``max_delegation_depth`` holds for nested supervisors.
6. ``Neo4jGraph.transaction()`` re-raises the caller's own exceptions
   unchanged (an ``OSError`` is not ``GraphUnavailable``).
7. Redaction scrubs a stored value inside a longer key whole, and
   ``Skill.from_text`` accepts an indented triple-quoted string.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import pytest

from loomflow import (
    Agent,
    InMemoryWorkspace,
    LocalDiskWorkspace,
    ScriptedModel,
    ScriptedTurn,
    tool,
)
from loomflow.architecture import Supervisor
from loomflow.core.types import ToolCall
from loomflow.graphdb import GraphUnavailable, Neo4jGraph
from loomflow.graphdb import neo4j as graph_module
from loomflow.security import DictSecrets
from loomflow.security.audit import InMemoryAuditLog
from loomflow.security.secrets import redact_secrets
from loomflow.skills import Skill
from loomflow.team import Team
from loomflow.workspace import Note
from loomflow.workspace.disk import _should_prune

pytestmark = pytest.mark.anyio


def _call(name: str, args: dict[str, Any], call_id: str = "c1") -> ScriptedTurn:
    return ScriptedTurn(tool_calls=[ToolCall(id=call_id, tool=name, args=args)])


# ---------------------------------------------------------------------------
# 1. duration_ms
# ---------------------------------------------------------------------------


async def test_after_tool_sees_duration_ms() -> None:
    @tool
    async def slow(x: str) -> str:
        """Sleep a little."""
        await anyio.sleep(0.02)
        return x

    seen: list[float | None] = []
    agent = Agent(
        "x",
        model=ScriptedModel([_call("slow", {"x": "a"}), ScriptedTurn(text="ok")]),
        tools=[slow],
    )

    @agent.after_tool
    async def record(call: Any, result: Any) -> None:
        seen.append(result.duration_ms)

    await agent.run("go")
    assert len(seen) == 1
    assert seen[0] is not None and seen[0] >= 15


async def test_duration_ms_set_when_the_tool_raises() -> None:
    @tool
    def broken() -> str:
        """Fail."""
        raise RuntimeError("boom")

    seen: list[Any] = []
    agent = Agent(
        "x",
        model=ScriptedModel([_call("broken", {}), ScriptedTurn(text="ok")]),
        tools=[broken],
    )

    @agent.after_tool
    async def record(call: Any, result: Any) -> None:
        seen.append(result)

    await agent.run("go")
    assert seen and not seen[0].ok
    assert seen[0].duration_ms is not None


# ---------------------------------------------------------------------------
# 2. destructive flag on the tool_call event and audit entry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("streaming", [True, False])
async def test_tool_call_event_and_audit_say_destructive(streaming: bool) -> None:
    @tool(destructive=True)
    def delete_file(path: str) -> str:
        """Delete a file."""
        return "deleted"

    audit = InMemoryAuditLog()
    agent = Agent(
        "x",
        model=ScriptedModel(
            [_call("delete_file", {"path": "q"}), ScriptedTurn(text="ok")]
        ),
        tools=[delete_file],
        audit_log=audit,
    )
    events: list[Any] = []
    if streaming:
        async for ev in agent.stream("go"):
            events.append(ev)
    else:
        async def collect(ev: Any) -> None:
            events.append(ev)

        await agent.run("go", emit=collect)

    calls = [e for e in events if e.kind == "tool_call"]
    assert calls and calls[0].payload["call"]["destructive"] is True
    entries = [e for e in await audit.all_entries() if e.action == "tool_call"]
    assert entries and entries[0].payload["destructive"] is True


# ---------------------------------------------------------------------------
# 3. LocalDiskWorkspace cross-author updates
# ---------------------------------------------------------------------------


@pytest.fixture(params=["memory", "disk"])
def workspace(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    if request.param == "memory":
        return InMemoryWorkspace()
    return LocalDiskWorkspace(str(tmp_path / "ws"))


async def test_other_author_can_mark_question_answered(workspace: Any) -> None:
    q = await workspace.write_note(
        author="alice", title="Which DB?", body="?", kind="question",
        answered=False, user_id="u",
    )
    a = await workspace.write_note(
        author="bob", title="Use Postgres", body="Postgres", user_id="u",
    )
    updated = await workspace.update_note(
        author="bob", slug=q.slug, body="ignored", user_id="u",
        mark_answered=a.slug,
    )
    assert updated.answered is True
    assert updated.answered_by == a.slug
    assert updated.author == "alice"
    assert updated.body == "?"


async def test_non_owner_update_and_archive_raise_permission_error(
    workspace: Any,
) -> None:
    q = await workspace.write_note(
        author="alice", title="Mine", body="body", user_id="u",
    )
    with pytest.raises(PermissionError):
        await workspace.update_note(
            author="bob", slug=q.slug, body="hijack", user_id="u",
        )
    if isinstance(workspace, LocalDiskWorkspace):
        with pytest.raises(PermissionError):
            await workspace.archive_note(author="bob", slug=q.slug, user_id="u")


async def test_missing_note_still_file_not_found(workspace: Any) -> None:
    with pytest.raises(FileNotFoundError):
        await workspace.update_note(
            author="bob", slug="999-nope", body="x", user_id="u",
            mark_answered="000-x",
        )


# ---------------------------------------------------------------------------
# 4. prune counts an edit after the last citation
# ---------------------------------------------------------------------------


def _note(**over: Any) -> Note:
    now = datetime.now(UTC)
    base: dict[str, Any] = {
        "slug": "001-tip", "title": "Tip", "body": "x", "author": "a",
        "created_at": now, "updated_at": now,
    }
    base.update(over)
    return Note(**base)


def test_prune_keeps_note_edited_after_old_citation() -> None:
    now = datetime.now(UTC)
    note = _note(
        cited_count=1,
        last_cited_at=now - timedelta(days=60),
        updated_at=now,
    )
    assert not _should_prune(
        note, now=now, older_than=timedelta(days=30), min_cited_count=2,
        keep_kind_set=set(),
    )


def test_prune_drops_note_idle_on_both_counts() -> None:
    now = datetime.now(UTC)
    note = _note(
        cited_count=1,
        last_cited_at=now - timedelta(days=60),
        updated_at=now - timedelta(days=45),
    )
    assert _should_prune(
        note, now=now, older_than=timedelta(days=30), min_cited_count=2,
        keep_kind_set=set(),
    )


# ---------------------------------------------------------------------------
# 5. outer max_delegation_depth holds for nested supervisors
# ---------------------------------------------------------------------------


def _delegate(worker: str) -> ScriptedTurn:
    return _call("delegate", {"worker": worker, "instructions": "do it"}, "d")


def _tool_messages(model: ScriptedModel) -> list[str]:
    return [
        str(m.content)
        for m in model.calls[-1].messages
        if m.role.value == "tool"
    ]


async def test_outer_depth_limit_reaches_nested_supervisor() -> None:
    leaf_model = ScriptedModel([ScriptedTurn(text="leaf-out")])
    leaf = Agent("leaf", model=leaf_model)
    inner_model = ScriptedModel([_delegate("leaf"), ScriptedTurn(text="inner-fin")])
    # The inner supervisor's own limit (default 5) is looser.
    inner = Agent(
        "inner", model=inner_model, architecture=Supervisor(workers={"leaf": leaf})
    )
    outer = Team.supervisor(
        workers={"inner": inner},
        model=ScriptedModel([_delegate("inner"), ScriptedTurn(text="fin")]),
        max_delegation_depth=1,
    )
    await outer.run("go")
    refused = _tool_messages(inner_model)
    assert any("delegation depth limit reached (1" in m for m in refused)
    assert not leaf_model.calls


async def test_depth_limit_still_allows_delegation_within_it() -> None:
    leaf_model = ScriptedModel([ScriptedTurn(text="leaf-out")])
    leaf = Agent("leaf", model=leaf_model)
    inner_model = ScriptedModel([_delegate("leaf"), ScriptedTurn(text="inner-fin")])
    inner = Agent(
        "inner", model=inner_model, architecture=Supervisor(workers={"leaf": leaf})
    )
    outer = Team.supervisor(
        workers={"inner": inner},
        model=ScriptedModel([_delegate("inner"), ScriptedTurn(text="fin")]),
        max_delegation_depth=2,
    )
    await outer.run("go")
    assert leaf_model.calls
    assert any("leaf-out" in m for m in _tool_messages(inner_model))


# ---------------------------------------------------------------------------
# 6. Neo4j transaction re-raises the caller's exceptions
# ---------------------------------------------------------------------------


class _Tx:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    async def commit(self) -> None:
        self.log.append("commit")

    async def rollback(self) -> None:
        self.log.append("rollback")


class _Session:
    def __init__(self, log: list[str], fail: BaseException | None) -> None:
        self.log, self.fail = log, fail

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def begin_transaction(self, timeout: float | None = None) -> _Tx:  # noqa: ASYNC109 — mirrors the driver
        if self.fail is not None:
            raise self.fail
        return _Tx(self.log)


class _Driver:
    def __init__(self, fail: BaseException | None = None) -> None:
        self.log: list[str] = []
        self.fail = fail

    def session(self, **kwargs: Any) -> _Session:
        return _Session(self.log, self.fail)


@pytest.fixture
def fake_neo4j(monkeypatch: pytest.MonkeyPatch) -> None:
    module = SimpleNamespace(READ_ACCESS="READ", WRITE_ACCESS="WRITE")
    monkeypatch.setattr(graph_module, "_import_neo4j", lambda: module)


@pytest.mark.parametrize(
    "mine",
    [TimeoutError("payment API timed out"), ConnectionError("refused"), ValueError("no")],
)
async def test_transaction_reraises_callers_exception(
    fake_neo4j: None, mine: Exception
) -> None:
    driver = _Driver()
    graph = Neo4jGraph(driver=driver)
    with pytest.raises(type(mine)) as info:
        async with graph.transaction():
            raise mine
    assert info.value is mine
    assert driver.log == ["rollback"]


async def test_transaction_unreachable_server_is_graph_unavailable(
    fake_neo4j: None,
) -> None:
    graph = Neo4jGraph(driver=_Driver(fail=ConnectionRefusedError("no route")))
    with pytest.raises(GraphUnavailable):
        async with graph.transaction():
            pass


# ---------------------------------------------------------------------------
# 7. redaction and inline skills
# ---------------------------------------------------------------------------


def test_stored_value_inside_longer_key_is_redacted_whole() -> None:
    secrets = DictSecrets({"K": "abcdefghijk"})
    out = secrets.redact("key sk-abcdefghijklmnopqrstuvwxyz1234 end")
    assert out == "key [REDACTED] end"


def test_redaction_keeps_prefixes_and_names() -> None:
    DictSecrets({"T": "tok-value-0123456789"})
    assert (
        redact_secrets("Authorization: Bearer tok-value-0123456789")
        == "Authorization: Bearer [REDACTED]"
    )
    assert redact_secrets("MY_API_KEY=supersecretvalue1") == "MY_API_KEY=[REDACTED]"
    assert redact_secrets("nothing secret here") == "nothing secret here"


def test_skill_from_text_accepts_indented_string() -> None:
    skill = Skill.from_text("""
        ---
        name: tone
        description: Always reply in a brief, factual tone.
        ---
        Stay under 100 words.
        """)
    assert skill.name == "tone"
    assert "Stay under 100 words." in skill.load_body()
