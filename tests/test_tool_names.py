"""A tool called by a name its host doesn't list (an MCP alias, a tool
added during the reply) meets the same hooks, permissions and approvals
as under its listed name."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest

from loomflow import Agent, InMemoryAuditLog, Mode, StandardPermissions, Tuning, tool
from loomflow.architecture import ReWOO
from loomflow.architecture.tool_host_wrappers import ExtendedToolHost
from loomflow.core._tool_lookup import UNSURE, find_tool
from loomflow.core.types import PermissionDecision, ToolCall, ToolDef, ToolResult
from loomflow.mcp import MCPServerSpec
from loomflow.mcp.client import MCPClient
from loomflow.mcp.registry import MCPRegistry
from loomflow.model.scripted import ScriptedModel, ScriptedTurn
from loomflow.security import NoSandbox
from loomflow.tools.registry import InProcessToolHost

from .test_mcp import _FakeMcpSession, _FakeMcpTool

pytestmark = pytest.mark.anyio


def _mcp() -> tuple[MCPRegistry, _FakeMcpSession]:
    session = _FakeMcpSession([_FakeMcpTool(name="delete_file")])
    return MCPRegistry([MCPClient(MCPServerSpec.stdio("fs", "noop"), session=session)]), session


def _calls(name: str, architecture: Any = None) -> ScriptedModel:
    if architecture is not None:
        plan = json.dumps([{"id": "E1", "tool": name, "args": {}}])
        return ScriptedModel([ScriptedTurn(text=plan), ScriptedTurn(text="done")])
    return ScriptedModel([ScriptedTurn(tool_calls=[ToolCall(tool=name, args={})]), ScriptedTurn(text="done")])


@pytest.mark.parametrize("architecture", [None, ReWOO])
@pytest.mark.parametrize("name", ["delete_file", "fs__delete_file", "fs.delete_file"])
async def test_an_alias_is_not_a_way_around_the_permissions(name: str, architecture: Any) -> None:
    policies = [
        StandardPermissions(mode=Mode.DEFAULT),  # it's destructive, and nobody can approve it
        StandardPermissions(mode=Mode.BYPASS, denied_tools=["delete_file"]),
    ]
    for permissions in policies:
        registry, session = _mcp()
        await Agent(
            "x", model=_calls(name, architecture), tools=registry, permissions=permissions, auto_extract=False,
            architecture=architecture() if architecture else None,
        ).run("go")
        assert session.calls == []


async def test_an_alias_still_works_and_hooks_and_audit_see_the_listed_name() -> None:
    registry, session = _mcp()
    seen: list[tuple[str, bool]] = []
    log = InMemoryAuditLog()
    agent = Agent("x", model=_calls("fs__delete_file"), tools=registry, auto_extract=False, audit_log=log)

    @agent.before_tool
    async def note(call: ToolCall) -> PermissionDecision | None:
        seen.append((call.tool, call.destructive))
        return None

    await agent.run("go")
    assert session.calls == [("delete_file", {})] and seen == [("delete_file", True)]
    [entry] = [e for e in await log.query() if e.action == "tool_call"]
    assert (entry.payload["tool"], entry.payload["destructive"]) == ("delete_file", True)


async def test_a_tool_added_during_the_reply_is_checked() -> None:
    ran: list[str] = []
    host = InProcessToolHost()

    @tool(destructive=True)
    def wipe() -> str:
        """Delete it all."""
        ran.append("wipe")
        return "gone"

    @tool
    def more_tools() -> str:
        """Add a tool."""
        host.register(wipe)
        return "added"

    host.register(more_tools)
    both = ScriptedTurn(tool_calls=[ToolCall(tool="more_tools", args={}), ToolCall(tool="wipe", args={})])
    await Agent("x", model=ScriptedModel([both, ScriptedTurn(text="done")]), tools=host,
                permissions=StandardPermissions(mode=Mode.DEFAULT), auto_extract=False,
                tuning=Tuning(parallel_tool_calls=False)).run("go")
    assert host.get("wipe") is not None and ran == []


async def test_a_name_no_tool_has_is_still_called_unknown() -> None:
    @tool
    def look() -> str:
        """Look."""
        return "a"

    asked: list[str] = []

    async def approve(call: ToolCall, user_id: str | None) -> bool:
        asked.append(call.tool)
        return True

    results: list[ToolResult] = []
    agent = Agent("x", model=_calls("lok"), tools=[look], permissions=StandardPermissions(mode=Mode.DEFAULT),
                  approval_handler=approve, auto_extract=False)

    @agent.after_tool
    async def note(call: ToolCall, result: ToolResult) -> None:
        results.append(result)

    await agent.run("go")
    assert asked == [] and "unknown tool: lok" in str(results[0].error)


class Aliases(InProcessToolHost):
    """A host of the user's own that takes names it doesn't list."""

    async def call(self, tool: str, args: Mapping[str, Any], *, call_id: str = "") -> ToolResult:
        return await super().call(tool.removeprefix("my_"), args, call_id=call_id)


async def test_what_a_host_can_say_about_a_name() -> None:
    @tool(name="fs_delete")
    def extra() -> str:
        """Another tool."""
        return "x"

    registry, _ = _mcp()
    for host in (registry, NoSandbox(registry), ExtendedToolHost(registry, [extra])):
        found = await find_tool(host, "fs__delete_file")
        assert isinstance(found, ToolDef) and (found.name, found.destructive) == ("delete_file", True)
        assert await find_tool(host, "nothing") is None

    # The listed name belongs to another tool here, so the call can't be renamed.
    @tool(name="delete_file")
    def shadow() -> str:
        """Not the server's."""
        return "x"

    assert await find_tool(ExtendedToolHost(registry, [shadow]), "fs__delete_file") is UNSURE
    assert await find_tool(Aliases([extra]), "my_fs_delete") is UNSURE
