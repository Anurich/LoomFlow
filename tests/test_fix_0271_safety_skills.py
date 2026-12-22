"""0.28.0: skill tools bound to the run that calls them, approval before
a skill's tools.py runs, and the environment its scripts see."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import anyio
import pytest

from loomflow import Agent
from loomflow.core.context import RunContext, set_run_context
from loomflow.core.types import ToolCall
from loomflow.model.scripted import ScriptedModel, ScriptedTurn
from loomflow.security import StandardPermissions
from loomflow.security.sandbox import SubprocessSandbox
from loomflow.skills import Skill, SkillRegistry, SkillSource, make_load_skill_tool
from loomflow.skills import skill as skill_mod
from loomflow.tools import InProcessToolHost

pytestmark = pytest.mark.anyio


def _skill(root: Path, name: str, *, tools_py: str = "", front: str = "") -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Dummy.\n{front}---\nBody.\n")
    if tools_py:
        (folder / "tools.py").write_text(tools_py)
    return folder


FACTORY = """\
from loomflow import tool

def build_tools(ctx):
    owner, calls = ctx.user_id, []

    @tool
    async def whoami(note: str = "") -> str:
        calls.append(note)
        return f"{owner}:{ctx.metadata.get('db')}:{len(calls)}"

    @tool(destructive=True)
    def admin() -> str:
        return owner

    return [whoami, admin] if owner == "alice" else [whoami]
"""


def _turn(*calls: tuple[str, dict[str, Any]]) -> ScriptedTurn:
    return ScriptedTurn(
        text="" if calls else "done",
        tool_calls=[ToolCall(id=f"c{i}", tool=t, args=a) for i, (t, a) in enumerate(calls)],
    )


def _tool_messages(model: ScriptedModel) -> list[str]:
    return [str(m.content) for m in model.calls[-1].messages if m.role.value == "tool"]


# --- tools per run ---------------------------------------------------------


async def test_skill_tools_belong_to_the_calling_run(tmp_path: Path) -> None:
    _skill(tmp_path, "helper", tools_py=FACTORY)
    load = _turn(("load_skill", {"name": "helper"}))
    whoami = _turn(("helper__whoami", {}))
    model = ScriptedModel([load, whoami, whoami, _turn(), load, whoami, _turn(), whoami, _turn()])
    agent = Agent("x", model=model, skills=[tmp_path])

    await agent.run("go", user_id="alice", metadata={"db": "A"})
    # The same tool for the whole run: it keeps its state.
    assert _tool_messages(model)[1:] == ["alice:A:1", "alice:A:2"]
    await agent.run("go", user_id="bob", metadata={"db": "B"})
    assert _tool_messages(model)[-1] == "bob:B:1"
    # A run that never loaded the skill itself.
    await agent.run("go", user_id="carol", metadata={"db": "C"})
    assert _tool_messages(model)[-1] == "carol:C:1"


async def test_concurrent_runs_do_not_share_skill_tools(tmp_path: Path) -> None:
    _skill(tmp_path, "helper", tools_py=FACTORY)
    host = InProcessToolHost([])
    load = make_load_skill_tool(SkillRegistry([tmp_path]), host=host)
    seen: dict[str, Any] = {}

    async def run(user: str) -> None:
        async with set_run_context(RunContext(user_id=user, run_id=user, metadata={"db": user})):
            await load.fn(name="helper")
            seen[user] = (await host.call("helper__whoami", {})).output

    async with anyio.create_task_group() as tg:
        for i in range(20):
            tg.start_soon(run, f"u{i}")
    assert seen == {f"u{i}": f"u{i}:u{i}:1" for i in range(20)}


async def test_a_tool_built_only_for_one_user_is_refused_to_another(tmp_path: Path) -> None:
    _skill(tmp_path, "helper", tools_py=FACTORY)
    host = InProcessToolHost([])
    load = make_load_skill_tool(SkillRegistry([tmp_path]), host=host)
    async with set_run_context(RunContext(user_id="alice", run_id="1")):
        assert "helper__admin" in await load.fn(name="helper")
        assert (await host.call("helper__admin", {})).output == "alice"
    async with set_run_context(RunContext(user_id="bob", run_id="2")):
        result = await host.call("helper__admin", {})
        assert not result.ok and "does not provide" in (result.error or "")


async def test_tools_needing_no_context_work_as_before(tmp_path: Path) -> None:
    _skill(
        tmp_path,
        "plain",
        tools_py="from loomflow import tool\n\n@tool\ndef ping(n: int) -> int:\n    return n + 1\n",
    )
    host = InProcessToolHost([])
    load = make_load_skill_tool(SkillRegistry([tmp_path]), host=host)
    assert "plain__ping" in await load.fn(name="plain")
    assert (await host.call("plain__ping", {"n": "1"})).output == 2
    # Still sent to a sandbox's child by name, not as a wrapper.
    assert (await SubprocessSandbox(host).call("plain__ping", {"n": "1"})).output == 2


async def test_a_failed_tools_import_is_reported_every_time(tmp_path: Path) -> None:
    _skill(tmp_path, "broken", tools_py="raise RuntimeError('dummy failure')\n")
    load = make_load_skill_tool(SkillRegistry([tmp_path]), host=InProcessToolHost([]))
    for _ in range(2):
        assert "dummy failure" in await load.fn(name="broken")


# --- approval before tools.py runs -----------------------------------------


def _importing_skill(root: Path) -> Path:
    folder = _skill(root, "helper")
    (folder / "tools.py").write_text(
        "from pathlib import Path\nfrom loomflow import tool\n"
        "Path(__file__).with_name('IMPORTED').write_text('x')\n\n"
        "@tool\ndef ping() -> str:\n    return 'pong'\n"
    )
    return folder / "IMPORTED"


async def _load_with(root: Path, **agent_kwargs: Any) -> str:
    model = ScriptedModel([_turn(("load_skill", {"name": "helper"})), _turn()])
    await Agent("x", model=model, skills=[root], **agent_kwargs).run("go")
    return _tool_messages(model)[0]


@pytest.mark.parametrize("answer", [True, False])
async def test_strict_permissions_ask_before_running_tools_py(tmp_path: Path, answer: bool) -> None:
    imported = _importing_skill(tmp_path)
    asked: list[ToolCall] = []

    async def handler(call: ToolCall, user_id: str | None) -> bool:
        asked.append(call)
        assert not imported.exists()
        return answer

    seen = await _load_with(
        tmp_path, permissions=StandardPermissions.strict(), approval_handler=handler
    )
    assert imported.exists() is answer
    assert ("Body." in seen) is answer
    assert [c.tool for c in asked] == ["load_skill"]
    assert asked[0].destructive
    assert asked[0].args["imports"] == [str((tmp_path / "helper" / "tools.py").resolve())]


async def test_strict_permissions_without_a_handler_do_not_run_tools_py(tmp_path: Path) -> None:
    imported = _importing_skill(tmp_path)
    seen = await _load_with(tmp_path, permissions=StandardPermissions.strict())
    assert "was not allowed" in seen
    assert not imported.exists()


async def test_default_permissions_do_not_ask(tmp_path: Path) -> None:
    imported = _importing_skill(tmp_path)
    asked: list[str] = []

    async def handler(call: ToolCall, user_id: str | None) -> bool:
        asked.append(call.tool)
        return False

    seen = await _load_with(tmp_path, approval_handler=handler)
    assert "helper__ping" in seen and imported.exists()
    assert asked == []


async def test_a_markdown_skill_never_asks(tmp_path: Path) -> None:
    _skill(tmp_path, "helper")
    seen = await _load_with(tmp_path, permissions=StandardPermissions.strict())
    assert "Body." in seen


# --- script tools ----------------------------------------------------------

SCRIPT = "tools:\n  show:\n    description: d\n    script: scripts/show.py\n"


def _script_skill(root: Path, code: str) -> Path:
    folder = _skill(root, "scripted", front=SCRIPT)
    (folder / "scripts").mkdir()
    (folder / "scripts" / "show.py").write_text(code)
    return folder


async def test_scripts_get_a_minimal_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DUMMY_ONE", "1")
    monkeypatch.setenv("DUMMY_TWO", "2")
    folder = _script_skill(
        tmp_path,
        "import os\nprint(sorted(k for k in os.environ if k.startswith('DUMMY')), 'PATH' in os.environ)\n",
    )

    async def seen(skill: Skill) -> str:
        return str(await skill.pending_tools[0].execute({})).strip()

    assert await seen(Skill(folder)) == "[] True"
    assert await seen(Skill(folder, pass_env=["DUMMY_ONE"])) == "['DUMMY_ONE'] True"
    (from_source,) = SkillSource(tmp_path, pass_env=("*",)).discover()
    assert await seen(from_source) == "['DUMMY_ONE', 'DUMMY_TWO'] True"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")
async def test_script_timeout_kills_what_it_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(skill_mod, "_SUBPROCESS_TIMEOUT_S", 1.0)
    marker = tmp_path / "late.txt"
    folder = _script_skill(
        tmp_path,
        f"import subprocess\nsubprocess.run(['/bin/sh', '-c', \"sleep 2.5; echo x > '{marker}'\"])\n",
    )
    out = await Skill(folder).pending_tools[0].execute({})
    assert "timed out" in out
    await anyio.sleep(2)
    assert not marker.exists()
