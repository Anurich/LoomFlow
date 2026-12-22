"""0.28.0: the built-in tools under the sandboxes, timeouts that end
everything a call started, and edits that keep a file's bytes."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import anyio
import pytest

from loomflow import tool
from loomflow.core.types import ToolResult
from loomflow.security.sandbox import FilesystemSandbox, OSSandbox, SubprocessSandbox
from loomflow.security.sandbox import os_sandbox as os_sandbox_mod
from loomflow.tools import (
    InProcessToolHost,
    SubprocessExecutor,
    bash_tool,
    edit_tool,
    filesystem_tools,
    read_tool,
    write_tool,
)

pytestmark = pytest.mark.anyio

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell and signals")


@tool
def big_result(n: int) -> str:
    return "x" * n


@tool
def unpicklable_result() -> Any:
    return lambda: None


@tool
def leaves_grandchild(marker: str) -> str:
    subprocess.run(["/bin/sh", "-c", f"sleep 3; echo late > '{marker}'"])
    return "done"


@tool
def leaves_grandchild_in_own_session(marker: str) -> str:
    subprocess.run(
        ["/bin/sh", "-c", f"sleep 3; echo late > '{marker}'"], start_new_session=True
    )
    return "done"


def _sandbox(kind: str, host: InProcessToolHost, root: Path, seconds: float = 20) -> Any:
    if kind == "subprocess":
        return SubprocessSandbox(host, timeout_seconds=seconds)
    box = OSSandbox(host, roots=[root], timeout_seconds=seconds)
    if kind == "os" and box.mode == "degraded":
        pytest.skip("no kernel sandbox on this host")
    return box


@pytest.fixture(params=["subprocess", "os", "degraded"])
def kind(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    if request.param == "degraded":
        monkeypatch.setattr(os_sandbox_mod, "_detect_mode", lambda: "degraded")
    return str(request.param)


# --- the built-in tools give the same results in a sandbox as outside ------


@posix_only
async def test_builtin_tools_run_under_every_sandbox(kind: str, tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, Any]]] = [
        ("write", {"path": "sub/a.txt", "content": "one\ntwo\n"}),
        # A stringified number, as models send: coerced as outside.
        ("read", {"path": "sub/a.txt", "offset": "1"}),
        ("edit", {"path": "sub/a.txt", "old_string": "two", "new_string": "2"}),
        ("grep", {"pattern": "^2$"}),
        ("find", {"glob": "*.txt"}),
        ("ls", {"path": "sub"}),
        ("read", {"path": "missing.txt"}),
        ("bash", {"command": "cat sub/a.txt; echo oops >&2; exit 3"}),
    ]

    async def outputs(host: Any) -> list[ToolResult]:
        return [await host.call(name, args, call_id="c") for name, args in calls]

    async def run(where: Path, wrap: bool) -> list[Any]:
        where.mkdir()  # noqa: ASYNC240
        host = InProcessToolHost([*filesystem_tools(where), bash_tool(where)])
        results = await outputs(_sandbox(kind, host, where) if wrap else host)
        assert [r.error or r.reason for r in results] == [None] * len(calls)
        return [r.output for r in results]

    assert await run(tmp_path / "in", True) == await run(tmp_path / "out", False)


@posix_only
async def test_workdir_limit_holds_under_every_sandbox(kind: str, tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "outside.txt").write_text("dummy")
    box = _sandbox(kind, InProcessToolHost(filesystem_tools(work)), work)
    for name, args in (
        ("read", {"path": "../outside.txt"}),
        ("write", {"path": "../outside.txt", "content": "changed"}),
    ):
        result = await box.call(name, args, call_id="c")
        text = f"{result.output} {result.error} {result.reason}"
        assert "escapes workdir" in text or "outside the allowed roots" in text
    assert (tmp_path / "outside.txt").read_text() == "dummy"


@posix_only
async def test_os_sandbox_contains_the_shell(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("dummy-outside")
    box = _sandbox("os", InProcessToolHost([bash_tool(work)]), work)
    result = await box.call("bash", {"command": f"cat '{outside}'; echo x > '{outside}'"})
    assert result.ok, result.error
    assert "dummy-outside" not in result.output
    assert outside.read_text() == "dummy-outside"


@posix_only
async def test_bash_timeout_works_inside_a_sandbox(kind: str, tmp_path: Path) -> None:
    box = _sandbox(kind, InProcessToolHost([bash_tool(tmp_path)]), tmp_path)
    result = await box.call(
        "bash", {"command": "(sleep 1.5; echo late > late.txt) & sleep 9", "timeout_sec": 0.5}
    )
    assert result.ok and "timed out after 0.5s" in result.output
    await anyio.sleep(1.5)
    assert not (tmp_path / "late.txt").exists()


def test_a_renamed_bash_tool_is_still_known_as_a_shell(tmp_path: Path) -> None:
    host = InProcessToolHost([bash_tool(tmp_path, name="helper")])
    box = FilesystemSandbox(host, roots=[tmp_path])
    assert box._is_shell_tool("helper", {})


# --- sandbox results and timeouts ------------------------------------------


async def test_subprocess_sandbox_returns_large_results() -> None:
    box = SubprocessSandbox(InProcessToolHost([big_result]), timeout_seconds=15)
    began = time.monotonic()
    result = await box.call("big_result", {"n": 2_000_000})
    assert result.ok, result.error
    assert len(result.output) == 2_000_000
    assert time.monotonic() - began < 10


async def test_subprocess_sandbox_reports_an_unpicklable_result() -> None:
    box = SubprocessSandbox(InProcessToolHost([unpicklable_result]), timeout_seconds=15)
    result = await box.call("unpicklable_result", {})
    assert not result.ok
    assert "<lambda>" in (result.error or "")


@posix_only
async def test_sandbox_timeout_kills_grandchildren(kind: str, tmp_path: Path) -> None:
    host = InProcessToolHost([leaves_grandchild, leaves_grandchild_in_own_session])
    box = _sandbox(kind, host, tmp_path, seconds=1.5)
    errors: dict[str, str | None] = {}

    async def call(name: str) -> None:
        result = await box.call(name, {"marker": str(tmp_path / f"{name}.late")})
        errors[name] = result.error

    names = ("leaves_grandchild", "leaves_grandchild_in_own_session")
    async with anyio.create_task_group() as tg:
        for name in names:
            tg.start_soon(call, name)
    assert all("exceeded 1.5s" in (errors[name] or "") for name in names), errors
    await anyio.sleep(3.2)
    assert list(tmp_path.glob("*.late")) == []  # noqa: ASYNC240


@posix_only
async def test_cancelling_a_sandboxed_call_stops_the_child(tmp_path: Path) -> None:
    box = SubprocessSandbox(InProcessToolHost([leaves_grandchild]), timeout_seconds=30)
    marker = tmp_path / "late.txt"
    began = time.monotonic()
    with anyio.move_on_after(1.5):
        await box.call("leaves_grandchild", {"marker": str(marker)})
    assert time.monotonic() - began < 3
    await anyio.sleep(3.2)
    assert not marker.exists()


@posix_only
async def test_executor_timeout_kills_grandchildren(tmp_path: Path) -> None:
    marker = tmp_path / "late.txt"
    result = await SubprocessExecutor().run(
        f"(sleep 2; echo late > '{marker}') & sleep 9", language="bash", timeout_s=0.5
    )
    assert result.timed_out
    await anyio.sleep(2.2)
    assert not marker.exists()


def test_degraded_os_sandbox_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    monkeypatch.setattr(os_sandbox_mod, "_detect_mode", lambda: "degraded")
    OSSandbox(InProcessToolHost([]), roots=[tmp_path])
    assert "NOT blocked" in caplog.text


# --- bounded output --------------------------------------------------------


@posix_only
async def test_bash_output_is_not_held_in_memory(tmp_path: Path) -> None:
    import tracemalloc

    bash = bash_tool(tmp_path)
    tracemalloc.start()
    try:
        out = await bash.fn("head -c 60000000 /dev/zero | tr '\\0' a")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert "... (truncated, 59990000 more bytes)" in out
    assert peak < 20_000_000


@posix_only
async def test_executor_output_is_not_held_in_memory() -> None:
    import tracemalloc

    tracemalloc.start()
    try:
        result = await SubprocessExecutor(max_output_chars=1000).run(
            "head -c 60000000 /dev/zero | tr '\\0' a", language="bash"
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result.stdout.endswith("... (truncated, 59999000 more chars)")
    assert peak < 20_000_000


# --- read / edit / write ---------------------------------------------------


async def test_read_reports_a_file_that_is_not_text(tmp_path: Path) -> None:
    (tmp_path / "blob.bin").write_bytes(b"\x89PNG\xff\xfe\x00")
    out = await read_tool(tmp_path).execute({"path": "blob.bin"})
    assert out.startswith("ERROR: ") and "UTF-8" in out


@pytest.mark.parametrize("newline", ["\r\n", "\r", "\n"])
async def test_edit_keeps_line_endings(tmp_path: Path, newline: str) -> None:
    path = tmp_path / "f.txt"
    path.write_bytes(newline.join(["one", "two", "three", ""]).encode())
    out = await edit_tool(tmp_path).execute(
        {"path": "f.txt", "old_string": "one\ntwo", "new_string": "1\n2\n2.5"}
    )
    assert out.startswith("edited"), out
    assert path.read_bytes() == newline.join(["1", "2", "2.5", "three", ""]).encode()


async def test_edit_keeps_bytes_that_are_not_utf8(tmp_path: Path) -> None:
    path = tmp_path / "latin.txt"
    path.write_bytes(b"\xef\xbb\xbfcaf\xe9 = 1\r\n")
    out = await edit_tool(tmp_path).execute(
        {"path": "latin.txt", "old_string": "= 1", "new_string": "= 2"}
    )
    assert out.startswith("edited"), out
    assert path.read_bytes() == b"\xef\xbb\xbfcaf\xe9 = 2\r\n"


async def test_a_crlf_pair_is_one_line_break_to_edit(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_bytes(b"a\r\nb")
    out = await edit_tool(tmp_path).execute(
        {"path": "f.txt", "old_string": "a\n\nb", "new_string": "x"}
    )
    assert "not found" in out
    assert (tmp_path / "f.txt").read_bytes() == b"a\r\nb"


async def test_parallel_edits_of_one_file_all_apply(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    path.write_text("".join(f"<{i}>" for i in range(30)) + "x" * 200_000)
    edit = edit_tool(tmp_path)

    async def one(i: int) -> None:
        await edit.execute({"path": "f.txt", "old_string": f"<{i}>", "new_string": f"[{i}]"})

    async with anyio.create_task_group() as tg:
        for i in range(30):
            tg.start_soon(one, i)
    assert path.read_text().rstrip("x") == "".join(f"[{i}]" for i in range(30))


async def test_write_refuses_invalid_text_without_emptying_the_file(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("keep")
    out = await write_tool(tmp_path).execute({"path": "f.txt", "content": "bad \ud83d"})
    assert out.startswith("ERROR: ")
    assert (tmp_path / "f.txt").read_text() == "keep"
