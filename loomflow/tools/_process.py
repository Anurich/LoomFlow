"""Child-process helpers shared by the shell tools, the code executor,
skill scripts and the sandboxes: run a command with a timeout that
really ends everything it started, and with bounded output."""

from __future__ import annotations

import contextlib
import os
import platform
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anyio


@dataclass(frozen=True)
class CompletedCommand:
    """Outcome of :func:`run_bounded`. ``stdout`` / ``stderr`` hold at
    most the first ``max_bytes`` of each stream; the ``*_total`` fields
    count everything the command wrote."""

    stdout: bytes
    stderr: bytes
    returncode: int | None
    stdout_total: int
    stderr_total: int


def _process_table() -> list[tuple[int, int, int]]:
    """``(pid, parent pid, process group)`` of every visible process;
    empty when that can't be read (as inside a sandbox)."""
    table: list[tuple[int, int, int]] = []
    if platform.system() == "Linux":  # not sys.platform: mypy narrows on it
        # Not ``ps``: slim container images don't have it.
        with contextlib.suppress(OSError):
            for entry in os.scandir("/proc"):
                if not entry.name.isdigit():
                    continue
                try:
                    stat = Path("/proc", entry.name, "stat").read_text("utf-8", "replace")
                    # ``pid (command) state ppid pgrp ...``; the command
                    # may itself contain spaces and parentheses.
                    fields = stat.rpartition(")")[2].split()
                    table.append((int(entry.name), int(fields[1]), int(fields[2])))
                except (OSError, ValueError, IndexError):
                    continue  # it exited meanwhile
        return table
    with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):
        listing = subprocess.run(
            ["/bin/ps", "-A", "-o", "pid=,ppid=,pgid="],
            capture_output=True,
            check=False,
            timeout=5,
        ).stdout.decode("ascii", "replace")
        for line in listing.splitlines():
            pid, ppid, pgid = (int(part) for part in line.split())
            table.append((pid, ppid, pgid))
    return table


def process_groups(pid: int) -> set[int]:
    """The process groups of ``pid`` and all its descendants (POSIX).
    A descendant can have a group of its own: a shell command does."""
    children: dict[int, list[tuple[int, int]]] = {}
    groups: set[int] = set()
    for child, parent, group in _process_table():
        children.setdefault(parent, []).append((child, group))
        if child == pid:
            groups.add(group)
    pending, seen = [pid], {pid}
    while pending:
        for child, group in children.get(pending.pop(), []):
            if child not in seen:
                seen.add(child)
                pending.append(child)
                groups.add(group)
    return groups


def kill_groups(groups: Iterable[int]) -> None:
    """SIGKILL each process group, except the caller's own."""
    if sys.platform == "win32":
        return
    import signal

    own = os.getpgrp()
    for group in groups:
        if group > 1 and group != own:
            with contextlib.suppress(OSError):
                os.killpg(group, signal.SIGKILL)


def kill_process_tree(pid: int) -> None:
    """Kill ``pid`` and everything it started (best effort).

    ``pid`` must lead its own process group. Killing that group reaches
    every descendant that didn't move to another one, including
    ``sleep 600 &`` children that outlive the shell; descendants that
    did move (a shell command run inside a sandboxed child) are found
    through the process table. Windows has no process groups in that
    sense; ``taskkill /T`` walks the tree.
    """
    if sys.platform == "win32":
        with contextlib.suppress(Exception):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                check=False,
                timeout=10,
            )
        return
    kill_groups({pid} | process_groups(pid))


async def run_bounded(
    argv: list[str],
    *,
    cwd: str | None,
    env: dict[str, str],
    limit_s: float,
    max_bytes: int,
    merge_stderr: bool = False,
) -> CompletedCommand | None:
    """Run ``argv`` with a timeout that actually bounds it, or return
    ``None`` when it ran out.

    ``anyio.run_process`` under ``fail_after`` is not enough: on
    timeout it kills only the direct child, then keeps reading the
    output pipes until EOF — and any child of the shell
    (``sleep 6; echo x`` forks ``sleep``) still holds them open, so the
    call returns when the CHILD finishes, not at the timeout, and
    backgrounded children are never killed at all. Here the command
    gets its own session / process group, everything it started is
    killed on timeout (and on cancellation), and the output readers are
    cancelled rather than awaited. Output past ``max_bytes`` per stream
    is read and counted but not kept, so a command can't fill the
    agent's memory.
    """
    spawn_kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        spawn_kwargs["creationflags"] = getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
    else:
        spawn_kwargs["start_new_session"] = True

    process = await anyio.open_process(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE,
        cwd=cwd,
        env=env,
        **spawn_kwargs,
    )
    kept = {"out": bytearray(), "err": bytearray()}
    totals = {"out": 0, "err": 0}

    async def _drain(stream: Any, key: str) -> None:
        if stream is None:
            return
        sink = kept[key]
        with contextlib.suppress(anyio.ClosedResourceError, anyio.BrokenResourceError):
            async for chunk in stream:
                totals[key] += len(chunk)
                room = max_bytes - len(sink)
                if room > 0:
                    sink.extend(chunk[:room])

    finished = False
    try:
        with anyio.move_on_after(limit_s):
            async with anyio.create_task_group() as tg:
                tg.start_soon(_drain, process.stdout, "out")
                tg.start_soon(_drain, process.stderr, "err")
                await process.wait()
            # Reached only when the command exited AND both pipes hit
            # EOF (no descendant still holds them) inside the budget.
            finished = True
    finally:
        with anyio.CancelScope(shield=True):
            if not finished:
                # Timeout, cancellation or an error: nothing this
                # command started may outlive it.
                await anyio.to_thread.run_sync(kill_process_tree, process.pid)
                with contextlib.suppress(Exception):
                    process.kill()
            with anyio.move_on_after(5):
                await process.aclose()
    if not finished:
        return None
    return CompletedCommand(
        stdout=bytes(kept["out"]),
        stderr=bytes(kept["err"]),
        returncode=process.returncode,
        stdout_total=totals["out"],
        stderr_total=totals["err"],
    )
