"""Subprocess sandbox: runs each tool call in a child Python process.

What you get:

* **Process isolation** — a tool that crashes (segfault, OOM, etc.)
  takes down its own subprocess, not the agent.
* **Hard timeout** — the parent process kills the child, and every
  process the child started, if it exceeds ``timeout_seconds``; the
  call returns
  ``ToolResult.error_(...)`` with a clear timeout message.
* **Memory boundary** — the child's heap is independent; large
  intermediate values get GC'd by process exit even if the tool
  leaks them.

What you don't get (yet):

* Filesystem isolation, network restrictions, or syscall sandboxing.
  For real OS-level isolation, layer this with a Bubblewrap /
  Seatbelt / Docker / gVisor wrapper as Phase 6 follow-up.

Constraints:

* The wrapped tool host must be an :class:`InProcessToolHost` because
  we need access to the registered ``Tool.fn`` callable to ship it
  to the child process. MCP / external hosts can't be sandboxed
  this way (they're already a process boundary themselves —
  re-process-isolating them adds nothing).
* The tool function and its arguments must be **picklable**. That
  means module-level functions (top-level ``def`` in a module, with
  or without ``@tool``); closures and locally-defined functions can't
  cross the process boundary. ``@tool`` rebinds the module name to the
  ``Tool`` wrapper, so such functions are sent by name and unwrapped
  in the child.
* With the ``spawn`` start method (the macOS and Windows default) the
  child re-imports your entry script, so guard it with
  ``if __name__ == "__main__":``.

Cost:

* Spawning a Python subprocess takes ~100-300ms on most platforms
  (it always uses the ``spawn`` start method, which is slower than
  fork).
  Don't use this for fast tools — the spawn dwarfs the work. It
  pays off for tools that take seconds, can crash, or use a lot of
  memory.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import inspect
import multiprocessing
import os
import pickle
import sys
import threading
import time
from collections.abc import AsyncIterator, Mapping
from multiprocessing.connection import Connection, wait
from typing import Any

import anyio

from ...core._tool_lookup import Found, find_tool
from ...core.errors import ConfigError
from ...core.protocols import ToolHost
from ...core.types import ToolDef, ToolEvent, ToolResult
from ...studio import _hooks as _studio
from ...tools._process import kill_groups, process_groups
from ...tools.registry import InProcessToolHost, Tool, ToolArgumentError
from .base import register_inside


class SubprocessSandbox:
    """Run each tool call in a fresh child Python process."""

    def __init__(
        self,
        inner: ToolHost,
        *,
        timeout_seconds: float = 30.0,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if not isinstance(inner, InProcessToolHost):
            raise ConfigError(
                "SubprocessSandbox wraps InProcessToolHost only "
                "(it needs access to the registered Tool.fn callable). "
                f"Got {type(inner).__name__}."
            )
        self._inner = inner
        self._timeout = timeout_seconds

    @property
    def inner(self) -> ToolHost:
        return self._inner

    def register(self, tool: Any) -> None:
        """Add ``tool`` under this sandbox (see :func:`register_inside`)."""
        register_inside(self, tool)

    @property
    def timeout_seconds(self) -> float:
        return self._timeout

    # ---- ToolHost protocol ----------------------------------------------

    async def list_tools(self, *, query: str | None = None) -> list[ToolDef]:
        return await self._inner.list_tools(query=query)

    async def _find_tool(self, name: str) -> Found:
        return await find_tool(self._inner, name)

    async def call(
        self,
        tool: str,
        args: Mapping[str, Any],
        *,
        call_id: str = "",
    ) -> ToolResult:
        # We narrowed the host type at __init__; cast for mypy.
        host = self._inner
        assert isinstance(host, InProcessToolHost)
        registered: Tool | None = host.get(tool)
        if registered is None:
            return ToolResult.error_(call_id=call_id, message=f"unknown tool: {tool}")

        try:
            registered = await registered.for_call()
        except Exception as exc:  # noqa: BLE001 — surface failure as ToolResult
            _studio.raised(exc)
            return ToolResult.from_exception(call_id, exc)
        try:
            output = await _run_in_subprocess(
                registered.fn,
                registered.prepare_args(args),
                timeout=self._timeout,
            )
        except _SubprocessTimeoutError as exc:
            return ToolResult.error_(
                call_id=call_id, message=str(exc)
            )
        except _SubprocessExecutionError as exc:
            return ToolResult.error_(
                call_id=call_id, message=str(exc)
            )
        except ToolArgumentError as exc:
            _studio.raised(exc)
            return ToolResult.from_exception(call_id, exc)
        except (pickle.PickleError, TypeError) as exc:
            return ToolResult.error_(
                call_id=call_id,
                message=(
                    f"SubprocessSandbox: tool {tool!r} or its arguments "
                    f"are not picklable ({exc}). Use a module-level "
                    "function and primitive args."
                ),
            )

        return ToolResult.success(call_id=call_id, output=output)

    async def watch(self) -> AsyncIterator[ToolEvent]:
        async for event in self._inner.watch():
            yield event


# ---------------------------------------------------------------------------
# Subprocess machinery
# ---------------------------------------------------------------------------


class _SubprocessTimeoutError(Exception):
    """Raised when a subprocess tool call exceeds the configured timeout."""


class _SubprocessExecutionError(Exception):
    """Raised when a subprocess tool call ran but raised an exception."""


def _file_module(fn: Any) -> tuple[str, str] | None:
    """``(module name, file)`` when ``fn`` is a function from a module
    the child can't import by name: one loaded from a file under a
    name that isn't on ``sys.path``, as a skill's ``tools.py`` is."""
    if not inspect.isfunction(fn):
        return None
    name = getattr(fn, "__module__", None) or ""
    module = sys.modules.get(name)
    path = getattr(module, "__file__", None)
    if not path or name == "__main__":
        return None
    if importlib.machinery.PathFinder.find_spec(name.split(".")[0], sys.path):
        return None
    return name, str(path)


def _dump_function(fn: Any) -> bytes:
    """Pickle ``fn`` for the child, by name if ``@tool`` shadowed it.

    Pickle sends functions by reference (module + qualified name) and
    refuses when that name no longer points at the function. ``@tool``
    does exactly that: the module attribute becomes the ``Tool``
    wrapper. So fall back to sending the name and let the child look it
    up and unwrap the Tool. A function from a module that can only be
    loaded from its file (a skill's ``tools.py``) is sent as that file.
    """
    qualname = getattr(fn, "__qualname__", "")
    from_file = _file_module(fn)
    if from_file is not None and "<locals>" not in qualname:
        return pickle.dumps(("file", *from_file, qualname))
    try:
        return pickle.dumps(("fn", fn))
    except (pickle.PicklingError, AttributeError) as exc:
        # A closure fails with AttributeError on some Pythons and
        # PicklingError on others; callers handle PicklingError.
        module = getattr(fn, "__module__", None)
        if not module or "<locals>" in qualname:
            raise pickle.PicklingError(str(exc)) from exc
        return pickle.dumps(("ref", module, qualname))


def _load_function(payload: bytes) -> Any:
    kind, *rest = pickle.loads(payload)
    if kind == "fn":
        return rest[0]
    if kind == "file":
        module_name, path, qualname = rest
        spec = importlib.util.spec_from_file_location(module_name, path)
        assert spec is not None and spec.loader is not None
        obj: Any = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = obj
        spec.loader.exec_module(obj)
    else:
        module, qualname = rest
        obj = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj.fn if isinstance(obj, Tool) else obj


def _worker(
    fn_pickled: bytes,
    args: dict[str, Any],
    results: Connection,
) -> None:
    """Child-process entry point. Module-level so it pickles."""
    if sys.platform != "win32":
        # Lead a process group of its own, so a timeout can kill what
        # the tool started along with it.
        os.setsid()
    try:
        fn = _load_function(fn_pickled)
        import asyncio

        result = fn(**args)
        # Not ``iscoroutinefunction(fn)``: a callable object with an
        # ``async def __call__`` returns an awaitable too.
        if inspect.isawaitable(result):
            result = asyncio.run(_wait_for(result))
        results.send(("ok", result))
    except BaseException as exc:  # noqa: BLE001 — relay all errors to parent
        results.send(("err", f"{type(exc).__name__}: {exc}"))


async def _wait_for(awaitable: Any) -> Any:
    return await awaitable


async def _run_in_subprocess(
    fn: Any,
    args: dict[str, Any],
    *,
    timeout: float,  # noqa: ASYNC109 — anyio.fail_after doesn't help here; we kill the subprocess directly
) -> Any:
    """Spawn a subprocess, run ``fn(**args)`` there, return the result.

    Raises:
        :class:`_SubprocessTimeoutError`: child didn't finish in time.
        :class:`_SubprocessExecutionError`: child raised; message wraps
            the original exception's repr.
        ``pickle.PickleError``/``TypeError``: ``fn`` or ``args`` weren't
            picklable (caught at the parent before spawn).
    """
    fn_pickled = _dump_function(fn)
    ctx = multiprocessing.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_worker, args=(fn_pickled, args, sender))
    deadline = time.monotonic() + timeout
    cancelled = threading.Event()
    try:
        proc.start()
    except BaseException:
        receiver.close()
        raise
    finally:
        # Only the child writes: once it is gone the pipe reports EOF.
        sender.close()

    def _wait_blocking() -> tuple[str, Any] | None:
        # Read the result before joining: a child whose result doesn't
        # fit the pipe's buffer can't exit until it is read.
        while not cancelled.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            if wait([receiver, proc.sentinel], min(remaining, 0.25)):
                break
        else:
            return None
        try:
            outcome: tuple[str, Any] | None = receiver.recv() if receiver.poll() else None
        except (EOFError, OSError):
            outcome = None
        # Let the tool's own threads finish, within the time it has.
        proc.join(max(0.0, deadline - time.monotonic()))
        return outcome

    def _stop() -> None:
        """Kill the child, cooperatively then forcefully, and
        everything it started."""
        assert proc.pid is not None
        groups = {proc.pid} | (process_groups(proc.pid) if sys.platform != "win32" else set())
        proc.terminate()
        proc.join(1.0)
        if proc.is_alive():
            proc.kill()
        kill_groups(groups)
        proc.join(1.0)

    outcome = None
    timed_out = False
    try:
        # On cancellation the thread is left behind; it sees
        # ``cancelled`` within a quarter of a second.
        outcome = await anyio.to_thread.run_sync(_wait_blocking, abandon_on_cancel=True)
    finally:
        cancelled.set()
        if proc.is_alive():
            timed_out = outcome is None
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(_stop)

    if timed_out:
        raise _SubprocessTimeoutError(
            f"SubprocessSandbox: tool exceeded {timeout}s"
        )

    if outcome is None:
        raise _SubprocessExecutionError(
            "SubprocessSandbox: subprocess exited without producing a result"
        )

    status, payload = outcome
    if status == "ok":
        return payload
    raise _SubprocessExecutionError(
        f"SubprocessSandbox: tool raised {payload}"
    )
