"""Built-in tools for filesystem + shell agents.

Four tools that any :class:`~loomflow.Agent` can register to
gain the canonical "Claude-Code-shaped" capability set:

* :func:`read_tool` — read a text file
* :func:`write_tool` — create or overwrite a file
* :func:`edit_tool` — find-and-replace inside an existing file
* :func:`bash_tool` — run a shell command, capture output

All four are **factory functions**: they take a ``workdir`` (and
in the case of ``bash_tool`` a few safety knobs) and return a
ready-to-register :class:`Tool` instance bound to that workdir, so
the resulting tool is workdir-scoped — the model can't escape it via
``../`` traversal or absolute paths. They also run under
:class:`~loomflow.security.sandbox.SubprocessSandbox` and
:class:`~loomflow.security.sandbox.OSSandbox`; for the latter the
workdir must be inside one of the sandbox's ``roots``.

Usage::

    from loomflow import Agent
    from loomflow.tools import read_tool, write_tool, edit_tool, bash_tool

    agent = Agent(
        "You are a research agent.",
        model="gpt-4.1-mini",
        tools=[
            read_tool(workdir="/tmp/agent_work"),
            write_tool(workdir="/tmp/agent_work"),
            edit_tool(workdir="/tmp/agent_work"),
            bash_tool(workdir="/tmp/agent_work", timeout=30.0),
        ],
    )

Or as a bundle::

    from loomflow.tools import filesystem_tools, bash_tool

    agent = Agent(
        "...",
        model="...",
        tools=filesystem_tools("/tmp/agent_work") + [bash_tool("/tmp/agent_work")],
    )

Safety
------

* **Workdir-scoped by default.** Read / write / edit refuse paths
  that resolve outside the workdir. ``bash_tool`` runs commands
  with the workdir as ``cwd``.
* **Timeout on bash.** Default 30 seconds; override via the
  ``timeout`` kwarg. Commands that exceed the timeout are killed.
* **Minimal environment on bash.** Subprocesses see only a small
  allowlist of environment variables (PATH, HOME, LANG, ...) by
  default — host secrets (API keys, tokens) are NOT handed to
  model-authored commands. Opt in via ``env_allowlist`` /
  ``inherit_env`` / ``extra_env``.
* **Destructive-command denylist (advisory only).** ``bash_tool``
  rejects a small set of obviously-dangerous patterns
  (``rm -rf /``, ``sudo``, ``mkfs``, etc.) by default. This is
  defense-in-depth against accidents, NOT a security boundary —
  see the note on ``_DEFAULT_DENY_PATTERNS``. Use
  :class:`~loomflow.security.sandbox.OSSandbox` for real isolation.
* **Edit requires unique match.** ``edit_tool``'s ``old_string``
  must appear EXACTLY once in the file (unless ``replace_all=True``
  is passed in the call) — forces the model to provide enough
  context for unambiguous edits, the same approach Claude Code
  takes.

These will be the foundation of the upcoming Deep Agent architecture
(planner + filesystem state + subagent registry).
"""

from __future__ import annotations

import contextlib
import fnmatch
import os
import re
import shutil
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import anyio

from ._process import run_bounded
from .registry import Tool

if TYPE_CHECKING:
    from .executor import CodeExecutor

# ---------------------------------------------------------------------------
# Default workdir — lazily created on first use, shared across all
# built-in tool factories that don't get an explicit workdir. So
# ``read_tool()`` + ``write_tool()`` + ``edit_tool()`` + ``bash_tool()``
# all see the same tempdir without the caller wiring it up.
# ---------------------------------------------------------------------------


_DEFAULT_WORKDIR: Path | None = None


def default_workdir() -> Path:
    """Return the framework's default workdir for built-in tools,
    creating it lazily on first call.

    The directory is a fresh tempdir under ``$TMPDIR/jeeves_agent_*``,
    created once per process. All built-in tool factories share it
    when called without an explicit ``workdir`` argument, so an
    Agent that registers ``read_tool()`` and ``write_tool()`` (no
    args) sees the same place.

    The directory is NOT auto-cleaned at process exit — leave that
    to the OS's tempdir cleanup so debug data survives a crash.
    """
    global _DEFAULT_WORKDIR
    if _DEFAULT_WORKDIR is None:
        _DEFAULT_WORKDIR = Path(
            tempfile.mkdtemp(prefix="jeeves_agent_")
        ).resolve()
    return _DEFAULT_WORKDIR


def _resolve_workdir(workdir: Path | str | None) -> Path:
    """Resolve an explicit workdir or fall back to the shared default."""
    if workdir is None:
        return default_workdir()
    return Path(workdir).resolve()

# ---------------------------------------------------------------------------
# Path safety
# ---------------------------------------------------------------------------


def _resolve_within(workdir: Path, rel: str) -> Path:
    """Resolve ``rel`` under ``workdir``; raise if it escapes."""
    target = (workdir / rel).resolve()
    workdir_resolved = workdir.resolve()
    try:
        target.relative_to(workdir_resolved)
    except ValueError as exc:
        raise PathEscapeError(
            f"path {rel!r} escapes workdir {str(workdir_resolved)!r}"
        ) from exc
    return target


class PathEscapeError(ValueError):
    """Raised when a tool argument resolves outside its workdir."""


# ---------------------------------------------------------------------------
# read_tool
# ---------------------------------------------------------------------------


_DEFAULT_READ_LINE_LIMIT = 2000


# The tools' callables are module-level classes, not closures, so the
# sandboxes can pickle them for the child process they run in.


@dataclass(frozen=True, eq=False)
class _Read:
    workdir: Path
    line_limit: int

    async def __call__(
        self,
        path: str,
        offset: int = 0,
        limit: int | None = None,
    ) -> str:
        try:
            target = _resolve_within(self.workdir, path)
        except PathEscapeError as exc:
            return f"ERROR: {exc}"
        if not target.exists():
            return f"ERROR: file not found: {path}"
        if not target.is_file():
            return f"ERROR: not a regular file: {path}"

        try:
            raw = await anyio.to_thread.run_sync(target.read_bytes)
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return f"ERROR: {path} is not a UTF-8 text file ({len(raw)} bytes)"
        except OSError as exc:
            return f"ERROR: cannot read {path}: {exc.strerror or exc}"
        lines = text.splitlines()
        end = (
            min(offset + limit, len(lines))
            if limit is not None
            else min(offset + self.line_limit, len(lines))
        )
        chunk = lines[offset:end]
        numbered = "\n".join(
            f"{offset + i + 1:6d}\t{line}"
            for i, line in enumerate(chunk)
        )
        if end < len(lines):
            numbered += (
                f"\n... ({len(lines) - end} more line(s); "
                f"call read() again with offset={end})"
            )
        return numbered or "(empty file)"


def read_tool(
    workdir: Path | str | None = None,
    *,
    name: str = "read",
    line_limit: int = _DEFAULT_READ_LINE_LIMIT,
) -> Tool:
    """Build a :class:`Tool` that reads a text file under ``workdir``.

    The tool's signature seen by the model:
        ``read(path: str, offset: int = 0, limit: int | None = None)``

    Returns the file's text with line numbers prefixed (one
    line per output line), in the same format Claude Code's Read
    tool uses — that lets the ``edit`` tool work without ambiguity
    later. Long files are truncated to ``line_limit`` lines per
    call; pass ``offset`` / ``limit`` to read further chunks.

    Errors (file-not-found, path-escape, a binary or otherwise
    non-UTF-8 file, a file that can't be opened) are returned as a string
    starting with ``"ERROR: "`` rather than raising — the model
    sees them as a tool result and can adjust.

    ``workdir`` is optional; ``None`` uses the framework's default
    tempdir (shared with the other built-in tools called without
    a workdir).
    """
    workdir_path = _resolve_workdir(workdir)

    return Tool(
        name=name,
        description=(
            f"Read a text file under {str(workdir_path)}. Returns "
            "the contents with 1-indexed line numbers prefixed "
            "(format: '   N\\tline content'). Use these line "
            "numbers when planning edits. For long files, pass "
            "offset (default 0) and limit (default "
            f"{_DEFAULT_READ_LINE_LIMIT}) to page through."
        ),
        fn=_Read(workdir_path, line_limit),
        input_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Path relative to the workdir. Cannot "
                        "escape the workdir via '..' or absolute "
                        "paths."
                    ),
                },
                "offset": {
                    "type": "integer",
                    "description": (
                        "Zero-indexed line offset to start reading "
                        "from. Default 0."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "description": (
                        "Max lines to return. Default "
                        f"{_DEFAULT_READ_LINE_LIMIT}."
                    ),
                },
            },
            "required": ["path"],
        },
    )


# ---------------------------------------------------------------------------
# write_tool
# ---------------------------------------------------------------------------


# One lock per file (by hash), so two write / edit calls running in
# parallel on the same file apply one after the other instead of the
# second one saving over the first one's change.
_FILE_LOCKS = tuple(threading.Lock() for _ in range(64))


def _file_lock(target: Path) -> threading.Lock:
    return _FILE_LOCKS[hash(str(target)) % len(_FILE_LOCKS)]


@dataclass(frozen=True, eq=False)
class _Write:
    workdir: Path
    create_parents: bool

    async def __call__(self, path: str, content: str) -> str:
        try:
            target = _resolve_within(self.workdir, path)
        except PathEscapeError as exc:
            return f"ERROR: {exc}"

        if self.create_parents:
            target.parent.mkdir(parents=True, exist_ok=True)
        elif not target.parent.exists():
            return (
                f"ERROR: parent directory does not exist: "
                f"{target.parent.relative_to(self.workdir)}"
            )

        try:
            # Before opening the file, which empties it.
            content.encode("utf-8")
        except UnicodeEncodeError as exc:
            return f"ERROR: content is not valid Unicode text: {exc}"

        def _save() -> None:
            with _file_lock(target):
                target.write_text(content, encoding="utf-8")

        await anyio.to_thread.run_sync(_save)
        return (
            f"wrote {len(content)} bytes to {path} "
            f"({content.count(chr(10)) + 1} line(s))"
        )


def write_tool(
    workdir: Path | str | None = None,
    *,
    name: str = "write",
    create_parents: bool = True,
) -> Tool:
    """Build a :class:`Tool` that writes / overwrites a text file
    under ``workdir``.

    The tool's signature seen by the model:
        ``write(path: str, content: str)``

    Overwrites existing files. With ``create_parents=True`` (the
    default), missing parent directories are created automatically.

    Returns a confirmation string with the byte count, or an
    ``"ERROR: "``-prefixed message on failure.

    ``workdir`` is optional; ``None`` uses the framework's default
    tempdir (shared with the other built-in tools).
    """
    workdir_path = _resolve_workdir(workdir)

    return Tool(
        name=name,
        description=(
            f"Create or OVERWRITE a text file under {str(workdir_path)}. "
            "Use this for new files or full rewrites; use the edit "
            "tool for in-place modifications. Parent directories "
            "are created automatically. Returns byte count + line "
            "count on success."
        ),
        fn=_Write(workdir_path, create_parents),
        input_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Path relative to the workdir. Cannot "
                        "escape the workdir."
                    ),
                },
                "content": {
                    "type": "string",
                    "description": "Full text content to write.",
                },
            },
            "required": ["path", "content"],
        },
        destructive=True,  # overwrites — flag for permission policies
    )


# ---------------------------------------------------------------------------
# edit_tool
# ---------------------------------------------------------------------------


# A line break as ``old_string``'s "\n" matches it: the file's own may
# be any of these, and a "\r\n" pair never counts as two.
_ANY_NEWLINE = r"(?:\r\n|(?<!\r)\n|\r(?!\n))"


def _main_newline(text: str) -> str:
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    cr = text.count("\r") - crlf
    if crlf and crlf >= max(lf, cr):
        return "\r\n"
    return "\r" if cr > lf else "\n"


def _to_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


@contextlib.contextmanager
def _exclusive(target: Path) -> Iterator[None]:
    """Hold ``target`` for a read-modify-write: against other threads,
    and (POSIX, where the filesystem supports it) other processes, since
    a sandbox runs each call in its own."""
    with _file_lock(target):
        if sys.platform == "win32":
            yield
            return
        import fcntl

        fd = os.open(target, os.O_RDONLY)
        try:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)


@dataclass(frozen=True, eq=False)
class _Edit:
    workdir: Path

    async def __call__(
        self,
        path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> str:
        try:
            target = _resolve_within(self.workdir, path)
        except PathEscapeError as exc:
            return f"ERROR: {exc}"
        if not target.exists():
            return f"ERROR: file not found: {path}"
        if not target.is_file():
            return f"ERROR: not a regular file: {path}"
        try:
            old_string.encode("utf-8")
            new_string.encode("utf-8")
        except UnicodeEncodeError as exc:
            return f"ERROR: old_string / new_string is not valid Unicode text: {exc}"
        return await anyio.to_thread.run_sync(
            self._apply, target, path, old_string, new_string, replace_all
        )

    def _apply(
        self, target: Path, path: str, old: str, new: str, replace_all: bool
    ) -> str:
        with _exclusive(target):
            # Bytes that aren't UTF-8 survive the round trip, and line
            # endings are matched and written as the file has them.
            text = target.read_bytes().decode("utf-8", "surrogateescape")
            pattern = _ANY_NEWLINE.join(re.escape(p) for p in _to_lf(old).split("\n"))
            count = len(re.findall(pattern, text))
            if count == 0:
                return (
                    f"ERROR: old_string not found in {path}. "
                    "It must match EXACTLY (whitespace, indentation, "
                    "line breaks)."
                )
            if count > 1 and not replace_all:
                return (
                    f"ERROR: old_string appears {count} times in "
                    f"{path}; pass replace_all=True or provide more "
                    "surrounding context to make the match unique."
                )
            replaced = count if replace_all else 1
            replacement = _to_lf(new).replace("\n", _main_newline(text))
            new_text = re.sub(pattern, lambda _m: replacement, text, count=replaced)
            target.write_bytes(new_text.encode("utf-8", "surrogateescape"))
        return (
            f"edited {path}: replaced {replaced} occurrence(s) "
            f"({len(text)} → {len(new_text)} bytes)"
        )


def edit_tool(
    workdir: Path | str | None = None,
    *,
    name: str = "edit",
) -> Tool:
    """Build a :class:`Tool` that does find-and-replace inside an
    existing file under ``workdir``.

    The tool's signature seen by the model:
        ``edit(path: str, old_string: str, new_string: str,
               replace_all: bool = False)``

    Behaviour matches Claude Code's Edit tool:

    * ``old_string`` must be EXACTLY present in the file. Mismatch
      (whitespace, indentation, line breaks) → error.
    * ``old_string`` must appear EXACTLY once in the file unless
      ``replace_all=True`` is passed — forces the model to give
      enough surrounding context for unambiguous matches.
    * ``new_string`` replaces ``old_string`` (or every occurrence
      if ``replace_all=True``).
    * A line break in ``old_string`` matches the file's line endings,
      and the edit keeps them (a CRLF file stays CRLF), as well as any
      bytes that aren't UTF-8.

    ``workdir`` is optional; ``None`` uses the framework's default
    tempdir (shared with the other built-in tools).
    """
    workdir_path = _resolve_workdir(workdir)

    return Tool(
        name=name,
        description=(
            f"Modify an existing text file under {str(workdir_path)} "
            "by replacing an exact string. ``old_string`` must match "
            "the file's contents EXACTLY (including whitespace) and "
            "must be unique in the file (unless ``replace_all=True``). "
            "If you don't have enough context for a unique match, "
            "read the file first to grab surrounding lines. Returns "
            "the number of replacements + new byte count on success."
        ),
        fn=_Edit(workdir_path),
        input_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Path relative to the workdir. File must exist."
                    ),
                },
                "old_string": {
                    "type": "string",
                    "description": (
                        "The exact string to replace, including "
                        "any surrounding whitespace needed for "
                        "uniqueness."
                    ),
                },
                "new_string": {
                    "type": "string",
                    "description": (
                        "The replacement string. Can be empty to "
                        "delete the matched region."
                    ),
                },
                "replace_all": {
                    "type": "boolean",
                    "description": (
                        "If true, replace every occurrence of "
                        "old_string. Default false (require "
                        "uniqueness)."
                    ),
                },
            },
            "required": ["path", "old_string", "new_string"],
        },
        destructive=True,  # mutates files — flag for permission policies
    )


# ---------------------------------------------------------------------------
# bash_tool
# ---------------------------------------------------------------------------

# Patterns that indicate a clearly-dangerous shell command.
#
# ADVISORY ONLY — these are defense-in-depth against *accidents*,
# not a security boundary. They are trivially bypassable by any
# adversarial (or merely creative) model: ``rm -rf /*`` doesn't
# match the ``rm -rf /`` pattern, ``python -c 'import shutil; ...'``
# matches nothing at all, and string-building (``r=rm; $r -rf /``)
# defeats any regex. If you need commands actually contained, run
# the agent under :class:`~loomflow.security.sandbox.OSSandbox`
# (or an equivalent OS-level jail); do not rely on this list.
#
# The default deny list is conservative — users can override
# entirely via ``allow_pattern``. The ``rm -rf /`` pattern matches
# only when the trailing slash is directly followed by whitespace
# or end-of-line — so ``rm -rf /tmp/foo`` (a perfectly normal
# cleanup) is NOT flagged.
_DEFAULT_DENY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\brm\s+-r[fr]*\s+/(?:\s|$)"),  # rm -rf / (root only)
    re.compile(r"\bsudo\b"),
    re.compile(r"\bmkfs\b"),
    re.compile(r"\bdd\s+if=.*of=/dev/"),
    re.compile(r":\(\)\{.*\}\s*;\s*:"),  # fork bomb
    re.compile(r">\s*/dev/sd"),  # write to raw disk
    re.compile(r"\bchmod\s+(?:777|-R\s+777)\s+/(?:\s|$)"),  # chmod 777 /
)


# Environment variables forwarded to bash_tool subprocesses by
# default. Deliberately minimal: enough for command lookup, temp
# files, and locale-correct output — but NOT the parent process's
# API keys / tokens / cloud credentials, which model-authored
# commands must not see (``env``, ``printenv``, ``python -c
# 'import os; ...'`` would exfiltrate them trivially). The
# Windows names are included unconditionally; missing vars are
# simply skipped on POSIX (and vice versa).
_DEFAULT_ENV_ALLOWLIST: tuple[str, ...] = (
    # POSIX basics
    "PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TERM",
    "TMPDIR", "USER", "LOGNAME", "SHELL", "TZ",
    # Windows equivalents (cmd.exe misbehaves without SystemRoot /
    # ComSpec; TEMP / TMP are the tempdir there)
    "SYSTEMROOT", "SYSTEMDRIVE", "COMSPEC", "PATHEXT", "WINDIR",
    "TEMP", "TMP", "USERPROFILE", "USERNAME",
)


# Characters of each output stream shown to the model.
_BASH_OUTPUT_CHARS = 10_000


def _clip(text: str, dropped: int = 0) -> str:
    """``text`` cut to what the model is shown. ``dropped`` bytes of the
    stream followed it and were not kept."""
    if len(text) <= _BASH_OUTPUT_CHARS:
        return text
    more = len(text) - _BASH_OUTPUT_CHARS + dropped
    return text[:_BASH_OUTPUT_CHARS] + f"\n... (truncated, {more} more bytes)"


@dataclass(frozen=True, eq=False)
class _Bash:
    workdir: Path
    timeout: float
    allow_pattern: Callable[[str], bool] | None
    extra_env: dict[str, str] | None
    env_names: tuple[str, ...]
    inherit_env: bool
    executor: CodeExecutor | None

    # Marker read by ``FilesystemSandbox``: this tool runs arbitrary
    # commands, which a path-argument check cannot contain.
    __loomflow_shell__: ClassVar[bool] = True

    def _is_allowed(self, command: str) -> tuple[bool, str | None]:
        if self.allow_pattern is not None:
            if self.allow_pattern(command):
                return True, None
            return False, "blocked by user-supplied allow_pattern"
        for pat in _DEFAULT_DENY_PATTERNS:
            if pat.search(command):
                return (
                    False,
                    f"blocked: matches denylist pattern {pat.pattern!r}",
                )
        return True, None

    async def __call__(self, command: str, timeout_sec: float | None = None) -> str:
        ok, reason = self._is_allowed(command)
        if not ok:
            return f"ERROR: {reason}"

        # ``timeout_sec`` comes from the MODEL; ``timeout`` is the
        # operator's ceiling. The model may shorten a call, never
        # extend it (a non-numeric / non-positive / NaN value falls
        # back to the ceiling).
        effective_timeout = self.timeout
        if timeout_sec is not None:
            try:
                requested = float(timeout_sec)
            except (TypeError, ValueError):
                requested = self.timeout
            if 0 < requested < self.timeout:
                effective_timeout = requested

        # Build env. Default: the minimal allowlist (or the caller's
        # replacement) — never the full parent environment unless
        # ``inherit_env=True`` was passed explicitly. ``extra_env``
        # is merged last in every mode.
        if self.inherit_env:
            env = dict(os.environ)
        else:
            env = {
                key: val
                for key in self.env_names
                if (val := os.environ.get(key)) is not None
            }
        if self.extra_env:
            env.update(self.extra_env)

        if self.executor is not None:
            # Executor seam: delegate the spawn to the configured
            # CodeExecutor (SubprocessExecutor / Docker / remote).
            # The deny check ran above and the computed env is
            # forwarded; timeout + output caps + formatting below
            # stay identical to the host path.
            try:
                exec_result = await self.executor.run(
                    command,
                    language="bash",
                    timeout_s=effective_timeout,
                    env=env,
                )
            except Exception as exc:  # noqa: BLE001 — surface as tool text
                return f"ERROR: executor failed: {type(exc).__name__}: {exc}"
            if exec_result.timed_out:
                return (
                    f"ERROR: command timed out after "
                    f"{effective_timeout:.1f}s: {command!r}"
                )
            stdout = _clip(exec_result.stdout)
            stderr = _clip(exec_result.stderr)
            rc: int | None = exec_result.returncode
        else:
            # Pick the host shell. ``/bin/sh`` doesn't exist on Windows
            # — invoking it there raises ``FileNotFoundError`` with the
            # confusing "[WinError 2] system cannot find the file
            # specified" message. ``cmd.exe`` is the cross-version
            # Windows fallback (PowerShell would also work but quoting
            # rules diverge more from sh, so cmd is the safer default).
            if sys.platform == "win32":
                argv = ["cmd.exe", "/c", command]
            else:
                argv = ["/bin/sh", "-c", command]

            # Own process group + kill-the-group on timeout, so the
            # timeout bounds the command AND everything it spawned.
            completed = await run_bounded(
                argv,
                cwd=str(self.workdir),
                env=env,
                limit_s=effective_timeout,
                # Up to 4 bytes per character shown, plus one so a
                # longer stream is seen to be longer.
                max_bytes=4 * (_BASH_OUTPUT_CHARS + 1),
            )
            if completed is None:
                return (
                    f"ERROR: command timed out after "
                    f"{effective_timeout:.1f}s: {command!r}"
                )
            rc = completed.returncode
            stdout = _clip(
                completed.stdout.decode("utf-8", errors="replace"),
                completed.stdout_total - len(completed.stdout),
            )
            stderr = _clip(
                completed.stderr.decode("utf-8", errors="replace"),
                completed.stderr_total - len(completed.stderr),
            )

        sections = [f"$ {command}\n[exit={rc}]"]
        if stdout:
            sections.append("--- stdout ---\n" + stdout.rstrip())
        if stderr:
            sections.append("--- stderr ---\n" + stderr.rstrip())
        if not stdout and not stderr:
            sections.append("(no output)")
        return "\n".join(sections)


def bash_tool(
    workdir: Path | str | None = None,
    *,
    name: str = "bash",
    timeout: float = 30.0,
    allow_pattern: Callable[[str], bool] | None = None,
    extra_env: dict[str, str] | None = None,
    env_allowlist: Sequence[str] | None = None,
    inherit_env: bool = False,
    executor: CodeExecutor | None = None,
) -> Tool:
    """Build a :class:`Tool` that runs a shell command with the
    workdir as the current working directory.

    Default safety:

    * Commands matching the built-in destructive patterns
      (``rm -rf /``, ``sudo``, ``mkfs``, fork bombs, ...) are
      rejected before being executed. This denylist is ADVISORY —
      trivially bypassable (``rm -rf /*``, ``python -c ...``); it
      guards against accidents, not adversaries. Real isolation
      requires an OS-level sandbox
      (:class:`~loomflow.security.sandbox.OSSandbox`).
    * The subprocess environment is a minimal allowlist (PATH,
      HOME, LANG, TERM, TMPDIR, ...) — NOT the full parent
      environment, so host secrets (API keys, tokens) are not
      handed to model-authored commands. See ``env_allowlist`` /
      ``inherit_env`` below to opt in to more.
    * Commands run with a default ``timeout`` of 30 seconds. The
      command runs in its own process group / session and the WHOLE
      group is killed on timeout (POSIX; ``taskkill /T`` best effort
      on Windows), so ``sleep 600; echo x`` and backgrounded
      children (``server &``) don't outlive it. ``timeout`` is the
      operator's ceiling: the model may pass ``timeout_sec`` to ask
      for LESS time, never more.
    * The shell is invoked via ``/bin/sh -c <command>`` on POSIX
      (macOS, Linux) and ``cmd.exe /c <command>`` on Windows. The
      command STRING is what the model emits — it must use the
      shell's native syntax for whichever host runs it. ``ls``
      and ``rm`` won't work in cmd.exe; ``dir`` and ``del`` won't
      work in sh. Surface the host platform to the model in the
      system prompt if you need cross-host commands.

    Knobs:

    * ``allow_pattern`` — a callable that takes the command string
      and returns True if the command should run. When provided, it
      OVERRIDES the default deny list — you take full responsibility.
    * ``env_allowlist`` — replace the default allowlist with your
      own set of parent-env variable names to forward (e.g.
      ``[*_DEFAULT_ENV_ALLOWLIST, "VIRTUAL_ENV", "CARGO_HOME"]``).
    * ``inherit_env`` — ``True`` forwards the ENTIRE parent
      environment (pre-fix behaviour). Opt-in only: this hands
      every host secret to the commands the model writes.
    * ``extra_env`` — extra environment variables merged into the
      subprocess env (applied last, on top of whichever base the
      two knobs above produced).
    * ``timeout`` — seconds before the command (and everything it
      spawned) is killed. Also the upper bound for the
      model-supplied ``timeout_sec``.
    * ``executor`` — a :class:`~loomflow.tools.executor.CodeExecutor`
      to route execution through (Docker / remote sandbox adapters,
      or :class:`~loomflow.tools.executor.SubprocessExecutor`).
      Deny-pattern checks, the timeout, the computed env, and output
      caps/formatting all still apply — only the process-spawning is
      delegated. NOTE: the executor decides the working directory;
      pass ``SubprocessExecutor(cwd=<same workdir>)`` to preserve
      this tool's workdir-cwd semantics (remote executors have their
      own filesystem). Default ``None`` = run on the host directly.

    Under a ``SubprocessSandbox`` / ``OSSandbox`` the command runs in
    the sandbox's child process: ``allow_pattern`` and ``executor`` must
    then be picklable (a module-level function, not a lambda), the
    sandbox's own ``timeout_seconds`` also applies, and under
    ``OSSandbox`` the forwarded environment is the sandbox's minimal
    one (add to it with its ``env=``).

    ``workdir`` is optional; ``None`` uses the framework's default
    tempdir (shared with the other built-in tools).
    """
    workdir_path = _resolve_workdir(workdir)
    allowed_env_names: tuple[str, ...] = (
        _DEFAULT_ENV_ALLOWLIST
        if env_allowlist is None
        else tuple(env_allowlist)
    )

    host_shell = "cmd.exe" if sys.platform == "win32" else "/bin/sh"
    return Tool(
        name=name,
        description=(
            f"Run a shell command with cwd={str(workdir_path)}. "
            f"Host shell: {host_shell} (use its native syntax — "
            f"sh on macOS/Linux, cmd on Windows). "
            f"Timeout {timeout:.0f}s (the command and anything it "
            "started are killed when it expires). Returns stdout + "
            "stderr + exit code in a structured block. The default "
            "deny list rejects obviously-dangerous patterns "
            "(rm -rf /, sudo, mkfs, fork bombs, ...). Pass "
            "timeout_sec to give a call LESS time; it cannot exceed "
            "the timeout above."
        ),
        fn=_Bash(
            workdir=workdir_path,
            timeout=timeout,
            allow_pattern=allow_pattern,
            extra_env=extra_env,
            env_names=allowed_env_names,
            inherit_env=inherit_env,
            executor=executor,
        ),
        input_schema={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": (
                        f"Shell command to run via {host_shell} "
                        "(use the host shell's native syntax). "
                        "Pipelines and redirections work as expected."
                    ),
                },
                "timeout_sec": {
                    "type": "number",
                    "description": (
                        "Shorter timeout for this call (seconds). "
                        f"Optional; capped at {timeout:g}s."
                    ),
                },
            },
            "required": ["command"],
        },
        destructive=True,  # arbitrary command execution
    )


# ---------------------------------------------------------------------------
# grep_tool — search file contents
# ---------------------------------------------------------------------------


# Directories never worth walking — keeps grep / find / ls fast and
# their output relevant in real codebases.
_NOISE_DIRS = frozenset({
    ".git", ".hg", ".svn", "node_modules", "__pycache__",
    ".venv", "venv", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "dist", "build", ".loom", ".idea", ".vscode", ".tox",
})


def _matches_glob(rel_posix: str, name: str, glob: str) -> bool:
    """Match one file against the tool's name-glob.

    Plain filename globs (``*.py``) match the basename at any
    depth — same semantics ``rglob`` gave the old implementation.
    Globs containing ``/`` match against the path relative to the
    search root; a leading ``**/`` also matches entries at the
    root itself (mirroring ``rglob``'s zero-directory ``**``).
    """
    if "/" not in glob:
        return fnmatch.fnmatch(name, glob)
    if fnmatch.fnmatch(rel_posix, glob):
        return True
    return glob.startswith("**/") and fnmatch.fnmatch(rel_posix, glob[3:])


@dataclass(frozen=True, eq=False)
class _Grep:
    workdir: Path
    max_results: int

    async def __call__(
        self,
        pattern: str,
        path: str = ".",
        glob: str = "*",
        ignore_case: bool = False,
    ) -> str:
        try:
            root = _resolve_within(self.workdir, path)
        except PathEscapeError as exc:
            return f"ERROR: {exc}"
        if not root.exists():
            return f"ERROR: path not found: {path}"
        try:
            flags = re.IGNORECASE if ignore_case else 0
            rx = re.compile(pattern, flags)
        except re.error as exc:
            return f"ERROR: invalid regex {pattern!r}: {exc}"

        workdir_real = self.workdir.resolve()

        def _grep_file(fp: Path, hits: list[str]) -> bool:
            """Append matches from one file; True when capped."""
            # A symlink in the tree can point outside the workdir:
            # ``read`` refuses those, so grep must not read them either.
            try:
                fp.resolve().relative_to(workdir_real)
            except (ValueError, OSError):
                return False
            try:
                text = fp.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                return False  # binary / unreadable — skip
            rel = fp.relative_to(self.workdir)
            for i, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{rel}:{i}: {line.rstrip()}")
                    if len(hits) >= self.max_results:
                        return True
            return False

        def _search() -> list[str]:
            # os.walk with in-place pruning: noise dirs (.git /
            # node_modules / .venv / ...) are never descended into,
            # and the walk stops as soon as max_results matches
            # exist — the old ``sorted(root.rglob(glob))``
            # materialised the whole tree up front, defeating both.
            # dirnames / filenames are sorted so traversal (and
            # therefore output) stays deterministic.
            hits: list[str] = []
            if root.is_file():
                _grep_file(root, hits)
                return hits
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(
                    d for d in dirnames if d not in _NOISE_DIRS
                )
                base = Path(dirpath)
                for fname in sorted(filenames):
                    fp = base / fname
                    rel_root = fp.relative_to(root).as_posix()
                    if not _matches_glob(rel_root, fname, glob):
                        continue
                    if not fp.is_file():
                        continue
                    if _grep_file(fp, hits):
                        return hits
            return hits

        hits = await anyio.to_thread.run_sync(_search)
        if not hits:
            return f"No matches for {pattern!r} under {path}"
        out = "\n".join(hits)
        if len(hits) >= self.max_results:
            out += f"\n... (capped at {self.max_results} matches)"
        return out


def grep_tool(
    workdir: Path | str | None = None,
    *,
    name: str = "grep",
    max_results: int = 200,
) -> Tool:
    """Build a :class:`Tool` that searches file contents for a
    regex under ``workdir`` — the read-only "find me where X is"
    tool every coding agent needs.

    The tool's signature seen by the model:
        ``grep(pattern: str, path: str = ".", glob: str = "*",
               ignore_case: bool = False)``

    Returns matching lines prefixed ``relpath:lineno: content``,
    capped at ``max_results``. Skips noise dirs (``.git``,
    ``node_modules``, ``__pycache__``, ...) so output stays
    relevant in real repos. Non-text files are skipped silently.

    ``workdir`` is optional; ``None`` uses the framework's default
    tempdir.
    """
    workdir_path = _resolve_workdir(workdir)

    return Tool(
        name=name,
        description=(
            f"Search file contents for a regex under {str(workdir_path)}. "
            "Returns matching lines as 'relpath:lineno: content'. "
            "Skips .git / node_modules / __pycache__ and other noise "
            "dirs. Use this to locate where a symbol / string / "
            "pattern lives before reading or editing."
        ),
        fn=_Grep(workdir_path, max_results),
        input_schema={
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Python regex to search for.",
                },
                "path": {
                    "type": "string",
                    "description": (
                        "Directory (or single file) to search "
                        "under, relative to the workdir. Default '.'."
                    ),
                },
                "glob": {
                    "type": "string",
                    "description": (
                        "Filename glob to restrict the search "
                        "(e.g. '*.py'). Default '*' (all files)."
                    ),
                },
                "ignore_case": {
                    "type": "boolean",
                    "description": "Case-insensitive match. Default false.",
                },
            },
            "required": ["pattern"],
        },
    )


# ---------------------------------------------------------------------------
# find_tool — locate files by name
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Find:
    workdir: Path
    max_results: int

    async def __call__(self, glob: str, path: str = ".") -> str:
        try:
            root = _resolve_within(self.workdir, path)
        except PathEscapeError as exc:
            return f"ERROR: {exc}"
        if not root.exists():
            return f"ERROR: path not found: {path}"

        def _walk() -> list[str]:
            # os.walk with in-place noise-dir pruning + early exit
            # once max_results paths matched (the old
            # ``sorted(root.rglob(glob))`` walked the entire tree
            # — node_modules and all — before the cap applied).
            # Sorted dirnames / filenames keep traversal
            # deterministic; the collected slice is sorted again
            # before returning for stable output.
            out: list[str] = []
            if root.is_file():
                rel_root = root.name
                if _matches_glob(rel_root, root.name, glob):
                    out.append(str(root.relative_to(self.workdir)))
                return out
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(
                    d for d in dirnames if d not in _NOISE_DIRS
                )
                base = Path(dirpath)
                # rglob matched directories too — keep that.
                for entry in sorted(dirnames + filenames):
                    fp = base / entry
                    rel_root = fp.relative_to(root).as_posix()
                    if not _matches_glob(rel_root, entry, glob):
                        continue
                    out.append(str(fp.relative_to(self.workdir)))
                    if len(out) >= self.max_results:
                        return out
            return out

        matches = await anyio.to_thread.run_sync(_walk)
        matches.sort()
        if not matches:
            return f"No files matching {glob!r} under {path}"
        result = "\n".join(matches)
        if len(matches) >= self.max_results:
            result += f"\n... (capped at {self.max_results})"
        return result


def find_tool(
    workdir: Path | str | None = None,
    *,
    name: str = "find",
    max_results: int = 300,
) -> Tool:
    """Build a :class:`Tool` that finds files by name-glob under
    ``workdir``.

    The tool's signature seen by the model:
        ``find(glob: str, path: str = ".")``

    Returns matching paths (relative to the workdir), one per
    line, capped at ``max_results``. Skips noise dirs. Use this
    to answer "where is the file called X" / "what test files
    exist" without shelling out.

    ``workdir`` is optional; ``None`` uses the framework's default
    tempdir.
    """
    workdir_path = _resolve_workdir(workdir)

    return Tool(
        name=name,
        description=(
            f"Find files by name-glob under {str(workdir_path)}. "
            "Returns matching relative paths, one per line. Skips "
            ".git / node_modules / build dirs. Example globs: "
            "'*.py', 'test_*.py', '**/config.*'."
        ),
        fn=_Find(workdir_path, max_results),
        input_schema={
            "type": "object",
            "properties": {
                "glob": {
                    "type": "string",
                    "description": (
                        "Filename glob, e.g. '*.py' or "
                        "'test_*.py'. Recursive by default."
                    ),
                },
                "path": {
                    "type": "string",
                    "description": (
                        "Directory to search under, relative to "
                        "the workdir. Default '.'."
                    ),
                },
            },
            "required": ["glob"],
        },
    )


# ---------------------------------------------------------------------------
# ls_tool — list a directory
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Ls:
    workdir: Path

    async def __call__(self, path: str = ".") -> str:
        try:
            target = _resolve_within(self.workdir, path)
        except PathEscapeError as exc:
            return f"ERROR: {exc}"
        if not target.exists():
            return f"ERROR: path not found: {path}"
        if not target.is_dir():
            return f"ERROR: not a directory: {path}"

        def _list() -> str:
            entries = sorted(
                target.iterdir(),
                key=lambda p: (p.is_file(), p.name.lower()),
            )
            lines: list[str] = []
            for e in entries:
                if e.is_dir():
                    lines.append(f"{e.name}/")
                else:
                    try:
                        size = e.stat().st_size
                        lines.append(f"{e.name}  ({size}B)")
                    except OSError:
                        lines.append(e.name)
            return "\n".join(lines) or "(empty directory)"

        return await anyio.to_thread.run_sync(_list)


def ls_tool(
    workdir: Path | str | None = None,
    *,
    name: str = "ls",
) -> Tool:
    """Build a :class:`Tool` that lists a directory's entries
    under ``workdir``.

    The tool's signature seen by the model:
        ``ls(path: str = ".")``

    Returns one entry per line, directories suffixed with ``/``,
    sorted dirs-first then files. Noise dirs are listed but not
    recursed (this is a single-level listing). Use this to orient
    in an unfamiliar part of the tree.

    ``workdir`` is optional; ``None`` uses the framework's default
    tempdir.
    """
    workdir_path = _resolve_workdir(workdir)

    return Tool(
        name=name,
        description=(
            f"List a directory's entries under {str(workdir_path)}. "
            "Single-level (not recursive — use find for that). "
            "Directories are suffixed '/', files show their byte "
            "size. Sorted dirs-first."
        ),
        fn=_Ls(workdir_path),
        input_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Directory to list, relative to the "
                        "workdir. Default '.'."
                    ),
                },
            },
            "required": [],
        },
    )


# ---------------------------------------------------------------------------
# Bundle helper
# ---------------------------------------------------------------------------


def filesystem_tools(
    workdir: Path | str | None = None,
) -> list[Tool]:
    """Return the read-only + mutating filesystem tools bound to a
    single workdir: ``read`` + ``write`` + ``edit`` + ``grep`` +
    ``find`` + ``ls``. ``bash_tool`` is excluded — pair it in only
    when you want shell access too.

    This is the "Claude-Code-shaped" / Pi-kernel tool set minus
    bash. ``workdir`` is optional; ``None`` uses the framework's
    default tempdir (shared with bash_tool() called the same way).
    """
    resolved = _resolve_workdir(workdir)
    return [
        read_tool(resolved),
        write_tool(resolved),
        edit_tool(resolved),
        grep_tool(resolved),
        find_tool(resolved),
        ls_tool(resolved),
    ]


__all__ = [
    "PathEscapeError",
    "bash_tool",
    "default_workdir",
    "edit_tool",
    "filesystem_tools",
    "find_tool",
    "grep_tool",
    "ls_tool",
    "read_tool",
    "write_tool",
]


# Re-exports kept here so the module is independently importable
# (some users might prefer ``from loomflow.tools.builtin import
# read_tool``).
_ = shutil  # noqa: F401 — reserved for potential future use (cp helper)
