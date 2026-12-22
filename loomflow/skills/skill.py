"""The :class:`Skill` class — one loadable agent skill.

A Skill is a directory on disk containing a ``SKILL.md`` file plus
optional supporting resources. The ``SKILL.md`` has YAML frontmatter
(metadata that loads at startup) and a markdown body (loaded only
when the skill is triggered).

Three flavours of "tools" a skill can ship — none required, freely
mixable in one skill:

* **Mode A** (markdown only): the body teaches the model how to use
  the agent's existing built-in tools (``read``, ``write``, ``bash``,
  etc.). No tool manifest, no Python imports. Pure instructions.
* **Mode C** (frontmatter manifest → subprocess Tool): SKILL.md's
  ``tools:`` block declares a script as a typed tool. At skill load
  the framework wraps the script in a Tool that executes via
  subprocess and returns stdout. Works for ANY language — Python,
  bash, Node, Go.
* **Mode B** (``tools.py`` auto-discovery): if a ``tools.py`` file
  sits in the skill folder, it's imported when the skill is first
  loaded. Any callable decorated with ``@tool`` becomes a registered
  Tool. In-process, Python-only.

Importing ``tools.py`` runs its code, so an agent whose permissions ask
before destructive tools asks before that import too. A script (Mode C)
gets the minimal environment ``bash_tool`` gives its commands, without
your API keys; name the variables it needs with ``pass_env=``. A
skill's ``allowed-tools`` is read but not enforced: it doesn't limit
what the agent can call.

Every Tool ships from a skill is **prefixed with the skill name**
(``web_research__fetch`` rather than ``fetch``) so multiple skills
loaded simultaneously don't collide.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shlex
import sys
import textwrap
import threading
import warnings
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any

import anyio.to_thread

from ..core.types import ToolDef
from ..tools._process import run_bounded
from ..tools.builtin import _DEFAULT_ENV_ALLOWLIST
from ..tools.registry import Tool
from ._frontmatter import FrontmatterError, parse_frontmatter

# Agent Skills spec (agentskills.io/specification): lowercase letters,
# digits and hyphens; no leading, trailing or doubled hyphen.
_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_RESERVED_WORDS = ("anthropic", "claude")
_MAX_NAME_LEN = 64
_MAX_DESC_LEN = 1024
_MAX_COMPATIBILITY_LEN = 500
# Claude's skill rules forbid XML tags in name and description; they'd
# also open or close tags in the prompt the catalog is rendered into.
_XML_TAG_RE = re.compile(r"</?[A-Za-z!?][^<>]*>")
#: Wall-clock cap for one Mode C subprocess-tool invocation. Generous —
#: it exists to stop a wedged script from hanging the agent loop forever,
#: not to police normal runtimes.
_SUBPROCESS_TIMEOUT_S = 300.0
#: Bytes of a script's output kept; the rest is read and dropped.
_MAX_SCRIPT_OUTPUT_BYTES = 10_000_000
#: Runs whose ``build_tools(ctx)`` tools a skill keeps at a time. An
#: evicted run gets them built again on its next call.
_MAX_BUILT_RUNS = 256


class SkillError(ValueError):
    """Raised on invalid skill construction or frontmatter."""


@dataclass
class SkillMetadata:
    """Lightweight skill descriptor — what loads at startup.

    The body is NOT in here; it's read on demand via
    :meth:`Skill.load_body`. Keep this small — it lives in the
    system prompt for the entire agent's lifetime."""

    name: str
    description: str
    license: str | None = None
    compatibility: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    allowed_tools: list[str] | None = None
    requires: list[str] = field(default_factory=list)
    """Names of other skills this one depends on. Loading this skill
    also loads every transitive requirement (dependencies first,
    then this skill) and materialises their tools. Cycles raise
    :class:`SkillError`."""
    source_label: str | None = None
    has_python_tools: bool = False    # tools.py was found
    declared_tool_count: int = 0      # # of frontmatter `tools:` entries

    def to_catalog_line(self) -> str:
        """One-line catalog entry for the system prompt."""
        n_tools = (
            (1 if self.has_python_tools else 0) + self.declared_tool_count
        )
        suffix = f" [+{n_tools} tools]" if n_tools else ""
        if self.source_label:
            return (
                f"  - {self.name}{suffix} "
                f"[{self.source_label}]: {self.description}"
            )
        return f"  - {self.name}{suffix}: {self.description}"


@dataclass(frozen=True)
class ToolSpec:
    """One subprocess-tool declaration parsed from frontmatter.

    Mode C — the user declared this script as a tool. The skill load
    flow turns it into a real ``Tool`` whose ``fn`` execs the script
    via subprocess and returns stdout."""

    name: str
    description: str
    script: str  # path relative to skill folder
    args: dict[str, dict[str, Any]] = field(default_factory=dict)


class Skill:
    """A loadable agent skill.

    ``pass_env`` names environment variables of this process to give
    the skill's script tools, on top of the minimal set they get
    (``PATH``, ``HOME``, locale, ...); ``("*",)`` passes them all.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        source_label: str | None = None,
        pass_env: Sequence[str] = (),
    ) -> None:
        if isinstance(pass_env, str):
            raise SkillError("pass_env must be a list of variable names, not a string")
        self.path = Path(path).expanduser().resolve()
        if self.path.is_file():
            skill_md = self.path
            self.path = self.path.parent
        else:
            skill_md = self.path / "SKILL.md"
        if not skill_md.exists():
            raise SkillError(
                f"No SKILL.md found at {skill_md}. A skill is a "
                "directory containing SKILL.md plus optional "
                "supporting files (REFERENCE.md, scripts/, etc.)."
            )
        text = skill_md.read_text(encoding="utf-8")
        meta, body, tool_specs = _parse_skill(
            text, source_label=source_label
        )
        if meta.name != self.path.name:
            warnings.warn(
                f"Skill {meta.name!r} lives in directory {self.path.name!r}; the "
                "Agent Skills spec requires the name to match its directory.",
                UserWarning,
                stacklevel=2,
            )
        self.metadata = meta
        self._body = body
        self._tool_specs = tool_specs
        self._skill_md_path = skill_md
        # Pending tools — Mode C subprocess wrappers are built
        # eagerly because they don't execute user code (just spawn
        # subprocesses at call time, which is fine in any context).
        self._pending_tools: list[Tool] = []
        self._pending_tools.extend(
            _build_subprocess_tools(
                tool_specs, self.path, self.name, tuple(pass_env)
            )
        )
        # Mode B (Python ``tools.py``) is detected here but NOT
        # imported — the import is deferred to first use via
        # :meth:`materialize_tools` below. Two reasons:
        #
        # 1. ``tools.py`` may run module-level setup code that needs
        #    an event loop (e.g. ``asyncio.run(setup())``). Importing
        #    at ``Skill(...)`` construction inside Jupyter — which
        #    has its own running loop — fails with ``RuntimeError:
        #    asyncio.run() cannot be called from a running event
        #    loop``. Deferring import to load_skill time means we
        #    import only when the agent loop is already executing.
        #
        # 2. Aligns with progressive disclosure: a skill costs
        #    nothing in the catalog until the model decides to load
        #    it. If we never load it, we never pay the cost of
        #    parsing / importing its tools.
        self._tools_py_path: Path | None = None
        self._reset_python_tools()
        if str(self.path) != "<inline>":
            tools_py = self.path / "tools.py"
            if tools_py.exists():
                self._tools_py_path = tools_py
                # Set the catalog-line flag based on file presence;
                # we accept that a tools.py with zero @tool defs
                # would lie about it, but that's a degenerate case
                # and avoids parsing AST at construction.
                self.metadata.has_python_tools = True

    @classmethod
    def from_text(
        cls, text: str, *, source_label: str | None = None
    ) -> Skill:
        """Build an inline skill from a SKILL.md-formatted string.

        No filesystem path; bundled scripts and ``tools.py`` aren't
        accessible. Useful for one-off skill definitions in code.

        A triple-quoted string may start on the line after the
        quotes and be indented with the surrounding code: the common
        indent and leading blank lines are removed first."""
        text = textwrap.dedent(text).lstrip()
        instance = cls.__new__(cls)
        instance.path = Path("<inline>")
        instance._skill_md_path = Path("<inline>")
        meta, body, tool_specs = _parse_skill(
            text, source_label=source_label
        )
        # Inline skills can't reference scripts on disk; reject any
        # `tools:` manifest entry that would dangle.
        if tool_specs:
            raise SkillError(
                "Inline skills (Skill.from_text) cannot declare "
                "subprocess tools — they have no filesystem path "
                "to reference scripts from. Put the skill on disk."
            )
        instance.metadata = meta
        instance._body = body
        instance._tool_specs = []
        instance._pending_tools = []
        # Inline skills have no on-disk ``tools.py`` to import, so
        # the lazy-import slots stay empty.
        instance._tools_py_path = None
        instance._reset_python_tools()
        return instance

    def _reset_python_tools(self) -> None:
        # Filled on the first materialize_tools() call.
        self._materialized_python_tools: list[Tool] | None = None
        self._factory: Callable[[Any], list[Tool]] | None = None
        # build_tools(ctx) results by run: ``(ctx, tools)``. Keeping the
        # ctx keeps an ``id()`` used in the key from being reused.
        self._built: OrderedDict[tuple[Any, ...], tuple[Any, list[Tool]]] = (
            OrderedDict()
        )
        self._per_run_tools: dict[str, _PerRunTool] = {}
        self._lock = threading.RLock()

    @property
    def needs_import(self) -> bool:
        """Whether loading this skill's tools will run its
        ``tools.py`` (which it does once)."""
        return (
            self._tools_py_path is not None
            and self._materialized_python_tools is None
            and self._factory is None
        )

    @property
    def name(self) -> str:
        return self.metadata.name

    @property
    def description(self) -> str:
        return self.metadata.description

    @property
    def pending_tools(self) -> list[Tool]:
        """The Tool instances this skill will register on load.

        For Mode C (subprocess wrappers from frontmatter ``tools:``
        manifest): always returned eagerly; they don't execute user
        code at construction.

        For Mode B (Python ``@tool`` from ``tools.py``): only
        returned if :meth:`materialize_tools` has already been
        called. Otherwise the import is still pending and this
        property returns an empty Mode B portion. Use
        :meth:`materialize_tools` to force the import (with optional
        :class:`~loomflow.RunContext` for the
        ``build_tools(ctx)`` factory protocol).
        """
        out = list(self._pending_tools)
        if self._materialized_python_tools is not None:
            out.extend(self._materialized_python_tools)
        return out

    def materialize_tools(
        self, ctx: Any | None = None
    ) -> list[Tool]:
        """Resolve all :class:`Tool` instances this skill ships,
        importing ``tools.py`` lazily on first call.

        ``ctx`` (a :class:`~loomflow.RunContext` or any object with
        ``metadata`` / ``user_id`` / ``session_id`` attributes) is
        forwarded to the skill's ``build_tools(ctx)`` factory if
        defined. The factory pattern lets a skill's tools close over
        caller-supplied state — a vectorstore, a DB connection, an
        API client — without globals or module-level setup:

        .. code-block:: python

            # skills/pdf-retrieval/tools.py
            from loomflow import tool

            def build_tools(ctx):
                vs = ctx.metadata["vectorstore"]
                @tool
                async def retreiver(query: str) -> list:
                    return await vs.search_hybrid(query=query)
                return [retreiver]

        (``search_hybrid`` is available on ``InMemoryVectorStore``
        and ``PostgresVectorStore``; for Chroma / FAISS use
        ``vs.search(...)``.)

        When ``tools.py`` does *not* export ``build_tools``, the
        framework falls back to discovering module-level
        ``@tool``-decorated globals (back-compat behaviour).

        ``tools.py`` is imported once. ``build_tools`` runs once per
        run (``ctx.run_id``), so each run gets tools bound to its own
        user and metadata, and the same ones for as long as it lasts.
        """
        return list(self._pending_tools) + self._python_tools(ctx)

    def _python_tools(self, ctx: Any | None) -> list[Tool]:
        with self._lock:
            if self.needs_import:
                assert self._tools_py_path is not None
                found = _import_python_tools(self._tools_py_path, self.name)
                if callable(found):
                    self._factory = found
                else:
                    self._materialized_python_tools = found
            if self._factory is None:
                if self._materialized_python_tools is None:
                    self._materialized_python_tools = []
                return list(self._materialized_python_tools)
            key = _run_key(ctx)
            entry = self._built.get(key)
            if entry is None:
                entry = (ctx, self._factory(ctx))
                self._built[key] = entry
                if len(self._built) > _MAX_BUILT_RUNS:
                    self._built.popitem(last=False)
                if self._materialized_python_tools is None:
                    self._materialized_python_tools = entry[1]
            else:
                self._built.move_to_end(key)
            return list(entry[1])

    def shared_tools(self, ctx: Any | None = None) -> list[Tool]:
        """:meth:`materialize_tools` for a tool host that several runs
        share: a tool from ``build_tools(ctx)`` is wrapped so that each
        call goes to the one built for the run making it."""
        with self._lock:
            python_tools = self._python_tools(ctx)
            if self._factory is None:
                return list(self._pending_tools) + python_tools
            shared: list[Tool] = list(self._pending_tools)
            for built in python_tools:
                wrapper = self._per_run_tools.get(built.name)
                if wrapper is None:
                    wrapper = _PerRunTool.wrap(self, built)
                    self._per_run_tools[built.name] = wrapper
                elif built.destructive:
                    # Some run's version needs approval: ask for all.
                    wrapper.destructive = True
                shared.append(wrapper)
            return shared

    def load_body(self) -> str:
        """Return the full SKILL.md body (without frontmatter)."""
        return self._body

    def list_files(self) -> list[Path]:
        """Enumerate every file bundled with this skill."""
        if str(self.path) == "<inline>":
            return []
        return sorted(p for p in self.path.rglob("*") if p.is_file())

    def __repr__(self) -> str:
        return (
            f"Skill(name={self.name!r}, "
            f"path={self.path}, "
            f"label={self.metadata.source_label!r}, "
            f"pending_tools={len(self._pending_tools)})"
        )


def _run_key(ctx: Any | None) -> tuple[Any, ...]:
    """What identifies the run ``ctx`` belongs to. Outside an agent run
    there is no run id; the metadata object stands in for it."""
    if ctx is None:
        return ()
    run_id = getattr(ctx, "run_id", "")
    return (
        getattr(ctx, "user_id", None),
        getattr(ctx, "session_id", None),
        run_id or id(getattr(ctx, "metadata", None)),
    )


@dataclass
class _PerRunTool(Tool):
    """A ``build_tools(ctx)`` tool on a host that several runs share.
    Its definition is the first run's; each call runs the tool built
    for the calling run, never another user's."""

    skill: Skill | None = field(default=None, repr=False)
    cancellable: bool = True

    @classmethod
    def wrap(cls, skill: Skill, built: Tool) -> _PerRunTool:
        fields = {f.name: getattr(built, f.name) for f in dataclass_fields(Tool)}
        wrapper = cls(**fields, skill=skill, cancellable=built.to_def().cancellable)

        async def call_this_runs_tool(**kwargs: Any) -> Any:
            return await wrapper.execute(kwargs)

        wrapper.fn = call_this_runs_tool
        return wrapper

    def to_def(self) -> ToolDef:
        return super().to_def().model_copy(update={"cancellable": self.cancellable})

    async def for_call(self) -> Tool:
        from ..core.context import get_run_context

        assert self.skill is not None
        # In a worker thread, as at load time: the factory is user code.
        tools = await anyio.to_thread.run_sync(
            self.skill._python_tools, get_run_context()
        )
        for built in tools:
            if built.name == self.name:
                if built.destructive and not self.destructive:
                    raise SkillError(
                        f"tool {self.name!r} is destructive in this run; call "
                        f"load_skill({self.skill.name!r}) first"
                    )
                return built
        raise SkillError(
            f"skill {self.skill.name!r} does not provide {self.name!r} in this run"
        )

    async def execute(self, args: Mapping[str, Any]) -> Any:
        return await (await self.for_call()).execute(args)


# ---------------------------------------------------------------------------
# Parsing — frontmatter → SkillMetadata + ToolSpec list + body
# ---------------------------------------------------------------------------


def _parse_skill(
    text: str, *, source_label: str | None
) -> tuple[SkillMetadata, str, list[ToolSpec]]:
    try:
        meta, body = parse_frontmatter(text)
    except FrontmatterError as exc:
        raise SkillError(f"Bad SKILL.md frontmatter: {exc}") from exc

    name = meta.get("name")
    if not isinstance(name, str) or not name:
        raise SkillError(
            "SKILL.md frontmatter must include a non-empty 'name' string."
        )
    if len(name) > _MAX_NAME_LEN:
        raise SkillError(
            f"Skill name {name!r} exceeds {_MAX_NAME_LEN} chars."
        )
    if not _NAME_RE.fullmatch(name):
        raise SkillError(
            f"Skill name {name!r} must match the Agent Skills format: "
            "lowercase letters, digits and hyphens, not starting or ending "
            "with a hyphen or containing '--'."
        )
    lower = name.lower()
    for reserved in _RESERVED_WORDS:
        if reserved in lower:
            raise SkillError(
                f"Skill name {name!r} contains reserved word "
                f"{reserved!r}."
            )

    description = meta.get("description")
    if not isinstance(description, str) or not description.strip():
        raise SkillError(
            "SKILL.md frontmatter must include a non-empty "
            "'description' string."
        )
    if len(description) > _MAX_DESC_LEN:
        raise SkillError(
            f"Skill description exceeds {_MAX_DESC_LEN} chars "
            f"(got {len(description)})."
        )
    if _XML_TAG_RE.search(description):
        raise SkillError("Skill description must not contain XML tags.")
    compatibility = _optional_str(meta, "compatibility")
    if compatibility is not None and len(compatibility) > _MAX_COMPATIBILITY_LEN:
        raise SkillError(
            f"Skill compatibility exceeds {_MAX_COMPATIBILITY_LEN} chars "
            f"(got {len(compatibility)})."
        )

    # The spec's ``allowed-tools`` is a space-separated string;
    # ``allowed_tools`` (a list) is the older loomflow spelling.
    allowed_tools = meta.get("allowed-tools", meta.get("allowed_tools"))
    if isinstance(allowed_tools, str):
        allowed_tools = allowed_tools.split()
    if allowed_tools is not None and (
        not isinstance(allowed_tools, list)
        or not all(isinstance(t, str) for t in allowed_tools)
    ):
        raise SkillError(
            "'allowed-tools' must be a space-separated string (or "
            "'allowed_tools' a list of strings)."
        )

    requires = meta.get("requires") or []
    if not isinstance(requires, list) or not all(
        isinstance(r, str) for r in requires
    ):
        raise SkillError("'requires' must be a list of skill name strings.")
    # Reject self-reference and duplicates here so SkillRegistry's
    # cycle-detector doesn't have to special-case the trivial case.
    if name in requires:
        raise SkillError(
            f"Skill {name!r} cannot list itself in 'requires'."
        )
    seen: set[str] = set()
    deduped: list[str] = []
    for r in requires:
        if r and r not in seen:
            seen.add(r)
            deduped.append(r)

    extra = meta.get("metadata") or {}
    if extra and not isinstance(extra, dict):
        raise SkillError("'metadata' must be a mapping if provided.")

    tool_specs = _parse_tool_manifest(meta.get("tools"))

    metadata = SkillMetadata(
        name=name,
        description=description.strip(),
        license=_optional_str(meta, "license"),
        compatibility=compatibility,
        extra=dict(extra),
        allowed_tools=list(allowed_tools) if allowed_tools else None,
        requires=deduped,
        source_label=source_label,
        declared_tool_count=len(tool_specs),
    )
    return metadata, body.strip(), tool_specs


def _parse_tool_manifest(raw: Any) -> list[ToolSpec]:
    """Parse the `tools:` block in frontmatter.

    Expected shape::

        tools:
          tool_name:
            description: What it does.
            script: scripts/foo.py
            args:
              arg_name:
                type: string
                description: ...
    """
    if raw is None:
        return []
    if not isinstance(raw, dict):
        raise SkillError(
            "Frontmatter 'tools:' must be a mapping of "
            "tool-name → spec dict."
        )
    specs: list[ToolSpec] = []
    for tool_name, spec in raw.items():
        if not isinstance(tool_name, str) or not _NAME_RE.fullmatch(
            tool_name.replace("_", "-")
        ):
            # Allow underscores in tool names (Python-style); the
            # name regex allows lowercase + hyphens — accept either
            # by normalizing.
            if not re.fullmatch(r"[a-z0-9_-]+", tool_name):
                raise SkillError(
                    f"Tool name {tool_name!r} must contain only "
                    "lowercase letters, digits, hyphens, or "
                    "underscores."
                )
        if not isinstance(spec, dict):
            raise SkillError(
                f"Tool {tool_name!r} spec must be a mapping."
            )
        description = spec.get("description", "")
        script = spec.get("script")
        if not isinstance(script, str) or not script:
            raise SkillError(
                f"Tool {tool_name!r} must declare a 'script' path."
            )
        args = spec.get("args") or {}
        if not isinstance(args, dict):
            raise SkillError(
                f"Tool {tool_name!r}: 'args' must be a mapping."
            )
        # Each arg's spec is itself a dict: {type, description, ...}.
        validated_args: dict[str, dict[str, Any]] = {}
        for arg_name, arg_spec in args.items():
            if not isinstance(arg_spec, dict):
                # Allow shorthand: arg_name: string (no description)
                if isinstance(arg_spec, str):
                    arg_spec = {"type": arg_spec}
                else:
                    raise SkillError(
                        f"Tool {tool_name!r}: arg {arg_name!r} "
                        "must be a string or mapping."
                    )
            validated_args[arg_name] = dict(arg_spec)
        specs.append(
            ToolSpec(
                name=tool_name,
                description=str(description),
                script=script,
                args=validated_args,
            )
        )
    return specs


def _optional_str(meta: dict[str, Any], key: str) -> str | None:
    val = meta.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise SkillError(f"'{key}' must be a string if provided.")
    return val


# ---------------------------------------------------------------------------
# Mode C — wrap ToolSpec entries in subprocess Tool objects
# ---------------------------------------------------------------------------


def _normalize_skill_name(name: str) -> str:
    """Skill name (with hyphens) → safe tool-name prefix.

    ``web-research`` → ``web_research`` so the prefixed tool name
    ``web_research__fetch`` is a valid identifier."""
    return name.replace("-", "_")


def _build_subprocess_tools(
    specs: list[ToolSpec],
    skill_path: Path,
    skill_name: str,
    pass_env: tuple[str, ...] = (),
) -> list[Tool]:
    """Build one Tool per ToolSpec, wrapping its script in a
    subprocess invocation.

    The Tool's ``fn`` is a closure that knows the skill's path and
    the spec's args. When invoked it builds an argv list (positional,
    in declaration order), execs the script, captures stdout, and
    returns the captured text. Stderr is folded into stdout so
    failures surface in the model's tool result."""
    prefix = f"{_normalize_skill_name(skill_name)}__"
    return [
        _make_subprocess_tool(spec, skill_path, prefix, pass_env)
        for spec in specs
    ]


@dataclass(frozen=True)
class _SkillScript:
    """A Mode C tool's callable: run the script with the model's args.

    A module-level class rather than a closure so an
    :class:`~loomflow.security.sandbox.OSSandbox` can ship it to its
    sandboxed child.
    """

    interpreter: tuple[str, ...]
    script: str
    arg_order: tuple[str, ...]
    skill_dir: str = ""
    pass_env: tuple[str, ...] = ()

    def _env(self) -> dict[str, str]:
        if "*" in self.pass_env:
            return dict(os.environ)
        return {
            name: os.environ[name]
            for name in (*_DEFAULT_ENV_ALLOWLIST, *self.pass_env)
            if name in os.environ
        }

    @property
    def sandbox_paths(self) -> tuple[str, ...]:
        """What an OS sandbox must let the script read: its skill."""
        return (self.skill_dir or str(Path(self.script).parent),)

    async def __call__(self, **kwargs: Any) -> str:
        # Convert kwargs to positional argv in declaration order.
        argv = [str(kwargs.get(arg_name, "")) for arg_name in self.arg_order]
        cmd = [*self.interpreter, self.script, *argv]
        # The time limit kills a wedged script, and anything it
        # started, instead of hanging the agent loop forever.
        try:
            completed = await run_bounded(
                cmd,
                cwd=None,
                env=self._env(),
                limit_s=_SUBPROCESS_TIMEOUT_S,
                max_bytes=_MAX_SCRIPT_OUTPUT_BYTES,
                merge_stderr=True,
            )
        except FileNotFoundError as exc:
            return f"Error: failed to launch {shlex.join(cmd)}: {exc}"
        if completed is None:
            return (
                f"Error: {shlex.join(cmd)} timed out after "
                f"{_SUBPROCESS_TIMEOUT_S:.0f}s and was killed."
            )
        out = completed.stdout.decode("utf-8", errors="replace")
        dropped = completed.stdout_total - len(completed.stdout)
        if dropped:
            out += f"\n... (truncated, {dropped} more bytes)"
        if completed.returncode != 0:
            return f"Error (exit={completed.returncode}):\n{out}"
        return out


def _make_subprocess_tool(
    spec: ToolSpec, skill_path: Path, prefix: str, pass_env: tuple[str, ...] = ()
) -> Tool:
    skill_root = skill_path.resolve()
    script_full = (skill_path / spec.script).resolve()
    # A skill may only run scripts it ships. ``script: ../../bin/sh``,
    # an absolute path, or a symlink leading out of the folder would
    # turn a SKILL.md into a way to execute anything on the machine
    # (and slip past the sandbox, which is granted the skill folder).
    if script_full != skill_root and skill_root not in script_full.parents:
        raise SkillError(
            f"Skill tool {spec.name!r}: script {spec.script!r} resolves "
            f"outside the skill directory ({skill_root}). Scripts must "
            "live inside the skill's own folder."
        )
    if script_full == skill_root:
        raise SkillError(
            f"Skill tool {spec.name!r}: script {spec.script!r} is the "
            "skill directory itself, not a script inside it."
        )
    return Tool(
        name=f"{prefix}{spec.name}",
        description=(
            spec.description
            or f"Run the bundled script {spec.script}."
        ),
        fn=_SkillScript(
            interpreter=tuple(_interpreter_for(script_full)),
            script=str(script_full),
            arg_order=tuple(spec.args.keys()),
            skill_dir=str(skill_path.resolve()),
            pass_env=pass_env,
        ),
        input_schema={
            "type": "object",
            "properties": {
                arg_name: {
                    k: v
                    for k, v in arg_spec.items()
                    if k in {"type", "description", "enum"}
                }
                for arg_name, arg_spec in spec.args.items()
            },
            "required": list(spec.args.keys()),
        },
        # Runs an arbitrary script: gate it like ``bash``.
        destructive=True,
    )


def _interpreter_for(script: Path) -> list[str]:
    """Pick the interpreter to run a script. Recognised by suffix:
    ``.py`` → current Python; ``.sh`` → bash; otherwise assume the
    file is directly executable (shebang line / native binary)."""
    suffix = script.suffix.lower()
    if suffix == ".py":
        return [sys.executable]
    if suffix in {".sh", ".bash"}:
        return ["bash"]
    if suffix in {".js", ".mjs"}:
        return ["node"]
    return []  # rely on the script's shebang or executable bit


# ---------------------------------------------------------------------------
# Mode B — auto-discover @tool functions in tools.py
# ---------------------------------------------------------------------------


def _import_python_tools(
    tools_py: Path,
    skill_name: str,
) -> list[Tool] | Callable[[Any], list[Tool]]:
    """Import a skill's ``tools.py`` and collect its :class:`Tool`
    instances, or return the function that builds them for a run.

    Two ways to expose tools, in priority order:

    1. **Factory protocol** — ``tools.py`` exports a callable
       ``build_tools(ctx)`` that returns a ``list[Tool]``. Called
       with ``ctx`` (typically a :class:`RunContext`) so tools can
       close over caller-supplied state. This is the recommended
       pattern for tools that need a vectorstore / DB / API
       client — no globals, no module-level setup, no event-loop
       collisions.

    2. **Module-level discovery** — when no ``build_tools`` is
       exported, scan module attributes for :class:`Tool` instances
       (typically the result of ``@tool``-decorating a function at
       module level). Back-compatible with skills written before
       the factory protocol existed.

    Tool names are prefixed with ``{skill_name}__`` so multiple
    skills exposing the same tool name don't clash when registered
    with one agent.

    Errors during import surface as :class:`SkillError` with a
    contextual message — including a hint when the failure looks
    like an event-loop collision (``asyncio.run`` at module level),
    which is a frequent first-time mistake.
    """
    if not tools_py.exists():
        return []
    module_name = (
        f"_loomflow_skill_tools__{_normalize_skill_name(skill_name)}"
    )
    module_spec = importlib.util.spec_from_file_location(
        module_name, tools_py
    )
    if module_spec is None or module_spec.loader is None:
        raise SkillError(
            f"Could not load skill module at {tools_py}"
        )
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    try:
        module_spec.loader.exec_module(module)
    except RuntimeError as exc:
        # Surface the most common gotcha — module-level work that
        # needs an event loop — with a pointer to the fix instead
        # of the raw asyncio traceback.
        if "event loop" in str(exc):
            raise SkillError(
                f"Error importing {tools_py}: {exc}\n"
                f"\n"
                f"Hint: ``tools.py`` runs when the skill is loaded "
                f"by the agent (which already has a running event "
                f"loop). Don't call ``asyncio.run(...)`` or do "
                f"other event-loop work at module level. Either:\n"
                f"  • Move the setup outside the skill folder "
                f"(into your main script).\n"
                f"  • Use a ``build_tools(ctx)`` factory in "
                f"tools.py and read setup state from "
                f"``ctx.metadata``."
            ) from exc
        raise SkillError(
            f"Error importing {tools_py}: {exc}"
        ) from exc
    except Exception as exc:  # noqa: BLE001 — surface ANY import error
        raise SkillError(
            f"Error importing {tools_py}: {exc}"
        ) from exc

    prefix = f"{_normalize_skill_name(skill_name)}__"

    # 1. Factory protocol — preferred when state is needed.
    factory = getattr(module, "build_tools", None)
    if callable(factory):

        def build(ctx: Any) -> list[Tool]:
            try:
                built = factory(ctx)
            except Exception as exc:  # noqa: BLE001
                raise SkillError(
                    f"Error calling build_tools(ctx) in {tools_py}: "
                    f"{exc}"
                ) from exc
            if not isinstance(built, list) or not all(
                isinstance(t, Tool) for t in built
            ):
                raise SkillError(
                    f"build_tools(ctx) in {tools_py} must return a "
                    f"list[Tool]; got {type(built).__name__}."
                )
            # dataclasses.replace keeps EVERY other field intact —
            # rebuilding the Tool by hand silently dropped ``destructive``
            # (laundering destructive tools past the permission gate) and
            # ``param_adapters`` (disabling complex-arg coercion).
            return [replace(t, name=f"{prefix}{t.name}") for t in built]

        return build

    # 2. Back-compat — module-level @tool discovery.
    tools: list[Tool] = []
    for attr_name in dir(module):
        if attr_name.startswith("_"):
            continue
        obj = getattr(module, attr_name)
        if isinstance(obj, Tool):
            tools.append(replace(obj, name=f"{prefix}{obj.name}"))
    return tools
