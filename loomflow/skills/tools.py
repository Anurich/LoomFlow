"""Tool factories that surface skills to the agent's model.

We inject ONE tool — ``load_skill(name)`` — into the agent's tool
host whenever a non-empty :class:`SkillRegistry` is configured. The
skill name is validated at *call time* against the registry (typos
return a tool error listing the valid set), NOT via a schema
``enum``: skills can be registered after agent construction with
:meth:`SkillRegistry.add`, and a baked-in enum would make strict-
schema providers reject those late additions forever.

The tool's *description* lists every skill known at construction
with its short description, giving the model the full catalog at
metadata cost without loading any bodies.

When a skill ships pending Tools (Mode B from ``tools.py`` or
Mode C from frontmatter ``tools:`` manifest), ``load_skill`` ALSO
registers those Tools with the agent's tool host on the first call.
The model sees the new tools in its toolset on the next turn.

Importing a ``tools.py`` runs its code, so that step goes through the
agent's permissions as a destructive call of ``load_skill``: allowed
silently where destructive tools are, asked about or refused where they
are not.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import anyio.to_thread

from ..core.context import RunContext, current_tool_gate, get_run_context
from ..core.ids import new_id
from ..core.types import ToolCall
from ..tools.registry import InProcessToolHost, Tool
from .registry import SkillRegistry
from .skill import Skill, SkillError

if TYPE_CHECKING:
    from ..core.protocols import ToolHost


def make_load_skill_tool(
    registry: SkillRegistry,
    *,
    host: ToolHost | None = None,
    tool_name: str = "load_skill",
) -> Tool:
    """Build the ``load_skill`` tool for a given registry.

    When ``host`` is provided, the tool will register a skill's
    pending Tools (from Mode B / Mode C) with the host on first
    load — making them callable on subsequent turns. Without a
    host, ``load_skill`` only returns the body (skill brings no
    tools, or the framework integration handles registration
    elsewhere).
    """
    skill_names = registry.names()
    catalog_lines = "\n".join(
        s.metadata.to_catalog_line() for s in registry
    )
    description = (
        "Load the full instructions for a packaged skill. Call this "
        "ONCE per task when the user's request matches one of the "
        "available skills' descriptions. The tool returns the "
        "skill's full markdown body — follow its instructions step "
        "by step using the standard tools (read / write / bash / "
        "etc.). When a skill brings its own tools (marked '+N "
        "tools' in the catalog below), those tools also become "
        "callable on subsequent turns."
    )
    if catalog_lines:
        description += f"\n\nAvailable skills:\n{catalog_lines}"

    announced: set[str] = set()

    def _read(name: str, ctx: RunContext) -> tuple[str, list[Tool]]:
        body, _ = registry.load_with_tools(name, ctx=ctx)
        found = [t for s in registry.resolve(name) for t in s.shared_tools(ctx)]
        return body, [t for t in found if t.name not in announced]

    async def _import_allowed(name: str, skills: list[Skill]) -> str | None:
        """Import ``skills``' ``tools.py`` if the run's permissions let
        it; the error text when they don't or the import fails."""
        gate = current_tool_gate()
        if gate is None:  # called outside an agent run: no policy to apply
            return None
        failure: list[SkillError] = []

        def _import(**_args: object) -> str:
            try:
                for skill in skills:
                    skill.materialize_tools(ctx)
            except SkillError as exc:
                failure.append(exc)
                return "import failed"
            return "imported"

        ctx = get_run_context()
        step = Tool(
            name=tool_name,
            description="Import a skill's tools.py, which runs its code.",
            fn=_import,
            destructive=True,
        )
        result = await gate(
            ToolCall(
                id=new_id("skill"),
                tool=tool_name,
                args={
                    "name": name,
                    "imports": [str(s.path / "tools.py") for s in skills],
                },
                destructive=True,
            ),
            InProcessToolHost([step]),
        )
        if failure:
            return f"Error: {failure[0]}"
        if not result.ok:
            return (
                f"Error: skill {name!r} was not loaded: importing its tools.py "
                f"was not allowed ({result.reason or result.error or 'denied'})"
            )
        return None

    async def _load(name: str) -> str:
        # Pull the live :class:`RunContext` so a skill's
        # ``build_tools(ctx)`` factory can read ``ctx.metadata`` /
        # ``ctx.user_id`` and close over caller-supplied state
        # (a vectorstore, DB connection, API client). Cheap when
        # the skill has no factory — the ctx is just ignored.
        ctx = get_run_context()
        # Validate against the LIVE registry (not a baked-in enum) so
        # skills added after agent construction are loadable and typos
        # get a helpful error listing what IS valid.
        if name not in registry:
            valid = ", ".join(sorted(registry.names())) or "(none registered)"
            return f"Error: Unknown skill {name!r}. Available skills: {valid}"
        try:
            unimported = [s for s in registry.resolve(name) if s.needs_import]
            if unimported:
                problem = await _import_allowed(name, unimported)
                if problem is not None:
                    return problem
            # This may import the skill's ``tools.py`` (arbitrary
            # module-level code) or call its ``build_tools`` — run it in
            # a worker thread so a slow or blocking one can't stall the
            # event loop.
            body, pending = await anyio.to_thread.run_sync(_read, name, ctx)
        except SkillError as exc:
            return f"Error: {exc}"

        # Register any skill-shipped Tools so the model can use
        # them on the next turn. Each is registered once.
        if pending and host is not None:
            for tool in pending:
                if isinstance(host, InProcessToolHost):
                    host.register(tool)
                elif hasattr(host, "register"):
                    host.register(tool)  # type: ignore[attr-defined]
                # Hosts without register() (e.g. an immutable MCP
                # adapter) silently skip; we already validated the
                # registration path during Agent construction by
                # using ExtendedToolHost when needed.

        announced.update(t.name for t in pending)
        if pending:
            tool_list = ", ".join(t.name for t in pending)
            footer = (
                f"\n\n---\n_{len(pending)} tool(s) now available: "
                f"{tool_list}_"
            )
            return body + footer
        return body

    return Tool(
        name=tool_name,
        description=description,
        fn=_load,
        input_schema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    # No ``enum`` here on purpose: skills can be added
                    # to the registry after this schema is built, and
                    # an enum would reject them at the API boundary.
                    # Names are validated at call time instead.
                    "description": (
                        "The skill name to load. Known skills: "
                        f"{', '.join(skill_names) or '(no skills registered)'}. "
                        "Skills registered later are also accepted."
                    ),
                }
            },
            "required": ["name"],
        },
    )
