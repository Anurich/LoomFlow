"""Team — sibling-style builders for multi-agent architectures.

Coming from LangGraph, CrewAI, AutoGen, or the OpenAI Agents SDK,
you'd expect to construct a multi-agent team like this::

    team = create_supervisor([researcher, writer], model="gpt-4")
    result = await team.invoke(...)

In Loom the same shape is :class:`Team`::

    team = Team.supervisor(
        workers={"researcher": researcher, "writer": writer},
        instructions="manage the pipeline",
        model="gpt-4.1-mini",
    )
    result = await team.run("write me a blog post")

Under the hood :class:`Team` returns a regular :class:`Agent` —
exactly what ``Agent(architecture=Supervisor(...))`` would produce.
The two shapes are interchangeable; :class:`Team` is the
"familiar-from-other-frameworks" facade for the common case, while
the nested ``Agent(architecture=...)`` form remains the path for
**recursive composition** (wrapping a Supervisor in Reflexion, etc.).

Provided builders
-----------------

* :meth:`Team.supervisor` — coordinator + workers
* :meth:`Team.swarm` — peer agents handing off control
* :meth:`Team.router` — classify-and-dispatch
* :meth:`Team.debate` — N debaters + optional judge
* :meth:`Team.actor_critic` — actor + critic pair
* :meth:`Team.blackboard` — shared workspace + coordinator

Each method lists the :class:`Agent` constructor kwargs it forwards
explicitly (rather than forwarding through ``**kwargs``) so that
IDEs and type-checkers surface the full parameter list with proper
types, defaults, and docstrings on hover. ``guardrails``,
``rate_limiter``, ``timeout``, ``output_schema``, ``name`` and
``tuning`` are not among them; the common :class:`Tuning` fields
are flat kwargs instead.

Permissions belong to each agent
--------------------------------

``permissions=``, ``approval_handler=``, ``hooks=`` and ``guardrails``
on a team guard the COORDINATOR's own tool calls. A worker is an Agent
of its own and runs its tools under what it was built with, so give a
worker with destructive tools its own::

    ops = Agent("...", tools=[delete_user],
                permissions=policy, approval_handler=ask_a_person)
    team = Team.supervisor({"ops": ops}, permissions=policy,
                           approval_handler=ask_a_person)

Building a guarded team around a worker whose destructive tools have
neither warns about it.

Standalone-run helper
---------------------

:func:`run_architecture` builds a minimal :class:`Agent` shell
around any :class:`Architecture` instance and runs it. Useful for
**testing orchestrators in isolation** without wiring a full Agent
yourself::

    sup = Supervisor(workers={"a": agent_a})
    result = await run_architecture(sup, "do the thing", model="gpt-4.1-mini")
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from .agent.api import DEFAULT_MAX_TURNS, Agent, Tuning
from .architecture import (
    ActorCritic,
    Architecture,
    BlackboardArchitecture,
    MultiAgentDebate,
    Router,
    RouterRoute,
    Supervisor,
    Swarm,
)
from .architecture.base import DEFAULT_MAX_DELEGATION_DEPTH
from .architecture.swarm import Handoff
from .core.types import RunResult
from .security.permissions import AllowAll

if TYPE_CHECKING:
    from .core.protocols import (
        Budget,
        Memory,
        Model,
        Permissions,
        Runtime,
        Telemetry,
        ToolHost,
    )
    from .security.audit import AuditLog
    from .security.hooks import HookRegistry
    from .tools.registry import Tool


# Type alias for the same ``tools=`` argument :class:`Agent` accepts —
# spelled out once so each builder can reference it cleanly.
_ToolsArg = (
    "list[Tool | Callable[..., object]] | ToolHost | Tool | "
    "Callable[..., object] | None"
)


def _attach_workspace_to_workers(
    workers: dict[str, Agent],
) -> None:
    """Stamp each worker with its team-name + teammates so when the
    parent coordinator's ambient workspace is picked up at run-time,
    the worker writes notes attributed to its team role (not the
    generic ``"agent"`` default).

    Mutates each worker's ``_workspace_name`` and
    ``_workspace_teammates`` post-construction. This is intentional:
    "team membership" is something the Team builder assigns, not
    something the agent decided about itself. Workers keep their
    own ``_workspace = None`` so the workflow-style ambient
    inheritance kicks in — they don't pin their own.
    """
    names = list(workers.keys())
    for name, worker in workers.items():
        worker._workspace_name = name  # noqa: SLF001 — intentional
        worker._workspace_teammates = names  # noqa: SLF001 — intentional


# ---------------------------------------------------------------------------
# Shared coordinator assembly
#
# Every Team builder forwards the same ~45 Agent kwargs, folds the
# same rarely-touched knobs into one Tuning, builds the same
# persistent-subagent worker registry, and stamps it onto the
# returned Agent. That logic lives ONCE here; each public builder is
# a thin wrapper that keeps its exact (IDE-friendly) signature and
# adds only its architecture-specific wiring.
# ---------------------------------------------------------------------------


# Kwargs forwarded verbatim to the ``Agent`` constructor. ``workspace``
# is deliberately excluded: supervisor / swarm / blackboard re-wrap it
# with a member identity first, so each builder passes it explicitly.
_AGENT_PARAMS: tuple[str, ...] = (
    "instructions",
    "model",
    "memory",
    "runtime",
    "budget",
    "permissions",
    "hooks",
    "tools",
    "telemetry",
    "audit_log",
    "max_turns",
    "skills",
    "living_plan",
    "run_until",
    "prompt_caching",
    "tool_result_summarizer",
    "persist_tool_transcripts",
    "snip_window",
    "auto_compact_at_tokens",
    "auto_extract",
    "approval_handler",
    "effort",
    "strict_effort",
)

# Rarely-touched knobs forwarded as one :class:`Tuning` (was 10 flat
# kwargs; see ``loomflow.Tuning``). ``auto_consolidate`` rides along.
_TUNING_PARAMS: tuple[str, ...] = (
    "stop_hooks",
    "max_stop_hook_iterations",
    "tool_result_summary_threshold",
    "tool_transcript_max_bytes",
    "auto_compact_summariser",
    "auto_compact_keep_recent_turns",
    "retry_policy",
    "secrets",
    "response_tone",
    "auto_consolidate",
)


def _common_kwargs(ns: Mapping[str, Any]) -> dict[str, Any]:
    """Collect the shared Agent + Tuning kwargs out of a builder's
    ``locals()``. Every name in ``_AGENT_PARAMS`` / ``_TUNING_PARAMS``
    is a parameter of every public ``Team`` builder, so the lookup
    never misses. Call this FIRST in each builder, before any local
    variables shadow parameter names."""
    return {k: ns[k] for k in _AGENT_PARAMS + _TUNING_PARAMS}


def _build_registry(
    agents: Mapping[str, Agent], persistent: bool | Literal["user"]
) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    """Build the persistent-subagent worker registry for ``agents``
    (role → Agent), or ``(None, None)`` when
    ``persistent_subagents=False`` — architectures fall back to the
    legacy stateless-per-call behaviour on ``None``.
    ``persistent_subagents="user"`` gives each named user one worker
    memory for all their chats."""
    if not isinstance(persistent, bool) and persistent != "user":
        raise ValueError(
            f"persistent_subagents must be True, False or 'user', not {persistent!r}"
        )
    if not persistent:
        return None, None
    from .agent.worker_registry import build_worker_registry

    return build_worker_registry(dict(agents), per_user=persistent == "user")


def _member_workspace(
    workspace: Any, member: str, workers: dict[str, Agent]
) -> Any:
    """Wire a shared team notebook: stamp each worker with its
    team-role author identity, then re-wrap the resolved workspace
    with ``member``'s identity for the coordinator / entry agent.
    Returns the (possibly re-wrapped) workspace spec; passes
    ``None`` / unresolvable specs through unchanged."""
    if workspace is None:
        return None
    _attach_workspace_to_workers(workers)
    from .workspace.resolver import resolve_workspace

    resolved = resolve_workspace(workspace)
    if resolved is not None and hasattr(resolved, "member"):
        return resolved.member(member, teammates=list(workers.keys()))
    return workspace


def _destructive_tools(host: Any) -> list[str]:
    """Names of a tool host's destructive tools, as far as they are
    known without connecting to anything (not an MCP server's)."""
    names: list[str] = []
    seen: set[int] = set()
    while host is not None and id(host) not in seen:
        seen.add(id(host))
        in_process = getattr(host, "_tools", None)
        own = list(in_process.values()) if isinstance(in_process, dict) else []
        own += list(getattr(host, "_extras", None) or [])
        names += [
            str(getattr(t, "name", t))
            for t in own
            if getattr(t, "destructive", False)
        ]
        host = getattr(host, "_base", None)
    return sorted(set(names))


def _unguarded_workers(coordinator: Agent) -> list[str]:
    """``worker (tools)`` for each worker with destructive tools and no
    permissions or approval handler, when the coordinator has some."""
    if (
        isinstance(coordinator._permissions, AllowAll)  # noqa: SLF001
        and coordinator._approval_handler is None  # noqa: SLF001
    ):
        return []
    return [
        f"{name} ({', '.join(tools)})"
        for name, worker in coordinator.architecture.declared_workers().items()
        if isinstance(worker._permissions, AllowAll)  # noqa: SLF001
        and worker._approval_handler is None  # noqa: SLF001
        and (tools := _destructive_tools(worker.tool_host))
    ]


def _build_coordinator(
    *,
    architecture: Architecture,
    workspace: Any,
    worker_registry: dict[str, Any] | None,
    common: Mapping[str, Any],
) -> Agent:
    """Assemble the coordinator :class:`Agent` every Team builder
    returns. ``common`` is the dict from :func:`_common_kwargs`.

    When a ``worker_registry`` was built, it is stamped onto the
    coordinator Agent so the ``send_message`` tool's closure (built
    inside the architecture's run) and external introspection
    (tests, observability) point at the SAME dict the architecture
    holds."""
    kwargs = dict(common)
    tuning = Tuning(**{k: kwargs.pop(k) for k in _TUNING_PARAMS})
    coordinator = Agent(
        workspace=workspace,
        tuning=tuning,
        architecture=architecture,
        **kwargs,
    )
    if worker_registry is not None:
        coordinator._worker_registry = worker_registry
    unguarded = _unguarded_workers(coordinator)
    if unguarded:
        warnings.warn(
            "This team's permissions / approval_handler only guard the "
            "coordinator's own tools. These workers have destructive tools "
            f"that will run without asking: {'; '.join(unguarded)}. Pass "
            "permissions= / approval_handler= to those Agents too.",
            UserWarning,
            stacklevel=3,
        )
    return coordinator


class Team:
    """Namespace for multi-agent team builders.

    Every classmethod returns a fully-built :class:`Agent` whose
    architecture is the corresponding multi-agent strategy. The
    returned Agent has the standard ``run`` / ``stream`` / etc.
    interface — call sites don't change between single-agent and
    team agents.

    ``permissions=`` / ``approval_handler=`` on a team do not reach its
    workers: each worker Agent needs its own (see the module docstring).

    Which primitive when:

    * **LLM-driven routing to one specialist** → :meth:`router`.
    * **LLM-driven delegation + synthesis across workers** →
      :meth:`supervisor` (or :meth:`swarm` / :meth:`debate` /
      :meth:`actor_critic` / :meth:`blackboard`).
    * **Deterministic, developer-controlled routing or fixed
      steps** → :class:`loomflow.Workflow`
      (``Workflow.route`` for classify-then-dispatch with your own
      classifier function; no LLM in the control flow).
    * **Drawing the team's structure** → ``loomflow.graph``
      (visualization only — it never executes anything).
    """

    # -----------------------------------------------------------------
    # Supervisor
    # -----------------------------------------------------------------

    @staticmethod
    def supervisor(
        workers: dict[str, Agent],
        *,
        instructions: str = "",
        # --- forwarded Agent kwargs (explicit so IDEs autocomplete) ---
        model: Model | str | None = None,
        memory: Memory | None = None,
        runtime: Runtime | None = None,
        budget: Budget | None = None,
        permissions: Permissions | None = None,
        hooks: HookRegistry | None = None,
        tools: (
            list[Tool | Callable[..., object]]
            | ToolHost
            | Tool
            | Callable[..., object]
            | None
        ) = None,
        telemetry: Telemetry | None = None,
        audit_log: AuditLog | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        auto_consolidate: bool = False,
        skills: list[Any] | None = None,
        workspace: Any | str | None = None,
        living_plan: Any = None,
        run_until: str | Mapping[str, Any] | None = None,
        stop_hooks: list[Any] | None = None,
        max_stop_hook_iterations: int = 15,
        prompt_caching: bool | Mapping[str, Any] | None = None,
        tool_result_summarizer: Model | str | None = None,
        tool_result_summary_threshold: int = 500,
        persist_tool_transcripts: bool = False,
        tool_transcript_max_bytes: int = 50_000,
        snip_window: int = 0,
        auto_compact_at_tokens: int | None = None,
        auto_compact_summariser: Model | str | None = None,
        auto_compact_keep_recent_turns: int = 4,
        retry_policy: Any | None = None,
        auto_extract: bool | None = None,
        approval_handler: Any | None = None,
        secrets: Any | None = None,
        response_tone: str | None = None,
        effort: str | None = None,
        strict_effort: bool = False,
        # --- supervisor-specific options ---
        instructions_template: str | None = None,
        delegate_tool_name: str = "delegate",
        forward_tool_name: str = "forward_message",
        persistent_subagents: bool | Literal["user"] = True,
        allow_spawn: bool = False,
        max_spawned: int = 5,
        spawn_template: Agent | None = None,
        delegate_timeout: float | None = None,
        max_delegation_depth: int | None = None,
    ) -> Agent:
        """Build a coordinator Agent that delegates to ``workers``.

        The coordinator can call ``delegate(worker, instructions)``
        to dispatch a subtask, or ``forward_message(worker)`` to
        return a worker's output verbatim. Multiple delegations in
        one turn run in parallel.

        ``persistent_subagents=True`` (default) lets each worker
        remember earlier delegations in the same conversation
        (``session_id``). ``"user"`` keeps one memory per named user
        across all their conversations; ``False`` starts every
        delegation fresh.

        ``delegate_timeout`` caps one delegation in seconds (default:
        no cap beyond the run's own timeout); ``max_delegation_depth``
        limits how deep supervisors may delegate to supervisors.

        ``allow_spawn=True`` additionally injects a
        ``spawn_worker(role, instructions)`` tool so the coordinator
        model can create NEW ephemeral specialists mid-run (at most
        ``max_spawned`` per run; they die when the run ends).
        ``spawn_template`` provides the model/tools spawned workers
        inherit; without it they use the coordinator's model and no
        tools. See :class:`~loomflow.architecture.Supervisor`.

        ``workspace`` wires a shared notebook onto the coordinator
        and every worker. The worker's dict key becomes its author
        identity in the notebook (so notes show up as
        ``[researcher]`` rather than the generic ``[agent]``).
        Workers pick up the workspace via ambient inheritance from
        the coordinator's run, so you don't have to rebuild them.

        ``prompt_caching=True`` (or the dict form ``{"enabled": True,
        "ttl": "1h"}``) enables provider-native caching on the
        coordinator. Workers cache independently — set
        ``prompt_caching=`` on each worker Agent at construction.
        """
        common = _common_kwargs(locals())
        # Resolve the spec, then re-wrap with the coordinator's
        # identity (``ws.member(...)``); workers get their dict key
        # as author identity.
        coord_ws = _member_workspace(workspace, "coordinator", workers)
        # Build the registry FIRST so the Supervisor architecture
        # can take a ref. When ``persistent_subagents=False``, both
        # are ``None`` and Supervisor falls back to legacy
        # stateless-per-delegate behavior (no send_message tool,
        # no per-handle locks, fresh ULID session_id per delegate).
        worker_registry, role_to_worker_id = _build_registry(
            workers, persistent_subagents
        )
        return _build_coordinator(
            architecture=Supervisor(
                workers=workers,
                instructions_template=instructions_template,
                delegate_tool_name=delegate_tool_name,
                forward_tool_name=forward_tool_name,
                worker_registry=worker_registry,
                role_to_worker_id=role_to_worker_id,
                allow_spawn=allow_spawn,
                max_spawned=max_spawned,
                spawn_template=spawn_template,
                delegate_timeout=delegate_timeout,
                max_delegation_depth=(
                    DEFAULT_MAX_DELEGATION_DEPTH
                    if max_delegation_depth is None
                    else max_delegation_depth
                ),
            ),
            workspace=coord_ws,
            worker_registry=worker_registry,
            common=common,
        )

    # -----------------------------------------------------------------
    # Swarm
    # -----------------------------------------------------------------

    @staticmethod
    def swarm(
        agents: dict[str, Agent | Handoff],
        entry_agent: str,
        *,
        instructions: str = "",
        model: Model | str | None = None,
        memory: Memory | None = None,
        runtime: Runtime | None = None,
        budget: Budget | None = None,
        permissions: Permissions | None = None,
        hooks: HookRegistry | None = None,
        tools: (
            list[Tool | Callable[..., object]]
            | ToolHost
            | Tool
            | Callable[..., object]
            | None
        ) = None,
        telemetry: Telemetry | None = None,
        audit_log: AuditLog | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        auto_consolidate: bool = False,
        skills: list[Any] | None = None,
        workspace: Any | str | None = None,
        living_plan: Any = None,
        run_until: str | Mapping[str, Any] | None = None,
        stop_hooks: list[Any] | None = None,
        max_stop_hook_iterations: int = 15,
        prompt_caching: bool | Mapping[str, Any] | None = None,
        tool_result_summarizer: Model | str | None = None,
        tool_result_summary_threshold: int = 500,
        persist_tool_transcripts: bool = False,
        tool_transcript_max_bytes: int = 50_000,
        snip_window: int = 0,
        auto_compact_at_tokens: int | None = None,
        auto_compact_summariser: Model | str | None = None,
        auto_compact_keep_recent_turns: int = 4,
        retry_policy: Any | None = None,
        auto_extract: bool | None = None,
        approval_handler: Any | None = None,
        secrets: Any | None = None,
        response_tone: str | None = None,
        effort: str | None = None,
        strict_effort: bool = False,
        # --- swarm-specific options ---
        max_handoffs: int = 8,
        detect_cycles: bool = True,
        pass_full_history: bool = True,
        handoff_tool_name: str = "handoff",
        handoffs: Mapping[str, Sequence[str]] | None = None,
        resume_last_agent: bool = True,
        persistent_subagents: bool | Literal["user"] = True,
    ) -> Agent:
        """Build a peer-swarm of agents that hand off control via a
        ``handoff`` tool (or per-target ``transfer_to_<name>`` tools
        when peers are wrapped in :class:`Handoff` with an
        ``input_type``).

        ``entry_agent`` is the peer that receives the first message.
        Later messages in the same ``session_id`` go to whichever peer
        answered last (``resume_last_agent=False`` always starts at
        ``entry_agent``).

        ``handoffs`` limits who may hand off to whom, e.g.
        ``{"triage": ["billing", "tech"], "billing": ["triage"]}``; a
        peer left out of the map cannot hand off. By default every
        peer may hand off to every other peer.

        ``workspace`` wires a shared notebook across every peer.
        Each peer's dict key becomes its author identity in the
        notebook so handoffs leave a clear trail of who wrote what.

        ``persistent_subagents=True`` (default) registers each peer
        with a stable ``worker_<role>_<ULID>`` ID and reuses one
        session per peer across every handoff — peer agents
        accumulate memory across handoffs and across the runs of one
        conversation (``session_id``). ``"user"`` keeps one memory
        per named user across all their conversations; ``False``
        restores legacy per-handoff stateless behaviour.

        ``prompt_caching=`` enables provider-native caching on the
        coordinator (see :meth:`Team.supervisor` for accepted shapes).
        Peers cache independently via their own ``Agent`` ctor.
        """
        common = _common_kwargs(locals())
        # Unwrap Handoff configs to plain Agent map up front — needed
        # for both workspace wiring and the worker registry.
        raw_agents: dict[str, Agent] = {
            k: (v.agent if isinstance(v, Handoff) else v)
            for k, v in agents.items()
        }
        entry_ws = _member_workspace(workspace, entry_agent, raw_agents)
        worker_registry, role_to_worker_id = _build_registry(
            raw_agents, persistent_subagents
        )
        return _build_coordinator(
            architecture=Swarm(
                agents=agents,
                entry_agent=entry_agent,
                max_handoffs=max_handoffs,
                detect_cycles=detect_cycles,
                pass_full_history=pass_full_history,
                handoff_tool_name=handoff_tool_name,
                handoffs=handoffs,
                resume_last_agent=resume_last_agent,
                worker_registry=worker_registry,
                role_to_worker_id=role_to_worker_id,
            ),
            workspace=entry_ws,
            worker_registry=worker_registry,
            common=common,
        )

    # -----------------------------------------------------------------
    # Router
    # -----------------------------------------------------------------

    @staticmethod
    def router(
        routes: list[RouterRoute],
        *,
        instructions: str = "",
        model: Model | str | None = None,
        memory: Memory | None = None,
        runtime: Runtime | None = None,
        budget: Budget | None = None,
        permissions: Permissions | None = None,
        hooks: HookRegistry | None = None,
        tools: (
            list[Tool | Callable[..., object]]
            | ToolHost
            | Tool
            | Callable[..., object]
            | None
        ) = None,
        telemetry: Telemetry | None = None,
        audit_log: AuditLog | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        auto_consolidate: bool = False,
        skills: list[Any] | None = None,
        workspace: Any | str | None = None,
        living_plan: Any = None,
        run_until: str | Mapping[str, Any] | None = None,
        stop_hooks: list[Any] | None = None,
        max_stop_hook_iterations: int = 15,
        prompt_caching: bool | Mapping[str, Any] | None = None,
        tool_result_summarizer: Model | str | None = None,
        tool_result_summary_threshold: int = 500,
        persist_tool_transcripts: bool = False,
        tool_transcript_max_bytes: int = 50_000,
        snip_window: int = 0,
        auto_compact_at_tokens: int | None = None,
        auto_compact_summariser: Model | str | None = None,
        auto_compact_keep_recent_turns: int = 4,
        retry_policy: Any | None = None,
        auto_extract: bool | None = None,
        approval_handler: Any | None = None,
        secrets: Any | None = None,
        response_tone: str | None = None,
        effort: str | None = None,
        strict_effort: bool = False,
        # --- router-specific options ---
        fallback_route: str | None = None,
        require_confidence_above: float = 0.0,
        classifier_prompt: str | None = None,
        decider: Any | None = None,
        persistent_subagents: bool | Literal["user"] = True,
        conversation_scope: str = "per_route",
    ) -> Agent:
        """Build a router that classifies once and dispatches to
        ONE specialist :class:`Agent`. Cheaper than Supervisor for
        tasks with clear specialist boundaries (one classifier call
        + one specialist run, no synthesis pass).

        ``persistent_subagents=True`` (default) gives each route's
        specialist a stable persistent session, so successive routes
        to the same specialist in one conversation (``session_id``)
        reuse memory: route to ``billing`` once, route to ``billing``
        again, and the second call sees the first. ``"user"`` keeps
        it across all of a named user's conversations.

        ``conversation_scope`` controls whether routes share message
        history with each other:

        * ``"per_route"`` (default, back-compat) — every route runs
          under its own derived session_id
          (``{parent}__route_{name}``). Right primitive for fan-out
          routing where routes are isolated worlds (multilingual,
          security domains, A/B experiments).

        * ``"shared"`` — every route runs under the PARENT
          session_id. All turns contribute to ONE conversation
          regardless of which route handled each. Right primitive
          for chat frontends where routes are an implementation
          detail (e.g. a SIMPLE-vs-COMPLEX classifier) and the user
          expects continuity across turns. In shared mode,
          persistent-subagent session_ids are bypassed so all
          rehydration keys off the parent session.

        ``prompt_caching=`` enables provider-native caching on the
        classifier-coordinator (see :meth:`Team.supervisor` for
        accepted shapes). Specialists cache via their own ``Agent``.

        **What the classifier must answer.** The router's ``model``
        gets one call and has to reply in this format (the default
        ``classifier_prompt`` asks for it)::

            route: <route name>
            confidence: <number between 0 and 1>

        A reply that is exactly one route's name is also accepted.
        Any other reply without a ``route:`` line is not routed: the
        run goes to
        ``fallback_route`` when set, otherwise it ends with a "Could
        not route this request" output. ``confidence:`` is optional
        (a missing one counts as 0 when ``require_confidence_above``
        is set, 1 otherwise). Matching is forgiving about case,
        ``=`` for ``:``, markdown / quotes, and spaces vs ``-`` / ``_``
        in the name. So a scripted classifier in a test looks like::

            router = Team.router(
                routes=[RouterRoute(name="billing", agent=billing)],
                model=ScriptedModel([ScriptedTurn(text="route: billing")]),
            )
        """
        common = _common_kwargs(locals())
        worker_registry, role_to_worker_id = _build_registry(
            {r.name: r.agent for r in routes}, persistent_subagents
        )
        return _build_coordinator(
            architecture=Router(
                routes=routes,
                fallback_route=fallback_route,
                require_confidence_above=require_confidence_above,
                classifier_prompt=classifier_prompt,
                decider=decider,
                worker_registry=worker_registry,
                role_to_worker_id=role_to_worker_id,
                conversation_scope=conversation_scope,  # type: ignore[arg-type]
            ),
            workspace=workspace,
            worker_registry=worker_registry,
            common=common,
        )

    # -----------------------------------------------------------------
    # Debate
    # -----------------------------------------------------------------

    @staticmethod
    def debate(
        debaters: list[Agent],
        *,
        judge: Agent | None = None,
        instructions: str = "",
        model: Model | str | None = None,
        memory: Memory | None = None,
        runtime: Runtime | None = None,
        budget: Budget | None = None,
        permissions: Permissions | None = None,
        hooks: HookRegistry | None = None,
        tools: (
            list[Tool | Callable[..., object]]
            | ToolHost
            | Tool
            | Callable[..., object]
            | None
        ) = None,
        telemetry: Telemetry | None = None,
        audit_log: AuditLog | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        auto_consolidate: bool = False,
        skills: list[Any] | None = None,
        workspace: Any | str | None = None,
        living_plan: Any = None,
        run_until: str | Mapping[str, Any] | None = None,
        stop_hooks: list[Any] | None = None,
        max_stop_hook_iterations: int = 15,
        prompt_caching: bool | Mapping[str, Any] | None = None,
        tool_result_summarizer: Model | str | None = None,
        tool_result_summary_threshold: int = 500,
        persist_tool_transcripts: bool = False,
        tool_transcript_max_bytes: int = 50_000,
        snip_window: int = 0,
        auto_compact_at_tokens: int | None = None,
        auto_compact_summariser: Model | str | None = None,
        auto_compact_keep_recent_turns: int = 4,
        retry_policy: Any | None = None,
        auto_extract: bool | None = None,
        approval_handler: Any | None = None,
        secrets: Any | None = None,
        response_tone: str | None = None,
        effort: str | None = None,
        strict_effort: bool = False,
        # --- debate-specific options ---
        rounds: int = 2,
        convergence_check: bool = True,
        convergence_similarity: float = 0.85,
        debater_instructions: str | None = None,
        judge_instructions: str | None = None,
        persistent_subagents: bool | Literal["user"] = True,
    ) -> Agent:
        """Build a multi-agent debate where ``debaters`` argue for
        ``rounds`` (with optional convergence early-exit). If
        ``judge`` is provided, the judge synthesizes a final
        answer; otherwise majority vote wins.

        ``persistent_subagents=True`` (default) registers each
        ``debater_<i>`` (and ``judge`` when provided) with a stable
        session so they remember prior debates in the same
        conversation (``session_id``). ``"user"`` keeps that across
        all of a named user's conversations; ``False`` restores the
        legacy per-round stateless behaviour.

        ``prompt_caching=`` enables provider-native caching on the
        coordinator (see :meth:`Team.supervisor` for accepted shapes).
        Debaters cache via their own ``Agent`` ctor.
        """
        common = _common_kwargs(locals())
        debate_agents: dict[str, Agent] = {
            f"debater_{i}": d for i, d in enumerate(debaters)
        }
        if judge is not None:
            debate_agents["judge"] = judge
        worker_registry, role_to_worker_id = _build_registry(
            debate_agents, persistent_subagents
        )
        return _build_coordinator(
            architecture=MultiAgentDebate(
                debaters=debaters,
                judge=judge,
                rounds=rounds,
                convergence_check=convergence_check,
                convergence_similarity=convergence_similarity,
                debater_instructions=debater_instructions,
                judge_instructions=judge_instructions,
                worker_registry=worker_registry,
                role_to_worker_id=role_to_worker_id,
            ),
            workspace=workspace,
            worker_registry=worker_registry,
            common=common,
        )

    # -----------------------------------------------------------------
    # Actor-Critic
    # -----------------------------------------------------------------

    @staticmethod
    def actor_critic(
        actor: Agent,
        critic: Agent,
        *,
        instructions: str = "",
        model: Model | str | None = None,
        memory: Memory | None = None,
        runtime: Runtime | None = None,
        budget: Budget | None = None,
        permissions: Permissions | None = None,
        hooks: HookRegistry | None = None,
        tools: (
            list[Tool | Callable[..., object]]
            | ToolHost
            | Tool
            | Callable[..., object]
            | None
        ) = None,
        telemetry: Telemetry | None = None,
        audit_log: AuditLog | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        auto_consolidate: bool = False,
        skills: list[Any] | None = None,
        workspace: Any | str | None = None,
        living_plan: Any = None,
        run_until: str | Mapping[str, Any] | None = None,
        stop_hooks: list[Any] | None = None,
        max_stop_hook_iterations: int = 15,
        prompt_caching: bool | Mapping[str, Any] | None = None,
        tool_result_summarizer: Model | str | None = None,
        tool_result_summary_threshold: int = 500,
        persist_tool_transcripts: bool = False,
        tool_transcript_max_bytes: int = 50_000,
        snip_window: int = 0,
        auto_compact_at_tokens: int | None = None,
        auto_compact_summariser: Model | str | None = None,
        auto_compact_keep_recent_turns: int = 4,
        retry_policy: Any | None = None,
        auto_extract: bool | None = None,
        approval_handler: Any | None = None,
        secrets: Any | None = None,
        response_tone: str | None = None,
        effort: str | None = None,
        strict_effort: bool = False,
        # --- actor-critic-specific options ---
        max_rounds: int = 3,
        approval_threshold: float = 0.9,
        critique_template: str | None = None,
        refine_template: str | None = None,
        persistent_subagents: bool | Literal["user"] = True,
    ) -> Agent:
        """Build an actor-critic pair where the critic reviews the
        actor's output (with structured JSON scoring + rubric) and
        the actor refines below ``approval_threshold``.

        ``persistent_subagents=True`` (default) registers the
        ``actor`` and ``critic`` agents with stable sessions so
        their memory carries across rounds and across the runs of one
        conversation (``session_id``): the critic remembers what it
        already flagged; the actor remembers what it already refined.
        ``"user"`` keeps it across all of a named user's conversations.

        ``prompt_caching=`` enables provider-native caching on the
        coordinator (see :meth:`Team.supervisor` for accepted shapes).
        Actor/critic cache via their own ``Agent`` ctor.
        """
        common = _common_kwargs(locals())
        worker_registry, role_to_worker_id = _build_registry(
            {"actor": actor, "critic": critic}, persistent_subagents
        )
        return _build_coordinator(
            architecture=ActorCritic(
                actor=actor,
                critic=critic,
                max_rounds=max_rounds,
                approval_threshold=approval_threshold,
                critique_template=critique_template,
                refine_template=refine_template,
                worker_registry=worker_registry,
                role_to_worker_id=role_to_worker_id,
            ),
            workspace=workspace,
            worker_registry=worker_registry,
            common=common,
        )

    # -----------------------------------------------------------------
    # Blackboard
    # -----------------------------------------------------------------

    @staticmethod
    def blackboard(
        agents: dict[str, Agent],
        *,
        coordinator: Agent | None = None,
        decider: Agent | None = None,
        instructions: str = "",
        model: Model | str | None = None,
        memory: Memory | None = None,
        runtime: Runtime | None = None,
        budget: Budget | None = None,
        permissions: Permissions | None = None,
        hooks: HookRegistry | None = None,
        tools: (
            list[Tool | Callable[..., object]]
            | ToolHost
            | Tool
            | Callable[..., object]
            | None
        ) = None,
        telemetry: Telemetry | None = None,
        audit_log: AuditLog | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        auto_consolidate: bool = False,
        skills: list[Any] | None = None,
        workspace: Any | str | None = None,
        living_plan: Any = None,
        run_until: str | Mapping[str, Any] | None = None,
        stop_hooks: list[Any] | None = None,
        max_stop_hook_iterations: int = 15,
        prompt_caching: bool | Mapping[str, Any] | None = None,
        tool_result_summarizer: Model | str | None = None,
        tool_result_summary_threshold: int = 500,
        persist_tool_transcripts: bool = False,
        tool_transcript_max_bytes: int = 50_000,
        snip_window: int = 0,
        auto_compact_at_tokens: int | None = None,
        auto_compact_summariser: Model | str | None = None,
        auto_compact_keep_recent_turns: int = 4,
        retry_policy: Any | None = None,
        auto_extract: bool | None = None,
        approval_handler: Any | None = None,
        secrets: Any | None = None,
        response_tone: str | None = None,
        effort: str | None = None,
        strict_effort: bool = False,
        # --- blackboard-specific options ---
        max_rounds: int = 10,
        coordinator_instructions: str | None = None,
        decider_instructions: str | None = None,
        persistent_subagents: bool | Literal["user"] = True,
    ) -> Agent:
        """Build a blackboard team where ``agents`` collaborate via
        a shared workspace; an optional ``coordinator`` selects who
        acts each round and when to stop, and an optional
        ``decider`` writes the final answer from the board.

        ``workspace`` adds a persistent shared notebook on top of
        the in-memory blackboard contributions, so notes survive
        across runs and humans can inspect them via the filesystem.
        Each agent's dict key becomes its author identity in the
        notebook.

        ``persistent_subagents=True`` (default) registers each
        contributing agent (plus the coordinator + decider, when
        provided) with stable sessions so each agent's conversation
        memory carries across rounds and across the runs of one
        conversation (``session_id``). ``"user"`` keeps it across all
        of a named user's conversations.

        ``prompt_caching=`` enables provider-native caching on the
        outer Agent that wraps the blackboard architecture (see
        :meth:`Team.supervisor` for accepted shapes). Contributing
        agents cache via their own ``Agent`` ctor.
        """
        common = _common_kwargs(locals())
        coord_ws = _member_workspace(workspace, "coordinator", agents)
        bb_workers: dict[str, Agent] = dict(agents)
        if coordinator is not None:
            bb_workers["__coordinator"] = coordinator
        if decider is not None:
            bb_workers["__decider"] = decider
        worker_registry, role_to_worker_id = _build_registry(
            bb_workers, persistent_subagents
        )
        return _build_coordinator(
            architecture=BlackboardArchitecture(
                agents=agents,
                coordinator=coordinator,
                decider=decider,
                max_rounds=max_rounds,
                coordinator_instructions=coordinator_instructions,
                decider_instructions=decider_instructions,
                worker_registry=worker_registry,
                role_to_worker_id=role_to_worker_id,
            ),
            workspace=coord_ws,
            worker_registry=worker_registry,
            common=common,
        )


# ---------------------------------------------------------------------------
# Standalone-run helper
# ---------------------------------------------------------------------------


async def run_architecture(
    architecture: Architecture,
    prompt: str,
    *,
    instructions: str = "",
    model: Model | str | None = None,
    memory: Memory | None = None,
    runtime: Runtime | None = None,
    budget: Budget | None = None,
    permissions: Permissions | None = None,
    hooks: HookRegistry | None = None,
    tools: (
        list[Tool | Callable[..., object]]
        | ToolHost
        | Tool
        | Callable[..., object]
        | None
    ) = None,
    telemetry: Telemetry | None = None,
    audit_log: AuditLog | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
    auto_consolidate: bool = False,
) -> RunResult:
    """Run an :class:`Architecture` once with a minimal Agent shell.

    Useful for testing orchestrators in isolation or for one-shot
    scripts where you don't want to construct an Agent yourself.

    The default ``model`` is the framework's resolver default (set
    via ``model=`` or env / config); pass an explicit model or
    string id to override.

    Example::

        sup = Supervisor(workers={"a": agent_a})
        result = await run_architecture(
            sup, "do the thing", model="gpt-4.1-mini"
        )
    """
    agent = Agent(
        instructions=instructions,
        model=model,
        memory=memory,
        runtime=runtime,
        budget=budget,
        permissions=permissions,
        hooks=hooks,
        tools=tools,
        telemetry=telemetry,
        audit_log=audit_log,
        max_turns=max_turns,
        tuning=Tuning(auto_consolidate=auto_consolidate),
        architecture=architecture,
    )
    return await agent.run(prompt)


# Silence unused-import lints — these names appear only in type
# hints behind ``TYPE_CHECKING`` but the runtime alias above
# (``_ToolsArg``) keeps the imports honest at static-analysis time.
_ = (Any, _ToolsArg)
