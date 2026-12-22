"""ReWOO: Reasoning WithOut Observation — plan-then-tool-execute.

Xu et al. 2023 — `ReWOO: Decoupling Reasoning from Observations
for Efficient Augmented Language Models
<https://arxiv.org/abs/2305.18323>`_. The cost-saving sibling of
:class:`~loomflow.architecture.PlanAndExecute`: each step in the
plan is a real **tool call**, with ``{{En}}`` placeholder
substitution to reference prior step outputs. Independent steps
(no dependency on each other) run in **parallel**.

Total cost: **2 LLM calls + N tool calls**. ReAct on the same task
needs roughly N+1 LLM calls (one per turn). For tool-heavy workloads
where the planner can predict the call sequence upfront, ReWOO is
30-50% cheaper.

Pattern
-------

1. **Planner.** ONE LLM call. Output is a JSON list of steps. Each
   step has shape::

       {"id": "E1", "tool": "<tool_name>", "args": {...}}

   Args may reference prior steps via ``{{En}}`` placeholders (or
   the paper's ``#En``) — ``{"args": {"url": "{{E1}}"}}`` will use
   E1's output as the ``url`` arg when E2 runs.

2. **Worker.** Compute topological levels from the plan's
   placeholder dependencies. For each level, dispatch all steps
   in parallel via ``deps.tools.call(...)``. Substitute
   ``{{En}}`` placeholders in args from prior step outputs first.

3. **Solver.** ONE LLM call. Given the original task and each
   step's tool, inputs and output (capped at
   ``tool_result_max_chars``), produce the final answer.

A step whose input step failed, or that references a step the plan
doesn't have, is skipped (its error names why) rather than run on
an error message or a literal placeholder. Repeated step ids get
fresh ones. Each executed step emits ``tool_call`` / ``tool_result``
events like a ReAct turn, and the planner and solver calls are
budget-gated.

Strengths
---------
* **Cheaper than ReAct on tool-heavy multi-step tasks.** Two LLM
  calls cap the LLM cost regardless of plan length.
* **Parallelism for free.** Independent steps run concurrently via
  ``anyio.create_task_group`` (same primitive Supervisor + ReAct
  use for parallel tool dispatch).
* **Observable plan.** The plan is a structured Pydantic object —
  log it, audit it, override it before execution.

Weaknesses
---------
* **Planner must predict accurately upfront.** No replanning on
  failure in v1. If a step fails, the worker logs the error, skips
  the steps that need its output, and the solver sees the errors.
* **Limited to known tool names.** A planner that hallucinates a
  tool name produces a step that errors at dispatch time.
* **Placeholder substitution is string-typed.** Tool outputs get
  stringified. For structured-output tools, the planner has to
  treat outputs as opaque text.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

import anyio
from pydantic import BaseModel, Field, PrivateAttr

from ..core.types import Event, Message, ToolCall, ToolDef, ToolResult
from .base import AgentSession, Dependencies
from .helpers import (
    budget_gate,
    build_task_context,
    consume_usage,
    fill_template,
    parse_fenced_json,
    raise_from_task_group,
    render_tool_output,
    resolve_role_model,
    run_gated_tool,
    stamp_destructive,
    text_only_model_call,
    with_role_prompt,
)
from .react import _dispatch_batches

if TYPE_CHECKING:
    from ..agent.api import Agent
    from ..core.protocols import Model


DEFAULT_PLANNER_PROMPT = """\
You produce a step-by-step plan to solve the user's task using the
available tools. Each step is a tool call.

Output ONLY a JSON array of step objects. Each step has:
- "id": a short identifier like "E1", "E2", ... unique within the plan
- "tool": the name of one of the available tools
- "args": a dict of arguments to pass to the tool

You may reference a prior step's output in args using `{{{{En}}}}`. The
worker will substitute `{{{{En}}}}` with the actual output of step En
before invoking the tool.

Available tools:
{tool_descriptions}

Output format example:
[
  {{"id": "E1", "tool": "web_search", "args": {{"query": "Tokyo weather"}}}},
  {{"id": "E2", "tool": "summarize", "args": {{"text": "{{{{E1}}}}"}}}}
]

Output ONLY the JSON array. No prose, no markdown fences.
"""


DEFAULT_SOLVER_PROMPT = """\
You synthesize the final answer from a sequence of tool-call
results. Use the original task and the step outputs to produce the
final answer. Be concise."""


class ReWOOStep(BaseModel):
    """One step of a ReWOO plan: id + tool + args."""

    id: str
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    # Every id in the plan: planners don't always number steps ``En``,
    # and ``{{fetch}}`` is a reference only if a step has that id.
    _plan_ids: frozenset[str] = PrivateAttr(default=frozenset())

    @property
    def depends_on(self) -> list[str]:
        """Extract the step ids referenced in args."""
        return _extract_placeholders(self.args, self._plan_ids)


class ReWOOPlan(BaseModel):
    """A list of ReWOO steps (no required ordering — dependencies
    are inferred from ``{{En}}`` placeholders)."""

    steps: list[ReWOOStep] = Field(default_factory=list)


class ReWOOStepResult(BaseModel):
    step_id: str
    tool: str
    output: str
    error: str | None = None


class ReWOO:
    """Plan-then-tool-execute with placeholder substitution."""

    name = "rewoo"

    def __init__(
        self,
        *,
        max_steps: int = 8,
        planner_prompt: str | None = None,
        solver_prompt: str | None = None,
        parallel_levels: bool = True,
        planner_model: str | Model | None = None,
        solver_model: str | Model | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self._max_steps = max_steps
        self._planner_prompt = (
            planner_prompt or DEFAULT_PLANNER_PROMPT
        )
        self._solver_prompt = (
            solver_prompt or DEFAULT_SOLVER_PROMPT
        )
        self._parallel_levels = parallel_levels
        # Per-role model routing — plan with one model, solve with
        # another; tool steps run through the tool host (no model).
        # ``None`` = the agent's main model (``deps.model``).
        self._planner_model = resolve_role_model(planner_model)
        self._solver_model = resolve_role_model(solver_model)

    def declared_workers(self) -> dict[str, Agent]:
        return {}

    async def run(
        self,
        session: AgentSession,
        deps: Dependencies,
        prompt: str,
    ) -> AsyncIterator[Event]:
        # === 1. Planner ===
        blocked, gate_events = await budget_gate(deps, session)
        for gate_event in gate_events:
            yield gate_event
        if blocked:
            return
        yield Event.architecture_event(
            session.id, "rewoo.planner_started"
        )
        # Fetch tool defs ONCE — used for both the planner's tool
        # descriptions and the per-step destructive-flag stamping
        # (no extra list_tools round-trip per executed step).
        tool_defs = await deps.tools.list_tools()
        destructive_map = {d.name: d.destructive for d in tool_defs}
        # The agent's instructions, memory and conversation: the planner
        # and the solver get them ahead of their role prompts.
        context = await build_task_context(deps, session, prompt)
        plan = await self._make_plan(deps, session, context, tool_defs)
        if len(plan.steps) > self._max_steps:
            plan = ReWOOPlan(steps=plan.steps[: self._max_steps])
        yield Event.architecture_event(
            session.id,
            "rewoo.plan_created",
            num_steps=len(plan.steps),
            steps=[
                {"id": s.id, "tool": s.tool, "depends_on": s.depends_on}
                for s in plan.steps
            ],
        )

        if not plan.steps:
            session.output = (
                "Planner produced no steps; cannot execute."
            )
            session.interrupted = True
            session.interruption_reason = "empty_plan"
            yield Event.architecture_event(
                session.id, "rewoo.empty_plan"
            )
            return

        # === 2. Topological worker ===
        levels = _topological_levels(plan.steps)
        if levels is None:
            # Cycle detected — planner-side bug.
            session.output = (
                "Planner produced a plan with cyclic dependencies; "
                "cannot execute."
            )
            session.interrupted = True
            session.interruption_reason = "cyclic_plan"
            yield Event.architecture_event(
                session.id, "rewoo.cyclic_plan"
            )
            return

        results: dict[str, ReWOOStepResult] = {}
        for level_index, level in enumerate(levels):
            blocked, gate_events = await budget_gate(deps, session)
            for gate_event in gate_events:
                yield gate_event
            if blocked:
                return

            yield Event.architecture_event(
                session.id,
                "rewoo.level_started",
                level=level_index,
                step_ids=[s.id for s in level],
            )

            executed: dict[str, tuple[ToolCall, ToolResult]] = {}
            level_results = await _execute_level(
                deps,
                session,
                level,
                results,
                self._parallel_levels,
                destructive_map,
                executed,
                {s.id for s in plan.steps},
                {d.name: d for d in tool_defs},
            )
            results.update(level_results)
            for step in level:
                if step.id in executed:
                    call, tool_result = executed[step.id]
                    yield Event.tool_call(session.id, call)
                    yield Event.tool_result(session.id, tool_result)
            for step_id, sr in level_results.items():
                yield Event.architecture_event(
                    session.id,
                    "rewoo.step_completed",
                    step_id=step_id,
                    tool=sr.tool,
                    error=sr.error,
                    output=sr.output[:300],
                )

        # === 3. Solver ===
        blocked, gate_events = await budget_gate(deps, session)
        for gate_event in gate_events:
            yield gate_event
        if blocked:
            return
        yield Event.architecture_event(
            session.id, "rewoo.solver_started"
        )
        final = await self._solve(
            deps, session, prompt, plan, results, context
        )
        session.output = final
        session.metadata["rewoo_plan"] = plan.model_dump()
        session.metadata["rewoo_results"] = {
            sid: r.model_dump() for sid, r in results.items()
        }
        yield Event.architecture_event(
            session.id,
            "rewoo.completed",
            num_steps=len(plan.steps),
            final=final[:300],
        )

    # ---- helpers -----------------------------------------------------

    async def _make_plan(
        self,
        deps: Dependencies,
        session: AgentSession,
        context: list[Message],
        tool_defs: list[ToolDef],
    ) -> ReWOOPlan:
        tool_descriptions = (
            "\n".join(
                f"  - {t.name}: {t.description}{_describe_args(t)}"
                for t in tool_defs
            )
            or "  (no tools registered)"
        )
        planner_text = fill_template(
            self._planner_prompt, tool_descriptions=tool_descriptions
        )
        msgs = with_role_prompt(context, planner_text)
        text, usage = await text_only_model_call(
            deps, "rewoo_planner", msgs, model=self._planner_model
        )
        await consume_usage(deps, session, usage)
        return _parse_rewoo_plan(text)

    async def _solve(
        self,
        deps: Dependencies,
        session: AgentSession,
        prompt: str,
        plan: ReWOOPlan,
        results: dict[str, ReWOOStepResult],
        context: list[Message],
    ) -> str:
        max_chars = deps.tool_result_max_chars

        def _evidence(step: ReWOOStep) -> str:
            result = results[step.id]
            if result.error:
                body = f"ERROR: {result.error}"
            else:
                body = result.output
                if len(body) > max_chars:
                    body = body[:max_chars] + f"\n…[truncated {len(body) - max_chars} chars]"
            return f"Step {step.id}: {step.tool}({json.dumps(step.args, default=str)})\n{body}"

        results_text = "\n\n".join(
            _evidence(step) for step in plan.steps if step.id in results
        )
        user_content = (
            f"Original task:\n{prompt}\n\n"
            f"Step outputs:\n{results_text}\n\n"
            f"Produce the final answer."
        )
        msgs = with_role_prompt(
            context, self._solver_prompt, user_content, final=True
        )
        # The solver produces the run's final answer — forward the
        # caller's output_schema so native structured-output
        # adapters can constrain it.
        text, usage = await text_only_model_call(
            deps,
            "rewoo_solver",
            msgs,
            model=self._solver_model,
            output_schema=deps.output_schema,
        )
        await consume_usage(deps, session, usage)
        return text.strip()


# ---------------------------------------------------------------------------
# Placeholder + topological helpers
# ---------------------------------------------------------------------------


def _describe_args(tool: ToolDef) -> str:
    """The tool's parameters for the planner: it writes the arguments
    of every call without ever being offered the tool itself."""
    schema = tool.input_schema or {}
    if not schema.get("properties"):
        return ""
    return "\n    args schema: " + json.dumps(schema, ensure_ascii=False, default=str)


# ``{{E1}}`` (our planner format), ``{E1}`` (what ``{{E1}}`` in a
# custom prompt becomes once ``str.format`` has filled it) or ``#E1``
# (the paper's). Any name matches; :func:`_extract_placeholders` keeps
# the ones that are step ids.
_PLACEHOLDER_RE = re.compile(
    r"\{\{\s*([^{}]+?)\s*\}\}"
    r"|(?<!\{)\{([A-Za-z_][\w-]*)\}(?!\})"
    r"|(?<![\w#])#([A-Za-z_]\w*)\b"
)
_STEP_ID_RE = re.compile(r"E\d+")


def _placeholder_id(match: re.Match[str]) -> str:
    return match.group(1) or match.group(2) or match.group(3)


def _extract_placeholders(
    value: Any, known: frozenset[str] = frozenset()
) -> list[str]:
    """Recursively walk ``value`` (a dict / list / str) and collect
    every placeholder id: ``{{En}}``, and any other name that is in
    ``known`` (the plan's step ids). Used to compute step dependencies
    from ``ReWOOStep.args``."""
    found: set[str] = set()

    def _walk(v: Any) -> None:
        if isinstance(v, str):
            for m in _PLACEHOLDER_RE.finditer(v):
                sid = _placeholder_id(m)
                if sid in known or _STEP_ID_RE.fullmatch(sid):
                    found.add(sid)
        elif isinstance(v, dict):
            for sub in v.values():
                _walk(sub)
        elif isinstance(v, list):
            for sub in v:
                _walk(sub)

    _walk(value)
    return sorted(found)


def _substitute_placeholders(
    value: Any, results: dict[str, ReWOOStepResult]
) -> Any:
    """Recursively replace ``{{En}}`` in ``value`` with the
    corresponding step's output text. Strings get substring
    substitution; non-string types are returned unchanged."""
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            sid = _placeholder_id(match)
            if sid in results:
                return results[sid].output
            return match.group(0)  # leave unresolved as-is

        return _PLACEHOLDER_RE.sub(_replace, value)
    if isinstance(value, dict):
        return {
            k: _substitute_placeholders(v, results)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [
            _substitute_placeholders(v, results) for v in value
        ]
    return value


def _topological_levels(
    steps: list[ReWOOStep],
) -> list[list[ReWOOStep]] | None:
    """Group steps by topological level — steps in level N depend
    only on steps in levels 0..N-1.

    Returns ``None`` if the dependency graph has a cycle (planner
    bug). Steps that reference unknown ids are treated as having
    no dependency on those — they run as soon as their KNOWN
    dependencies are satisfied (the substitution leaves the
    placeholder literal in place at execution time).
    """
    by_id = {s.id: s for s in steps}
    remaining = {s.id for s in steps}
    levels: list[list[ReWOOStep]] = []
    placed: set[str] = set()

    while remaining:
        # Steps whose deps are all placed already (or unknown ids)
        # qualify for this level.
        # In plan order: destructive steps run in the order planned.
        current_level = [
            step
            for sid, step in by_id.items()
            if sid in remaining
            and all(
                dep in placed or dep not in by_id
                for dep in step.depends_on
            )
        ]
        if not current_level:
            # Nothing made progress → cycle.
            return None
        levels.append(current_level)
        for s in current_level:
            placed.add(s.id)
            remaining.discard(s.id)

    return levels


async def _execute_level(
    deps: Dependencies,
    session: AgentSession,
    level: list[ReWOOStep],
    prior_results: dict[str, ReWOOStepResult],
    parallel: bool,
    destructive_map: dict[str, bool] | None = None,
    executed: dict[str, tuple[ToolCall, ToolResult]] | None = None,
    plan_ids: set[str] | None = None,
    tool_defs: dict[str, ToolDef] | None = None,
) -> dict[str, ReWOOStepResult]:
    """Run every step in ``level`` and return the new step results
    keyed by step id. The tool call and result of each step that ran
    land in ``executed``.

    Steps run concurrently under the same rules as a ReAct turn's tool
    calls: a destructive tool always runs alone, in plan order, and
    ``parallel_tool_calls=False`` (or ``parallel=False``) runs
    everything one by one."""
    new_results: dict[str, ReWOOStepResult] = {}
    executed = executed if executed is not None else {}
    known = plan_ids if plan_ids is not None else set(prior_results) | {s.id for s in level}

    async def _run(slot: int) -> None:
        await _run_one_step(
            deps,
            session,
            level[slot],
            prior_results,
            new_results,
            slot,
            destructive_map,
            executed,
            known,
            tool_defs,
        )

    if parallel:
        batches = _dispatch_batches(
            deps,
            [ToolCall(id=s.id, tool=s.tool) for s in level],
            destructive_map or {},
        )
    else:
        batches = [[slot] for slot in range(len(level))]
    for batch in batches:
        if len(batch) == 1:
            await _run(batch[0])
            continue
        try:
            async with anyio.create_task_group() as tg:
                for slot in batch:
                    tg.start_soon(_run, slot)
        except BaseExceptionGroup as group:
            # As in ReAct: a failed dispatch is raised as itself.
            raise_from_task_group(group)
    # In plan order, not completion order.
    return {s.id: new_results[s.id] for s in level if s.id in new_results}


async def _run_one_step(
    deps: Dependencies,
    session: AgentSession,
    step: ReWOOStep,
    prior_results: dict[str, ReWOOStepResult],
    out_results: dict[str, ReWOOStepResult],
    slot: int = 0,
    destructive_map: dict[str, bool] | None = None,
    executed: dict[str, tuple[ToolCall, ToolResult]] | None = None,
    plan_ids: set[str] | None = None,
    tool_defs: dict[str, ToolDef] | None = None,
) -> None:
    """Resolve placeholders, dispatch the tool call through the
    SHARED gated executor (hooks → permissions → approval handler →
    audit log → timeout-bounded, journaled tool host call — the
    exact same path ReAct uses), capture output or error into
    ``out_results[step.id]``.

    Routing through :func:`run_gated_tool` is load-bearing: a
    destructive tool in a ReWOO plan must hit the same permission /
    approval gates and leave the same audit trail as it would in a
    ReAct turn. Pre-fix, ReWOO called ``deps.tools.call`` directly
    and bypassed all of it.
    """
    unknown = [d for d in step.depends_on if plan_ids is not None and d not in plan_ids]
    failed = [d for d in step.depends_on if d in prior_results and prior_results[d].error]
    if unknown or failed:
        reason = (
            f"skipped: references unknown step(s) {', '.join(unknown)}"
            if unknown
            else f"skipped: input step(s) {', '.join(failed)} failed"
        )
        out_results[step.id] = ReWOOStepResult(
            step_id=step.id, tool=step.tool, output="", error=reason
        )
        return
    resolved_args = _substitute_placeholders(
        step.args, prior_results
    )
    call = stamp_destructive(
        ToolCall(
            id=f"rewoo_{step.id}",
            tool=step.tool,
            args=resolved_args if isinstance(resolved_args, dict) else {},
        ),
        destructive_map,
    )
    tool_result: ToolResult = await run_gated_tool(
        deps,
        session,
        call,
        slot=slot,
        step_name=f"rewoo_step_{step.id}",
        destructive_map=destructive_map,
        tool_defs=tool_defs,
    )

    # Record this tool call for plan_write's strong-mode
    # verification (no-op when living_plan isn't enabled).
    # Recording happens for both ok + error paths so the model
    # can't claim a step DONE on a tool call that actually
    # failed — failed call_ids ARE in the observed set, but
    # the model needs to also pass them inspection (the
    # ToolResult.error in the prior turn message will steer it).
    from ..tools.plan import record_tool_call
    record_tool_call(str(tool_result.call_id))
    if executed is not None:
        executed[step.id] = (call, tool_result)

    if tool_result.ok:
        out_results[step.id] = ReWOOStepResult(
            step_id=step.id,
            tool=step.tool,
            output=render_tool_output(tool_result.output),
        )
    else:
        out_results[step.id] = ReWOOStepResult(
            step_id=step.id,
            tool=step.tool,
            output="",
            error=tool_result.error
            or tool_result.reason
            or "tool failed",
        )


# ---------------------------------------------------------------------------
# Plan parsing
# ---------------------------------------------------------------------------


def _parse_rewoo_plan(text: str) -> ReWOOPlan:
    """Parse a ReWOO plan from JSON. Tolerant of markdown code
    fences. Returns an empty plan on parse failure (caller's
    ``empty_plan`` branch handles termination)."""
    parsed = parse_fenced_json(text)
    if isinstance(parsed, dict):
        # {"steps": [...]} / {"plan": [...]}
        parsed = next(
            (v for k in ("steps", "plan") if isinstance(v := parsed.get(k), list)),
            None,
        )
    if not isinstance(parsed, list):
        return ReWOOPlan(steps=[])

    steps: list[ReWOOStep] = []
    used: set[str] = set()
    for i, item in enumerate(parsed):
        if not isinstance(item, dict):
            continue
        sid = str(item.get("id") or f"E{i + 1}").lstrip("#")
        if sid in used:
            # A repeated id: references keep meaning the first one.
            n = len(parsed) + 1
            while f"E{n}" in used:
                n += 1
            sid = f"E{n}"
        tool = item.get("tool")
        if not isinstance(tool, str) or not tool:
            continue
        args = item.get("args", {})
        if not isinstance(args, dict):
            args = {}
        used.add(sid)
        steps.append(ReWOOStep(id=sid, tool=tool, args=args))

    ids = frozenset(used)
    for step in steps:
        step._plan_ids = ids
    return ReWOOPlan(steps=steps)
