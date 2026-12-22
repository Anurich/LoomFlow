"""Blackboard: shared state board with a coordinator picking the
next contributor each round.

Classical AI: Erman et al. 1980 (Hearsay-II). Han & Zhang 2025
revived for LLM agents (arXiv:2507.01701). Salemi et al. 2026
(arXiv:2510.01285) reports +13-57% relative improvement on
data-discovery tasks, but for a different design: there agents read
the board and volunteer, with no coordinator picking who goes next.

Pattern
-------

1. Initialize the blackboard with the user's problem statement.
2. Each round, the **coordinator** reads the blackboard and picks
   one agent to contribute next (or terminates).
3. The chosen agent runs with the blackboard view in its prompt and
   produces a contribution.
4. The contribution is appended to the blackboard.
5. Loop until the coordinator terminates or ``max_rounds`` is hit.
6. The **decider** synthesizes the final answer from the
   blackboard. ``decider=None`` falls back to the last
   ``answer``-kind contribution, or the most recent contribution
   if no answer-kind exists.

Coordinator API
---------------

The coordinator is a :class:`Agent` that produces JSON in this shape::

    {"terminate": bool, "next_agent": str|null, "instruction": str|null}

If ``terminate`` is true, the loop ends. Otherwise ``next_agent``
must name one of the configured agents. If the coordinator emits an
unknown name or malformed JSON, the round is skipped and a warning
event fires (Blackboard does not crash on coordinator misbehavior).

Set ``coordinator=None`` to fall back to round-robin selection —
useful for testing / prototyping but defeats the "contribute when
relevant" feature of the architecture.

Strengths
---------
* Decentralized contribution; agents react to current state rather
  than being forced into a fixed delegation graph.
* Transparent state — the blackboard is the audit log.

Weaknesses
----------
* Coordinator quality is critical. A bad coordinator picks wrong
  agents and the system stalls.
* Blackboard state grows monotonically; long sessions can blow up
  the LLM context.
* "Theoretically interesting but rarely outperforms hierarchical or
  graph in production" (2026 taxonomy guide). Reserve for
  exploratory research / data-discovery problems.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from ..core.context import inherit_ambient_memory
from ..core.types import Event
from .base import AgentSession, Dependencies
from .helpers import (
    SubagentInvocation,
    budget_gate,
    consume_worker_usage,
    fill_template,
    parse_fenced_json,
    usage_from_result_dict,
)

if TYPE_CHECKING:
    from ..agent.api import Agent


_BBRegistryT = dict[str, Any]  # worker handle registry
_BBRoleMapT = dict[str, str]   # role → worker_id (incl. __coordinator/__decider)


DEFAULT_COORDINATOR_INSTRUCTIONS = """\
You coordinate a team of specialist agents on a shared problem.

Read the blackboard state below and decide:
- Should we terminate now? (Has a satisfactory answer been written?)
- If continuing, which agent should contribute next?
- What specific instruction should that agent receive?

Available agents:
{agents}

Output JSON exactly:
{{"terminate": <bool>, "next_agent": <str|null>, "instruction": <str|null>}}

If terminating, set next_agent and instruction to null.
"""


DEFAULT_DECIDER_INSTRUCTIONS = """\
You synthesize the final answer from a multi-agent blackboard
discussion. Read the blackboard state below and produce the best
answer you can. Cite specific contributions when useful;
acknowledge dissent if it matters.
"""


@dataclass
class BlackboardEntry:
    """One contribution on the blackboard."""

    timestamp: datetime
    author: str
    content: str
    kind: str = "contribution"


@dataclass
class Blackboard:
    """Public + per-agent private state for the architecture."""

    public: list[BlackboardEntry] = field(default_factory=list)
    private: dict[str, list[BlackboardEntry]] = field(
        default_factory=dict
    )

    def post(
        self,
        author: str,
        content: str,
        *,
        kind: str = "contribution",
        private_to: str | None = None,
    ) -> BlackboardEntry:
        entry = BlackboardEntry(
            timestamp=datetime.now(UTC),
            author=author,
            content=content,
            kind=kind,
        )
        if private_to:
            self.private.setdefault(private_to, []).append(entry)
        else:
            self.public.append(entry)
        return entry

    def render_for(self, agent_name: str) -> str:
        """Format the blackboard state as a string for ``agent_name``.

        Includes every public entry and the agent's own private
        scratchpad if any.
        """
        public_lines = [
            f"[{e.kind}] {e.author}: {e.content}"
            for e in self.public
        ]
        private_lines = [
            f"[private:{e.kind}] {e.content}"
            for e in self.private.get(agent_name, [])
        ]
        parts = []
        if public_lines:
            parts.append(
                "=== Public board ===\n" + "\n".join(public_lines)
            )
        if private_lines:
            parts.append(
                "=== Your private notes ===\n"
                + "\n".join(private_lines)
            )
        return "\n\n".join(parts) if parts else "(empty)"


@dataclass
class _CoordinatorDecision:
    terminate: bool
    next_agent: str | None
    instruction: str | None
    raw: str


class BlackboardArchitecture:
    """Coordinator + agents + decider, mediated by a shared
    blackboard."""

    name = "blackboard"

    def __init__(
        self,
        *,
        agents: dict[str, Agent],
        coordinator: Agent | None = None,
        decider: Agent | None = None,
        max_rounds: int = 10,
        coordinator_instructions: str | None = None,
        decider_instructions: str | None = None,
        worker_registry: _BBRegistryT | None = None,
        role_to_worker_id: _BBRoleMapT | None = None,
    ) -> None:
        if not agents:
            raise ValueError(
                "Blackboard requires at least one agent"
            )
        if max_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        self._agents = dict(agents)
        self._coordinator = coordinator
        self._decider = decider
        self._max_rounds = max_rounds
        self._coordinator_instructions = (
            coordinator_instructions
            or DEFAULT_COORDINATOR_INSTRUCTIONS
        )
        self._decider_instructions = (
            decider_instructions or DEFAULT_DECIDER_INSTRUCTIONS
        )
        # Persistent-subagent wiring — when Team.blackboard built us
        # with ``persistent_subagents=True``, every contributing agent
        # (plus the coordinator + decider, which are also registered)
        # runs under its handle's stable session_id. Long-running
        # blackboard sessions then accumulate per-agent memory across
        # rounds + runs instead of restarting each round.
        self._worker_registry = worker_registry
        self._role_to_worker_id = role_to_worker_id

    def declared_workers(self) -> dict[str, Agent]:
        workers = dict(self._agents)
        if self._coordinator is not None:
            workers["__coordinator"] = self._coordinator
        if self._decider is not None:
            workers["__decider"] = self._decider
        return workers

    async def run(
        self,
        session: AgentSession,
        deps: Dependencies,
        prompt: str,
    ) -> AsyncIterator[Event]:
        # Memory propagation — all spawn sites (coordinator,
        # contributors, decider) inherit the coordinator's memory.
        # See base helper docstring.
        with inherit_ambient_memory(deps.memory):
            async for ev in self._run_inner(session, deps, prompt):
                yield ev

    async def _run_inner(
        self,
        session: AgentSession,
        deps: Dependencies,
        prompt: str,
    ) -> AsyncIterator[Event]:
        bb = Blackboard()
        bb.post("user", prompt, kind="problem")

        yield Event.architecture_event(
            session.id,
            "blackboard.started",
            agents=list(self._agents),
            has_coordinator=self._coordinator is not None,
            has_decider=self._decider is not None,
        )

        contributed = False
        last_failure: Exception | None = None
        for round_num in range(1, self._max_rounds + 1):
            # Shared budget gate — restores the ``status.warn``
            # branch this copy had silently dropped, and forwards
            # user_id like every other architecture.
            blocked, gate_events = await budget_gate(deps, session)
            for gate_event in gate_events:
                yield gate_event
            if blocked:
                # Keep what the board has so far rather than ''.
                session.output = _fallback_final(bb)
                return

            # Coordinator: stream its events through, capture decision.
            decision_holder: list[_CoordinatorDecision] = []
            async for ev in self._coordinate_streaming(
                session, deps, bb, round_num, decision_holder
            ):
                yield ev
            decision = decision_holder[0]
            yield Event.architecture_event(
                session.id,
                "blackboard.coordinator_decided",
                round=round_num,
                terminate=decision.terminate,
                next_agent=decision.next_agent,
                raw=decision.raw[:300],
            )

            if decision.terminate:
                break

            if decision.next_agent is None:
                yield Event.architecture_event(
                    session.id,
                    "blackboard.no_contributor",
                    round=round_num,
                )
                continue

            if decision.next_agent not in self._agents:
                bb.post(
                    "system",
                    f"Coordinator picked unknown agent "
                    f"{decision.next_agent!r}; skipping.",
                    kind="error",
                )
                yield Event.architecture_event(
                    session.id,
                    "blackboard.unknown_agent",
                    round=round_num,
                    agent_name=decision.next_agent,
                )
                continue

            picked = self._agents[decision.next_agent]
            view = bb.render_for(decision.next_agent)
            instruction = (
                decision.instruction
                or f"Contribute to the blackboard as {decision.next_agent}."
            )
            agent_prompt = (
                f"You are {decision.next_agent}.\n\n"
                f"Blackboard state:\n{view}\n\n"
                f"Coordinator instruction: {instruction}\n\n"
                f"Produce ONE contribution in plain text. Be "
                f"specific; cite prior contributions when useful."
            )
            yield Event.architecture_event(
                session.id,
                "blackboard.invoking",
                round=round_num,
                agent=decision.next_agent,
            )
            from ..agent.worker_registry import (
                CrossUserWorkerError,
                acquire_worker_session,
                resolve_persistent_session,
            )
            sub_session_id, handle = resolve_persistent_session(
                decision.next_agent,
                fallback=(
                    f"{session.id}__bb_{decision.next_agent}"
                    f"_round_{round_num}"
                ),
                registry=self._worker_registry,
                role_to_id=self._role_to_worker_id,
            )
            invocation = SubagentInvocation(
                picked,
                agent_prompt,
                session_id=sub_session_id,
                rollup_into=session,
            )
            failure: Exception | None = None
            if handle is not None:
                # Cross-user check + lock + touch, held for the
                # contribution so concurrent invocations of the
                # same persistent worker serialise.
                try:
                    async with acquire_worker_session(
                        handle, deps.context.user_id
                    ):
                        async for ev in invocation.events():
                            yield ev
                except CrossUserWorkerError as exc:
                    bb.post(
                        "system",
                        f"Contributor {decision.next_agent!r} "
                        f"rejected: {exc}",
                        kind="error",
                    )
                    yield Event.architecture_event(
                        session.id,
                        "blackboard.cross_user_rejected",
                        round=round_num,
                        agent=decision.next_agent,
                        error=str(exc),
                    )
                    continue
                except Exception as exc:  # noqa: BLE001 — see below
                    failure = exc
            else:
                try:
                    async for ev in invocation.events():
                        yield ev
                except Exception as exc:  # noqa: BLE001 — see below
                    failure = exc
            if failure is not None:
                # One contributor's failure isn't the board's: post it,
                # so the coordinator can pick someone else.
                await consume_worker_usage(deps, picked, invocation.usage)
                error = f"{type(failure).__name__}: {failure}"
                bb.post(
                    "system",
                    f"Contributor {decision.next_agent!r} failed: {error}",
                    kind="error",
                )
                yield Event.architecture_event(
                    session.id,
                    "blackboard.contributor_failed",
                    round=round_num,
                    agent=decision.next_agent,
                    error=error,
                )
                last_failure = failure
                continue
            picked_result = invocation.result
            session.turns += int(picked_result.get("turns", 0) or 0)
            # Charge the contributor's spend against the parent
            # budget (cumulative_usage was already rolled up by
            # ``rollup_into=session``).
            await consume_worker_usage(
                deps, picked, usage_from_result_dict(picked_result)
            )
            output = str(picked_result.get("output", ""))
            if picked_result.get("interrupted"):
                # Cut short: the board must not read as if it finished.
                reason = picked_result.get("interruption_reason") or "unknown"
                output = f"[interrupted: {reason}]\n{output}"
            contributed = True
            bb.post(
                decision.next_agent,
                output,
                kind="contribution",
            )
            yield Event.architecture_event(
                session.id,
                "blackboard.contribution",
                round=round_num,
                agent=decision.next_agent,
                content=output[:300],
            )

        if last_failure is not None and not contributed:
            # Nobody contributed anything: a real error, not an answer.
            raise last_failure

        # === Synthesize ===
        final_holder: list[str] = []
        async for ev in self._decide_final_streaming(
            session, deps, bb, final_holder
        ):
            yield ev
        final = final_holder[0]
        session.output = final
        yield Event.architecture_event(
            session.id,
            "blackboard.completed",
            final=final[:300],
            board_size=len(bb.public),
        )

    # ---- helpers -----------------------------------------------------

    async def _coordinate_streaming(
        self,
        session: AgentSession,
        deps: Dependencies,
        bb: Blackboard,
        round_num: int,
        decision_holder: list[_CoordinatorDecision],
    ) -> AsyncIterator[Event]:
        """Run the coordinator (LLM Agent or round-robin fallback)
        and stream its events; write the decision into
        ``decision_holder[0]``."""
        if self._coordinator is None:
            # Round-robin fallback — no LLM call, no events.
            names = list(self._agents)
            picked = names[(round_num - 1) % len(names)]
            decision_holder.append(
                _CoordinatorDecision(
                    terminate=False,
                    next_agent=picked,
                    instruction=None,
                    raw="(round-robin fallback)",
                )
            )
            return

        coord_prompt = fill_template(
            self._coordinator_instructions,
            agents="\n".join(
                f"  - {n}: {(a.instructions or '(no description)')[:120]}"
                for n, a in self._agents.items()
            )
        ) + (
            f"\n\nBlackboard state:\n{bb.render_for('__coordinator')}"
        )
        from ..agent.worker_registry import (
            CrossUserWorkerError,
            acquire_worker_session,
            resolve_persistent_session,
        )
        sub_session_id, coord_handle = resolve_persistent_session(
            "__coordinator",
            fallback=f"{session.id}__bb_coord_round_{round_num}",
            registry=self._worker_registry,
            role_to_id=self._role_to_worker_id,
        )
        invocation = SubagentInvocation(
            self._coordinator,
            coord_prompt,
            session_id=sub_session_id,
            rollup_into=session,
        )
        if coord_handle is not None:
            try:
                async with acquire_worker_session(
                    coord_handle, deps.context.user_id
                ):
                    async for ev in invocation.events():
                        yield ev
            except CrossUserWorkerError as exc:
                # A cross-tenant coordinator can't be consulted —
                # terminate the round loop gracefully; the decider
                # (or fallback selection) still synthesizes from
                # whatever is on the board.
                yield Event.architecture_event(
                    session.id,
                    "blackboard.cross_user_rejected",
                    round=round_num,
                    agent="__coordinator",
                    error=str(exc),
                )
                decision_holder.append(
                    _CoordinatorDecision(
                        terminate=True,
                        next_agent=None,
                        instruction=None,
                        raw=f"(cross-user rejected: {exc})",
                    )
                )
                return
        else:
            async for ev in invocation.events():
                yield ev
        coord_result = invocation.result
        session.turns += int(coord_result.get("turns", 0) or 0)
        await consume_worker_usage(
            deps,
            self._coordinator,
            usage_from_result_dict(coord_result),
        )
        decision_holder.append(
            _parse_coordinator_decision(
                str(coord_result.get("output", ""))
            )
        )

    async def _decide_final_streaming(
        self,
        session: AgentSession,
        deps: Dependencies,
        bb: Blackboard,
        final_holder: list[str],
    ) -> AsyncIterator[Event]:
        """Run the decider (LLM Agent or fallback) and stream its
        events; write the final answer into ``final_holder[0]``."""
        if self._decider is None:
            final_holder.append(_fallback_final(bb))
            return

        decide_prompt = self._decider_instructions + (
            f"\n\nFull blackboard state:\n{bb.render_for('__decider')}"
        )
        from ..agent.worker_registry import (
            CrossUserWorkerError,
            acquire_worker_session,
            resolve_persistent_session,
        )
        sub_session_id, dec_handle = resolve_persistent_session(
            "__decider",
            fallback=f"{session.id}__bb_decider",
            registry=self._worker_registry,
            role_to_id=self._role_to_worker_id,
        )
        invocation = SubagentInvocation(
            self._decider,
            decide_prompt,
            session_id=sub_session_id,
            rollup_into=session,
        )
        if dec_handle is not None:
            try:
                async with acquire_worker_session(
                    dec_handle, deps.context.user_id
                ):
                    async for ev in invocation.events():
                        yield ev
            except CrossUserWorkerError as exc:
                # Cross-tenant decider can't synthesize — degrade
                # to the no-decider fallback selection.
                yield Event.architecture_event(
                    session.id,
                    "blackboard.cross_user_rejected",
                    agent="__decider",
                    error=str(exc),
                )
                final_holder.append(_fallback_final(bb))
                return
        else:
            async for ev in invocation.events():
                yield ev
        decider_result = invocation.result
        session.turns += int(decider_result.get("turns", 0) or 0)
        await consume_worker_usage(
            deps,
            self._decider,
            usage_from_result_dict(decider_result),
        )
        final = str(decider_result.get("output", ""))
        if decider_result.get("interrupted"):
            session.interrupted = True
            session.interruption_reason = (
                f"decider:{decider_result.get('interruption_reason') or 'unknown'}"
            )
            final = final if final.strip() else _fallback_final(bb)
        final_holder.append(final)


def _truthy(value: object) -> bool:
    """JSON booleans, and the strings and numbers models write for
    them: ``"false"`` / ``"no"`` / ``"0"`` are false."""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1", "y")
    return bool(value)


def _fallback_final(bb: Blackboard) -> str:
    """No-decider final answer: last ``answer``-kind entry wins;
    fall through to the last ``contribution``; finally the empty
    string. Also used when the configured decider is unavailable
    (cross-user rejection)."""
    for entry in reversed(bb.public):
        if entry.kind == "answer":
            return entry.content
    for entry in reversed(bb.public):
        if entry.kind == "contribution":
            return entry.content
    return ""


def _parse_coordinator_decision(text: str) -> _CoordinatorDecision:
    """Parse a coordinator's JSON output. Robust to markdown fences
    and free-form prose; falls back to "no contributor this round"
    when parsing fails entirely."""
    parsed: object = parse_fenced_json(text)

    if isinstance(parsed, dict):
        terminate = _truthy(parsed.get("terminate", False))
        next_agent_raw = parsed.get("next_agent")
        next_agent = (
            str(next_agent_raw).strip()
            if next_agent_raw is not None
            and str(next_agent_raw).strip().lower() not in ("", "null", "none")
            else None
        )
        instruction_raw = parsed.get("instruction")
        instruction = (
            str(instruction_raw)
            if instruction_raw is not None
            else None
        )
        return _CoordinatorDecision(
            terminate=terminate,
            next_agent=next_agent,
            instruction=instruction,
            raw=text,
        )

    # Parse failure → conservative no-op.
    return _CoordinatorDecision(
        terminate=False,
        next_agent=None,
        instruction=None,
        raw=text,
    )
