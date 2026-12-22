"""Tree of Thoughts: branching exploration with per-node evaluation.

Yao et al. 2023 — `Tree of Thoughts: Deliberate Problem Solving with
Large Language Models <https://arxiv.org/abs/2305.10601>`_. Useful
for combinatorial reasoning, multi-step planning, math (Game of 24),
puzzle solving — anywhere a single straight-shot ReAct trajectory
would commit too early.

Pattern (BFS beam search)
-------------------------

1. **Root** is the problem statement.
2. **For each level up to ``max_depth``:**

   a. **Expand:** for every frontier node, the proposer generates
      ``branch_factor`` candidate "thoughts" (next steps toward a
      solution).
   b. **Evaluate:** the evaluator scores each candidate 0-1 (how
      promising is this branch?).
   c. **Prune:** keep only the top ``beam_width`` scored
      candidates as the next frontier.
   d. **Early exit:** if any candidate scores ``>= solved_threshold``,
      we stop early and use that branch.

3. **Best of the last level wins, then synthesis.** As in the
   paper's BFS (Alg. 1, argmax over the final frontier), the
   highest-scoring node of the deepest level reached — the solved
   node on an early exit — selects the winning root→leaf reasoning
   chain, so an interior step never wins over the steps built on it.
   A closing model call (``synthesize_final=True``, the default)
   turns that chain into the actual final answer written to
   ``session.output``. With ``synthesize_final=False`` the raw
   winning thought is the output (legacy behaviour).

This is the "BFS-with-beam" variant — DFS with backtracking is a
follow-up. For a structured combinatorial task, BFS-beam covers most
of what users need.

Cost
----
Per level: ONE batched proposer call per frontier node (asking for
``branch_factor`` numbered thoughts at once) + one evaluator call
per candidate — ``beam_width × (1 + branch_factor) × max_depth``
model calls, plus one closing synthesis call (``synthesize_final``,
on by default). With defaults ``(3, 2, 3)`` that's ~25 calls.
Reserve ToT for problems where the search structure earns the cost
— math/planning tasks where ReAct visibly meanders.

Strengths
---------
* **Explicit search tree.** Every candidate, score, and decision is
  observable through ``architecture_event`` events.
* **Composable.** Wrap inside :class:`Reflexion` to learn which
  evaluation patterns predict real success.
* **Replay-correct.** Node ids are tree paths (``n``, ``n.1``,
  ``n.1.2``) and each proposer / evaluator call is a ``runtime.step``
  named after its node, so journaled runtimes replay deterministically.

Weaknesses
----------
* **Expensive.** 30-50× a single ReAct turn for typical settings.
* **Evaluator-quality bound.** A weak evaluator picks weak branches
  and the search wastes budget on dead ends.
* **Domain-specific.** Branch-and-evaluate makes sense for
  combinatorial problems; for open-ended writing tasks, use
  Self-Refine or Actor-Critic.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

import anyio
from pydantic import BaseModel

from ..core.types import Event, Message, Role, Usage
from .base import AgentSession, Dependencies
from .helpers import (
    budget_gate,
    build_task_context,
    consume_usage,
    parse_score,
    raise_from_task_group,
    resolve_role_model,
    text_only_model_call,
    with_role_prompt,
)

if TYPE_CHECKING:
    from ..agent.api import Agent
    from ..core.protocols import Model


DEFAULT_PROPOSER_PROMPT = """\
You are exploring possible reasoning paths to solve a problem.

Given the problem and any prior steps, propose {n} DISTINCT candidate
next steps ("thoughts") toward a solution. A thought can be a
sub-step, intermediate calculation, sub-decision, or partial answer.
Each thought should explore a genuinely different direction — do not
propose near-duplicates.

Output ONLY a numbered list, one thought per line:
1. <first thought>
2. <second thought>
...

No preamble, no commentary, no prefixes like "Thought:".
"""


DEFAULT_SYNTHESIZER_PROMPT = """\
You are given a problem and the chain of reasoning steps that a
tree search selected as the most promising path. Produce the FINAL
ANSWER to the problem, using the reasoning chain. Do not describe
the steps — deliver the completed solution the user asked for.
"""


# Score levels for the System One evaluator path
# (``evaluator_decider=``). Ordered worst-first; ``.normalized`` maps
# the returned level position onto the same 0-1 scale the LLM
# evaluator emits, so pruning / early-exit logic is shared.
DEFAULT_EVALUATOR_LEVELS: tuple[str, ...] = (
    "Dead end — contradicts the task or cannot lead to a solution.",
    "Weak — mostly unpromising; little salvageable direction.",
    "Plausible — could work, but unproven or incomplete.",
    "Strong — clear, likely-correct progress toward the solution.",
    "Near-solution — essentially solves the task already.",
)

DEFAULT_EVALUATOR_PROMPT = """\
You evaluate a candidate reasoning step. Given the original problem
and the proposed thought, score how promising this thought is for
arriving at the correct solution.

Output exactly one line:
score: <number between 0 and 1>

Then optionally one line of brief justification. The first line
must match the score format exactly so it can be parsed.

- 1.0 = this thought is correct and final / will obviously lead to a
  correct answer
- 0.7-0.9 = strong direction, likely correct
- 0.4-0.6 = plausible but uncertain
- 0.0-0.3 = wrong direction or contradicts the problem
"""


class ThoughtNode(BaseModel):
    """One node in the Tree-of-Thoughts search tree.

    Children are stored implicitly (each node has a ``parent_id``).
    The full tree is reconstructable from the node list ToT keeps in
    its session metadata. ``id`` is the node's path from the root:
    ``n`` for the root, ``n.2`` for its second thought, ``n.2.1``...
    """

    id: str
    parent_id: str | None
    content: str
    score: float = 0.0
    depth: int


class TreeOfThoughts:
    """Branch + evaluate + prune. BFS beam search over thoughts."""

    name = "tree-of-thoughts"

    def __init__(
        self,
        *,
        branch_factor: int = 3,
        max_depth: int = 3,
        beam_width: int = 2,
        solved_threshold: float = 1.0,
        min_score: float = 0.0,
        parallel: bool = True,
        proposer_prompt: str | None = None,
        evaluator_prompt: str | None = None,
        synthesize_final: bool = True,
        synthesizer_prompt: str | None = None,
        proposer_model: str | Model | None = None,
        evaluator_model: str | Model | None = None,
        synthesizer_model: str | Model | None = None,
        evaluator_decider: Any | None = None,
    ) -> None:
        if branch_factor < 1:
            raise ValueError("branch_factor must be >= 1")
        if max_depth < 1:
            raise ValueError("max_depth must be >= 1")
        if beam_width < 1:
            raise ValueError("beam_width must be >= 1")
        if not 0.0 <= solved_threshold <= 1.0:
            raise ValueError(
                "solved_threshold must be in [0.0, 1.0]"
            )
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be in [0.0, 1.0]")
        self._branch_factor = branch_factor
        self._max_depth = max_depth
        self._beam_width = beam_width
        self._solved_threshold = solved_threshold
        # Floor below which a candidate is dropped REGARDLESS of beam
        # capacity. Lets bad branches die quickly instead of riding
        # along just because the beam has room. 0.0 = legacy behavior
        # (no floor).
        self._min_score = min_score
        # Run proposer + evaluator calls within a level concurrently
        # via anyio.create_task_group. Pure speedup — branch_factor *
        # beam_width independent calls are now wall-clock parallel
        # instead of sequential. Disable for deterministic test
        # ordering or when your model provider has tight rate limits.
        self._parallel = parallel
        self._proposer_prompt = (
            proposer_prompt or DEFAULT_PROPOSER_PROMPT
        )
        self._evaluator_prompt = (
            evaluator_prompt or DEFAULT_EVALUATOR_PROMPT
        )
        # When True (default), a closing model call synthesizes a
        # real final answer from the root→best-leaf reasoning chain.
        # Without it, ``session.output`` would be the winning leaf's
        # content — a single incremental *thought*, not a solution.
        # Set False to get the raw best-thought behaviour (useful
        # when the caller does its own synthesis).
        self._synthesize_final = synthesize_final
        self._synthesizer_prompt = (
            synthesizer_prompt or DEFAULT_SYNTHESIZER_PROMPT
        )
        # Per-role model routing: the evaluator's "rate this thought
        # 0-1" calls are cheap-model territory (branch_factor *
        # beam_width * depth of them per run), while proposals and the
        # final synthesis may warrant the main model. ``None`` = use
        # the agent's model (``deps.model``) — today's behavior.
        self._proposer_model = resolve_role_model(proposer_model)
        self._evaluator_model = resolve_role_model(evaluator_model)
        self._synthesizer_model = resolve_role_model(synthesizer_model)
        # System One evaluation (G-JEV): score each thought with one
        # 5-level Score question instead of an LLM call. This is the
        # hottest internal loop in the framework — takes precedence
        # over ``evaluator_model`` when both are set. Local import:
        # Tier-2 package, off the hot import path.
        self._evaluator_decider: Any | None = None
        if evaluator_decider is not None:
            from ..decisions.base import resolve_decision_model

            self._evaluator_decider = resolve_decision_model(
                evaluator_decider
            )

    def declared_workers(self) -> dict[str, Agent]:
        return {}

    async def run(
        self,
        session: AgentSession,
        deps: Dependencies,
        prompt: str,
    ) -> AsyncIterator[Event]:
        # Root represents the problem itself; depth 0; no model call.
        root = ThoughtNode(
            id="n",
            parent_id=None,
            content=prompt,
            score=1.0,  # root is "perfect" by definition
            depth=0,
        )
        all_nodes: list[ThoughtNode] = [root]
        frontier: list[ThoughtNode] = [root]
        # The deepest evaluated level: the winner comes from here.
        last_level: list[ThoughtNode] = []
        context: list[Message] = []

        yield Event.architecture_event(
            session.id,
            "tot.started",
            branch_factor=self._branch_factor,
            beam_width=self._beam_width,
            max_depth=self._max_depth,
        )

        for depth in range(1, self._max_depth + 1):
            blocked, gate_events = await budget_gate(deps, session)
            for gate_event in gate_events:
                yield gate_event
            if blocked:
                break
            if not context:
                # The agent's instructions, memory and conversation, for
                # the proposer and the synthesizer.
                context = await build_task_context(deps, session, prompt)

            yield Event.architecture_event(
                session.id,
                "tot.level_started",
                depth=depth,
                frontier_size=len(frontier),
            )

            # === Expand: ONE proposer call per frontier node asks
            # for ``branch_factor`` numbered thoughts at once. ===
            #
            # Pre-fix, this issued branch_factor byte-identical calls
            # per parent (same messages, k only distinguished the
            # runtime step name) — N-1 of the N calls bought nothing
            # but provider-sampling luck at full price. One batched
            # call is branch_factor× cheaper on input tokens and
            # explicitly asks for DISTINCT candidates.
            #
            # Parallel mode runs the per-parent calls concurrently;
            # sequential mode preserves deterministic ordering for
            # tests / strict rate limits.
            candidates: list[ThoughtNode] = []
            parents = list(frontier)
            propose_results: list[tuple[str, Usage] | None] = [
                None
            ] * len(parents)

            # B023 false positive: the task_group below joins on
            # all spawned tasks before the for-loop advances, so the
            # captured ``depth`` / ``propose_results`` are stable
            # for the closure's entire lifetime.
            async def _propose_for_parent(  # noqa: B023
                idx: int, parent: ThoughtNode
            ) -> None:
                chain = _chain_to_root(all_nodes, parent)
                role, ask = _proposer_messages(
                    self._proposer_prompt,
                    prompt,
                    chain,
                    self._branch_factor,
                )
                msgs = with_role_prompt(context, role.content, ask.content)  # noqa: B023
                text, usage = await text_only_model_call(
                    deps,
                    f"tot_propose_d{depth}_p{parent.id}",  # noqa: B023
                    msgs,
                    model=self._proposer_model,
                )
                propose_results[idx] = (text, usage)  # noqa: B023

            if self._parallel:
                try:
                    async with anyio.create_task_group() as tg:
                        for idx, parent in enumerate(parents):
                            tg.start_soon(_propose_for_parent, idx, parent)
                except BaseExceptionGroup as group:
                    # A model error is raised as itself, not in a group.
                    raise_from_task_group(group)
            else:
                for idx, parent in enumerate(parents):
                    await _propose_for_parent(idx, parent)

            for parent, pr in zip(
                parents, propose_results, strict=True
            ):
                assert pr is not None
                text, usage = pr
                await consume_usage(deps, session, usage)
                thoughts = _parse_numbered_thoughts(
                    text, self._branch_factor
                )
                for k, thought in enumerate(thoughts, start=1):
                    candidate = ThoughtNode(
                        id=f"{parent.id}.{k}",
                        parent_id=parent.id,
                        content=thought,
                        depth=depth,
                    )
                    candidates.append(candidate)
                    all_nodes.append(candidate)
                    yield Event.architecture_event(
                        session.id,
                        "tot.proposed",
                        depth=depth,
                        node_id=candidate.id,
                        parent_id=parent.id,
                        content=candidate.content[:200],
                    )

            # === Evaluate every candidate (parallel where possible) ===
            eval_results: list[tuple[float, Usage] | None] = [
                None
            ] * len(candidates)

            # Same B023-safe pattern as the proposer task group above.
            async def _eval_one(idx: int, cand: ThoughtNode) -> None:  # noqa: B023
                chain = _chain_to_root(all_nodes, cand)
                msgs = _evaluator_messages(
                    self._evaluator_prompt, prompt, chain, cand
                )
                if self._evaluator_decider is not None:
                    # System One path: one 5-level Score instead of an
                    # LLM call. State reuses the evaluator message's
                    # rendered task+chain+candidate text so both paths
                    # judge identical context. ``.normalized`` maps
                    # the level position onto the existing 0-1 scale.
                    from ..decisions.types import Score as _EvalScore

                    decisions = await self._evaluator_decider.decide(
                        str(msgs[-1].content),
                        questions={
                            "promise": _EvalScore(
                                instructions=(
                                    "How promising is the candidate "
                                    "thought as the next step toward "
                                    "solving the task?"
                                ),
                                criteria=list(DEFAULT_EVALUATOR_LEVELS),
                            )
                        },
                    )
                    answer = decisions.answers["promise"]
                    eval_results[idx] = (  # noqa: B023
                        answer.normalized,
                        decisions.usage,
                    )
                    return
                text, usage = await text_only_model_call(
                    deps,
                    f"tot_eval_d{depth}_n{cand.id}",  # noqa: B023
                    msgs,
                    model=self._evaluator_model,
                )
                eval_results[idx] = (parse_score(text), usage)  # noqa: B023

            if self._parallel:
                try:
                    async with anyio.create_task_group() as tg:
                        for idx, cand in enumerate(candidates):
                            tg.start_soon(_eval_one, idx, cand)
                except BaseExceptionGroup as group:
                    raise_from_task_group(group)
            else:
                for idx, cand in enumerate(candidates):
                    await _eval_one(idx, cand)

            for cand, er in zip(
                candidates, eval_results, strict=True
            ):
                assert er is not None
                score, usage = er
                await consume_usage(deps, session, usage)
                cand.score = score
                yield Event.architecture_event(
                    session.id,
                    "tot.evaluated",
                    depth=depth,
                    node_id=cand.id,
                    score=cand.score,
                )

            # === Prune: top beam_width by score, AND drop anything
            # below the min_score floor. The floor lets a clearly-
            # losing branch die immediately even if the beam has
            # room — saves the next level's compute. ===
            # Stable sort: equal scores keep proposal order.
            candidates.sort(key=lambda n: n.score, reverse=True)
            if candidates:
                last_level = candidates
            survivors = [
                c for c in candidates if c.score >= self._min_score
            ]
            frontier = survivors[: self._beam_width]
            n_pruned_floor = len(candidates) - len(survivors)
            yield Event.architecture_event(
                session.id,
                "tot.pruned",
                depth=depth,
                kept=[n.id for n in frontier],
                kept_scores=[n.score for n in frontier],
                pruned_below_floor=n_pruned_floor,
            )

            # === Early exit if any candidate is "solved" ===
            if frontier and frontier[0].score >= self._solved_threshold:
                yield Event.architecture_event(
                    session.id,
                    "tot.solved",
                    depth=depth,
                    node_id=frontier[0].id,
                    score=frontier[0].score,
                )
                break

            if not frontier:
                # Beam went empty (shouldn't happen unless candidates
                # was empty too). Bail with whatever's best so far.
                yield Event.architecture_event(
                    session.id,
                    "tot.empty_beam",
                    depth=depth,
                )
                break

        # The best node of the deepest level reached (Yao et al.,
        # Alg. 1: argmax over the final frontier). ``last_level`` is
        # sorted best-first; the surviving frontier is its prefix.
        if not last_level:
            session.output = ""
            yield Event.architecture_event(
                session.id,
                "tot.no_thoughts",
                total_nodes=len(all_nodes),
            )
            return
        best = frontier[0] if frontier and frontier[0] in last_level else last_level[0]
        session.output = best.content

        # === Final synthesis over the winning root→leaf chain ===
        #
        # ``best.content`` is a single incremental *thought*, not a
        # solution — without this closing call the architecture never
        # actually answers the problem. One text-only model call
        # turns the selected reasoning chain into the final answer.
        if self._synthesize_final:
            chain = _chain_to_root(all_nodes, best)
            steps = [n for n in chain if n.parent_id is not None]
            steps_text = "\n".join(
                f"Step {i + 1}: {n.content}"
                for i, n in enumerate(steps)
            )
            synth_msgs = with_role_prompt(
                context,
                self._synthesizer_prompt,
                f"Problem:\n{prompt}\n\n"
                f"Selected reasoning chain:\n{steps_text}\n\n"
                f"Produce the final answer.",
                final=True,
            )
            synth_text, synth_usage = await text_only_model_call(
                deps,
                "tot_synthesize",
                synth_msgs,
                model=self._synthesizer_model,
                output_schema=deps.output_schema,
            )
            await consume_usage(deps, session, synth_usage)
            if synth_text.strip():
                session.output = synth_text.strip()
            yield Event.architecture_event(
                session.id,
                "tot.synthesized",
                winner_id=best.id,
                chain_length=len(steps),
                final=session.output[:300],
            )

        # Stash the full tree on session.metadata so consumers can
        # render the search tree post-hoc.
        session.metadata["tot_nodes"] = [
            n.model_dump() for n in all_nodes
        ]
        session.metadata["tot_winner_id"] = best.id

        yield Event.architecture_event(
            session.id,
            "tot.completed",
            winner_id=best.id,
            winner_score=best.score,
            total_nodes=len(all_nodes),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _chain_to_root(
    all_nodes: list[ThoughtNode], leaf: ThoughtNode
) -> list[ThoughtNode]:
    """Reconstruct the chain from root to ``leaf`` by parent pointers.

    Returns root first, leaf last.
    """
    by_id = {n.id: n for n in all_nodes}
    chain: list[ThoughtNode] = []
    cursor: ThoughtNode | None = leaf
    while cursor is not None:
        chain.append(cursor)
        if cursor.parent_id is None:
            break
        cursor = by_id.get(cursor.parent_id)
    return list(reversed(chain))


_NUMBERED_LINE_RE = re.compile(r"^\s*(?:\d+[\.\)]|[-*•])\s+(.*\S)\s*$")


def _parse_numbered_thoughts(text: str, expected: int) -> list[str]:
    """Parse a numbered / bulleted list of thoughts from one
    batched proposer response.

    Continuation lines (non-empty, not starting a new item) are
    folded into the current thought so multi-line thoughts survive.
    When no list markers are found at all, the whole response is
    treated as a single thought (graceful degradation for models
    that ignore the format). At most ``expected`` thoughts are
    returned — extras beyond ``branch_factor`` are dropped.
    """
    thoughts: list[str] = []
    current: list[str] = []
    for line in text.split("\n"):
        match = _NUMBERED_LINE_RE.match(line)
        if match is not None:
            if current:
                thoughts.append(" ".join(current).strip())
            current = [match.group(1).strip()]
        elif line.strip() and current:
            current.append(line.strip())
    if current:
        thoughts.append(" ".join(current).strip())
    if not thoughts:
        stripped = text.strip()
        return [stripped] if stripped else []
    return [t for t in thoughts if t][:expected]


def _proposer_messages(
    system_prompt: str,
    problem: str,
    chain: list[ThoughtNode],
    n: int,
) -> list[Message]:
    """Build messages for a batched proposer call.

    The chain from root to current frontier node provides the
    "prior steps so far"; the proposer extends with ``n`` distinct
    candidate next thoughts in one response.
    """
    # Custom prompts may not carry the ``{n}`` placeholder (or may
    # contain literal braces) — fall back to the raw prompt rather
    # than crashing on .format().
    try:
        system = system_prompt.format(n=n)
    except (KeyError, IndexError, ValueError):
        system = system_prompt
    # Drop the root (which holds the original prompt) since we send
    # the prompt explicitly.
    prior_steps = [n_ for n_ in chain if n_.parent_id is not None]
    prior_text = (
        "\n".join(
            f"Step {i + 1}: {node.content}"
            for i, node in enumerate(prior_steps)
        )
        if prior_steps
        else "(no prior steps yet — propose the first ones)"
    )
    return [
        Message(role=Role.SYSTEM, content=system),
        Message(
            role=Role.USER,
            content=(
                f"Problem:\n{problem}\n\n"
                f"Prior steps:\n{prior_text}\n\n"
                f"Propose {n} distinct candidate next steps as a "
                f"numbered list."
            ),
        ),
    ]


def _evaluator_messages(
    system_prompt: str,
    problem: str,
    chain: list[ThoughtNode],
    candidate: ThoughtNode,
) -> list[Message]:
    """Build messages for an evaluator call.

    The chain shows prior steps; the candidate is the new step
    being evaluated.
    """
    # Chain includes the candidate at the end; the prior chain is
    # everything before the candidate.
    prior = [
        n
        for n in chain
        if n.parent_id is not None and n.id != candidate.id
    ]
    prior_text = (
        "\n".join(
            f"Step {i + 1}: {n.content}"
            for i, n in enumerate(prior)
        )
        if prior
        else "(none)"
    )
    return [
        Message(role=Role.SYSTEM, content=system_prompt),
        Message(
            role=Role.USER,
            content=(
                f"Problem:\n{problem}\n\n"
                f"Prior steps:\n{prior_text}\n\n"
                f"Candidate next step:\n{candidate.content}\n\n"
                f"Score this candidate."
            ),
        ),
    ]
