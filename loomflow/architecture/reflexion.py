"""Reflexion: verbal reinforcement learning via memory.

Shinn et al. 2023 — `Reflexion: Language Agents with Verbal
Reinforcement Learning <https://arxiv.org/abs/2303.11366>`_. After
each attempt, an evaluator scores the output. Below threshold, a
reflector produces a single-sentence "lesson" — written advice the
agent can read on its next attempt.

Lesson storage modes
--------------------

Two storage modes for the persisted lessons:

* **Monotonic block (legacy default).** Every lesson is appended
  to ``memory.<lessons_block_name>`` and shown to the agent on
  every subsequent attempt. Simple but bloats context as lessons
  accumulate.
* **Selective recall (recommended).** Pass ``lesson_store=`` a
  :class:`VectorStore`. Lessons are stored as embedded chunks;
  before each attempt, only the **top-k most relevant lessons**
  for the current task are retrieved and surfaced. Avoids
  context bloat and keeps tutorial advice scoped to where it
  applies. Pair with :class:`InMemoryVectorStore` for in-process,
  or :class:`PostgresVectorStore` for cross-session learning.

Pattern
-------

For each attempt up to ``max_attempts``:

1. **Recall** (selective-recall mode only): query ``lesson_store``
   with the current prompt; write the top-k results into the
   working memory block for this attempt.
2. **Run base architecture** (default
   :class:`~loomflow.architecture.ReAct`).
3. **Evaluate.** A text-only model call scores the output (0-1).
   An attempt that ran out of turns (the base's ``max_turns``) is a
   failed trial — score 0, no evaluator call — and goes on to
   reflection like any other failure, as in the paper; one stopped
   by the budget or a guardrail ends the run.
4. **Threshold check.** If ``score >= threshold``, terminate.
5. **Max-attempts check.** If we've hit the cap, terminate.
6. **Reflect.** A text-only model call produces a single sentence
   identifying what went wrong, from the attempt's trajectory (its
   tool calls and observations, most recent last) and output.
7. **Persist.** Append (legacy: the block keeps the last
   ``max_lessons``) or add to ``lesson_store`` (selective-recall) —
   keyed by the failing prompt so future recall can find it.
8. **Reset.** Clear ``session.messages`` so the base re-seeds its
   context. Cumulative usage and the turn counter carry across
   attempts, but each attempt gets a fresh turn ALLOWANCE
   (``session.turns_at_start`` moves up to the current count before
   the base runs): the base terminates at ``max_turns``, and a shared
   allowance would starve attempt 2+ down to a couple of turns. The
   counter itself is never reset, because a durable runtime names its
   journal steps by turn: attempt 2 must not be given attempt 1's
   recorded tool results.

When no attempt reaches the threshold, the run returns the attempt
that scored highest (the latest one on a tie), not simply the last.

Strengths
---------
* **Cross-session learning** when paired with a persistent
  memory backend (legacy) or a persistent vector store
  (selective recall).
* **Wraps any base** that reads ``memory.working()``.
* **Cheap**: 1 evaluator + 1 reflector call per failed attempt.

Weaknesses
----------
* **Same-model evaluation.** Self-grading is biased; the score
  may not match human judgment.
* **Score parsing is best-effort.** Falls back to 0.0 on parse
  failure (treated as a failed attempt).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from ..core.types import Event, Message, Role
from ..loader.base import Chunk
from .base import AgentSession, Architecture, Dependencies
from .helpers import (
    budget_gate,
    consume_usage,
    parse_score,
    resolve_role_model,
    text_only_model_call,
)
from .react import ReAct

if TYPE_CHECKING:
    from ..agent.api import Agent
    from ..core.protocols import Model
    from ..vectorstore.base import VectorStore


DEFAULT_EVALUATOR_PROMPT = """\
You are an evaluator scoring an agent's output against a task.

Score the output from 0.0 (completely failed) to 1.0 (fully
successful). Be calibrated:
- 1.0 = task is fully solved with no issues
- 0.7-0.9 = mostly correct, minor gaps
- 0.4-0.6 = partially correct, significant gaps
- 0.0-0.3 = wrong or missing key components

Output exactly one line in this format:
score: <number between 0 and 1>

Then on subsequent lines, briefly justify the score. The first line
must match the score format exactly so it can be parsed."""


DEFAULT_REFLECTOR_PROMPT = """\
You are a reflector that produces lessons for an agent that just
fell short on a task.

Read the original task and the agent's failed attempt. Produce ONE
sentence describing the most important thing the agent should do
differently next time. Be specific and concrete:
- Bad: "Be more careful."
- Good: "When asked to extract dates, always normalize to ISO 8601
  format before returning."

Output ONLY the single sentence — no preamble, no list."""


class Reflexion:
    """Wrap a base architecture with evaluator + reflector + lesson
    memory.

    See module docstring for the full mechanism. Constructor
    parameters:

    * ``base`` — architecture to retry. Default :class:`ReAct`.
    * ``max_attempts`` — cap on retries within a single run.
      Default 3.
    * ``threshold`` — minimum evaluator score to terminate as
      success. Default 0.8.
    * ``evaluator_prompt`` / ``reflector_prompt`` — override the
      default system prompts.
    * ``lessons_block_name`` — memory working-block name for
      persisted lessons. Default ``"reflexion_lessons"``. Multiple
      Reflexion-wrapped agents in the same memory should pick
      distinct names.
    * ``lesson_store`` — optional :class:`VectorStore` enabling
      selective recall. When set, lessons are stored as embedded
      chunks and only the top-``top_k_lessons`` most relevant
      lessons are surfaced on each attempt (instead of all past
      lessons). Avoids context bloat as lessons accumulate.
      Lessons are tagged with the run's ``user_id`` (``""`` when
      anonymous) and a run recalls only its own user's lessons plus
      any tagged ``user_id="*"`` (:data:`SHARED_LESSON`), so seed
      curated lessons for everyone with that tag.
    * ``top_k_lessons`` — how many lessons to recall per attempt
      (selective-recall mode only). Default 5.
    * ``max_lessons`` — how many lessons the working block keeps
      (legacy mode, oldest dropped first) so the prompt doesn't grow
      without bound. Default 10.
    """

    name = "reflexion"

    def __init__(
        self,
        *,
        base: Architecture | None = None,
        max_attempts: int = 3,
        threshold: float = 0.8,
        evaluator_prompt: str | None = None,
        reflector_prompt: str | None = None,
        lessons_block_name: str = "reflexion_lessons",
        lesson_store: VectorStore | None = None,
        top_k_lessons: int = 5,
        evaluator_model: str | Model | None = None,
        reflector_model: str | Model | None = None,
        max_lessons: int = 10,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0.0, 1.0]")
        if top_k_lessons < 1:
            raise ValueError("top_k_lessons must be >= 1")
        if max_lessons < 1:
            raise ValueError("max_lessons must be >= 1")
        self._max_lessons = max_lessons
        self._base: Architecture = base if base is not None else ReAct()
        self._max_attempts = max_attempts
        self._threshold = threshold
        self._evaluator_prompt = evaluator_prompt or DEFAULT_EVALUATOR_PROMPT
        self._reflector_prompt = reflector_prompt or DEFAULT_REFLECTOR_PROMPT
        self._lessons_block = lessons_block_name
        self._lesson_store = lesson_store
        self._top_k = top_k_lessons
        # Per-role model routing — the pass/fail evaluator and the
        # one-sentence reflector are cheap-model territory; the base
        # attempt keeps the agent's main model. ``None`` = main model.
        self._evaluator_model = resolve_role_model(evaluator_model)
        self._reflector_model = resolve_role_model(reflector_model)

    def declared_workers(self) -> dict[str, Agent]:
        return self._base.declared_workers()

    async def run(
        self,
        session: AgentSession,
        deps: Dependencies,
        prompt: str,
    ) -> AsyncIterator[Event]:
        # Per-attempt turn budget. The base architecture terminates
        # ``max_turns`` after ``turns_at_start``: moving that up gives
        # every attempt a full allowance while ``session.turns`` keeps
        # counting, so turn numbers — which name the journal steps of a
        # durable run — are never reused by a later attempt.
        turns_at_start = session.turns_at_start
        # The best scored attempt: (score, attempt, output, finish_reason).
        best: tuple[float, int, str, str | None] | None = None
        try:
            for attempt in range(1, self._max_attempts + 1):
                session.turns_at_start = session.turns
                # Budget gate — one check per attempt, covering the
                # base run AND the evaluator / reflector helper
                # calls that follow. Mirrors SelfRefine (per round)
                # and Plan-and-Execute (per step); pre-fix, an
                # exhausted budget only stopped the base loop while
                # Reflexion kept burning evaluator + reflector
                # calls.
                blocked, gate_events = await budget_gate(
                    deps, session
                )
                for gate_event in gate_events:
                    yield gate_event
                if blocked:
                    return
                yield Event.architecture_event(
                    session.id,
                    "reflexion.attempt_started",
                    attempt=attempt,
                    max_attempts=self._max_attempts,
                )

                # Selective recall: when a lesson_store is configured,
                # query for lessons relevant to THIS prompt and write
                # them to the working memory block. The block is
                # rewritten (not appended) so the agent only sees the
                # top-k relevant lessons, not the full lesson history.
                if self._lesson_store is not None:
                    # Lessons quote the failing prompt, so they stay
                    # with the user whose run produced them; lessons
                    # tagged ``user_id="*"`` are shared with everyone.
                    hits = await self._lesson_store.search(
                        prompt,
                        k=self._top_k,
                        filter={
                            "user_id": {
                                "$in": [_lesson_owner(deps), SHARED_LESSON]
                            }
                        },
                    )
                    if hits:
                        bullets = "\n".join(
                            f"- {r.chunk.content}" for r in hits
                        )
                        await deps.memory.update_block(
                            self._lessons_block,
                            bullets,
                            user_id=deps.context.user_id,
                        )
                        yield Event.architecture_event(
                            session.id,
                            "reflexion.lessons_recalled",
                            attempt=attempt,
                            n_recalled=len(hits),
                        )

                # Attempt 2+ is a fresh seed: clear messages so the
                # base re-runs seed_context, which will pick up
                # lessons from memory.working() automatically.
                # Attempt 1 does NOT clear — on a brand-new session
                # the list is empty anyway, and on a stop-hook
                # re-invocation (Ralph loop) or a follow-up run on
                # the same session, wiping here would destroy the
                # conversation the re-entry depends on (the prior
                # turns aren't persisted to memory yet, so the
                # base's re-seed could not rebuild them).
                if attempt > 1:
                    session.messages = []

                async for event in self._base.run(session, deps, prompt):
                    yield event

                ran_out = session.interrupted and session.interruption_reason in _OUT_OF_TURNS
                if session.interrupted and not (ran_out and attempt < self._max_attempts):
                    # Stopped by the budget, a guardrail, ... — or out
                    # of turns on the last attempt: nothing to retry.
                    # A finished earlier attempt beats one that the
                    # budget or the turn cap cut short.
                    if best is not None and (
                        ran_out
                        or str(session.interruption_reason).startswith("budget:")
                    ):
                        _, _, session.output, session.finish_reason = best
                    return

                # --- Evaluate ---
                if ran_out:
                    # A trial that ran out of turns failed; reflect and
                    # retry (Shinn et al. treat stuck trials so).
                    session.interrupted = False
                    session.interruption_reason = None
                    score = 0.0
                else:
                    score = await self._evaluate(
                        deps, session, prompt, attempt
                    )
                if not ran_out and (best is None or score >= best[0]):
                    best = (score, attempt, session.output, session.finish_reason)
                yield Event.architecture_event(
                    session.id,
                    "reflexion.evaluated",
                    attempt=attempt,
                    score=score,
                    **({"reason": "out_of_turns"} if ran_out else {}),
                )

                if score >= self._threshold:
                    yield Event.architecture_event(
                        session.id,
                        "reflexion.threshold_met",
                        attempt=attempt,
                        score=score,
                    )
                    return

                if attempt >= self._max_attempts:
                    if best is not None:
                        _, _, session.output, session.finish_reason = best
                    yield Event.architecture_event(
                        session.id,
                        "reflexion.max_attempts_reached",
                        final_score=score,
                        attempts=attempt,
                        best_attempt=best[1] if best is not None else attempt,
                        best_score=best[0] if best is not None else score,
                    )
                    return

                # --- Reflect → produce a lesson ---
                lesson = await self._reflect(
                    deps, session, prompt, attempt, score
                )
                yield Event.architecture_event(
                    session.id,
                    "reflexion.lesson_produced",
                    attempt=attempt,
                    lesson=lesson,
                )

                # --- Persist the lesson.
                #
                # Selective-recall mode: write to the vector store with
                # the failing prompt as metadata so future recalls of
                # similar prompts surface this lesson. The store handles
                # the embedding internally.
                #
                # Legacy mode: append to the memory working block.
                if self._lesson_store is not None:
                    await self._lesson_store.add(
                        [
                            Chunk(
                                content=lesson,
                                metadata={
                                    "attempt": attempt,
                                    "score": score,
                                    "prompt_excerpt": prompt[:200],
                                    "user_id": _lesson_owner(deps),
                                },
                            )
                        ]
                    )
                    persist_target = "lesson_store"
                else:
                    await self._append_lesson(deps, lesson)
                    persist_target = self._lessons_block
                yield Event.architecture_event(
                    session.id,
                    "reflexion.lesson_persisted",
                    attempt=attempt,
                    block=persist_target,
                )
        finally:
            session.turns_at_start = turns_at_start

    # ---- helpers ---------------------------------------------------------

    async def _evaluate(
        self,
        deps: Dependencies,
        session: AgentSession,
        prompt: str,
        attempt: int,
    ) -> float:
        msgs = [
            Message(role=Role.SYSTEM, content=self._evaluator_prompt),
            Message(
                role=Role.USER,
                content=(
                    f"Task:\n{prompt}\n\n"
                    f"Agent output (attempt {attempt}):\n{session.output}"
                ),
            ),
        ]
        text, usage = await text_only_model_call(
            deps,
            f"reflexion_eval_{attempt}",
            msgs,
            model=self._evaluator_model,
        )
        await consume_usage(deps, session, usage)
        return parse_score(text)

    async def _append_lesson(self, deps: Dependencies, lesson: str) -> None:
        """Add a lesson line to the working block, keeping the last
        ``max_lessons``."""
        user_id = deps.context.user_id
        blocks = await deps.memory.working(user_id=user_id)
        current = next((b.content for b in blocks if b.name == self._lessons_block), "")
        lines = [line for line in current.splitlines() if line.strip()]
        lines.append(f"- {' '.join(lesson.split())}")
        await deps.memory.update_block(
            self._lessons_block,
            "\n".join(lines[-self._max_lessons :]) + "\n",
            user_id=user_id,
        )

    async def _reflect(
        self,
        deps: Dependencies,
        session: AgentSession,
        prompt: str,
        attempt: int,
        score: float,
    ) -> str:
        msgs = [
            Message(role=Role.SYSTEM, content=self._reflector_prompt),
            Message(
                role=Role.USER,
                content=(
                    f"Task:\n{prompt}\n\n"
                    + (
                        f"Trajectory of the attempt:\n{trajectory}\n\n"
                        if (trajectory := _trajectory(session.messages))
                        else ""
                    )
                    + f"Failed attempt (score {score:.2f}):\n{session.output or '(no answer)'}\n\n"
                    f"Produce one sentence of advice for the next attempt."
                ),
            ),
        ]
        text, usage = await text_only_model_call(
            deps,
            f"reflexion_reflect_{attempt}",
            msgs,
            model=self._reflector_model,
        )
        await consume_usage(deps, session, usage)
        return text.strip()


# ---------------------------------------------------------------------------
# Score-parsing alias (kept for backwards compat with tests that
# import ``_parse_score`` from this module).
# ---------------------------------------------------------------------------

_parse_score = parse_score

#: Interruption reasons that mean an attempt ran out of turns.
_OUT_OF_TURNS = frozenset({"max_turns_exceeded", "max_turns"})

#: Most recent trajectory text the reflector sees.
_TRAJECTORY_CHARS = 6000


def _trajectory(messages: list[Message]) -> str:
    """The attempt's actions and observations as text (the latest
    ``_TRAJECTORY_CHARS``), for the reflector."""
    lines: list[str] = []
    for m in messages:
        if m.role == Role.ASSISTANT:
            for call in m.tool_calls or ():
                lines.append(f"Action: {call.tool}({json.dumps(call.args, default=str)[:300]})")
            if m.content:
                lines.append(f"Assistant: {str(m.content)[:500]}")
        elif m.role == Role.TOOL:
            lines.append(f"Observation: {str(m.content)[:500]}")
    text = "\n".join(lines)
    return text[-_TRAJECTORY_CHARS:]


#: ``user_id`` metadata value for a lesson every user may recall
#: (e.g. curated lessons seeded into a ``lesson_store``).
SHARED_LESSON = "*"


def _lesson_owner(deps: Dependencies) -> str:
    """The ``user_id`` metadata lessons are stored and recalled under
    (``""`` for anonymous runs: not every vector store accepts None)."""
    user = deps.context.user_id
    return "" if user is None else str(user)
