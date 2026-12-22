"""Self-Refine: iterative refinement via critique.

Madaan et al. 2023 — `Self-Refine: Iterative Refinement with
Self-Feedback <https://arxiv.org/abs/2303.17651>`_. The same model
plays generator, critic, and refiner across rounds.

Pattern:

1. **Round 0 (generator).** Run the base architecture (default
   :class:`~loomflow.architecture.ReAct`) to produce an initial
   output.
2. **Round 1..max_rounds:**

   a. **Critic.** Review the current output. Output a critique. If
      the critique *is* ``stop_phrase`` (default ``"no issues"``) —
      the whole reply, or its first line, ignoring case, markdown and
      punctuation — terminate: the model considers the output good
      enough. A critique that merely mentions it ("Grammar: no
      issues. Fact: the date is wrong.") doesn't stop the loop.
   b. **Refiner.** Produce a revised output that addresses the
      critique, given every earlier output and critique (the paper's
      Eq. 4 conditions on the whole history). The new output
      replaces the old.

When the same model plays all three roles, gains are real but
modest (~5-15% on most tasks). For asymmetric blind-spot coverage,
use ``ActorCritic`` with a different model for the critic — that
ships in a later release.

Strengths
---------
* Simple, well-defined; one new architecture wraps any base.
* Cheap relative to multi-agent debate or actor-critic with
  separate models.
* Composes with :class:`~loomflow.architecture.ReAct` (default
  ``base``) and any other architecture that satisfies the protocol.

Weaknesses
----------
* Same-model self-critique shares blind spots — bounded gains.
* 2-3× token cost vs single-pass.
* Latency adds up — sequential critic / refiner per round.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from ..core.types import Event, Message, Role
from .base import AgentSession, Architecture, Dependencies
from .helpers import (
    budget_gate,
    consume_usage,
    resolve_role_model,
    text_only_model_call,
)
from .react import ReAct

if TYPE_CHECKING:
    from ..agent.api import Agent
    from ..core.protocols import Model


DEFAULT_CRITIC_PROMPT = """\
You are a careful reviewer. Read the original task and the proposed
output. Identify every issue you can find: factual errors, missing
edge cases, unclear language, inconsistent reasoning, gaps versus
what the task asked for.

Be specific. Cite the relevant section of the output.

If you find no issues at all and the output fully satisfies the
task, respond with exactly:

  no issues

Otherwise, list the issues as a bulleted critique."""


DEFAULT_REFINER_PROMPT = """\
You are revising your previous output based on a critique. Address
every point in the critique. Preserve what was correct; fix what
was wrong; add what was missing. Output ONLY the revised version,
not commentary about the changes."""


class SelfRefine:
    """Wrap a base architecture with iterative critique / refine.

    ``base`` defaults to :class:`ReAct`; the round-0 generator runs
    the base architecture's full strategy. Subsequent rounds are
    text-only model calls — no tools, just critique and rewrite.
    """

    name = "self-refine"

    def __init__(
        self,
        *,
        base: Architecture | None = None,
        max_rounds: int = 3,
        critic_prompt: str | None = None,
        refiner_prompt: str | None = None,
        stop_phrase: str = "no issues",
        critic_model: str | Model | None = None,
        refiner_model: str | Model | None = None,
    ) -> None:
        if max_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        self._base: Architecture = base if base is not None else ReAct()
        self._max_rounds = max_rounds
        self._critic_prompt = critic_prompt or DEFAULT_CRITIC_PROMPT
        self._refiner_prompt = refiner_prompt or DEFAULT_REFINER_PROMPT
        self._stop_phrase = stop_phrase
        # Per-role model routing — critique with a cheap model while
        # the initial draft (base architecture) keeps the agent's
        # main model. ``None`` = main model (``deps.model``).
        self._critic_model = resolve_role_model(critic_model)
        self._refiner_model = resolve_role_model(refiner_model)

    def declared_workers(self) -> dict[str, Agent]:
        return self._base.declared_workers()

    async def run(
        self,
        session: AgentSession,
        deps: Dependencies,
        prompt: str,
    ) -> AsyncIterator[Event]:
        # === Round 0: initial generation via base architecture ===
        yield Event.architecture_event(
            session.id,
            "self_refine.round_started",
            round=0,
            role="generator",
        )
        async for event in self._base.run(session, deps, prompt):
            yield event

        # If the base architecture interrupted itself (max_turns,
        # budget, ...) don't refine — refining a partial result would
        # waste tokens and confuse downstream consumers.
        if session.interrupted:
            return

        # === Refinement rounds ===
        # (output, critique) pairs so far: the refiner sees them all.
        history: list[tuple[str, str]] = []
        for round_num in range(1, self._max_rounds + 1):
            blocked, gate_events = await budget_gate(deps, session)
            for gate_event in gate_events:
                yield gate_event
            if blocked:
                return

            # --- Critic ---
            yield Event.architecture_event(
                session.id,
                "self_refine.round_started",
                round=round_num,
                role="critic",
            )
            critic_messages = [
                Message(role=Role.SYSTEM, content=self._critic_prompt),
                Message(
                    role=Role.USER,
                    content=(
                        f"Original task:\n{prompt}\n\n"
                        f"Output to review:\n{session.output}"
                    ),
                ),
            ]
            critique, critic_usage = await text_only_model_call(
                deps,
                f"self_refine_critic_{round_num}",
                critic_messages,
                model=self._critic_model,
            )
            await consume_usage(deps, session, critic_usage)

            yield Event.architecture_event(
                session.id,
                "self_refine.critique",
                round=round_num,
                critique=critique,
            )

            if _is_stop(critique, self._stop_phrase):
                yield Event.architecture_event(
                    session.id,
                    "self_refine.converged",
                    round=round_num,
                )
                return

            # --- Refiner ---
            yield Event.architecture_event(
                session.id,
                "self_refine.round_started",
                round=round_num,
                role="refiner",
            )
            earlier = "".join(
                f"Output {i}:\n{out}\n\nCritique {i}:\n{fb}\n\n"
                for i, (out, fb) in enumerate(history, start=1)
            )
            history.append((session.output, critique))
            refiner_messages = [
                Message(role=Role.SYSTEM, content=self._refiner_prompt),
                Message(
                    role=Role.USER,
                    content=(
                        f"Original task:\n{prompt}\n\n"
                        + (f"Earlier outputs and critiques:\n\n{earlier}" if earlier else "")
                        + f"Previous output:\n{session.output}\n\n"
                        f"Critique to address:\n{critique}\n\n"
                        f"Produce the revised output."
                    ),
                ),
            ]
            # The refiner's output replaces session.output — forward
            # the caller's output_schema so native structured-output
            # adapters can constrain the final answer.
            refined, refiner_usage = await text_only_model_call(
                deps,
                f"self_refine_refiner_{round_num}",
                refiner_messages,
                model=self._refiner_model,
                output_schema=deps.output_schema,
            )
            await consume_usage(deps, session, refiner_usage)

            session.output = refined
            yield Event.architecture_event(
                session.id,
                "self_refine.refined",
                round=round_num,
                output=refined,
            )

        # max_rounds reached without convergence — current output is
        # the best we have; let it stand.
        yield Event.architecture_event(
            session.id,
            "self_refine.max_rounds_reached",
            rounds=self._max_rounds,
        )


def _normal(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text).lower().split())


def _is_stop(critique: str, stop_phrase: str) -> bool:
    """True when the critique is the stop phrase: the whole reply or
    its first line, ignoring case, markdown and punctuation."""
    stop = _normal(stop_phrase)
    if not stop:
        return False
    lines = [line for line in critique.splitlines() if line.strip()]
    return _normal(critique) == stop or (bool(lines) and _normal(lines[0]) == stop)
