"""LLM-backed DecisionModel — the no-waitlist fallback.

Constrains any loomflow :class:`~loomflow.Model` to the System One
output shapes: one completion call answers every question with
probability distributions, which are normalised and coerced into the
same frozen result types :class:`~loomflow.decisions.JevModel`
returns. Code written against the fallback swaps to Jev by changing
one spec string — and threshold logic behaves identically because the
result semantics (including Noul's bare P(yes)) are reproduced
exactly.

Not calibrated the way Jev claims to be — an LLM's self-reported
probabilities are directional, not statistical. Good enough to build
and test every seam today; revisit thresholds when real traffic moves
onto Jev.

Images in the state or questions are attached to the user message
(placeholders ``<image 1>``, ``<image 2>``, … mark where each one
sits), so wrap a VISION-capable model when you send them. Box answers
from an LLM are rough — fine for development, use Jev for real
localisation.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from ..core.protocols import Model
from ..core.types import Image, Message, Role, Usage
from ..studio import _hooks as _studio
from .base import DecisionError, DecisionState
from .types import (
    Box,
    BoxDecision,
    Choice,
    ChoiceDecision,
    DecisionAnswer,
    Decisions,
    Noul,
    NoulDecision,
    Question,
    Score,
    ScoreDecision,
    describe_content,
)

__all__ = ["LLMDecisionModel"]

_SYSTEM_PROMPT = """\
You are a decision engine. You do NOT converse or explain. You
evaluate the STATE against each QUESTION and output probability
distributions as JSON.

Rules:
- Output ONLY a JSON object, no prose, no code fences.
- Probabilities are your honest degree of belief. Spread them when
  uncertain; concentrate them when the state is clear.
- The JSON must have exactly this shape:
  {"answers": {<question name>: <answer>, ...}}
  where <answer> is, per question type:
  - choice:  {"probabilities": {<option key>: <p>, ...}} over the
    listed option keys (they should sum to ~1)
  - score:   {"level_probabilities": [<p per level, in order>]}
    (one entry per listed level, summing to ~1)
  - noul:    {"yes_probability": <p that the answer is yes>}
  - box:     {"box": {"top": <t>, "left": <l>, "bottom": <b>,
    "right": <r>}} — edges of the target's bounding box as fractions
    (0-1) of the image height (top/bottom) and width (left/right),
    measured from the top-left corner

QUESTIONS:
{questions}
"""


class LLMDecisionModel:
    """Any loomflow ``Model``, constrained to decision output."""

    def __init__(self, model: Model) -> None:
        self._model = model
        self.name = f"llm-decisions:{getattr(model, 'name', 'model')}"

    async def decide(
        self,
        state: DecisionState,
        *,
        questions: Mapping[str, Question],
    ) -> Decisions:
        if not questions:
            raise DecisionError("decide() requires at least one question")
        # State first, so its images take the low placeholder numbers.
        render = _Renderer()
        user = _render_state(state, render)
        system = _SYSTEM_PROMPT.replace(
            "{questions}", _render_questions(questions, render)
        )
        if render.images:
            user += (
                f"\n\nIMAGES: {len(render.images)} attached, in order, "
                "as <image 1> … <image "
                f"{len(render.images)}>."
            )
        messages = [
            Message(role=Role.SYSTEM, content=system),
            Message(
                role=Role.USER, content=user, images=tuple(render.images)
            ),
        ]
        total = Usage()
        last_error = ""
        # One retry with parse feedback, mirroring the framework's
        # validate-with-retry philosophy for structured outputs.
        for _attempt in range(2):
            text, usage = await self._complete(messages)
            total = _add_usage(total, usage)
            try:
                answers = _coerce(text, questions)
            except DecisionError as exc:
                last_error = str(exc)
                messages = messages + [
                    Message(role=Role.ASSISTANT, content=text),
                    Message(
                        role=Role.USER,
                        content=(
                            f"Invalid: {exc}. Reply again with ONLY "
                            "the JSON object, exactly matching the "
                            "required shape."
                        ),
                    ),
                ]
                continue
            return Decisions(answers=answers, usage=total)
        raise DecisionError(
            f"model failed to produce valid decisions after retry: "
            f"{last_error}"
        )

    async def _complete(
        self, messages: list[Message]
    ) -> tuple[str, Usage]:
        """One text answer from the wrapped model.

        The ``Model`` protocol only REQUIRES ``stream``; ``complete``
        is an optional fast path adapters may expose (same posture as
        ``text_only_model_call``) — use it when present, else drain
        the stream.
        """
        with _studio.model_step("decision", self._model, messages) as recorded:
            if hasattr(self._model, "complete"):
                text, _calls, usage, _finish = await self._model.complete(
                    messages
                )
                recorded.done(text=text, usage=usage)
                return text, usage
            parts: list[str] = []
            usage = Usage()
            async for chunk in self._model.stream(messages):
                recorded.chunk(chunk)
                if chunk.kind == "text" and chunk.text:
                    parts.append(chunk.text)
                # Usage rides the "finish" chunk (ModelChunk is
                # kind-discriminated; there is no separate usage kind).
                if chunk.usage is not None:
                    usage = chunk.usage
            recorded.done()
            return "".join(parts), usage


class _Renderer:
    """Renders question/state content to text, swapping each distinct
    :class:`Image` for an ``<image N>`` placeholder and collecting the
    images, in order, for the user message."""

    def __init__(self) -> None:
        self.images: list[Image] = []
        self._index: dict[int, int] = {}

    def placeholder(self, image: Image) -> str:
        n = self._index.get(id(image))
        if n is None:
            self.images.append(image)
            n = self._index[id(image)] = len(self.images)
        return f"<image {n}>"

    def text(self, value: Any, *, indent: int | None = None) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, Image):
            return self.placeholder(value)
        return json.dumps(
            value,
            indent=indent,
            default=lambda o: (
                self.placeholder(o) if isinstance(o, Image) else str(o)
            ),
        )


def _render_questions(
    questions: Mapping[str, Question], render: _Renderer | None = None
) -> str:
    render = render or _Renderer()
    lines: list[str] = []
    for name, q in questions.items():
        # Same rejection JevModel gives, before any model call — not an
        # AttributeError, and never rendered as one type, parsed as another.
        if not isinstance(q, Choice | Score | Noul | Box):
            raise DecisionError(f"unknown question type: {type(q).__name__}")
        instructions = (
            "" if q.instructions is None else render.text(q.instructions)
        )
        if isinstance(q, Choice):
            opts = "; ".join(
                f"{key}: "
                + ("(no description)" if desc is None else render.text(desc))
                for key, desc in q.criteria.items()
            )
            lines.append(
                f"- {name} (choice): {instructions}\n  options: {opts}"
            )
        elif isinstance(q, Score):
            levels = "; ".join(
                f"[{i}] {render.text(level)}"
                for i, level in enumerate(q.criteria)
            )
            lines.append(
                f"- {name} (score): {instructions}\n  levels: {levels}"
            )
        elif isinstance(q, Box):
            lines.append(f"- {name} (box): locate {instructions}")
        else:
            described = [
                f"{'yes' if k == 'true' else 'no'} means: {render.text(v)}"
                for k, v in (q.wire_criteria() or {}).items()
                if v is not None
            ]
            clar = f" ({'; '.join(described)})" if described else ""
            lines.append(f"- {name} (noul): {instructions}{clar}")
    return "\n".join(lines)


def _render_state(
    state: DecisionState, render: _Renderer | None = None
) -> str:
    render = render or _Renderer()
    if isinstance(state, str | Image):
        return f"STATE:\n{render.text(state)}"
    if isinstance(state, Mapping):
        return "STATE:\n" + render.text(state, indent=2)
    return "STATE:\n" + "\n".join(render.text(part) for part in state)


def _coerce(
    text: str, questions: Mapping[str, Question]
) -> dict[str, DecisionAnswer]:
    payload = _parse_json(text)
    raw_answers = payload.get("answers")
    if not isinstance(raw_answers, Mapping):
        raise DecisionError("missing top-level 'answers' object")
    out: dict[str, DecisionAnswer] = {}
    for name, question in questions.items():
        raw = raw_answers.get(name)
        if not isinstance(raw, Mapping):
            raise DecisionError(f"missing answer for question {name!r}")
        if isinstance(question, Choice):
            out[name] = _coerce_choice(name, question, raw)
        elif isinstance(question, Score):
            out[name] = _coerce_score(name, question, raw)
        elif isinstance(question, Noul):
            out[name] = _coerce_noul(name, raw)
        else:
            out[name] = _coerce_box(name, raw)
    return out


def _parse_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    # Models fenced-code despite instructions often enough to be
    # worth tolerating (same posture as the agent loop's parser).
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise DecisionError("no JSON object in response")
    try:
        parsed = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise DecisionError(f"malformed JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise DecisionError("response JSON is not an object")
    return parsed


def _coerce_choice(
    name: str, question: Choice, raw: Mapping[str, Any]
) -> ChoiceDecision:
    probs_raw = raw.get("probabilities")
    if not isinstance(probs_raw, Mapping):
        raise DecisionError(
            f"choice answer {name!r} needs a 'probabilities' object"
        )
    # Only declared option keys count; extras are ignored, missing
    # options get 0. Normalise so downstream thresholds see a
    # distribution regardless of how sloppily the LLM summed.
    probs: dict[str, float] = {}
    for key in question.criteria:
        try:
            probs[key] = max(0.0, _finite(probs_raw.get(key, 0.0)))
        except (TypeError, ValueError) as exc:
            raise DecisionError(
                f"choice answer {name!r} has a non-numeric "
                f"probability for {key!r}"
            ) from exc
    total = sum(probs.values())
    if total <= 0:
        raise DecisionError(
            f"choice answer {name!r} assigns no probability to any "
            "declared option"
        )
    probs = {k: v / total for k, v in probs.items()}
    choice = max(probs, key=lambda k: probs[k])
    return ChoiceDecision(
        choice=choice, probabilities=probs, confidence=probs[choice]
    )


def _coerce_score(
    name: str, question: Score, raw: Mapping[str, Any]
) -> ScoreDecision:
    levels_raw = raw.get("level_probabilities")
    if not isinstance(levels_raw, Sequence) or isinstance(
        levels_raw, str | bytes
    ):
        raise DecisionError(
            f"score answer {name!r} needs a 'level_probabilities' list"
        )
    if len(levels_raw) != len(question.criteria):
        raise DecisionError(
            f"score answer {name!r} has {len(levels_raw)} "
            f"probabilities for {len(question.criteria)} levels"
        )
    try:
        probs = [max(0.0, _finite(p)) for p in levels_raw]
    except (TypeError, ValueError) as exc:
        raise DecisionError(
            f"score answer {name!r} has a non-numeric probability"
        ) from exc
    total = sum(probs)
    if total <= 0:
        raise DecisionError(
            f"score answer {name!r} assigns no probability to any level"
        )
    probs = [p / total for p in probs]
    # Probability-weighted expectation — the score "can fall between
    # two levels", matching the wire API's semantics.
    score = sum(i * p for i, p in enumerate(probs))
    return ScoreDecision(
        score=score,
        legend=[describe_content(level) for level in question.criteria],
        probabilities=probs,
        confidence=max(probs),
    )


def _finite(value: Any) -> float:
    """``value`` as a float; NaN and infinity are a ``ValueError``."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{number} is not a finite number")
    return number


def _coerce_noul(name: str, raw: Mapping[str, Any]) -> NoulDecision:
    p_raw = raw.get("yes_probability")
    try:
        p = _finite(p_raw)
    except (TypeError, ValueError) as exc:
        raise DecisionError(
            f"noul answer {name!r} needs a numeric 'yes_probability'"
        ) from exc
    if not 0.0 <= p <= 1.0:
        # Not clamped: -3 would read as a certain "no".
        raise DecisionError(
            f"noul answer {name!r} has 'yes_probability' {p}; it must be "
            "between 0 and 1"
        )
    return NoulDecision(noul=p)


def _coerce_box(name: str, raw: Mapping[str, Any]) -> BoxDecision:
    box = raw.get("box")
    if not isinstance(box, Mapping):
        raise DecisionError(f"box answer {name!r} needs a 'box' object")
    try:
        edges = {
            k: min(1.0, max(0.0, _finite(box[k])))
            for k in ("top", "left", "bottom", "right")
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise DecisionError(
            f"box answer {name!r} needs numeric top/left/bottom/right"
        ) from exc
    # Tolerate swapped edges rather than burn a retry on them.
    top, bottom = sorted((edges["top"], edges["bottom"]))
    left, right = sorted((edges["left"], edges["right"]))
    # No calibrated confidence from an LLM — None, as the wire allows.
    return BoxDecision(top=top, left=left, bottom=bottom, right=right)


def _add_usage(a: Usage, b: Usage) -> Usage:
    return Usage(
        input_tokens=a.input_tokens + b.input_tokens,
        cached_input_tokens=a.cached_input_tokens
        + b.cached_input_tokens,
        cache_write_tokens=a.cache_write_tokens + b.cache_write_tokens,
        output_tokens=a.output_tokens + b.output_tokens,
        cost_usd=a.cost_usd + b.cost_usd,
    )
