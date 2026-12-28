"""How the experiment pages read an eval's results: whether a case
passed, what state an eval is in, and what changed between two of them.
Plain data in, plain data out; the pages turn it into words.
"""

from __future__ import annotations

import difflib
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

PASS_MARK = 0.5
"""A run passes when each of its scores is at least this. Pass/fail
metrics score 0 or 1; a judge scores anywhere between."""

LONG_EXPECTED = 60
"""An expected answer longer than this rarely turns up word for word in
a reply, which is what the text metrics look for."""

TEXT_METRICS = ("contains", "exact_match")

Outcome = Literal["errored", "failed", "sometimes", "unscored", "passed"]
OUTCOMES: tuple[Outcome, ...] = ("errored", "failed", "sometimes", "unscored", "passed")
"""Worst first: the order the experiment page lists cases in."""


def case_runs(case: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The runs of a case: its trials, or the one run it is."""
    trials = case.get("trials")
    return list(trials) if trials else [case]


def run_outcome(run: Mapping[str, Any]) -> Outcome:
    if run.get("error"):
        return "errored"
    scores = [float(v) for v in (run.get("scores") or {}).values() if isinstance(v, int | float)]
    if not scores:
        return "unscored"
    return "passed" if min(scores) >= PASS_MARK else "failed"


@dataclass(frozen=True)
class CaseOutcome:
    """A case's outcome over its runs. ``sometimes``: it passed in some
    runs and not in others."""

    kind: Outcome
    passed: int
    runs: int


def case_outcome(case: Mapping[str, Any]) -> CaseOutcome:
    outcomes = [run_outcome(r) for r in case_runs(case)]
    passed = outcomes.count("passed")
    kind: Outcome
    if passed:
        kind = "passed" if passed == len(outcomes) else "sometimes"
    elif "errored" in outcomes:
        kind = "errored"
    else:
        kind = "failed" if "failed" in outcomes else "unscored"
    return CaseOutcome(kind, passed, len(outcomes))


def count_outcomes(cases: Iterable[Mapping[str, Any]]) -> dict[Outcome, int]:
    counts: dict[Outcome, int] = dict.fromkeys(OUTCOMES, 0)
    for case in cases:
        counts[case_outcome(case).kind] += 1
    return counts


def score_means(cases: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Each metric's mean over the cases it scored, in the order the
    cases have them."""
    totals: dict[str, list[float]] = {}
    for case in cases:
        for name, value in (case.get("scores") or {}).items():
            if isinstance(value, int | float):
                totals.setdefault(name, []).append(float(value))
    return {name: sum(v) / len(v) for name, v in totals.items()}


def score_range(case: Mapping[str, Any], metric: str) -> tuple[float, float] | None:
    """The lowest and highest ``metric`` any run of the case got."""
    values = [
        float(v) for r in case_runs(case) if isinstance(v := (r.get("scores") or {}).get(metric), int | float)
    ]
    return (min(values), max(values)) if values else None


# ---------------------------------------------------------------------------
# An eval's state
# ---------------------------------------------------------------------------

HEARTBEAT = 30.0
"""A running trace is written about at least every few seconds; one
quiet for longer has lost its process."""
QUIET = 300.0
"""Between runs (a judge is scoring, say) an eval writes nothing. One
quiet for longer than this isn't running any more."""
OLD_RECORDER = 3600.0
"""How long a running trace without heartbeats (recorded by an older
loomflow) is believed."""


@dataclass(frozen=True)
class State:
    key: Literal["running", "finished", "stopped", "failed"]
    done: int
    """Runs done, out of ``total``."""
    total: int
    reason: str = ""


def experiment_state(
    exp: Mapping[str, Any], *, alive: bool | None = None, now: float | None = None
) -> State:
    """Whether ``exp`` is running, finished, stopped early or failed.

    ``alive`` is what the app knows of an eval it started itself. For
    one started elsewhere it is worked out from ``exp["activity"]``
    (see ``StudioQueries``): a process that was killed never says so.
    """
    summary = exp.get("summary") or {}
    metadata = exp.get("metadata") or {}
    done = int(exp.get("runs_done") or 0)
    total = int(metadata.get("cases") or 0) * int(metadata.get("repeats") or 1) or done
    reason = str(summary.get("stopped") or "")
    if exp.get("ended_at") is None:
        if alive if alive is not None else _seems_alive(exp, now if now is not None else time.time()):
            return State("running", done, total)
        return State("stopped", done, total, "The process running it ended before the eval did")
    if reason.startswith("Failed: "):
        return State("failed", done, total, reason.removeprefix("Failed: "))
    if reason:
        return State("stopped", done, total, reason)
    counts: Mapping[Outcome, int] = exp.get("outcomes") or {}
    if counts and counts["errored"] and counts["errored"] == sum(counts.values()):
        return State("failed", done, total, "Every case ended in an error")
    return State("finished", done, total)


def _seems_alive(exp: Mapping[str, Any], now: float) -> bool:
    activity = exp.get("activity") or {}
    heartbeat = activity.get("heartbeat_at")
    if activity.get("running"):
        if heartbeat is not None:
            return bool(now - heartbeat < HEARTBEAT)
        return bool(now - (activity.get("running_since") or 0) < OLD_RECORDER)
    last = max(exp.get("started_at") or 0, activity.get("last_at") or 0, heartbeat or 0)
    return bool(now - last < QUIET)


# ---------------------------------------------------------------------------
# Comparing two evals
# ---------------------------------------------------------------------------

Verdict = Literal["worse", "mixed", "only_a", "only_b", "better", "same"]
VERDICTS: tuple[Verdict, ...] = ("worse", "mixed", "better", "only_a", "only_b", "same")
"""The order the comparison lists cases in."""


@dataclass(frozen=True)
class CaseChange:
    """One case in two evals; ``a`` or ``b`` is ``None`` when only the
    other one ran it. ``size`` is how far it moved, worst first when
    sorted by :attr:`rank`."""

    a: Mapping[str, Any] | None
    b: Mapping[str, Any] | None
    verdict: Verdict
    size: float = 0.0

    @property
    def case(self) -> Mapping[str, Any]:
        found = self.b if self.b is not None else self.a
        assert found is not None  # noqa: S101 — one side always has it
        return found

    @property
    def edited(self) -> bool:
        """Whether the case's input or expected answer changed between
        the two evals (it keeps its id when edited)."""
        return (
            self.a is not None
            and self.b is not None
            and any((self.a.get(k) or "") != (self.b.get(k) or "") for k in ("input", "expected"))
        )

    @property
    def rank(self) -> tuple[int, float, int]:
        return (VERDICTS.index(self.verdict), -abs(self.size), int(self.case.get("position") or 0))


def _error_share(case: Mapping[str, Any]) -> float:
    runs = case_runs(case)
    return sum(1 for r in runs if r.get("error")) / len(runs)


def change_of(a: Mapping[str, Any], b: Mapping[str, Any]) -> tuple[Verdict, float]:
    """Whether a case got better or worse from ``a`` to ``b``, and by
    how much: errors count first, then every score both have."""
    errors = _error_share(a) - _error_share(b)
    if abs(errors) > 1e-9:
        return ("better" if errors > 0 else "worse"), 1.0 + abs(errors)
    old, new = a.get("scores") or {}, b.get("scores") or {}
    deltas = [float(new[k]) - float(old[k]) for k in old if k in new]
    moved = [d for d in deltas if abs(d) > 1e-9]
    if not moved:
        return "same", 0.0
    size = sum(deltas) / len(deltas)
    if min(moved) < 0 < max(moved):
        return "mixed", size
    return ("better" if size > 0 else "worse"), size


def compare_cases(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]]) -> list[CaseChange]:
    """The cases of two evals side by side, worst changes first."""
    old = {c["case_key"]: c for c in a}
    out: list[CaseChange] = []
    for case in b:
        before = old.pop(case["case_key"], None)
        if before is None:
            out.append(CaseChange(None, case, "only_b"))
        else:
            verdict, size = change_of(before, case)
            out.append(CaseChange(before, case, verdict, size))
    out += [CaseChange(case, None, "only_a") for case in old.values()]
    return sorted(out, key=lambda c: c.rank)


def telling_run(case: Mapping[str, Any], *, good: bool | None) -> int:
    """Which run of a case (by index) shows a change best: the first that
    passed (``good``) or didn't, or else the first."""
    if good is None:
        return 0
    runs = case_runs(case)
    return next((i for i, r in enumerate(runs) if (run_outcome(r) == "passed") is good), 0)


MAX_DIFF_WORDS = 1200


@dataclass(frozen=True)
class WordDiff:
    """Two texts as ``(text, differs)`` pieces, or why none are marked."""

    a: list[tuple[str, bool]]
    b: list[tuple[str, bool]]
    note: Literal["", "same", "all", "long"] = ""
    marked: bool = field(default=False)


def word_diff(a: str, b: str) -> WordDiff:
    """Which words of ``a`` and ``b`` aren't in the other, in order.
    Nothing is marked when almost every word would be."""
    plain = ([(a, False)], [(b, False)])
    if a == b:
        return WordDiff(*plain, note="same")
    words_a, words_b = re.findall(r"\s*\S+", a), re.findall(r"\s*\S+", b)
    if len(words_a) > MAX_DIFF_WORDS or len(words_b) > MAX_DIFF_WORDS:
        return WordDiff(*plain, note="long")
    matcher = difflib.SequenceMatcher(None, [w.strip() for w in words_a], [w.strip() for w in words_b], autojunk=False)
    blocks = matcher.get_matching_blocks()
    same = sum(block.size for block in blocks)
    if same * 4 < max(len(words_a), len(words_b)):
        return WordDiff(*plain, note="all")
    out_a: list[tuple[str, bool]] = []
    out_b: list[tuple[str, bool]] = []
    at_a = at_b = 0
    for block in blocks:
        for out, words, start, stop in ((out_a, words_a, at_a, block.a), (out_b, words_b, at_b, block.b)):
            if stop > start:
                out.append(("".join(words[start:stop]), True))
            if block.size:
                out.append(("".join(words[stop : stop + block.size]), False))
        at_a, at_b = block.a + block.size, block.b + block.size
    return WordDiff(out_a, out_b, marked=True)


# ---------------------------------------------------------------------------
# Expected answers a text metric can't find
# ---------------------------------------------------------------------------


def is_long_expected(expected: str | None) -> bool:
    text = (expected or "").strip()
    return len(text) > LONG_EXPECTED or "\n" in text
