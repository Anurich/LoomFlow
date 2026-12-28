"""One trace while it is recorded: its steps, their state and totals.

The run's own thread adds and changes steps; the writer thread reads
them to write them. Every change to a step raises its ``rev``, so the
writer knows what it has yet to write. A step's content is replaced,
never changed in place, once the writer may have seen it.
"""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..core.streaming import STREAM_CLOSED
from ..core.types import Usage
from . import _state
from ._content import Content

if TYPE_CHECKING:
    from ._recorder import Recorder

MAX_SPANS = 5_000
"""Steps kept per trace; later ones are counted, not stored."""

_KINDS = {
    "loom.run": "agent",
    "loom.turn": "turn",
    "loom.model.complete": "model",
    "loom.model.stream": "model",
    "loom.tool": "tool",
    "loom.workflow.step": "step",
}

CANCELLED = "Cancelled before it finished"

# Set on an exception whose traceback a trace has: the trace's id.
_MARK = "_loomflow_studio_trace"


def new_id() -> str:
    return uuid.uuid4().hex


def outcome_of(exc: BaseException) -> tuple[str, str | None]:
    """How a step that raised ``exc`` ended, ``(status, reason)``:
    ``error``; ``paused`` when it waits for a person; ``interrupted``
    when something else stopped it."""
    if isinstance(exc, Exception):
        return "error", None
    leaves = list(_leaves(exc))
    if any(isinstance(leaf, Exception) for leaf in leaves):
        return "error", None
    if all(hasattr(leaf, "requests") for leaf in leaves):
        return "paused", None
    if any(isinstance(leaf, GeneratorExit) or STREAM_CLOSED in leaf.args for leaf in leaves):
        return "interrupted", "stream_closed"
    if isinstance(exc, KeyboardInterrupt):
        return "interrupted", "keyboard_interrupt"
    if isinstance(exc, SystemExit):
        return "interrupted", "process_exit"
    return "interrupted", "cancelled"


def _leaves(exc: BaseException) -> Iterator[BaseException]:
    if isinstance(exc, BaseExceptionGroup):
        for inner in exc.exceptions:
            yield from _leaves(inner)
    else:
        yield exc


@dataclass(slots=True)
class SpanRecord:
    """One step."""

    span_id: str
    parent_id: str | None
    name: str
    kind: str
    started_at: float
    ended_at: float | None = None
    duration_ms: float | None = None
    status: str = "ok"
    error: str | None = None
    run_id: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    content: dict[str, Any] = field(default_factory=dict)
    # The agent run it belongs to (its own id, for an agent run).
    agent_id: str | None = None
    # A model call: what it used, once known.
    usage: Usage | None = None
    # ... its reply came from a journal, so nothing was spent again.
    replayed: bool = False
    # ... made for the run, but not part of the agent's own total.
    extra: bool = False
    call: ModelStep | None = None
    # An agent run: its result's total, and what it started from when
    # it was resumed.
    reported: Usage | None = None
    restored: Usage | None = None
    rev: int = 1
    saved: int = -1
    _t0: float = field(default_factory=time.perf_counter)

    def put(self, **content: Any) -> None:
        """Add to the step's content."""
        self.content.update(content)
        self.rev += 1

    def note(self, **attributes: Any) -> None:
        """Add to the step's attributes; ``None`` is left out."""
        self.attributes.update({k: v for k, v in attributes.items() if v is not None})
        self.rev += 1

    def retrying(self, error: str) -> None:
        """An attempt failed and another one follows."""
        self.note(attempts=int(self.attributes.get("attempts") or 1) + 1)
        self.put(retries=[*(self.content.get("retries") or []), error][-20:])

    def spent(self, usage: Usage) -> None:
        """What a model call used. As in ``RunResult``, input tokens
        are the ones billed in full; cached ones are counted apart."""
        self.usage = usage
        self.attributes["gen_ai.usage.input_tokens"] = usage.input_tokens
        self.attributes["gen_ai.usage.output_tokens"] = usage.output_tokens
        for key, value in (
            ("gen_ai.usage.cache_read.input_tokens", usage.cached_input_tokens),
            ("gen_ai.usage.cache_write.input_tokens", usage.cache_write_tokens),
            ("cost_usd", usage.cost_usd),
        ):
            if value:
                self.attributes[key] = value
        self.rev += 1

    def close(self) -> None:
        if self.ended_at is None:
            self.ended_at = time.time()
            self.duration_ms = (time.perf_counter() - self._t0) * 1000.0
        self.rev += 1

    def row(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "kind": self.kind,
            "run_id": self.run_id,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_ms": self.duration_ms,
            "status": "running" if self.ended_at is None and self.status == "ok" else self.status,
            "error": self.error,
            "attributes": dict(self.attributes),
            "content": dict(self.content),
        }


@dataclass
class TraceState:
    """One trace being recorded."""

    recorder: Recorder
    trace_id: str
    project: str
    tags: list[str]
    metadata: dict[str, Any]
    content: Content
    experiment_id: str | None = None
    case_key: str | None = None
    spans: dict[str, SpanRecord] = field(default_factory=dict)
    root_id: str | None = None
    # (agent run, tool call id) -> the steps of that call. Ids are only
    # unique within one agent's run, and some models leave them blank.
    tool_spans: dict[tuple[str | None, str], list[str]] = field(default_factory=dict)
    agents: dict[str, dict[str, Any]] = field(default_factory=dict)
    # How it ended, when the run raised: (status, error, reason).
    outcome: tuple[str, str | None, str | None] | None = None
    dropped: int = 0
    # What model calls that aren't stored (past MAX_SPANS) used.
    unstored: list[float] = field(default_factory=lambda: [0, 0, 0, 0.0])
    # Steps that have started and not ended.
    open: int = 0
    ended: bool = False
    pid: int = field(default_factory=os.getpid)
    # The writer's: when it last wrote this trace, and to which file.
    beat: float = 0.0
    epoch: int = -1

    # ---- steps ---------------------------------------------------------

    def current(self) -> SpanRecord | None:
        """The innermost step that is running here."""
        return self.spans.get(_state.parent_var.get() or "")

    def add(self, span: SpanRecord) -> SpanRecord | None:
        if len(self.spans) >= MAX_SPANS:
            self.dropped += 1
            return None
        parent = self.spans.get(span.parent_id or "")
        if span.kind == "agent":
            span.agent_id = span.span_id
        elif parent is not None:
            span.agent_id = parent.agent_id
        if span.ended_at is None:
            self.open += 1
        self.spans[span.span_id] = span
        if span.parent_id is None and self.root_id is None:
            self.root_id = span.span_id
        return span

    def start(
        self, name: str, attrs: dict[str, Any], *, kind: str | None = None, span_id: str | None = None
    ) -> SpanRecord | None:
        """Begin a step under the current one. ``None`` when the trace
        has all the steps it may have."""
        kind = kind if kind is not None else _KINDS.get(name, "span")
        label = name
        if kind == "agent":
            label = str(attrs.get("gen_ai.agent.name") or name)
            label = "agent" if label == "loom.run" else label
        elif kind == "turn":
            label = f"turn {attrs.get('turn', '')}".strip()
        elif kind == "model" and name in _KINDS:
            label = f"chat {attrs.get('model', '')}".strip()
        elif kind == "tool":
            label = str(attrs.get("tool") or "tool")
        elif kind == "step":
            label = str(attrs.get("step") or "step")
        span = self.add(SpanRecord(
            span_id=span_id if span_id is not None else new_id()[:16],
            parent_id=_state.parent_var.get(),
            name=label,
            kind=kind,
            started_at=time.time(),
            attributes=self.content.attributes(attrs),
        ))
        if span is not None and kind == "tool":
            key = (span.agent_id, str(attrs.get("call_id") or ""))
            self.tool_spans.setdefault(key, []).append(span.span_id)
        return span

    def end(self, span: SpanRecord, exc: BaseException | None = None) -> None:
        """The step is over; ``exc`` is what it raised."""
        if span.ended_at is None:
            self.open -= 1
        if exc is not None:
            self.fail(span, exc)
        if span.call is not None:
            span.call.stop()
        span.close()
        if self.ended and self.open <= 0:
            # It outlived its trace (a run started in the background,
            # fact extraction): write the trace again, now complete.
            self.recorder.finish(self)

    def fail(self, span: SpanRecord, exc: BaseException) -> None:
        status, reason = outcome_of(exc)
        span.status = status
        if status == "error":
            span.error = self.content.error(exc)
            # Only on the innermost step it passed through.
            if not all(self._known(leaf) for leaf in _leaves(exc)):
                self.trace_back(span, exc)
        elif status == "paused" and span.kind in ("agent", "step"):
            span.put(requests=self.content.data([r for leaf in _leaves(exc) for r in leaf.requests]))  # type: ignore[attr-defined]
        elif status == "interrupted":
            span.error = CANCELLED if reason in ("cancelled", "stream_closed") else type(exc).__name__
            span.attributes.setdefault("interruption_reason", reason)
        span.rev += 1

    def _known(self, exc: BaseException) -> bool:
        return getattr(exc, _MARK, None) == self.trace_id

    def trace_back(self, span: SpanRecord, exc: BaseException) -> None:
        for leaf in _leaves(exc):
            try:
                setattr(leaf, _MARK, self.trace_id)
            except Exception:  # noqa: BLE001 — a class that takes no attributes
                pass
        text = self.content.traceback(exc)
        if text is not None:
            span.put(traceback=text)

    def event(self, name: str, *, at: float, content: dict[str, Any], status: str = "ok") -> None:
        """A point-in-time step (a guardrail hit, an error, ...) under
        the current one."""
        self.add(SpanRecord(
            span_id=new_id()[:16],
            parent_id=_state.parent_var.get(),
            name=name,
            kind="event",
            started_at=at,
            ended_at=at,
            duration_ms=0.0,
            status=status,
            content=content,
        ))

    def stopped(self, reason: str, why: str) -> None:
        """Whatever is still going ends here (the process is exiting)."""
        if not self.ended:
            self.outcome = ("interrupted", None, reason)
        for span in list(self.spans.values()):
            if span.ended_at is None:
                span.status, span.error = "interrupted", why
                span.close()
        self.open = 0

    def changed(self) -> bool:
        """Whether there are steps the writer hasn't written."""
        return any(span.rev != span.saved for span in list(self.spans.values()))

    def failed(self, exc: BaseException) -> None:
        """The run raised ``exc``: a timeout or a cancellation ends it
        outside its own step."""
        status, reason = outcome_of(exc)
        self.outcome = (status, self.content.error(exc) if status == "error" else None, reason)

    # ---- the trace's row -----------------------------------------------

    def row(self, *, running: bool) -> dict[str, Any]:
        root = self.spans.get(self.root_id or "")
        attrs = root.attributes if root is not None else {}
        content = root.content if root is not None else {}
        error = root.error if root is not None and root.status == "error" else None
        reason = attrs.get("interruption_reason")
        if running:
            status = "running"
        elif self.outcome is not None:
            status, error, stopped_by = self.outcome
            reason = reason or stopped_by
        elif attrs.get("paused"):
            status = "paused"
        elif root is not None and root.status == "error":
            status = "error"
        elif attrs.get("interrupted") or (root is not None and root.status == "interrupted"):
            status = "interrupted"
        else:
            status = "ok"
        tokens_in, tokens_out, cached, cost = self.totals(final=not running)
        spans = list(self.spans.values())
        model = attrs.get("model")
        if model is None:
            model = next(
                (s.attributes.get("model") for s in spans if s.kind == "model" and not s.extra), None
            )
        metadata = self.metadata
        if self.dropped:
            metadata = {**metadata, "studio.dropped_spans": self.dropped}
        ended = root is not None and not running
        return {
            "trace_id": self.trace_id,
            "project": self.project,
            "kind": root.kind if root is not None else "agent",
            "name": root.name if root is not None else None,
            "agent_key": attrs.get("agent_key"),
            "agent_version": None,
            "run_id": root.run_id if root is not None else None,
            "user_id": attrs.get("user_id"),
            "session_id": attrs.get("session_id"),
            "input": _preview(content.get("input")),
            "output": _preview(content.get("output")),
            "status": status,
            "error": error,
            "interruption_reason": reason,
            "model": model,
            "started_at": root.started_at if root is not None else time.time(),
            "ended_at": root.ended_at if root is not None and ended else None,
            "duration_ms": root.duration_ms if root is not None and ended else None,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": cost,
            "tags": self.tags,
            "metadata": metadata,
            "experiment_id": self.experiment_id,
            "case_key": self.case_key,
            "cached_tokens": cached,
            "tool_errors": sum(1 for s in spans if s.kind == "tool" and s.status == "error"),
            "steps": len(spans),
            "heartbeat_at": time.time(),
        }

    def totals(self, *, final: bool = False) -> tuple[int, int, int, float]:
        """``(input tokens, output tokens, cached tokens, cost)`` of this
        trace: what its model calls used, each counted once.

        An agent's own result may know of calls no step shows (a custom
        architecture that calls the model itself), and steps may show
        calls the result leaves out (a run that failed has no result; an
        agent called from a plain tool isn't in its caller's). So an
        agent run counts as the larger of the two, less what a resumed
        run brought along from before. With ``final``, agent runs that
        have no result get their steps' sum."""
        total = [0, 0, 0, 0.0]
        # Per step: its calls, those outside agents' results, replays.
        sums: dict[str, tuple[list[float], list[float], list[float]]] = {}
        # A parent is always added before its children.
        for span in reversed(list(self.spans.values())):
            own = sums.pop(span.span_id, None)
            if span.usage is not None:
                own = own if own is not None else _nothing()
                _add(own[2 if span.replayed else 1 if span.extra else 0], _numbers(span.usage))
            if span.reported is not None:
                own = own if own is not None else _nothing()
                known = _numbers(span.reported)
                if span.restored is not None:
                    known = [a - b for a, b in zip(known, _numbers(span.restored), strict=True)]
                known = [a - b for a, b in zip(known, own[2], strict=True)]
                own[0][:] = [max(a, b) for a, b in zip(own[0], known, strict=True)]
            elif final and span.kind == "agent" and own is not None and "tokens_in" not in span.attributes:
                span.note(tokens_in=int(own[0][0]), tokens_out=int(own[0][1]), cost_usd=own[0][3])
            if own is None:
                continue
            if span.parent_id is not None and span.parent_id in self.spans:
                above = sums.setdefault(span.parent_id, _nothing())
                for mine, theirs in zip(above, own, strict=True):
                    _add(mine, theirs)
            else:
                _add(total, own[0])
                _add(total, own[1])
        if self.dropped:
            stored = list(self.unstored)
            for span in list(self.spans.values()):
                if span.usage is not None and not span.replayed:
                    _add(stored, _numbers(span.usage))
            total = [max(a, b) for a, b in zip(total, stored, strict=True)]
        return int(total[0]), int(total[1]), int(total[2]), float(total[3])


class ModelStep:
    """One model call being recorded. What a run hands it can't fail."""

    __slots__ = ("state", "span", "_t0", "_text", "_thoughts", "_done", "_ran")

    def __init__(self, state: TraceState, span: SpanRecord | None) -> None:
        self.state = state
        self.span = span
        self._t0 = time.perf_counter()
        self._text: list[str] = []
        self._thoughts: list[str] = []
        self._done = False
        self._ran: bool | None = None
        if span is not None:
            span.call = self

    def track(self, fn: Any) -> Any:
        """``fn``, noting whether it is called: a journaled runtime
        returns an earlier run's reply without asking the model."""
        self._ran = False

        def tracked(*args: Any, **kwargs: Any) -> Any:
            self._ran = True
            return fn(*args, **kwargs)

        return tracked

    def sent(self, messages: Sequence[Any], settings: dict[str, Any]) -> None:
        span = self.span
        if span is None:
            return
        try:
            span.put(**self.state.content.messages(messages))
            if settings := {k: v for k, v in settings.items() if v is not None}:
                span.note(settings=settings)
        except Exception as exc:  # noqa: BLE001 — recording must never break a run
            self.state.recorder.skipped("model", "a model call", exc)

    def chunk(self, chunk: Any) -> None:
        """A piece of a streamed reply."""
        kind = getattr(chunk, "kind", None)
        if kind == "finish":
            if isinstance(getattr(chunk, "usage", None), Usage) and self.span is not None:
                self.span.usage = chunk.usage  # kept if the caller never calls ``done``
            return
        if self.span is not None and "ttft_ms" not in self.span.attributes:
            self.span.note(ttft_ms=round((time.perf_counter() - self._t0) * 1000.0, 1))
        text = getattr(chunk, "text", None)
        if text:
            (self._thoughts if kind == "thinking" else self._text).append(text)

    def restart(self) -> None:
        """The attempt failed; what came of its reply is void."""
        self._text.clear()
        self._thoughts.clear()
        if self.span is not None:
            self.span.attributes.pop("ttft_ms", None)

    def thinking(self, text: str) -> None:
        self._thoughts.append(text)

    def done(self, *, text: str | None = None, tool_calls: Sequence[Any] = (), usage: Any = None) -> None:
        """The reply. Without ``text``, what :meth:`chunk` was given."""
        self._done = True
        used = usage if isinstance(usage, Usage) else self.span.usage if self.span is not None else None
        if self.span is None:
            if used is not None and self._ran is not False:
                _add(self.state.unstored, _numbers(used))
            return
        try:
            content = self.state.content
            reply: dict[str, Any] = {"reply": content.text(text if text is not None else "".join(self._text))}
            if tool_calls:
                reply["tool_calls"] = content.calls(tool_calls)
            if self._thoughts:
                reply["reasoning"] = content.text("".join(self._thoughts))
            self.span.put(**reply)
            if self._ran is False:
                self.span.replayed = True
                self.span.attributes["replayed"] = True
            if used is not None:
                self.span.spent(used)
        except Exception as exc:  # noqa: BLE001
            self.state.recorder.skipped("model", "a model call", exc)

    def stop(self) -> None:
        """The step ended. If it did so before the reply was complete,
        keep the part that came."""
        if self._done or self.span is None:
            return
        self._done = True
        content = self.state.content
        if self._text:
            self.span.put(reply=content.text("".join(self._text)))
        if self._thoughts:
            self.span.put(reasoning=content.text("".join(self._thoughts)))
        if self.span.usage is not None:
            self.span.spent(self.span.usage)


def _nothing() -> tuple[list[float], list[float], list[float]]:
    return [0, 0, 0, 0.0], [0, 0, 0, 0.0], [0, 0, 0, 0.0]


def _numbers(usage: Usage) -> list[float]:
    return [usage.input_tokens, usage.output_tokens, usage.cached_input_tokens, usage.cost_usd]


def _add(to: list[float], more: Sequence[float]) -> None:
    for i, value in enumerate(more):
        to[i] += value


def _preview(value: Any) -> str | None:
    if value is None:
        return None
    text = value if isinstance(value, str) else str(value)
    return text[:2000]
