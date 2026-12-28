"""Recording: turn a run's spans, events and model calls into a trace.

Three inputs build a trace:

* **Spans** from loomflow's telemetry. :class:`StudioTelemetry` is a
  telemetry sink; for a recorded run the agent's telemetry is
  composed with it (``MultiTelemetry``), so the run, its turns, model
  calls, tool calls and workflow steps arrive with their timing and
  attributes, and nesting comes from the context.
* **Events** the run emits (:meth:`Recorder.on_event`): the final
  result, guardrail hits, architecture progress, errors.
* **Calls** from the places that know more than a span says
  (:mod:`._hooks`): the messages sent and the reply, a tool call's
  arguments and result, a workflow step's input. These never travel on
  spans, so they never reach an OpenTelemetry exporter.

A trace is kept in memory (:mod:`._trace`) and written by one
background thread (:mod:`._writer`): while it runs, the steps that
started or ended, a couple of times a second; when it ends, the rest.
Text is redacted and cut first (:mod:`._content`).

Recording never breaks a run. What goes wrong here is logged once and
the run goes on.
"""

from __future__ import annotations

import logging
import random
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any

from ..core.types import Event, EventKind, Span, Usage
from ..observability.tracing import _SPAN_CTX_KEY
from . import _catalog, _state
from ._content import MAX_MESSAGES, MAX_TEXT, Content
from ._trace import MAX_SPANS, SpanRecord, TraceState, new_id
from ._writer import Writer

__all__ = ["MAX_MESSAGES", "MAX_SPANS", "MAX_TEXT", "Recorder", "SpanRecord", "StudioTelemetry", "TraceState"]

_LOG = logging.getLogger("loomflow.studio")


class StudioTelemetry:
    """The telemetry sink that feeds spans into the current trace.

    Outside a recorded run it does nothing. It keeps its own parent
    linkage (``parent_var``), so it agrees with itself whether it is
    used alone or composed with other sinks.
    """

    # MultiTelemetry hands composed spans their shared ids.
    _accepts_span_ctx: bool = True

    def __init__(self, recorder: Recorder) -> None:
        self._recorder = recorder

    @asynccontextmanager
    async def trace(self, name: str, **attrs: Any) -> AsyncIterator[Span]:
        span_ctx = attrs.pop(_SPAN_CTX_KEY, None)
        span_id = str(span_ctx[1]) if span_ctx else new_id()[:16]
        clean = {k: v for k, v in attrs.items() if v is not None}
        state = _state.trace_var.get()
        handle = Span(
            name=name,
            trace_id=state.trace_id if state is not None else new_id(),
            span_id=span_id,
            attributes=dict(clean),
        )
        record = None
        if state is not None:
            try:
                record = state.start(name, clean, span_id=span_id)
            except Exception as exc:  # noqa: BLE001 — recording must never break a run
                self._recorder.skipped("span", "a step", exc)
        if state is None or record is None:
            yield handle
            return
        if record.kind == "agent":
            run = _state.run_var.get()
            if run is not None and run.span is None:
                run.span = record
        token = _state.parent_var.set(span_id)
        failure: BaseException | None = None
        try:
            yield handle
        except BaseException as exc:  # a cancelled step is recorded too
            failure = exc
            raise
        finally:
            _state.reset(_state.parent_var, token)
            try:
                self._close(state, record, handle, failure)
            except Exception as exc:  # noqa: BLE001
                self._recorder.skipped("span", "a step", exc)

    @staticmethod
    def _close(
        state: TraceState, record: SpanRecord, handle: Span, failure: BaseException | None
    ) -> None:
        record.attributes.update(state.content.attributes(handle.attributes))
        if record.kind == "model":
            if record.usage is not None:
                record.spent(record.usage)  # the span's own counts mean something else
            elif "gen_ai.usage.input_tokens" in record.attributes:
                record.spent(_usage_of(record.attributes))
        error_type = record.attributes.get("error.type")
        if error_type and record.status == "ok" and failure is None:
            record.status, record.error = "error", str(error_type)
        state.end(record, failure)

    async def emit_metric(self, name: str, value: float, **attrs: Any) -> None:
        return None


def _usage_of(attributes: Mapping[str, Any]) -> Usage:
    """A model span's usage from its ``gen_ai.*`` attributes, whose
    input tokens include the cached ones."""
    cached = int(attributes.get("gen_ai.usage.cache_read.input_tokens") or 0)
    written = int(attributes.get("gen_ai.usage.cache_write.input_tokens") or 0)
    return Usage(
        input_tokens=max(0, int(attributes.get("gen_ai.usage.input_tokens") or 0) - cached - written),
        cached_input_tokens=cached,
        cache_write_tokens=written,
        output_tokens=int(attributes.get("gen_ai.usage.output_tokens") or 0),
        cost_usd=float(attributes.get("cost_usd") or 0.0),
    )


class Recorder:
    """Records traces into one Studio database (one per file per
    process; see :func:`loomflow.studio.enable`). Making one doesn't
    touch the file: the writer thread opens it."""

    def __init__(self, settings: _state.Settings) -> None:
        self.settings = settings
        self.writer = Writer(settings.path, keep_days=lambda: self.settings.keep_days)
        self.sink = StudioTelemetry(self)
        self.content = self._new_content()
        # Definitions as they are stored, by fingerprint.
        self._definitions: dict[str, dict[str, Any]] = {}

    def configure(self, settings: _state.Settings) -> None:
        if settings != self.settings:
            self.settings = settings
            self.content = self._new_content()
            self._definitions = {}

    def _new_content(self) -> Content:
        return Content(
            capture=self.settings.capture_content, redact=self.settings.redact, warn=self.writer.warn_once
        )

    @property
    def path(self) -> Any:
        return self.settings.path

    def skipped(self, key: str, what: str, exc: BaseException) -> None:
        # The type only: a message may quote what was being recorded.
        self.writer.warn_once(key, f"Studio skipped {what} it couldn't record ({type(exc).__name__}).")
        _LOG.debug("Studio skipped %s", what, exc_info=exc)

    # ---- traces --------------------------------------------------------

    def sampled(self) -> bool:
        rate = self.settings.sample_rate
        return rate >= 1.0 or (rate > 0.0 and random.random() < rate)

    def new_trace(self) -> TraceState:
        scope = _state.scope_var.get()
        content = self._new_content()
        project = (
            (scope.project if scope is not None else None)
            or self.settings.project
            or _state.default_project()
        )
        return TraceState(
            recorder=self,
            trace_id=new_id(),
            project=project,
            tags=[content.label(t) or "" for t in scope.tags] if scope is not None else [],
            metadata=self._metadata(scope.metadata, content) if scope is not None else {},
            content=content,
            experiment_id=scope.experiment_id if scope is not None else None,
            case_key=scope.case_key if scope is not None else None,
        )

    @staticmethod
    def _metadata(given: dict[str, Any], content: Content) -> dict[str, Any]:
        kept: dict[str, Any] = content.labels(given) if given else {}
        if "eval.trial" in given:  # ours: the store looks runs up by it
            if content.redact is not None:
                kept = content.labels({k: v for k, v in given.items() if k != "eval.trial"})
            kept["eval.trial"] = given["eval.trial"]
        return kept

    def start(self, state: TraceState) -> None:
        """The trace knows whose run it is: write it as it goes."""
        self.writer.watch(state)

    def finish(self, state: TraceState) -> None:
        """Queue the finished trace for writing."""
        state.ended = True
        self.writer.finish(state)

    def definition(self, record: dict[str, Any]) -> dict[str, Any]:
        """A catalog record as it may be stored."""
        content = self.content
        if content.capture and content.redact is None:
            return record
        key = record["key"] + record["fingerprint"]
        known = self._definitions.get(key)
        if known is None:
            known = _catalog.scrubbed(record, content)
            if len(self._definitions) >= 500:
                self._definitions.clear()
            self._definitions[key] = known
        return known

    # ---- what runs report ----------------------------------------------

    async def agent_started(self, agent: Any, run_ctx: Any, prompt: str) -> None:
        state = _state.trace_var.get()
        span = state.current() if state is not None else None
        if state is None or span is None or span.kind != "agent":
            return
        record = self.definition(await _catalog.describe_agent(agent))
        state.agents[record["key"] + record["fingerprint"]] = record
        content = state.content
        span.name = record["name"]
        span.run_id = run_ctx.run_id
        span.note(
            agent_key=record["key"],
            fingerprint=record["fingerprint"],
            user_id=content.label(run_ctx.user_id),
            session_id=content.session(run_ctx.session_id),
            run_id=run_ctx.run_id,
        )
        span.put(input=content.text(prompt))
        if span.span_id == state.root_id:
            self.start(state)

    def on_event(self, event: Event) -> None:
        state = _state.trace_var.get()
        if state is None or event.kind == EventKind.MODEL_CHUNK:
            return
        try:
            self._on_event(state, event)
        except Exception as exc:  # noqa: BLE001 — recording must never break a run
            self.skipped("event", "an event", exc)

    def _on_event(self, state: TraceState, event: Event) -> None:
        kind, payload, content = event.kind, event.payload, state.content
        current = state.current()
        at = event.at.timestamp()
        if kind == EventKind.STARTED or kind.value.startswith("workflow"):
            return
        if kind == EventKind.COMPLETED:
            result = payload.get("result")
            if current is not None and current.kind == "agent" and isinstance(result, Mapping):
                self._completed(state, current, result)
        elif kind == EventKind.TOOL_CALL or kind == EventKind.TOOL_RESULT:
            self._tool_event(state, event, current, at)
        elif kind == EventKind.ERROR:
            state.event(
                f"error: {payload.get('type', 'Error')}",
                at=at,
                content={"message": content.text(payload.get("message"))},
                status="error",
            )
        elif kind == EventKind.ARCHITECTURE_EVENT:
            name = str(payload.get("name") or "event")
            data = {k: v for k, v in payload.items() if k != "name"}
            if name == "guardrail.triggered":
                name = f"guardrail {data.get('guard') or ''}".strip()
            state.event(name, at=at, content={"data": content.data(data)})
        else:
            state.event(kind.value.replace("_", " "), at=at, content={"data": content.data(payload)})

    @staticmethod
    def _completed(state: TraceState, span: SpanRecord, result: Mapping[str, Any]) -> None:
        content = state.content
        span.put(output=content.text(result.get("output")))
        if result.get("parsed") is not None:
            span.put(parsed=content.data(result.get("parsed")))
        total = Usage(
            input_tokens=int(result.get("tokens_in") or 0),
            output_tokens=int(result.get("tokens_out") or 0),
            cached_input_tokens=int(result.get("cached_tokens_in") or 0),
            cost_usd=float(result.get("cost_usd") or 0.0),
        )
        span.reported = total
        before = span.restored or Usage()  # a resumed run's result starts from these
        reason = result.get("interruption_reason")
        span.note(
            turns=result.get("turns"),
            tokens_in=max(0, total.input_tokens - before.input_tokens),
            tokens_out=max(0, total.output_tokens - before.output_tokens),
            cached_tokens_in=max(0, total.cached_input_tokens - before.cached_input_tokens),
            cost_usd=max(0.0, total.cost_usd - before.cost_usd),
            interrupted=result.get("interrupted"),
            interruption_reason=content.label(reason),
        )

    @staticmethod
    def _tool_event(state: TraceState, event: Event, current: SpanRecord | None, at: float) -> None:
        """A tool call's event. Its step has it all from the dispatcher
        already; what's left are calls refused before they became a
        step, and custom loops that run tools themselves."""
        payload, content = event.payload, state.content
        is_call = event.kind == EventKind.TOOL_CALL
        about = payload.get("call" if is_call else "result") or {}
        call_id = str(about.get("id" if is_call else "call_id") or "")
        agent_id = current.agent_id if current is not None else None
        if is_call:
            body = {"args": content.data(about.get("args"))}
        else:
            body = result_content(content, about)
        steps = state.tool_spans.get((agent_id, call_id))
        if steps:
            missing = "args" if is_call else "result"
            for span_id in steps:
                span = state.spans[span_id]
                if missing not in span.content:
                    span.put(**body)
                    if about.get("denied"):
                        span.status = "denied"
                    break
            return
        agent = state.spans.get(agent_id or "")
        if agent is not None and content.session(event.session_id) != agent.attributes.get("session_id"):
            return  # a sub-agent's event, passed on: it was recorded there
        state.event(f"tool call {about.get('tool')}" if is_call else "tool result", at=at, content=body)

    # ---- content (used by the eval harness hooks) ----------------------

    def text(self, value: Any) -> str | None:
        """``value`` as kept text: redacted, capped, or ``None`` when
        content capture is off."""
        return self.content.text(value)

    def data(self, value: Any) -> Any:
        """A JSON-safe copy of ``value`` with its strings kept as
        :meth:`text` keeps them."""
        return self.content.data(value)

    # ---- writing -------------------------------------------------------

    def submit(self, op: tuple[Any, ...]) -> None:
        """Queue a write (see :class:`._writer.Writer`)."""
        self.writer.submit(op)

    def flush(self, timeout: float = 5.0) -> bool:  # noqa: ASYNC109 — blocking by design
        """Wait until everything recorded so far is written. Returns
        ``False`` if ``timeout`` seconds pass first."""
        return self.writer.flush(timeout)

    def close(self, timeout: float = 5.0) -> None:  # noqa: ASYNC109 — blocking by design
        """Write what's queued, then stop the writer and close its
        connection."""
        self.writer.close(timeout)


def result_content(content: Content, result: Any) -> dict[str, Any]:
    def get(name: str) -> Any:
        return result.get(name) if isinstance(result, Mapping) else getattr(result, name, None)

    error = get("error")
    return {
        "result": content.data(get("output")),
        "error": content.text(error) if content.capture or error is None else content.error_text(error),
        "denied": bool(get("denied")),
        "reason": content.text(get("reason")),
    }


def tap(recorder: Recorder, emit: Callable[[Event], Awaitable[None]]) -> Callable[[Event], Awaitable[None]]:
    """``emit`` that also records each event. A sub-agent's events pass
    through its own run and then its caller's: recorded once."""

    async def recording_emit(event: Event) -> None:
        if event.kind != EventKind.MODEL_CHUNK and _seen.get(id(event)) is not event:
            _seen[id(event)] = event
            recorder.on_event(event)
        await emit(event)

    return recording_emit


# Events recorded already, for as long as somebody holds them.
_seen: weakref.WeakValueDictionary[int, Event] = weakref.WeakValueDictionary()
