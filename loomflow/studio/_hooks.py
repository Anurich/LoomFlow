"""The seams loomflow's core calls. Each is a no-op unless Studio is
recording the current run, at the cost of one context-variable read,
and none of them raises: recording must never break a run.

* :func:`agent_run` / :func:`workflow_run` wrap a run: the first one
  in a call chain starts a trace (when Studio is on and the trace is
  sampled); runs inside it become part of it.
* :func:`compose` adds Studio's telemetry sink to a run's telemetry.
* :func:`tap` records the events a run emits.
* The rest add what spans and events don't carry to the step that is
  running: the agent's definition, a model call's messages, settings
  and reply (:func:`model_started`), a tool call's arguments and
  result, a workflow step's input and output, retries and tracebacks.
* :func:`model_step` records a model call that has no telemetry span
  of its own (a summary, a judge, a moderation check).
* The ``experiment_*`` functions record an eval harness run.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..core.types import Event, EventKind, Usage
from . import _state

if TYPE_CHECKING:
    from ._trace import ModelStep, SpanRecord, TraceState

Emit = Callable[[Event], Awaitable[None]]


def _skipped(state: TraceState, what: str, exc: BaseException) -> None:
    state.recorder.skipped(what, what, exc)


@asynccontextmanager
async def _trace_root() -> AsyncIterator[Any]:
    """Start a trace unless one is running (or suppressed) already;
    yield its state when this call owns it, else ``None``."""
    if _state.trace_var.get() is not None or _state.suppress_var.get():
        yield None
        return
    state = None
    sampled = True
    try:
        recorder = _state.active_recorder()
        if recorder is not None:
            sampled = recorder.sampled()
            state = recorder.new_trace() if sampled else None
    except Exception as exc:  # noqa: BLE001 — a path that can't be resolved, ...
        _state.warn_once(f"Studio can't record: {type(exc).__name__}: {exc}")
    if state is None:
        if sampled:
            yield None
            return
        token = _state.suppress_var.set(True)
        try:
            yield None
        finally:
            _state.reset(_state.suppress_var, token)
        return
    trace_token = _state.trace_var.set(state)
    parent_token = _state.parent_var.set(None)
    try:
        yield state
    except BaseException as exc:
        try:
            state.failed(exc)
        except Exception as problem:  # noqa: BLE001
            _skipped(state, "how a run ended", problem)
        raise
    finally:
        _state.reset(_state.parent_var, parent_token)
        _state.reset(_state.trace_var, trace_token)
        try:
            state.recorder.finish(state)
        except Exception as problem:  # noqa: BLE001 — recording must never break a run
            _skipped(state, "a finished run", problem)


_NOTHING: contextlib.AbstractAsyncContextManager[Any] = contextlib.nullcontext()


def agent_run() -> contextlib.AbstractAsyncContextManager[Any]:
    """Around one ``Agent`` run (``_loop_guarded``). With nothing to
    record (the default) it's a shared no-op context: the hot path."""
    if (
        _state.trace_var.get() is None
        and not _state.suppress_var.get()
        and _state.current_settings() is None
    ):
        return _NOTHING
    return _agent_run()


@asynccontextmanager
async def _agent_run() -> AsyncIterator[None]:
    async with _trace_root():
        state = _state.trace_var.get()
        if state is None:
            yield
            return
        run = _state.Run()
        token = _state.run_var.set(run)
        try:
            yield
        except Exception as exc:
            # A timeout: the run was cancelled, then raised RunTimeout.
            span = run.span
            if span is not None and span.status == "interrupted":
                span.status, span.error = "error", state.content.error(exc)
                span.attributes.pop("interruption_reason", None)
                span.rev += 1
            raise
        finally:
            _state.reset(_state.run_var, token)


def compose(telemetry: Any) -> Any:
    """``telemetry`` with Studio's sink added, while recording."""
    state = _state.trace_var.get()
    if state is None:
        return telemetry
    from ..observability.tracing import MultiTelemetry, NoTelemetry

    sink = state.recorder.sink
    if telemetry is None or isinstance(telemetry, NoTelemetry):
        return sink
    return MultiTelemetry([telemetry, sink])


def tap(emit: Emit) -> Emit:
    state = _state.trace_var.get()
    if state is None:
        return emit
    from ._recorder import tap as _tap

    return _tap(state.recorder, emit)


async def agent_started(agent: Any, run_ctx: Any, prompt: str) -> None:
    state = _state.trace_var.get()
    if state is not None:
        try:
            await state.recorder.agent_started(agent, run_ctx, prompt)
        except Exception as exc:  # noqa: BLE001
            _skipped(state, "an agent's definition", exc)


def agent_restored(usage: Usage) -> None:
    """The run continues from a checkpoint: ``usage`` was spent before,
    by the run (and trace) that wrote it."""
    span = _current("agent")
    if span is not None:
        span.restored = usage
        span.note(resumed=True)


# ---------------------------------------------------------------------------
# The step that is running
# ---------------------------------------------------------------------------


def _current(*kinds: str) -> SpanRecord | None:
    """The step running here, if it is one of ``kinds``."""
    state = _state.trace_var.get()
    span = state.current() if state is not None else None
    return span if span is not None and span.kind in kinds else None


def _put(what: str, *kinds: str, **content: Callable[[Any], Any]) -> SpanRecord | None:
    """Add content to the step running here, if it is one of ``kinds``:
    each value is computed from the trace's content settings."""
    span = _current(*kinds)
    state = _state.trace_var.get()
    if span is None or state is None:
        return None
    try:
        span.put(**{key: make(state.content) for key, make in content.items()})
    except Exception as exc:  # noqa: BLE001
        _skipped(state, what, exc)
    return span


def raised(exc: BaseException) -> None:
    """A tool raised ``exc``, which is about to become an error for the
    model to read: keep the traceback."""
    span = _current("tool")
    state = _state.trace_var.get()
    if span is not None and state is not None:
        try:
            state.trace_back(span, exc)
        except Exception as problem:  # noqa: BLE001
            _skipped(state, "a traceback", problem)


def retrying(exc: BaseException, model: str | None = None) -> None:
    """The model call or workflow step running here failed with ``exc``
    and is tried again (``model``: by the next model in a chain, after
    this one failed)."""
    span = _current("model", "step")
    state = _state.trace_var.get()
    if span is not None and state is not None:
        try:
            error = state.content.error(exc)
            span.retrying(f"{model}: {error}" if model else error)
            if span.call is not None:
                span.call.restart()
        except Exception as problem:  # noqa: BLE001
            _skipped(state, "a retry", problem)


# ---------------------------------------------------------------------------
# Model calls
# ---------------------------------------------------------------------------


class _Off:
    """What :func:`model_started` returns when nothing is recorded."""

    __slots__ = ()

    def __enter__(self) -> _Off:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def track(self, fn: Any) -> Any:
        return fn

    def chunk(self, chunk: Any) -> None:
        return None

    def done(self, *, text: str | None = None, tool_calls: Sequence[Any] = (), usage: Any = None) -> None:
        return None


_OFF = _Off()


def model_started(messages: Sequence[Any], **settings: Any) -> ModelStep | _Off:
    """The model call whose telemetry span was just opened: what is
    sent. Report the reply with ``chunk`` (streamed) and ``done``."""
    state = _state.trace_var.get()
    if state is None:
        return _OFF
    from ._trace import ModelStep

    step = ModelStep(state, _current("model"))
    step.sent(messages, _settings(settings))
    return step


def _settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in settings.items() if v is not None}
    schema = out.get("output_schema")
    if schema is not None:
        out["output_schema"] = getattr(schema, "__name__", None) or type(schema).__name__
    return out


@contextlib.contextmanager
def _model_step(
    state: TraceState, name: str, model: Any, messages: Sequence[Any], attrs: dict[str, Any],
    extra: bool, settings: dict[str, Any],
) -> Iterator[ModelStep]:
    from ._trace import ModelStep

    span = None
    try:
        attrs = {"model": getattr(model, "name", None), **attrs}
        span = state.start(name, {k: v for k, v in attrs.items() if v is not None}, kind="model")
        if span is not None:
            span.extra = extra
            if extra:
                span.note(outside_result=True)
    except Exception as exc:  # noqa: BLE001
        _skipped(state, "a model call", exc)
    step = ModelStep(state, span)
    step.sent(messages, settings)
    if span is None:
        yield step
        return
    token = _state.parent_var.set(span.span_id)
    failure: BaseException | None = None
    try:
        yield step
    except BaseException as exc:
        failure = exc
        raise
    finally:
        _state.reset(_state.parent_var, token)
        try:
            state.end(span, failure)
        except Exception as problem:  # noqa: BLE001
            _skipped(state, "a model call", problem)


def model_step(
    purpose: str, model: Any, messages: Sequence[Any], *, extra: bool = False, **settings: Any
) -> contextlib.AbstractContextManager[ModelStep | _Off]:
    """Around a model call without a telemetry span of its own, made
    for ``purpose`` (the step's name). ``extra``: the call isn't in the
    ``RunResult`` totals of the agent it is made for (its step says so:
    ``outside_result``)."""
    state = _state.trace_var.get()
    if state is None:
        return _OFF
    return _model_step(state, purpose, model, messages, {"purpose": purpose}, extra, _settings(settings))


def text_call(
    step_name: str, model: Any, messages: Sequence[Any], **settings: Any
) -> contextlib.AbstractContextManager[ModelStep | _Off]:
    """Around an architecture's one-shot model call ``step_name``."""
    state = _state.trace_var.get()
    if state is None:
        return _OFF
    name = f"chat {getattr(model, 'name', None) or ''}".strip()
    return _model_step(state, name, model, messages, {"purpose": step_name}, False, _settings(settings))


@contextlib.contextmanager
def judge_step(run_id: str | None, name: str, model: Any, messages: Sequence[Any]) -> Iterator[ModelStep | _Off]:
    """Around a judge's model call about the finished run ``run_id``. It
    is stored with that run's steps; its cost is the eval's, so the
    run's own totals don't include it (``after_run`` marks it)."""
    if _state.trace_var.get() is not None:
        with model_step(name, model, messages) as step:
            yield step
        return
    state = None
    if run_id:
        try:
            recorder = _state.active_recorder()
            state = recorder.new_trace() if recorder is not None else None
        except Exception as exc:  # noqa: BLE001
            _state.warn_once(f"Studio can't record a judge: {type(exc).__name__}")
    if state is None:
        yield _OFF
        return
    attrs = {"purpose": name, "after_run": True}
    try:
        with _model_step(state, name, model, messages, attrs, True, {}) as step:
            yield step
    finally:
        for span in state.spans.values():
            state.recorder.submit(("late_step", run_id, span.row()))


def request_sent(kwargs: Mapping[str, Any]) -> None:
    """An adapter's final request: the settings that really go out
    (some are dropped or renamed for some models)."""
    span = _current("model")
    if span is None:
        return
    settings = dict(span.attributes.get("settings") or {})
    settings.pop("effort", None)  # what was asked for; below is what is sent
    output = kwargs.get("output_config")
    sent = {
        "temperature": kwargs.get("temperature"),
        "max_tokens": kwargs.get("max_tokens") or kwargs.get("max_completion_tokens"),
        "effort": kwargs.get("reasoning_effort")
        or (output.get("effort") if isinstance(output, Mapping) else None),
        "thinking": kwargs.get("thinking"),
        "tool_choice": kwargs.get("tool_choice"),
    }
    # An SDK's "not given" marker isn't a setting.
    plain = (str, int, float, dict)
    settings.update({k: v for k, v in sent.items() if isinstance(v, plain)})
    if settings or "settings" in span.attributes:
        span.note(settings=settings)


def drained(chunk: Any) -> None:
    """A piece of a streamed reply that is collected into a whole one:
    the caller sees no pieces, so no thinking and no first token."""
    span = _current("model")
    if span is not None and span.call is not None:
        span.call.chunk(chunk)


def thinking(text: str) -> None:
    """Thinking text of a reply that wasn't streamed."""
    span = _current("model")
    if span is not None and span.call is not None and text:
        span.call.thinking(text)


# ---------------------------------------------------------------------------
# Tool calls
# ---------------------------------------------------------------------------


def tool_started(call: Any) -> SpanRecord | None:
    """The tool call whose telemetry span was just opened. Pass what
    this returns to :func:`tool_finished`."""
    return _put("a tool call", "tool", args=lambda content: content.data(call.args))


@contextlib.contextmanager
def waiting(span: SpanRecord | None) -> Iterator[None]:
    """Around asking whether a tool call may run. The step says so
    meanwhile, and keeps how long it took: that isn't the tool's time."""
    if span is None:
        yield
        return
    began = time.perf_counter()
    span.note(**{"loom.approval": "waiting"})
    try:
        yield
    except asyncio.CancelledError:
        span.note(**{"loom.approval": "unanswered"})
        raise
    finally:
        span.note(**{"loom.approval.waited_ms": (time.perf_counter() - began) * 1000})


def tool_edited(call: Any) -> None:
    """The approver changed the arguments: these are the ones used."""
    _put("a tool call", "tool", args_edited=lambda content: content.data(call.args))


def tool_finished(span: SpanRecord | None, result: Any) -> None:
    """The result, as the model will see it (after the guards)."""
    state = _state.trace_var.get()
    if span is None or state is None:
        return
    from ._recorder import result_content

    try:
        if getattr(result, "denied", False):
            span.status = "denied"
        span.put(**result_content(state.content, result))
    except Exception as exc:  # noqa: BLE001
        _skipped(state, "a tool result", exc)


def tool_refused(call: Any, result: Any) -> None:
    """A tool call that couldn't be made (its arguments didn't parse)."""
    state = _state.trace_var.get()
    if state is None:
        return
    from ._recorder import result_content

    try:
        span = state.start("loom.tool", {"tool": call.tool, "call_id": call.id})
        if span is not None:
            span.put(args=state.content.data(call.args), **result_content(state.content, result))
            span.status, span.error = "error", "InvalidArguments"
            state.end(span)
    except Exception as exc:  # noqa: BLE001
        _skipped(state, "a tool call", exc)


# ---------------------------------------------------------------------------
# Workflows
# ---------------------------------------------------------------------------


@dataclass
class WorkflowHandle:
    state: Any
    span: Any


@asynccontextmanager
async def workflow_run(
    workflow: Any,
    input: Any,
    *,
    user_id: str | None,
    session_id: str,
) -> AsyncIterator[WorkflowHandle | None]:
    """Around one ``Workflow`` run: a ``workflow`` span (the trace's
    root, or a child of the run that called it)."""
    async with _trace_root() as owned:
        state = _state.trace_var.get()
        span = None
        if state is not None:
            try:
                span = await _workflow_span(state, workflow, input, user_id, session_id)
                if span is not None and owned is not None:
                    state.recorder.start(state)
            except Exception as exc:  # noqa: BLE001
                _skipped(state, "a workflow", exc)
        if state is None or span is None:
            yield None
            return
        token = _state.parent_var.set(span.span_id)
        failure: BaseException | None = None
        try:
            yield WorkflowHandle(state=state, span=span)
        except BaseException as exc:
            failure = exc
            raise
        finally:
            _state.reset(_state.parent_var, token)
            try:
                state.end(span, failure)
            except Exception as problem:  # noqa: BLE001
                _skipped(state, "a workflow", problem)


async def _workflow_span(
    state: TraceState, workflow: Any, input: Any, user_id: str | None, session_id: str
) -> SpanRecord | None:
    from ._catalog import describe_workflow

    record = state.recorder.definition(await describe_workflow(workflow))
    state.agents[record["key"] + record["fingerprint"]] = record
    content = state.content
    span = state.start(record["name"], {}, kind="workflow")
    if span is not None:
        span.note(
            agent_key=record["key"],
            fingerprint=record["fingerprint"],
            user_id=content.label(user_id),
            session_id=content.session(session_id),
        )
        span.put(input=content.data(input))
    return span


def workflow_event(handle: WorkflowHandle | None, event: Event) -> None:
    """The workflow's start (a resumed run's input comes from its
    checkpoint) and end. Its steps report themselves."""
    if handle is None or "workflow_node" in event.payload:
        return
    state, span, payload = handle.state, handle.span, event.payload
    try:
        if event.kind == EventKind.WORKFLOW_STARTED and payload.get("resumed"):
            span.note(resumed=True)
            span.put(input=state.content.data(payload.get("input")))
        elif event.kind == EventKind.WORKFLOW_COMPLETED:
            span.put(output=state.content.data(payload.get("output")))
            if payload.get("interrupted"):
                span.note(
                    interrupted=True,
                    interruption_reason=state.content.label(payload.get("interruption_reason")),
                )
            if payload.get("paused"):
                span.status = "paused"
                span.note(paused=True)
                span.put(requests=state.content.data(payload.get("requests")))
    except Exception as exc:  # noqa: BLE001
        _skipped(state, "a workflow event", exc)


def step_input(value: Any) -> None:
    """What the workflow step (or branch) running here was given."""
    _put("a workflow step", "step", input=lambda content: content.data(value))


def step_output(value: Any) -> None:
    """What it returned; an agent or workflow that was cut short comes
    back marked as interrupted."""
    # Nothing here may touch a step's own value outside ``_put``: reading
    # an attribute of it can run the user's code, and can raise.
    if type(value).__name__ != "_Interrupted":
        _put("a workflow step", "step", output=lambda content: content.data(value))
        return
    reason = getattr(value, "reason", None)
    span = _put("a workflow step", "step", output=lambda content: content.data(value.output))
    if span is not None:
        span.status = "interrupted"
        span.note(interruption_reason=None if reason is None else str(reason))


def step_paused(signal: Any) -> None:
    """It waits for an answer from outside."""
    span = _put(
        "a workflow step", "step",
        requests=lambda content: content.data([
            {"id": path, "payload": payload} for path, payload in signal.requests
        ]),
    )
    if span is not None:
        span.status = "paused"
        span.note(paused=True)


# ---------------------------------------------------------------------------
# Experiments (the eval harness)
# ---------------------------------------------------------------------------


@dataclass
class ExperimentHandle:
    recorder: Any
    id: str
    project: str
    metrics: list[str] = field(default_factory=list)


def case_key(case: Any) -> str:
    """How a case is matched across experiments: its ``id`` when one was
    given, else a hash of its input and expected output (generated ids
    differ every time a dataset is loaded)."""
    if "id" in getattr(case, "model_fields_set", set()):
        return str(case.id)
    raw = f"{getattr(case, 'input', '')}\x00{getattr(case, 'expected', '') or ''}"
    return "input:" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def dataset_name(dataset: Any, cases: Sequence[Any]) -> str:
    name = getattr(dataset, "name", None)
    if isinstance(name, str) and name:
        return name
    digest = hashlib.sha1("\x00".join(case_key(c) for c in cases).encode("utf-8")).hexdigest()[:8]
    return f"dataset {digest}"


async def experiment_start(
    agent: Any,
    dataset: Any,
    cases: Sequence[Any],
    metrics: Sequence[str],
    *,
    name: str | None = None,
    repeats: int = 1,
) -> ExperimentHandle | None:
    if _state.trace_var.get() is not None:
        return None  # an eval inside a recorded run: just record the runs
    try:
        recorder = _state.active_recorder()
        if recorder is None:
            return None
        return await _experiment(recorder, agent, dataset, cases, metrics, name, repeats)
    except Exception as exc:  # noqa: BLE001
        _state.warn_once(f"Studio can't record this eval: {type(exc).__name__}")
        return None


async def _experiment(
    recorder: Any, agent: Any, dataset: Any, cases: Sequence[Any], metrics: Sequence[str],
    name: str | None, repeats: int,
) -> ExperimentHandle:
    from ._catalog import describe_agent, describe_workflow
    from ._trace import new_id

    agent_record: Mapping[str, Any] | None = None
    if hasattr(agent, "_instructions"):
        agent_record = recorder.definition(await describe_agent(agent))
    elif (workflow := getattr(agent, "workflow", None)) is not None:
        agent_record = recorder.definition(await describe_workflow(workflow))
    scope = _state.scope_var.get()
    project = (scope.project if scope else None) or recorder.settings.project or _state.default_project()
    exp_id = _state.next_experiment_var.get() or "exp_" + new_id()[:20]
    _state.next_experiment_var.set(None)  # one experiment per id
    label = name or (agent_record["name"] if agent_record else "experiment")
    recorder.submit((
        "experiment_start",
        {
            "id": exp_id,
            "project": project,
            "name": label,
            "dataset": dataset_name(dataset, cases),
            "agent": agent_record,
            "started_at": time.time(),
            "metadata": {"metrics": list(metrics), "cases": len(cases),
                         **({"repeats": repeats} if repeats > 1 else {})},
        },
    ))
    return ExperimentHandle(recorder=recorder, id=exp_id, project=project, metrics=list(metrics))


@contextlib.contextmanager
def experiment_case(handle: ExperimentHandle | None, key: str, *, trial: int | None = None) -> Iterator[None]:
    """Runs inside are recorded as this experiment's case ``key``;
    ``trial`` counts them (from 0) when each case runs several times."""
    if handle is None:
        yield
        return
    outer = _state.scope_var.get()
    scope = _state.Scope(
        enabled=True,
        project=handle.project,
        tags=outer.tags if outer else (),
        # The trial is how the store finds the trace of a run that raised.
        metadata={**(outer.metadata if outer else {}), **({"eval.trial": trial} if trial is not None else {})},
        experiment_id=handle.id,
        case_key=key,
        settings=outer.settings if outer else None,
    )
    token = _state.scope_var.set(scope)
    try:
        yield
    finally:
        _state.scope_var.reset(token)


def experiment_record_case(
    handle: ExperimentHandle | None,
    *,
    position: int,
    key: str,
    case: Any,
    run_id: str | None,
    output: str | None,
    scores: Mapping[str, float],
    error: str | None,
    trial: int | None = None,
) -> None:
    """Record a case's result; with ``trial``, one of its runs, which
    the store adds to the ones already recorded."""
    if handle is None:
        return
    recorder = handle.recorder
    recorder.submit((
        "experiment_case",
        {
            "experiment_id": handle.id,
            "case_key": key,
            "position": position,
            "input": recorder.text(getattr(case, "input", None)),
            "expected": recorder.text(getattr(case, "expected", None)),
            "output": recorder.text(output),
            "run_id": run_id,
            "scores": {k: v for k, v in scores.items() if _finite(v)},
            "error": recorder.content.error_text(error),
            "trial": trial,
            "score_rows": []
            if run_id is not None
            else [_score_row(None, k, v, None, "eval") for k, v in scores.items()],
        },
    ))
    if run_id is None:
        return  # a workflow's run has no run id: the store finds it by its case
    for metric, value in scores.items():
        recorder.submit(("score", _score_row(run_id, metric, value, None, "eval")))


def experiment_finish(handle: ExperimentHandle | None, summary: Any) -> None:
    if handle is not None:
        stopped = summary.get("stopped") if isinstance(summary, Mapping) else None
        if stopped and stopped.startswith("Failed: "):
            error = handle.recorder.content.error_text(stopped.removeprefix("Failed: "))
            summary = {**summary, "stopped": f"Failed: {error}"}
        handle.recorder.submit(("experiment_finish", handle.id, time.time(), summary))


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def _finite(value: Any) -> bool:
    return not isinstance(value, float) or math.isfinite(value)


def _score_row(
    run_id: str | None, key: str, value: Any, comment: str | None, source: str
) -> dict[str, Any]:
    score: float | None
    text: str | None
    if isinstance(value, bool):
        score, text = (1.0 if value else 0.0), ("yes" if value else "no")
    elif not _finite(value):  # "nan": kept, but no number to average
        score, text = None, str(value)
    elif isinstance(value, int | float):
        score, text = float(value), None
    else:
        score, text = None, str(value)
    return {
        "run_id": run_id,
        "key": key,
        "score": score,
        "value": text,
        "comment": comment,
        "source": source,
        "created_at": time.time(),
    }


def record_scores(result: Any, scores: Mapping[str, Any], *, source: str) -> None:
    """Record metric scores for a finished run (the online scorer)."""
    run_id = getattr(result, "run_id", None)
    if not run_id or not scores:
        return
    try:
        recorder = _state.active_recorder()
    except Exception:  # noqa: BLE001
        return
    if recorder is None:
        return
    for key, value in scores.items():
        recorder.submit(("score", _score_row(run_id, key, value, None, source)))
