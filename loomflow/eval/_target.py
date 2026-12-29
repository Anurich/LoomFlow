"""What an eval can run: an Agent as it is, a Workflow, or a plain
Python function that takes the question and returns the answer. The
function can call anything, so an agent built with another library, or
one behind an HTTP API, can be tested without changing it."""

from __future__ import annotations

import dataclasses
import inspect
import json
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from ..core.ids import new_id
from ..core.types import Event, RunResult

Emit = Callable[[Event], Awaitable[None]]


class WorkflowTarget:
    """A Workflow with the ``run`` the harness calls on an Agent."""

    def __init__(self, workflow: Any) -> None:
        self.workflow = workflow
        self.name: str = workflow.name
        # The harness clears what a case wrote to this memory.
        self.memory = workflow._memory

    async def run(
        self,
        prompt: str,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        emit: Emit | None = None,
    ) -> RunResult:
        from ..workflow import WorkflowResult, _result_from_events

        started_at = datetime.now(UTC)
        session_id = session_id or new_id("wf_session")
        events: list[Event] = []
        stream = self.workflow._stream_impl(prompt, user_id=user_id, session_id=session_id, nested=True)
        async with aclosing(stream):
            async for event in stream:
                events.append(event)
                if emit is not None:
                    await emit(event)
        result = _result_from_events(events)
        value = result.output
        if isinstance(value, RunResult):
            return value  # the function ran an Agent and returned its result
        if isinstance(value, WorkflowResult):
            result, value = value, value.output
        interrupted = result.interrupted or result.paused
        return RunResult(
            session_id=session_id,
            # A run that stopped early may have no answer yet.
            output="" if interrupted and value is None else _text(value, self.name),
            parsed=None if isinstance(value, str) else value,
            turns=len(result.visited),
            tokens_in=result.usage.input_tokens,
            cached_tokens_in=result.usage.cached_input_tokens,
            cache_write_tokens=result.usage.cache_write_tokens,
            tokens_out=result.usage.output_tokens,
            cost_usd=result.usage.cost_usd,
            started_at=started_at,
            finished_at=datetime.now(UTC),
            interrupted=interrupted,
            interruption_reason=result.interruption_reason or ("paused" if result.paused else None),
        )


def as_runnable(target: Any) -> Any:
    """``target`` as something with an Agent's ``run``. Raises
    ``ValueError`` when an eval can't run it, before any case has."""
    from ..workflow import Workflow

    if isinstance(target, WorkflowTarget):
        return target
    if isinstance(target, Workflow):
        return WorkflowTarget(target)
    kind = type(target).__name__
    if isinstance(target, type):
        raise ValueError(f"{target.__name__} is a class: pass an instance of it, or a function that uses one")
    run = getattr(target, "run", None)
    if callable(run):
        if not _takes(run, "question", user_id=None, session_id=None, emit=None):
            raise ValueError(
                f"this {kind} has a run() that isn't a LoomFlow Agent's; pass a function that takes the question,"
                " calls it and returns the answer as text"
            )
        return target
    if not callable(target):
        raise ValueError(
            f"can't run a {kind}: pass an Agent, a Workflow, or a function that takes the question and returns the"
            " answer"
        )
    name = getattr(target, "__name__", None) or kind
    if not _takes(target, "question"):
        raise ValueError(f"{name}() must take the question as its only required argument")
    return WorkflowTarget(Workflow.chain([target], name=name))


def _takes(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> bool:
    try:
        inspect.signature(fn).bind(*args, **kwargs)
    except TypeError:
        return False
    except ValueError:  # a builtin without a signature: find out by calling it
        return True
    return True


def _text(value: Any, name: str) -> str:
    """The answer as text, for metrics to compare. Only values with an
    obvious text form: an object's ``repr`` could hold the expected
    words without being the answer."""
    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    if isinstance(value, dict | list | tuple | int | float):
        return json.dumps(value, ensure_ascii=False, default=str)
    what = "None" if value is None else f"a {type(value).__name__}"
    raise TypeError(f"{name} returned {what}; it must return the answer (text, a number, a dict or a list)")
