"""ReAct: the canonical observe-think-act loop.

Each turn:

1. Check budget; emit warning / exceeded.
2. Call the model with current messages + available tools.
3. Stream tokens, accumulate text + tool calls + usage.
4. If no tool calls, the model is done; break.
5. Otherwise, dispatch the tool calls through hooks → permissions
   → tool host — in parallel, except that calls to ``destructive``
   tools run alone, in the order emitted (and everything does when
   ``Tuning(parallel_tool_calls=False)``). Append results to messages.
6. If one of them was an ``ends_turn`` tool that succeeded (a
   Swarm handoff), stop; otherwise loop.

This is the v0.1.x default behaviour, lifted verbatim out of
``Agent._loop`` and behind the :class:`Architecture` protocol.
Behaviour is identical; the refactor only changes the shape.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from itertools import zip_longest
from typing import TYPE_CHECKING, Any, cast

import anyio

from ..core.streaming import relay
from ..core.types import (
    Event,
    Image,
    Message,
    Role,
    ToolCall,
    ToolDef,
    ToolResult,
    Usage,
)
from ..observability.semconv import (
    chat_attrs,
    inference_metrics,
    set_span_attributes,
    usage_attrs,
)
from ..studio import _hooks as _studio
from .base import AgentSession, Dependencies
from .helpers import (
    _NULL_CTX,
    UsageTap,
    accepts_kwarg,
    budget_gate,
    consume_usage,
    raise_from_task_group,
    render_tool_output,
    run_gated_tool,
    stamp_destructive,
    truncation_note,
)

if TYPE_CHECKING:
    from ..agent.api import Agent
    from ..core.protocols import Model


class ReAct:
    """Observe-think-act in a tight loop.

    The default architecture for every :class:`Agent`. Other
    architectures wrap or replace this strategy; see ``Subagent.md``.

    ``max_turns`` overrides ``Dependencies.max_turns`` for this
    architecture only — useful when wrapping ReAct inside another
    architecture that sets its own per-leaf cap (Reflexion,
    Plan-and-Execute, etc.). ``None`` means "use whatever the Agent
    was configured with".
    """

    name = "react"

    def __init__(self, *, max_turns: int | None = None) -> None:
        self._max_turns_override = max_turns

    def declared_workers(self) -> dict[str, Agent]:
        return {}

    async def run(
        self,
        session: AgentSession,
        deps: Dependencies,
        prompt: str,
    ) -> AsyncIterator[Event]:
        # 1. Seed context (system prompt + memory recall + user prompt)
        # — but ONLY on first entry. On re-invocation (the stop-hook
        # Ralph loop calls ``run()`` again on the same session) the
        # seed context is already in ``session.messages``; re-seeding
        # would duplicate the system prompt + memory recall +
        # rehydrated history on every iteration. Per the
        # re-invocation contract (base.py), the new ``prompt`` is
        # appended as a fresh USER turn instead.
        if not session.messages:
            session.messages.extend(
                await _build_seed_messages(deps, session.instructions, prompt)
            )
        else:
            session.messages.append(
                Message(role=Role.USER, content=prompt)
            )

        # 1a. Snip — bounded-window trim of the rehydrated message
        # list before the first model call. Pure list slicing; no
        # API call. ``deps.fast_snip`` short-circuits when
        # ``snip_window=0`` (the default) so the call site costs
        # zero allocation. See :mod:`loomflow.agent.snip` for the
        # slicing rules — snips at user-message boundaries so
        # tool_call / tool_result pairs stay intact.
        if not deps.fast_snip:
            from ..agent.snip import snip_messages
            snipped, dropped = snip_messages(
                session.messages, deps.snip_window
            )
            if dropped > 0:
                session.messages = snipped
                yield Event.architecture_event(
                    session.id,
                    "messages_snipped",
                    dropped=dropped,
                    kept=len(snipped),
                    window_turns=deps.snip_window,
                )

        max_turns = (
            self._max_turns_override
            if self._max_turns_override is not None
            else deps.max_turns
        )

        # The last non-empty text the model produced in this pass —
        # what a ``max_turns`` exit hands back (see below).
        last_text = ""

        # 2. The ReAct loop.
        while True:
            # ``max_turns`` is an allowance per ``run`` / ``resume``
            # call: a run restored from a checkpoint carries its earlier
            # turns in ``session.turns`` (``turns_at_start``) and must
            # not start out already over the cap.
            if session.turns - session.turns_at_start >= max_turns:
                session.interrupted = True
                session.interruption_reason = "max_turns_exceeded"
                # The turn that hit the cap ended on tool calls, usually
                # with no text at all. Hand back the last thing the
                # model did say rather than an empty answer.
                if not session.output.strip() and last_text:
                    session.output = last_text
                break

            # Budget gate — shared helper (user_id forwarding +
            # legacy fallback + fast_budget skip live in ONE place).
            blocked, gate_events = await budget_gate(deps, session)
            for gate_event in gate_events:
                yield gate_event
            if blocked:
                break

            # Steering — mid-run user guidance. The application can
            # pass a queue-like object in the run context's metadata
            # under ``_loom_steering`` (the ``_loom_images`` pattern);
            # anything the user typed while the loop was working is
            # appended as fresh USER messages before the next model
            # call, so guidance lands mid-run instead of waiting for
            # the whole run to finish. Duck-typed: the object needs a
            # ``pop_all() -> list[str]``; absent/empty → zero-cost
            # no-op. Each injection is surfaced as a
            # ``react.steering_injected`` event so streaming UIs can
            # render it.
            try:
                from ..core import get_run_context

                _steer_ctx = get_run_context()
                _steer = (
                    (_steer_ctx.metadata or {}).get("_loom_steering")
                    if _steer_ctx
                    else None
                )
                if _steer is not None and hasattr(_steer, "pop_all"):
                    for _steer_msg in _steer.pop_all():
                        _steer_text = str(_steer_msg).strip()
                        if not _steer_text:
                            continue
                        session.messages.append(
                            Message(role=Role.USER, content=_steer_text)
                        )
                        yield Event.architecture_event(
                            session.id,
                            "react.steering_injected",
                            content=_steer_text,
                        )
            except Exception:  # noqa: BLE001 — steering is best-effort
                pass

            # Auto-compact before the call, when the agent opted in:
            # this run's own tool results (or a long rehydrated
            # history) may have pushed the context past its threshold.
            if deps.compact_context is not None:
                compacted = await deps.compact_context(session)
                if compacted is not None:
                    yield compacted

            session.turns += 1

            turn_trace: contextlib.AbstractAsyncContextManager[Any] = (
                _NULL_CTX
                if deps.fast_telemetry
                else deps.telemetry.trace(
                    "loom.turn",
                    turn=session.turns,
                    session_id=session.id,
                )
            )

            async with turn_trace:
                # 2a. Model call.
                #
                # Non-streaming hot path: when nobody's reading from
                # ``agent.stream()``, prefer the model adapter's
                # single-shot ``complete()`` method. Skips per-token
                # async-generator yields + per-chunk Event
                # constructions and uses a non-streaming HTTP call
                # on the wire (no SSE overhead). About 100-200 ms
                # per turn faster on token-heavy responses.
                #
                # Streaming path: yield each ModelChunk as a
                # ``model_chunk`` Event so a ``stream()`` consumer
                # sees tokens as they arrive.
                tool_defs = await deps.tools.list_tools()
                # Read before tool-search stubbing, which rebuilds defs.
                ends_turn_tools = {d.name for d in tool_defs if d.ends_turn}
                # The REAL defs by name, for dispatch: per-tool timeout
                # and whether a timeout can stop the tool.
                defs_by_name = {d.name: d for d in tool_defs}
                # G1 — tool search / deferred tool loading. When
                # enabled AND the full def block is heavier than the
                # threshold, ship stubs (name + one-liner +
                # permissive schema) for everything except: the
                # configured keep set, tools the model already
                # called this session (``hydrated`` — their full
                # schemas are earned), and ``search_tools`` itself.
                # Stubs stay callable; server-side dispatch validates
                # against the REAL tool regardless of what schema the
                # model saw. Default OFF — this branch is dead code
                # unless ``Tuning(tool_search=True)``.
                if deps.tool_search and tool_defs:
                    from ..tools.search import (
                        estimate_tool_def_tokens,
                        stub_defs,
                    )
                    if (
                        estimate_tool_def_tokens(tool_defs)
                        > deps.tool_search_threshold_tokens
                    ):
                        hydrated: set[str] = session.metadata.setdefault(
                            "_tool_search_hydrated", set()
                        )
                        tool_defs = stub_defs(
                            tool_defs,
                            set(deps.tool_search_keep) | hydrated,
                        )
                # One ``{name: destructive}`` map per turn, built
                # from the defs we just fetched — passed down into
                # the tool dispatch so the destructive-flag backstop
                # never needs a second ``list_tools()`` round-trip
                # per call.
                destructive_map = {
                    d.name: d.destructive for d in tool_defs
                }
                tool_calls: list[ToolCall] = []
                usage = Usage()
                finish_reason: str | None = None
                model_started = anyio.current_time()

                if not deps.streaming and hasattr(deps.model, "complete"):
                    model_trace: contextlib.AbstractAsyncContextManager[Any] = (
                        _NULL_CTX
                        if deps.fast_telemetry
                        else deps.telemetry.trace(
                            "loom.model.complete",
                            model=deps.model.name,
                            turn=session.turns,
                            session_id=session.id,
                            tool_count=len(tool_defs),
                            **chat_attrs(deps.model),
                        )
                    )
                    async with model_trace as model_span:
                        # Studio: the messages and settings sent, then
                        # the reply (kept off the span, so no exporter
                        # sees them).
                        recorded = _studio.model_started(
                            session.messages, effort=deps.effort, output_schema=deps.output_schema
                        )
                        if deps.fast_runtime:
                            # Inline path: skip ``runtime.step`` wrapping
                            # (no idempotency_key derivation, no journal
                            # write — InProcRuntime's step is a literal
                            # ``await fn(*args)``).
                            text, tool_calls, usage, finish_reason = (
                                await deps.model.complete(
                                    session.messages,
                                    tools=tool_defs or None,
                                    output_schema=deps.output_schema,
                                    effort=deps.effort,
                                    strict_effort=deps.strict_effort,
                                    prompt_caching=deps.prompt_caching,
                                )
                            )
                        else:
                            text, tool_calls, usage, finish_reason = (
                                await deps.runtime.step(  # type: ignore[func-returns-value]
                                    f"model_call_{session.turns}",
                                    recorded.track(deps.model.complete),
                                    session.messages,
                                    tools=tool_defs or None,
                                    output_schema=deps.output_schema,
                                    effort=deps.effort,
                                    strict_effort=deps.strict_effort,
                                    prompt_caching=deps.prompt_caching,
                                )
                            )
                        # Usage is only known after the call — set the
                        # gen_ai.* usage attrs on the still-open span.
                        # ``model_span`` is None on the fast-telemetry
                        # null-context path.
                        if model_span is not None:
                            set_span_attributes(
                                model_span,
                                usage_attrs(
                                    usage.input_tokens,
                                    usage.output_tokens,
                                    finish_reason,
                                    cache_read_tokens=usage.cached_input_tokens,
                                    cache_write_tokens=usage.cache_write_tokens,
                                ),
                            )
                        recorded.done(text=text, tool_calls=tool_calls, usage=usage)
                else:
                    text_parts: list[str] = []
                    stream_finish_reason: str | None = None
                    stream_trace: contextlib.AbstractAsyncContextManager[Any] = (
                        _NULL_CTX
                        if deps.fast_telemetry
                        else deps.telemetry.trace(
                            "loom.model.stream",
                            model=deps.model.name,
                            turn=session.turns,
                            session_id=session.id,
                            tool_count=len(tool_defs),
                            **chat_attrs(deps.model),
                        )
                    )
                    async with stream_trace as stream_span:
                        recorded = _studio.model_started(
                            session.messages, effort=deps.effort, output_schema=deps.output_schema
                        )
                        if deps.fast_runtime:
                            chunks = deps.model.stream(
                                session.messages,
                                tools=tool_defs or None,
                                output_schema=deps.output_schema,
                                effort=deps.effort,
                                strict_effort=deps.strict_effort,
                                prompt_caching=deps.prompt_caching,
                            )
                        else:
                            chunks = deps.runtime.stream_step(
                                f"model_call_{session.turns}",
                                recorded.track(deps.model.stream),
                                session.messages,
                                tools=tool_defs or None,
                                output_schema=deps.output_schema,
                                effort=deps.effort,
                                strict_effort=deps.strict_effort,
                                prompt_caching=deps.prompt_caching,
                            )
                        async for chunk in chunks:
                            recorded.chunk(chunk)
                            yield Event.model_chunk(session.id, chunk)
                            if chunk.kind == "text" and chunk.text is not None:
                                text_parts.append(chunk.text)
                            elif (
                                chunk.kind == "tool_call"
                                and chunk.tool_call is not None
                            ):
                                tool_calls.append(chunk.tool_call)
                            elif chunk.kind == "finish":
                                if chunk.usage is not None:
                                    usage = chunk.usage
                                if chunk.finish_reason is not None:
                                    stream_finish_reason = chunk.finish_reason
                        # Usage is only known once the stream finishes —
                        # set the gen_ai.* usage attrs on the still-open
                        # span. ``stream_span`` is None on the
                        # fast-telemetry null-context path.
                        if stream_span is not None:
                            set_span_attributes(
                                stream_span,
                                usage_attrs(
                                    usage.input_tokens,
                                    usage.output_tokens,
                                    stream_finish_reason,
                                    cache_read_tokens=usage.cached_input_tokens,
                                    cache_write_tokens=usage.cache_write_tokens,
                                ),
                            )
                        text = "".join(text_parts)
                        recorded.done(text=text, tool_calls=tool_calls, usage=usage)
                    finish_reason = stream_finish_reason

                # 2b. Update budget + telemetry + cumulative usage.
                # ``count_turn=False`` — ReAct already incremented
                # its turn counter at the top of the loop.
                await consume_usage(
                    deps, session, usage, count_turn=False
                )
                if not deps.fast_telemetry:
                    # No session id on metrics: it's unbounded
                    # cardinality (it lives on the spans instead).
                    await deps.telemetry.emit_metric(
                        "loom.tokens.input",
                        usage.input_tokens,
                        model=deps.model.name,
                    )
                    await deps.telemetry.emit_metric(
                        "loom.tokens.output",
                        usage.output_tokens,
                        model=deps.model.name,
                    )
                    if usage.cost_usd:
                        await deps.telemetry.emit_metric(
                            "loom.cost.usd",
                            usage.cost_usd,
                            model=deps.model.name,
                        )
                    for name, value, attrs in inference_metrics(
                        deps.model, usage, anyio.current_time() - model_started
                    ):
                        await deps.telemetry.emit_metric(name, value, **attrs)
                session.output = text
                if text.strip():
                    last_text = text
                # Why the model stopped (``length`` / ``max_tokens`` =
                # cut off, ``content_filter`` = withheld): surfaced on
                # the RunResult so a truncated reply isn't mistaken for
                # a complete answer.
                session.finish_reason = finish_reason

                # A tool call whose arguments were unusable is not run
                # (see ``run_single_tool``). When the reply was cut off
                # by the token limit, say so in the error the model
                # gets — "invalid JSON" alone invites the same call.
                cut_off = truncation_note(finish_reason)
                if cut_off is not None:
                    tool_calls = [
                        c.model_copy(
                            update={"args_error": f"{c.args_error}; {cut_off}"}
                        )
                        if c.args_error is not None
                        else c
                        for c in tool_calls
                    ]

                session.messages.append(
                    Message(
                        role=Role.ASSISTANT,
                        content=text,
                        tool_calls=tuple(tool_calls),
                    )
                )

                # 2c. No tool calls = model is done.
                if not tool_calls:
                    break

                # G1 — hydration: any tool the model chose to call
                # (stubbed or not) ships its FULL definition from the
                # next turn onward. Session-scoped: stored on
                # ``session.metadata`` so re-invocations (Ralph loop)
                # keep the earned schemas without leaking across runs.
                if deps.tool_search:
                    session.metadata.setdefault(
                        "_tool_search_hydrated", set()
                    ).update(c.tool for c in tool_calls)

                # 2d. Dispatch tool calls — in parallel where that is
                # safe. ``_dispatch_batches`` splits the turn's calls
                # into batches run one after another: each call to a
                # destructive tool is a batch of its own (so writes
                # land in the order the model emitted them, and a read
                # emitted after a write sees it), the non-destructive
                # calls between them run concurrently.
                #
                # Two paths picked from ``deps.streaming``:
                #
                # - **Buffered (default for ``agent.run``)**: events
                #   for each tool are appended to a per-call list
                #   while the task runs. After all tasks complete
                #   we yield the lists in call order. One task
                #   group, no memory channel, no per-call clones —
                #   ~25-35% faster end-to-end on tool-heavy turns
                #   in the Loom vs LangChain bench.
                #
                # - **Streaming (``agent.stream``)**: events flow
                #   through a memory-object channel as tasks emit
                #   them. Slower but preserves arrival-order
                #   semantics so a consumer that breaks out of the
                #   stream cancels long-running tools promptly.
                # Mark calls to destructive tools before anything
                # reports them, so the tool_call event and audit entry
                # carry the flag the permission check acts on.
                tool_calls = [
                    stamp_destructive(c, destructive_map) for c in tool_calls
                ]
                results: list[ToolResult | None] = [None] * len(tool_calls)
                batches = _dispatch_batches(deps, tool_calls, destructive_map)

                if deps.streaming:
                    async for ev in _dispatch_streaming(
                        deps, session, tool_calls, results,
                        destructive_map, defs_by_name, batches,
                    ):
                        yield ev
                else:
                    events_per_call: list[list[Event]] = [
                        [] for _ in tool_calls
                    ]
                    for batch in batches:
                        if len(batch) == 1:
                            slot = batch[0]
                            await _run_one_tool(
                                deps,
                                session,
                                tool_calls[slot],
                                slot,
                                results,
                                events_per_call[slot],
                                destructive_map,
                                defs_by_name,
                            )
                            continue
                        try:
                            async with anyio.create_task_group() as tg:
                                for slot in batch:
                                    tg.start_soon(
                                        _run_one_tool,
                                        deps,
                                        session,
                                        tool_calls[slot],
                                        slot,
                                        results,
                                        events_per_call[slot],
                                        destructive_map,
                                        defs_by_name,
                                    )
                        except BaseExceptionGroup as group:
                            # A failed dispatch (a raising hook,
                            # permission backend, audit log) is raised
                            # as itself, not wrapped in a group.
                            raise_from_task_group(group)
                    for event_list in events_per_call:
                        for ev in event_list:
                            yield ev

                # 2e. Append tool results to messages in the order calls
                # were emitted (preserves model's expected ordering).
                # When a tool-result summariser is wired (Agent
                # constructed with ``tool_result_summarizer=``) and
                # the rendered result is larger than the threshold,
                # we replace the verbatim text with a model-generated
                # summary before it enters conversation history — see
                # :mod:`loomflow.tools.result_summarizer` for the
                # fall-back semantics (failures + empty summaries
                # both ship the original verbatim).
                for r, c in zip(results, tool_calls, strict=True):
                    final = (
                        r
                        if r is not None
                        else ToolResult.error_(c.id, "no_result")
                    )
                    msg_content = _format_tool_message(final)
                    if (
                        not deps.fast_tool_summary
                        and deps.tool_result_summarizer is not None
                        and len(msg_content)
                        > deps.tool_result_summary_threshold
                    ):
                        # Lazy import: ``tools.result_summarizer``
                        # would create a tools→architecture cycle
                        # at module-load time.
                        from ..tools.result_summarizer import (
                            summarize_tool_result,
                        )
                        original_len = len(msg_content)
                        # The summariser is a model call like any
                        # other: its tokens / cost count towards the
                        # run's usage and the budget.
                        summary_tap = UsageTap(deps.tool_result_summarizer)
                        msg_content = await summarize_tool_result(
                            msg_content,
                            tool_name=c.tool,
                            summarizer=cast("Model", summary_tap),
                            threshold=(
                                deps.tool_result_summary_threshold
                            ),
                        )
                        if summary_tap.spent:
                            await consume_usage(
                                deps,
                                session,
                                summary_tap.usage,
                                count_turn=False,
                            )
                        if len(msg_content) != original_len:
                            yield Event.architecture_event(
                                session.id,
                                "tool_result_summarized",
                                tool=c.tool,
                                call_id=final.call_id,
                                original_chars=original_len,
                                summary_chars=len(msg_content),
                            )
                    # Unconditional hard cap — the floor beneath the
                    # optional summariser above. A pathological
                    # multi-megabyte tool output must never blow up
                    # the next model call's input tokens.
                    max_chars = deps.tool_result_max_chars
                    if len(msg_content) > max_chars:
                        dropped_chars = len(msg_content) - max_chars
                        msg_content = (
                            msg_content[:max_chars]
                            + f"\n…[truncated {dropped_chars} chars]"
                        )
                        yield Event.architecture_event(
                            session.id,
                            "tool_result_truncated",
                            tool=c.tool,
                            call_id=final.call_id,
                            kept_chars=max_chars,
                            truncated_chars=dropped_chars,
                        )
                    session.messages.append(
                        Message(
                            role=Role.TOOL,
                            content=msg_content,
                            tool_call_id=final.call_id,
                        )
                    )
                    # Record this tool call for plan_write's
                    # strong-mode verification. Skip plan_write
                    # itself — letting the model verify a step by
                    # the same plan call that marked it done
                    # defeats the whole point. Only SUCCESSFUL
                    # calls count: a denied or errored tool call
                    # is not evidence that work happened, so it
                    # must not be usable as ``verified_by`` for a
                    # DONE transition. ``record_tool_call`` is a
                    # no-op when living_plan isn't enabled.
                    if c.tool != "plan_write" and final.ok:
                        from ..tools.plan import record_tool_call
                        record_tool_call(str(final.call_id))

                # 2f. A successful call to an ``ends_turn`` tool (a Swarm
                # handoff, say) has handed control elsewhere: stop here
                # instead of asking the model to carry on.
                ended_by = next(
                    (
                        c.tool
                        for r, c in zip(results, tool_calls, strict=True)
                        if r is not None and r.ok and c.tool in ends_turn_tools
                    ),
                    None,
                )
                if ended_by is not None:
                    session.metadata["ended_by_tool"] = ended_by
                    break


# ---------------------------------------------------------------------------
# Helpers (module-level so multiple architectures can reuse)
# ---------------------------------------------------------------------------


def _rank_relevance(rank: int, k: int = 60) -> float:
    """Reciprocal-rank relevance (Cormack et al.'s RRF term)."""
    return 1.0 / (k + rank + 1)


async def _build_seed_messages(
    deps: Dependencies, instructions: str, prompt: str
) -> list[Message]:
    """Construct the initial message list: system + memory recall +
    rehydrated session history + current user prompt.

    Two layers of memory feed the model:

    * **Cross-session recall** (``recall_facts`` + ``recall_episodes``)
      — surfaces relevant context from OTHER conversations the same
      user has had. Returned as a single SYSTEM block above the
      message log, partitioned by ``deps.context.user_id``. It quotes
      what users and tools once said, so it sits between
      ``<recalled_memory>`` tags, labelled as data and not
      instructions.

    * **Within-session continuity** (``session_messages``) —
      rehydrates this conversation's prior user/assistant turns as
      real :class:`Message` history so the model sees the chat
      thread, not just a recall summary. Driven by
      ``deps.context.session_id``: reusing the same id continues
      the conversation.

    Recall episodes that belong to *this same session* are filtered
    out before the SYSTEM block is built — those would just
    duplicate content the rehydrated message history already
    carries.
    """
    from datetime import UTC, datetime

    from ..memory.injection import (
        budget_items,
        estimate_tokens,
        quote_line,
        wrap_recalled,
    )

    user_id = deps.context.user_id
    session_id = deps.context.session_id
    messages: list[Message] = [
        Message(role=Role.SYSTEM, content=instructions),
    ]

    # Working blocks are user-partitioned (M9) — pass the run's
    # user_id so alice's pinned context never bleeds into bob's
    # seed prompt. Fall back gracefully for legacy custom Memory
    # implementations whose ``working()`` predates the kwarg.
    if accepts_kwarg(deps.memory.working, "user_id"):
        blocks = await deps.memory.working(user_id=user_id)
    else:
        blocks = await deps.memory.working()
    if blocks:
        block_text = "\n\n".join(b.format() for b in blocks)
        messages.append(Message(role=Role.SYSTEM, content=block_text))

    # 0.1.x backends without recall_facts, or older signatures missing
    # ``user_id`` (told apart by signature): no facts. ``AttributeError``
    # covers a wrapper whose inner backend lacks the method.
    facts: list[Any] = []
    recall_facts = getattr(deps.memory, "recall_facts", None)
    if recall_facts is not None and accepts_kwarg(recall_facts, "user_id"):
        try:
            # Only what holds today: superseded facts used to take the
            # five places and push the current one out.
            now = datetime.now(UTC)
            if accepts_kwarg(recall_facts, "valid_at"):
                facts = await recall_facts(prompt, limit=5, valid_at=now, user_id=user_id)
            else:
                facts = await recall_facts(prompt, limit=5, user_id=user_id)
                facts = [
                    f
                    for f in facts
                    if getattr(f, "valid_until", None) is None or f.valid_until > now
                ]
        except AttributeError:
            facts = []

    # G7 — when a memory token budget is set we prefer SCORED recall
    # so the budgeter can rank by true retrieval relevance; backends
    # without ``recall_scored`` fall back to plain recall with a
    # neutral relevance of 1.0. When no budget is configured the
    # legacy plain-recall path below runs unchanged (byte-identical
    # seed messages).
    episode_scores: dict[str, float] = {}
    # Same-session hits are dropped below (that conversation is
    # rehydrated as real turns), so over-fetch: recalling exactly 3
    # lost the cross-session answer whenever this session's own turns
    # ranked first.
    episode_limit = 3
    fetch = episode_limit * 4 if session_id is not None else episode_limit
    episodes: list[Any] | None = None
    if deps.memory_token_budget is not None:
        recall_scored = getattr(deps.memory, "recall_scored", None)
        if recall_scored is not None and accepts_kwarg(recall_scored, "user_id"):
            try:
                matches = await recall_scored(
                    prompt, kind="episodic", limit=fetch, user_id=user_id
                )
            except AttributeError:
                pass  # a wrapper whose inner backend has no scored recall
            else:
                episodes = [m.episode for m in matches]
                episode_scores = {m.episode.id: m.score for m in matches}
    if episodes is None:
        if accepts_kwarg(deps.memory.recall, "user_id"):
            episodes = await deps.memory.recall(
                prompt, kind="episodic", limit=fetch, user_id=user_id
            )
        else:
            # Backends that haven't picked up the user_id kwarg yet.
            episodes = await deps.memory.recall(
                prompt, kind="episodic", limit=fetch
            )

    # Cross-session recall only — drop any episode that belongs to
    # this same conversation (its content will be rehydrated as a
    # real chat turn below).
    if session_id is not None:
        episodes = [e for e in episodes if e.session_id != session_id]
    episodes = episodes[:episode_limit]

    recall_parts: list[str] = []
    if deps.memory_token_budget is None:
        # Legacy path — item-count limits only, unchanged.
        if facts:
            recall_parts.append(
                "Known facts:\n" + "\n".join(quote_line(f.format()) for f in facts)
            )
        if episodes:
            recall_parts.append(
                "Relevant past episodes:\n"
                + "\n".join(quote_line(e.format()) for e in episodes)
            )
    else:
        # G7 — token-budgeted (optionally decaying) injection.
        # Working blocks are PINNED by contract: injected above,
        # never dropped or truncated — but they count against the
        # budget, so oversized blocks shrink the recall allowance.
        # Facts + episodes are then ranked relevance x recency-decay
        # and greedily packed into the remainder as ONE merged list
        # (uniform treatment; the partitioned "Known facts /
        # Relevant past episodes" headers only apply to the legacy
        # path). Facts decay on ``recorded_at``, episodes on
        # ``occurred_at``. Facts and episodes are ranked by different
        # scorers (a fixed 1.0 for facts beat every episode's RRF
        # score), so each list's relevance is its reciprocal rank, as
        # in RRF: the best fact and the best episode count the same.
        block_cost = sum(estimate_tokens(b.format()) for b in blocks)
        remaining = deps.memory_token_budget - block_cost
        ranked_episodes = sorted(
            episodes, key=lambda e: episode_scores.get(e.id, 0.0), reverse=True
        ) if episode_scores else episodes
        fact_items = [
            (quote_line(f.format()), _rank_relevance(rank), getattr(f, "recorded_at", None))
            for rank, f in enumerate(facts)
        ]
        episode_items = [
            (quote_line(e.format()), _rank_relevance(rank), getattr(e, "occurred_at", None))
            for rank, e in enumerate(ranked_episodes)
        ]
        # Interleaved, so equal relevance alternates fact / episode.
        items: list[tuple[str, float, datetime | None]] = [
            item
            for pair in zip_longest(fact_items, episode_items)
            for item in pair
            if item is not None
        ]
        if items and remaining > 0:
            selected = budget_items(
                items,
                budget_tokens=remaining,
                half_life_days=deps.memory_decay_half_life,
                now=datetime.now(UTC),
            )
            if selected:
                recall_parts.append(
                    "Recalled memory (most relevant first):\n"
                    + "\n".join(selected)
                )
    if recall_parts:
        messages.append(
            Message(role=Role.SYSTEM, content=wrap_recalled("\n\n".join(recall_parts)))
        )

    # Rehydrate this conversation's prior turns so the model sees
    # real chat history rather than relying only on semantic
    # recall. Backends without persisted message logs return [] —
    # in which case we fall through to the current-prompt-only path.
    if session_id is not None:
        history: list[Message] = []
        session_messages = getattr(deps.memory, "session_messages", None)
        if (
            session_messages is not None
            and accepts_kwarg(session_messages, "user_id")
            and accepts_kwarg(session_messages, "limit")
        ):
            try:
                history = await session_messages(
                    session_id, user_id=user_id, limit=20
                )
            except AttributeError:
                history = []
        messages.extend(history)

    # Vision: attach any images passed for this run (carried on the run
    # context's metadata under ``_loom_images`` as a list of Image — or
    # of dicts with {data, media_type}). Adapters fold them into the
    # provider's multimodal format. Empty/absent → a plain text message.
    images: tuple[Image, ...] = ()
    try:
        from ..core import get_run_context

        ctx = get_run_context()
        raw = (ctx.metadata or {}).get("_loom_images") if ctx else None
        if raw:
            coerced: list[Image] = []
            for it in raw:
                if isinstance(it, Image):
                    coerced.append(it)
                elif isinstance(it, dict) and it.get("data"):
                    coerced.append(Image(
                        data=str(it["data"]),
                        media_type=str(it.get("media_type", "image/png")),
                    ))
            images = tuple(coerced)
    except Exception:  # noqa: BLE001 — vision is best-effort, never break a run
        images = ()

    messages.append(Message(role=Role.USER, content=prompt, images=images))
    return messages


def _dispatch_batches(
    deps: Dependencies,
    tool_calls: list[ToolCall],
    destructive_map: dict[str, bool],
) -> list[list[int]]:
    """Split a turn's tool calls into batches (lists of call indices)
    that run one after another; the calls inside a batch run
    concurrently.

    A call to a destructive tool is always a batch of its own, so
    destructive calls execute in the order the model emitted them and
    never race anything else. Consecutive non-destructive calls share
    a batch. With ``deps.parallel_tool_calls`` off, every call is its
    own batch — the whole turn runs sequentially in emitted order.
    """
    batches: list[list[int]] = []
    current: list[int] = []
    for i, call in enumerate(tool_calls):
        alone = (
            not deps.parallel_tool_calls
            or call.destructive
            # A name the turn didn't list may be a destructive tool's.
            or destructive_map.get(call.tool, True)
        )
        if not alone:
            current.append(i)
            continue
        if current:
            batches.append(current)
            current = []
        batches.append([i])
    if current:
        batches.append(current)
    return batches


async def _dispatch_streaming(
    deps: Dependencies,
    session: AgentSession,
    tool_calls: list[ToolCall],
    results: list[ToolResult | None],
    destructive_map: dict[str, bool] | None = None,
    tool_defs: dict[str, ToolDef] | None = None,
    batches: list[list[int]] | None = None,
) -> AsyncIterator[Event]:
    """Streaming path for tool dispatch — events flow as they happen.

    Each worker emits its tool_call event BEFORE running the tool
    (via the channel) and its tool_result event AFTER, so a stream
    consumer can break the iterator on a tool_call event and the
    surrounding task group cancels the in-flight worker promptly.

    ``batches`` (see :func:`_dispatch_batches`) run one after another;
    ``None`` means one batch with every call.
    """
    from anyio.streams.memory import MemoryObjectSendStream

    send, receive = anyio.create_memory_object_stream[Event](
        max_buffer_size=len(tool_calls) * 4
    )
    if batches is None:
        batches = [list(range(len(tool_calls)))]

    async def _stream_one(
        slot: int,
        call: ToolCall,
        sender: MemoryObjectSendStream[Event],
    ) -> None:
        async with sender:
            await sender.send(Event.tool_call(session.id, call))
            result = await run_gated_tool(
                deps,
                session,
                call,
                slot=slot,
                destructive_map=destructive_map,
                tool_defs=tool_defs,
            )
            results[slot] = result
            await sender.send(Event.tool_result(session.id, result))

    async def _dispatch_all() -> None:
        async with send:
            for batch in batches:
                if len(batch) == 1:
                    slot = batch[0]
                    await _stream_one(slot, tool_calls[slot], send.clone())
                    continue
                try:
                    async with anyio.create_task_group() as tg:
                        for slot in batch:
                            tg.start_soon(
                                _stream_one, slot, tool_calls[slot], send.clone()
                            )
                except BaseExceptionGroup as group:
                    # As in the buffered path: a failure is raised as
                    # itself, not wrapped in a group.
                    raise_from_task_group(group)

    # The workers' task group lives in its own task (core/streaming.py),
    # so no cancel scope is held across ``yield``.
    async with contextlib.aclosing(relay(_dispatch_all, receive)) as events:
        async for ev in events:
            yield ev


async def _run_one_tool(
    deps: Dependencies,
    session: AgentSession,
    call: ToolCall,
    slot: int,
    results: list[ToolResult | None],
    event_buffer: list[Event],
    destructive_map: dict[str, bool] | None = None,
    tool_defs: dict[str, ToolDef] | None = None,
) -> None:
    """Per-call worker: append tool_call event, run the tool through
    the shared gated executor (audit → hooks → permissions →
    approval → timeout-bounded host call → audit), write result into
    ``results[slot]``, append tool_result event. Buffered into
    ``event_buffer`` so the caller can yield events in deterministic
    call order after the parallel dispatch completes."""
    event_buffer.append(Event.tool_call(session.id, call))
    result = await run_gated_tool(
        deps,
        session,
        call,
        slot=slot,
        destructive_map=destructive_map,
        tool_defs=tool_defs,
    )
    results[slot] = result
    event_buffer.append(Event.tool_result(session.id, result))


def _format_tool_message(result: ToolResult) -> str:
    if result.ok:
        # dict / list / Pydantic results go out as JSON, not a repr.
        return render_tool_output(result.output)
    if result.denied:
        return f"DENIED: {result.reason or 'no reason given'}"
    return f"ERROR: {result.error or 'unknown'}"


__all__ = ["ReAct"]
