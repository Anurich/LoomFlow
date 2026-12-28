"""Adapter for OpenAI chat completions via the official ``openai`` SDK.

Streams via ``chat.completions.create(stream=True)``. OpenAI streams
text in ``delta.content`` and tool calls in ``delta.tool_calls`` arrays
where each entry carries an ``index``; the same index across chunks
refers to the same tool call (so we accumulate by index). The final
chunk with ``stream_options={"include_usage": True}`` carries token
counts.

The SDK is imported lazily inside ``__init__`` so users without the
``openai`` extra installed can still ``from loomflow.model import
OpenAIModel`` — the import only fires when constructing without
passing a ``client``.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import anyio

from ..core._loop_clients import LoopClients, loop_bound_http
from ..core.ids import new_id
from ..core.types import Message, ModelChunk, Role, ToolCall, ToolDef, Usage
from ..studio import _hooks as _studio
from ._names import canonical_model_name
from ._pricing import bills_cache_writes, estimate_cost
from ._timeout import deadline_from, iter_with_deadline, timeout_error
from ._toolargs import parse_tool_args


@dataclass
class _OAIPartial:
    id: str = ""
    name: str = ""
    args_json: str = ""


# Reasoning-model families reject the legacy ``max_tokens`` parameter
# in favour of ``max_completion_tokens``. Prefix-matched (like the
# reasoning-effort table in ``_effort.py``) so dated snapshots match.
# Older chat models — and OpenAI-compatible third-party servers
# reached via ``base_url`` — still accept ``max_tokens``, so we keep
# it for everything else rather than switching unconditionally.
_MAX_COMPLETION_TOKENS_PREFIXES = ("o1", "o3", "o4", "gpt-5", "gpt-6")

# Chat Completions limits on tool calling, as the API answered for each
# model on 2026-12-22. None at all on these (tools need the Responses
# API) ...
_NO_CHAT_COMPLETIONS_TOOLS = (
    "gpt-6.3-astra", "gpt-6.2-astra", "gpt-6-astra", "gpt-6.2-sol", "gpt-6.1-sol",
)
# ... only with ``reasoning_effort="none"`` on these, whose default is
# higher ...
_CHAT_COMPLETIONS_TOOLS_NEED_NO_REASONING = (
    "gpt-6-sol", "gpt-6-luna", "gpt-6.1-terra", "gpt-5.6",
)
# ... and on these the default works, but no requested effort does.
_CHAT_COMPLETIONS_TOOLS_REJECT_EFFORT = ("gpt-5.5", "gpt-5.4")
_WARNED_TOOL_EFFORT: set[str] = set()


def _apply_chat_tool_limits(model_name: str, kwargs: dict[str, Any]) -> None:
    """Fail clearly, or adjust ``reasoning_effort``, where a model's
    Chat Completions endpoint restricts tool calling."""
    if "tools" not in kwargs:
        return
    name = canonical_model_name(model_name).lower()
    if name.startswith(_NO_CHAT_COMPLETIONS_TOOLS):
        from ..core.errors import PermanentModelError

        raise PermanentModelError(
            f"{model_name} doesn't support tool calling through Chat "
            "Completions (OpenAI requires the Responses API for it). "
            "Use it without tools, or pick a model that has them, such "
            "as gpt-6-luna or gpt-6.1-terra."
        )
    requested = kwargs.get("reasoning_effort")
    if name.startswith(_CHAT_COMPLETIONS_TOOLS_NEED_NO_REASONING) or (
        requested is not None
        and name.startswith(_CHAT_COMPLETIONS_TOOLS_REJECT_EFFORT)
    ):
        if requested not in (None, "none") and model_name not in _WARNED_TOOL_EFFORT:
            _WARNED_TOOL_EFFORT.add(model_name)
            import warnings

            warnings.warn(
                f"{model_name} calls tools through Chat Completions only "
                f"with reasoning_effort='none'; effort={requested!r} is "
                "dropped on requests that offer tools.",
                UserWarning,
                stacklevel=3,
            )
        kwargs["reasoning_effort"] = "none"


# From GPT-5.6 on, OpenAI reuses a cached prompt only up to a breakpoint,
# and places one after the whole opening run of system messages.
_CACHE_BREAKPOINT_MODELS = ("gpt-5.6", "gpt-6")


def _mark_instructions_for_cache(
    model_name: str, client: Any, oai_messages: list[dict[str, Any]]
) -> None:
    """Put a cache breakpoint after the instructions when more system
    messages follow them. Those hold recalled memory, which changes from
    run to run, so without it the instructions are never read from the
    cache and are billed as a cache write every time.

    Only for OpenAI's own endpoint: compatible servers may reject the
    field, as OpenAI's older models do.
    """
    if [m["role"] for m in oai_messages[:2]] != ["system", "system"]:
        return
    host = getattr(getattr(client, "base_url", None), "host", None)
    if not isinstance(host, str) or not (
        host == "api.openai.com" or host.endswith(".api.openai.com")
    ):
        return
    text = oai_messages[0]["content"]
    if not text or not canonical_model_name(model_name).lower().startswith(
        _CACHE_BREAKPOINT_MODELS
    ):
        return
    oai_messages[0]["content"] = [
        {
            "type": "text",
            "text": text,
            "prompt_cache_breakpoint": {"mode": "explicit"},
        }
    ]


def _max_tokens_param(model_name: str) -> str:
    """Pick the output-cap parameter name for a model."""
    name = canonical_model_name(model_name).lower()
    if any(name.startswith(p) for p in _MAX_COMPLETION_TOKENS_PREFIXES):
        return "max_completion_tokens"
    return "max_tokens"


class OpenAIModel:
    """Talks to OpenAI via :class:`openai.AsyncOpenAI`."""

    # Tells the agent loop this adapter translates ``output_schema``
    # into a provider-native call (``response_format=json_schema``,
    # ``strict=True``). When True, the loop skips the redundant
    # in-prompt JSON Schema directive — the API-level constraint is
    # enough on its own. Saves ~2k input tokens per structured-output
    # call without changing reliability (the validate-with-retry
    # path still adds the schema to the retry message if validation
    # ever fails). Off-by-default so unknown / custom adapters keep
    # the prompt-augmentation safety net.
    supports_native_structured_output: bool = True

    def __init__(
        self,
        model: str = "gpt-6-luna",
        *,
        client: Any = None,
        api_key: str | None = None,
        base_url: str | None = None,
        secrets: Any | None = None,
        cost_per_mtoken: tuple[float, float]
        | tuple[float, float, float]
        | None = None,
        request_timeout_s: float | None = None,
    ) -> None:
        self.name = model
        # Per-call wall clock (seconds). Threaded into the SDK as
        # the per-request ``timeout=`` option AND enforced with an
        # anyio deadline (``complete``: fail_after around the call;
        # ``stream``: shared deadline charged against every chunk
        # await) so a hung SSE stream can't block forever. Timeouts
        # raise ``TransientModelError`` — retryable / fallback-worthy.
        self._request_timeout_s = request_timeout_s
        # Optional ``(input_rate, output_rate)`` USD-per-million-token
        # override — takes precedence over the built-in pricing table
        # (negotiated rates, or models the table doesn't know).
        self._cost_per_mtoken = cost_per_mtoken
        if client is not None:
            self._clients = LoopClients(None)
            self._client = client
        else:
            try:
                from openai import AsyncOpenAI
            except ImportError as exc:  # pragma: no cover — depends on user env
                raise ImportError(
                    "OpenAI SDK not installed. "
                    "Install with: pip install 'loomflow[openai]'"
                ) from exc
            # Resolution order for the API key:
            #   1. Explicit ``api_key=`` argument
            #   2. ``secrets.lookup_sync("OPENAI_API_KEY")`` if a
            #      Secrets backend is wired (vault / dict-based)
            #   3. ``os.environ["OPENAI_API_KEY"]`` as the bare
            #      fallback for unconfigured callers
            resolved_key = api_key
            if resolved_key is None and secrets is not None:
                resolved_key = secrets.lookup_sync("OPENAI_API_KEY")
            if resolved_key is None:
                resolved_key = os.environ.get("OPENAI_API_KEY")

            def build() -> Any:
                kwargs: dict[str, Any] = {}
                try:
                    from openai import DefaultAsyncHttpxClient
                except ImportError:  # an SDK too old to export it
                    pass
                else:
                    kwargs["http_client"] = loop_bound_http(DefaultAsyncHttpxClient)
                # Retries happen once, in loomflow's RetryingModel; the
                # SDK's own (2 by default) would multiply them.
                return AsyncOpenAI(
                    api_key=resolved_key, base_url=base_url, max_retries=0, **kwargs
                )

            self._clients = LoopClients(build)
            self._client = self._clients.first

    def _client_for_loop(self) -> Any:
        """The client to use on the running event loop (see
        :class:`~loomflow.core._loop_clients.LoopClients`)."""
        return self._clients.get(self._client)

    def _usage(self, u: Any) -> Usage:
        """OpenAI's usage as loomflow's separate buckets.

        OpenAI uses subset semantics: ``prompt_tokens`` is the TOTAL
        prompt, of which ``prompt_tokens_details.cached_tokens`` were
        cache hits and ``cache_write_tokens`` were written to the cache.
        """
        total_in = getattr(u, "prompt_tokens", 0) or 0
        out_tok = getattr(u, "completion_tokens", 0) or 0
        details = getattr(u, "prompt_tokens_details", None)
        cache_read = getattr(details, "cached_tokens", 0) or 0
        if not cache_read:
            # DeepSeek's OpenAI-compatible API reports cache hits as
            # a top-level ``prompt_cache_hit_tokens`` field (same
            # subset-of-prompt_tokens semantics). Fall back to it so
            # direct-to-DeepSeek callers get honest cache accounting.
            cache_read = getattr(u, "prompt_cache_hit_tokens", 0) or 0
        # Written tokens are their own bucket only where the model bills
        # them at a different rate; elsewhere they're ordinary input.
        cache_write = 0
        if bills_cache_writes(self.name):
            cache_write = getattr(details, "cache_write_tokens", 0) or 0
        in_tok = max(0, total_in - cache_read - cache_write)
        return Usage(
            input_tokens=in_tok,
            cached_input_tokens=cache_read,
            cache_write_tokens=cache_write,
            output_tokens=out_tok,
            cost_usd=estimate_cost(
                self.name,
                in_tok,
                out_tok,
                cached_input_tokens=cache_read,
                cache_write_tokens=cache_write,
                override=self._cost_per_mtoken,
            ),
        )

    def _effort_kwargs(
        self, effort: str | None, strict_effort: bool
    ) -> dict[str, Any]:
        """Translate the reasoning-effort dial into provider kwargs.

        Default is the OpenAI prefix-matched mapping in
        :mod:`loomflow.model._effort`. Subclasses that route through a
        different transport (e.g. :class:`LiteLLMModel` — same wire
        shape, many providers) override this to do their own
        translation, since the ``self.name`` check below only knows
        about real OpenAI models.
        """
        from ._effort import openai_kwargs
        return openai_kwargs(effort, self.name, strict=strict_effort)

    def _response_format(self, output_schema: Any | None) -> dict[str, Any] | None:
        """Build the ``response_format`` payload for an output schema.

        Hook for subclasses: :class:`LiteLLMModel` returns ``None``
        because many routed providers hard-reject
        ``response_format=json_schema`` (the agent loop's prompt-
        augmentation fallback handles structured output there).
        """
        return _build_response_format(output_schema)

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDef] | None = None,
        temperature: float = 1.0,
        max_tokens: int | None = None,
        output_schema: Any | None = None,
        effort: str | None = None,
        strict_effort: bool = False,
        prompt_caching: Any = None,
    ) -> tuple[str, list[ToolCall], Usage, str]:
        """Single-shot completion (no per-chunk yields).

        Tries the OpenAI non-streaming endpoint
        (``stream=False``) first. If that fails — e.g. when a test
        fake client only supports streaming, or a transport doesn't
        honor ``stream=False`` — falls back to consuming
        :meth:`stream` internally and accumulating the result. The
        fallback still saves the per-chunk yield + Event
        construction overhead on the architecture side because
        ReAct calls ``complete`` with a single ``await``.

        ``output_schema`` (when set) is translated to OpenAI's
        ``response_format=json_schema`` with ``strict=True``. The
        model is then constrained at decode time to emit valid JSON
        matching the schema, eliminating the need for the agent
        loop's validation-retry round-trip on the happy path.
        """
        oai_messages = _to_openai_messages(messages)
        _mark_instructions_for_cache(self.name, self._client, oai_messages)
        oai_tools = [_to_openai_tool(t) for t in (tools or [])]

        kwargs: dict[str, Any] = {
            "model": self.name,
            "messages": oai_messages,
            "stream": False,
        }
        if temperature != 1.0:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs[_max_tokens_param(self.name)] = max_tokens
        if oai_tools:
            kwargs["tools"] = oai_tools
        rf = self._response_format(output_schema)
        if rf is not None:
            kwargs["response_format"] = rf
        # Reasoning-effort translation. Adapter knows which OpenAI
        # models accept ``reasoning_effort`` and drops the kwarg on
        # everything else (warn-once or strict-raise depending on
        # the caller). See ``loomflow/model/_effort.py``.
        kwargs.update(self._effort_kwargs(effort, strict_effort))
        _apply_chat_tool_limits(self.name, kwargs)

        # OpenAI prompt caching is **automatic** — no request-side
        # change required. The optional ``prompt_cache_key`` improves
        # cache-hit routing when many requests share a long prefix
        # (e.g. per-user system prompt). Forward it when the caller
        # supplied one via ``PromptCacheConfig(cache_key=...)``.
        # For OpenAI-compatible gateways that fail over across
        # upstream hosts, this key is what pins consecutive requests
        # to one host — without it the prefix cache never gets a
        # second look, so it is the ONLY wire-visible caching knob on
        # this path. Gated on ``enabled`` (the config's master
        # switch); duck-typed configs without the field still forward.
        if (
            prompt_caching is not None
            and getattr(prompt_caching, "enabled", True)
            and getattr(prompt_caching, "cache_key", None)
        ):
            kwargs["prompt_cache_key"] = prompt_caching.cache_key

        # Per-request timeout: SDK-native option (HTTP-layer
        # connect/read timeouts) plus an anyio wall clock — belt and
        # suspenders. Timeout surfaces as a classified
        # TransientModelError so retry/fallback layers react.
        timeout_s = self._request_timeout_s
        if timeout_s is not None:
            kwargs["timeout"] = timeout_s

        client = self._client_for_loop()
        _studio.request_sent(kwargs)
        try:
            if timeout_s is not None:
                with anyio.fail_after(timeout_s):
                    response = await client.chat.completions.create(
                        **kwargs
                    )
            else:
                response = await client.chat.completions.create(**kwargs)
        except TimeoutError as exc:
            raise timeout_error(self.name, timeout_s, exc) from exc
        except (AttributeError, TypeError):
            # Duck-typing fallback ONLY: fake / non-conforming
            # clients that don't accept the non-streaming call shape.
            # Real SDK errors (rate limit, auth, 4xx/5xx) propagate
            # to the retry layer instead of being swallowed and
            # re-issued as a second API call.
            return await _consume_stream(
                self.stream(
                    messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    output_schema=output_schema,
                    effort=effort,
                    strict_effort=strict_effort,
                    prompt_caching=prompt_caching,
                )
            )

        choices = getattr(response, "choices", None) or []
        if not choices:
            # Some clients (test fakes; transports that don't honour
            # ``stream=False``) return an iterator instead of a
            # single response object. Fall back to consuming the
            # adapter's own ``stream`` — it knows how to parse the
            # chunks into ModelChunks.
            if hasattr(response, "__aiter__"):
                return await _consume_stream(
                    self.stream(
                        messages,
                        tools=tools,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        output_schema=output_schema,
                        effort=effort,
                        strict_effort=strict_effort,
                        prompt_caching=prompt_caching,
                    )
                )
            return ("", [], Usage(), "stop")
        choice = choices[0]
        message = getattr(choice, "message", None)

        text = (getattr(message, "content", None) or "") if message else ""

        tool_calls: list[ToolCall] = []
        raw_tool_calls = (
            getattr(message, "tool_calls", None) if message else None
        )
        for tc in raw_tool_calls or []:
            fn = getattr(tc, "function", None)
            name = getattr(fn, "name", "") if fn else ""
            args_json = getattr(fn, "arguments", "") if fn else ""
            # Unusable arguments (cut-off / non-object JSON) are NOT
            # turned into ``{}``: the error rides on the ToolCall and
            # the dispatcher refuses to run it.
            args, args_error = parse_tool_args(args_json)
            tool_calls.append(
                ToolCall(
                    id=getattr(tc, "id", None) or new_id("tc"),
                    tool=name,
                    args=args,
                    args_error=args_error,
                )
            )

        usage = self._usage(getattr(response, "usage", None))
        finish_reason = getattr(choice, "finish_reason", None) or "stop"
        # A structured-output refusal arrives in its own field, with no
        # content and ``finish_reason="stop"``.
        refusal = getattr(message, "refusal", None) if message else None
        if refusal and isinstance(refusal, str):
            text = text or refusal
            if finish_reason == "stop":
                finish_reason = "refusal"
        return text, tool_calls, usage, str(finish_reason)

    async def stream(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDef] | None = None,
        temperature: float = 1.0,
        max_tokens: int | None = None,
        output_schema: Any | None = None,
        effort: str | None = None,
        strict_effort: bool = False,
        prompt_caching: Any = None,
    ) -> AsyncIterator[ModelChunk]:
        oai_messages = _to_openai_messages(messages)
        _mark_instructions_for_cache(self.name, self._client, oai_messages)
        oai_tools = [_to_openai_tool(t) for t in (tools or [])]

        kwargs: dict[str, Any] = {
            "model": self.name,
            "messages": oai_messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if temperature != 1.0:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs[_max_tokens_param(self.name)] = max_tokens
        if oai_tools:
            kwargs["tools"] = oai_tools
        rf = self._response_format(output_schema)
        if rf is not None:
            kwargs["response_format"] = rf
        kwargs.update(self._effort_kwargs(effort, strict_effort))
        _apply_chat_tool_limits(self.name, kwargs)
        # See the ``complete()`` path for the rationale — caching is
        # automatic on OpenAI; only the optional routing hint flows
        # through here (and it's what pins failover gateways to one
        # upstream host so the prefix cache can hit).
        if (
            prompt_caching is not None
            and getattr(prompt_caching, "enabled", True)
            and getattr(prompt_caching, "cache_key", None)
        ):
            kwargs["prompt_cache_key"] = prompt_caching.cache_key

        # Per-request timeout: forward the SDK-native option and set
        # up a shared wall-clock deadline covering both the initial
        # request and the whole chunk iteration below
        # (``iter_with_deadline`` kills a hung SSE stream by bounding
        # every next-chunk await against it).
        timeout_s = self._request_timeout_s
        if timeout_s is not None:
            kwargs["timeout"] = timeout_s
        deadline = deadline_from(timeout_s)

        partials: dict[int, _OAIPartial] = {}
        usage = Usage()
        finish_reason: str | None = None
        refused = False
        saw_usage = False

        client = self._client_for_loop()
        _studio.request_sent(kwargs)
        try:
            if deadline is not None:
                with anyio.fail_after(
                    max(0.0, deadline - anyio.current_time())
                ):
                    stream = await client.chat.completions.create(
                        **kwargs
                    )
            else:
                stream = await client.chat.completions.create(**kwargs)
        except TimeoutError as exc:
            raise timeout_error(self.name, timeout_s, exc) from exc
        async for chunk in iter_with_deadline(
            stream, deadline, self.name, timeout_s
        ):
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                usage = self._usage(chunk_usage)
                saw_usage = True

            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            choice = choices[0]
            fr = getattr(choice, "finish_reason", None)
            if fr:
                finish_reason = fr
            delta = getattr(choice, "delta", None)
            if delta is None:
                continue

            content = getattr(delta, "content", None)
            if content:
                yield ModelChunk(kind="text", text=content)
            refusal = getattr(delta, "refusal", None)
            if refusal and isinstance(refusal, str):
                refused = True
                yield ModelChunk(kind="text", text=refusal)

            tool_call_deltas = getattr(delta, "tool_calls", None)
            if tool_call_deltas:
                for tc in tool_call_deltas:
                    idx = getattr(tc, "index", 0) or 0
                    p = partials.setdefault(idx, _OAIPartial())
                    tc_id = getattr(tc, "id", None)
                    if tc_id:
                        p.id = tc_id
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        fn_name = getattr(fn, "name", None)
                        if fn_name:
                            p.name = fn_name
                        fn_args = getattr(fn, "arguments", None)
                        if fn_args:
                            p.args_json += fn_args

        if finish_reason is None:
            # Usage comes in the last chunk of a full reply, so with it
            # the server merely left the reason out. Without it the
            # connection ended early: don't call that a normal stop.
            finish_reason = "stop" if saw_usage else "incomplete"
        if refused and finish_reason == "stop":
            finish_reason = "refusal"

        # OpenAI emits each tool call across many deltas keyed by index;
        # only after the stream ends do we have a complete picture.
        for idx in sorted(partials.keys()):
            p = partials[idx]
            # See ``complete()``: unusable arguments are flagged, not
            # replaced by ``{}``.
            args, args_error = parse_tool_args(p.args_json)
            if not p.args_json.strip() and finish_reason in ("incomplete", "length"):
                # Cut off before the first argument: not a call with none.
                args_error = (
                    "this tool call was cut off before its arguments were complete"
                )
            yield ModelChunk(
                kind="tool_call",
                tool_call=ToolCall(
                    id=p.id or new_id("tc"),
                    tool=p.name,
                    args=args,
                    args_error=args_error,
                ),
            )

        yield ModelChunk(
            kind="finish",
            finish_reason=finish_reason,
            usage=usage,
        )


# ---------------------------------------------------------------------------
# Stream-consumption fallback for complete()
# ---------------------------------------------------------------------------


async def _consume_stream(
    chunks: AsyncIterator[ModelChunk],
) -> tuple[str, list[ToolCall], Usage, str]:
    """Drain a ``ModelChunk`` stream into the same return tuple as
    :meth:`OpenAIModel.complete`. Used when the non-streaming
    transport isn't available."""
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    usage = Usage()
    finish_reason = "stop"
    async for chunk in chunks:
        _studio.drained(chunk)
        if chunk.kind == "text" and chunk.text is not None:
            text_parts.append(chunk.text)
        elif (
            chunk.kind == "tool_call" and chunk.tool_call is not None
        ):
            tool_calls.append(chunk.tool_call)
        elif chunk.kind == "finish":
            if chunk.usage is not None:
                usage = chunk.usage
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
    return "".join(text_parts), tool_calls, usage, finish_reason


async def _replay(it: AsyncIterator[Any]) -> AsyncIterator[ModelChunk]:
    """Last-resort: yield from an unknown async iterator that we
    couldn't classify as a Response. Only used when a fake test
    client returns an iterator from a ``stream=False`` call."""
    async for item in it:
        if isinstance(item, ModelChunk):
            yield item


# ---------------------------------------------------------------------------
# Message conversion
# ---------------------------------------------------------------------------


def _to_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert our messages to OpenAI's role/tool_call_id wire format."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == Role.SYSTEM:
            out.append({"role": "system", "content": m.content})
        elif m.role == Role.USER:
            if m.images:
                # Vision: OpenAI wants content as a list of parts — the
                # text, then each image as a base64 data-URI image_url.
                parts: list[dict[str, Any]] = []
                if m.content:
                    parts.append({"type": "text", "text": m.content})
                for img in m.images:
                    parts.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{img.media_type};base64,{img.data}"
                        },
                    })
                out.append({"role": "user", "content": parts})
            else:
                out.append({"role": "user", "content": m.content})
        elif m.role == Role.ASSISTANT:
            msg: dict[str, Any] = {"role": "assistant"}
            # ``content`` is required unless there are tool calls.
            if m.content or not m.tool_calls:
                msg["content"] = m.content or ""
            if m.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.tool,
                            "arguments": json.dumps(tc.args),
                        },
                    }
                    for tc in m.tool_calls
                ]
            out.append(msg)
        elif m.role == Role.TOOL:
            out.append(
                {
                    "role": "tool",
                    "content": m.content,
                    "tool_call_id": m.tool_call_id or "",
                }
            )
    return out


def _to_openai_tool(t: ToolDef) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": t.name,
            "description": t.description,
            "parameters": t.input_schema or {"type": "object", "properties": {}},
        },
    }


def _build_response_format(output_schema: Any | None) -> dict[str, Any] | None:
    """Translate a Pydantic ``BaseModel`` subclass into OpenAI's
    ``response_format=json_schema`` payload.

    Returns ``None`` when the caller didn't request structured
    output, or when the supplied object isn't a Pydantic model
    (defensive — the protocol types this loosely as ``Any``).

    The ``strict=True`` flag tells OpenAI to enforce the schema at
    decode time. The model is constrained to emit valid JSON
    matching the schema, which means the agent loop's
    validation-with-retry path becomes a fallback that almost
    never fires. Supported on ``gpt-4o``
    and newer; older models silently fall back to
    prompt-augmentation behaviour at the OpenAI side.

    Pydantic's emitted schemas are *not* compatible with OpenAI's
    strict mode out of the box: strict mode requires every object
    to carry ``additionalProperties: false`` AND lists every
    property in ``required``. We normalise the schema in place
    before sending so callers don't need to hand-roll a strict-
    compatible Pydantic model.
    """
    if output_schema is None:
        return None
    # Tagged unions (``A | B``) — OpenAI strict mode requires the
    # root schema to be a single ``type: object``, so we can't use
    # native response_format here. The agent loop's prompt-
    # augmentation + validate-with-retry path handles unions
    # correctly; returning ``None`` opts into that fallback.
    if not (isinstance(output_schema, type) and hasattr(output_schema, "model_json_schema")):
        return None
    schema_method = getattr(output_schema, "model_json_schema", None)
    if not callable(schema_method):
        return None
    name = _schema_name(output_schema)
    raw = schema_method()
    if _has_free_form_object(raw):
        # A ``dict[str, X]`` (or untyped ``dict``) field can't be
        # strict: strict mode needs ``additionalProperties: false``,
        # which would leave the model able to return only ``{}``.
        # Send the schema unconstrained; the agent loop validates.
        return {
            "type": "json_schema",
            "json_schema": {"name": name, "schema": raw, "strict": False},
        }
    schema = _normalise_schema_for_openai_strict(raw)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "schema": schema,
            "strict": True,
        },
    }


def _schema_name(output_schema: Any) -> str:
    """The model's name in the characters OpenAI allows (letters,
    digits, ``_``, ``-``; at most 64): a generic model is called
    ``Page[int]``."""
    name = re.sub(r"[^a-zA-Z0-9_-]+", "_", getattr(output_schema, "__name__", ""))
    return name.strip("_")[:64] or "Output"


def _has_free_form_object(schema: Any) -> bool:
    """Does any object in ``schema`` take arbitrary keys (a mapping
    field) rather than a fixed set of ``properties``?"""
    if isinstance(schema, list):
        return any(_has_free_form_object(v) for v in schema)
    if not isinstance(schema, dict):
        return False
    if schema.get("type") == "object" and "properties" not in schema:
        if schema.get("additionalProperties", True) is not False:
            return True
    return any(_has_free_form_object(v) for v in schema.values())


def _normalise_schema_for_openai_strict(schema: Any) -> Any:
    """Mutate a JSON Schema in place so it satisfies OpenAI's
    ``response_format=json_schema, strict=True`` constraints.

    Two transformations are applied to every nested ``"type":
    "object"`` node (top-level + ``$defs`` + nested properties):

    1. ``additionalProperties`` is set to ``False`` if not already
       present. OpenAI strict mode rejects schemas that don't
       explicitly forbid extra fields.
    2. The ``required`` array is set to every key in
       ``properties``. Strict mode rejects schemas with optional
       properties; Pydantic ``Optional[T]`` fields are emitted as
       ``anyOf: [T, null]`` which strict mode DOES accept when
       listed as required, so this is the right move.

    3. A ``$ref`` with sibling keywords (Pydantic puts a field's
       ``description`` / ``default`` next to it) is inlined, as the
       openai SDK's ``to_strict_json_schema`` does: strict mode
       rejects ``$ref`` combined with other keys.
    4. ``default: null`` is dropped (strict mode rejects it).

    Returns the same object (mutated). Non-dict inputs return
    unchanged.
    """
    return _normalise_strict(schema, schema)


def _resolve_ref(root: Any, ref: str) -> Any:
    node = root
    for part in ref.removeprefix("#/").split("/"):
        node = node[part]
    return node


def _normalise_strict(schema: Any, root: Any) -> Any:
    if isinstance(schema, dict):
        ref = schema.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/") and len(schema) > 1:
            siblings = {k: v for k, v in schema.items() if k != "$ref"}
            schema.clear()
            schema.update({**_resolve_ref(root, ref), **siblings})
        if "default" in schema and schema["default"] is None:
            del schema["default"]
        # Walk $defs first so the referenced sub-schemas are
        # normalised before strict-mode validation reads them.
        defs = schema.get("$defs")
        if isinstance(defs, dict):
            for d in defs.values():
                _normalise_strict(d, root)
        if schema.get("type") == "object":
            schema["additionalProperties"] = False
            props = schema.get("properties")
            if isinstance(props, dict):
                schema["required"] = list(props.keys())
                for v in props.values():
                    _normalise_strict(v, root)
        # Recurse into other constructs (anyOf / oneOf / allOf /
        # arrays / etc.) so nested objects deeper in the tree are
        # also normalised.
        for key, v in list(schema.items()):
            if key in ("$defs", "properties"):
                continue
            if isinstance(v, (dict, list)):
                _normalise_strict(v, root)
    elif isinstance(schema, list):
        for item in schema:
            _normalise_strict(item, root)
    return schema
