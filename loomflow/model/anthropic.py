"""Adapter for Anthropic's Claude models via the official ``anthropic`` SDK.

Streams via ``messages.stream``; normalises Anthropic's event types into
our :class:`ModelChunk` shape:

* ``text_delta`` -> ``ModelChunk(kind="text", text=...)``
* ``thinking_delta`` -> ``ModelChunk(kind="thinking", text=...)``;
  the full thinking block (content + signature) is captured so it
  can be replayed on the next assistant turn (extended thinking +
  tool use requires signed thinking blocks to round-trip)
* ``input_json_delta`` accumulates partial tool-use JSON; on
  ``content_block_stop`` we emit ``ModelChunk(kind="tool_call", ...)``
* ``message_delta`` carries the final ``stop_reason`` and output token
  count; ``message_start`` carries the input token count
* a single trailing ``ModelChunk(kind="finish", ...)`` is emitted when
  the stream ends, regardless of whether tools were called

The SDK is imported lazily inside ``__init__`` so users can
``from loomflow.model import AnthropicModel`` without the
``anthropic`` extra installed; the import only fires when the
constructor needs to build a default client.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import anyio

from ..core._loop_clients import LoopClients, loop_bound_http
from ..core.types import Message, ModelChunk, Role, ToolCall, ToolDef, Usage
from ..studio import _hooks as _studio
from ._names import canonical_model_name
from ._pricing import estimate_cost
from ._timeout import deadline_from, iter_with_deadline, timeout_error
from ._toolargs import parse_tool_args


def _cache_control_for(prompt_caching: Any) -> dict[str, Any] | None:
    """Build the ``cache_control`` block for Anthropic's API when
    caching is enabled, otherwise return ``None``.

    Anthropic accepts ``{"type": "ephemeral"}`` (5-min TTL, default)
    or ``{"type": "ephemeral", "ttl": "1h"}`` (1-hour TTL at 2x
    write premium). The dict goes onto the LAST cacheable content
    block in ``system`` / ``tools`` / ``messages`` — Anthropic
    caches everything up to and including that breakpoint.
    """
    if prompt_caching is None or not getattr(prompt_caching, "enabled", False):
        return None
    ttl = getattr(prompt_caching, "ttl", "5m")
    out: dict[str, Any] = {"type": "ephemeral"}
    if ttl == "1h":
        out["ttl"] = "1h"
    return out


def _apply_anthropic_cache_control(
    kwargs: dict[str, Any],
    system_parts: list[str],
    anth_tools: list[dict[str, Any]],
    cache_ctrl: dict[str, Any] | None,
    messages: list[dict[str, Any]] | None = None,
) -> None:
    """Inject Anthropic cache breakpoints when caching is enabled.

    Anthropic accepts **up to four** ``cache_control`` markers per
    request, each creating an independent cache entry (the longest
    matching prefix wins on read). We use them like this:

    1. The LAST content block of the FINAL message — caches the
       whole conversation prefix, so multi-turn agent loops re-read
       the growing history at the 0.1x cache rate instead of paying
       the full input rate on every turn (quadratic cost otherwise).
    2. The LAST tool definition — caches the entire tool array.
    3. The LAST *system content block* — caches the full system
       prompt (catches turns where recall is empty / unchanged).
    4. One earlier system block, working backward — caches a stable
       prefix (instructions / memory) independently of any
       per-turn-volatile recall block that sits later.

    Budget accounting: 1 breakpoint is reserved for the message
    tail whenever ``messages`` is supplied and 1 for tools whenever
    any exist; system blocks get the remainder (never more than 3).
    Typical fully-loaded request: 2 system + 1 tools + 1 message
    tail = the 4 the API supports.

    Mutates in place: rewrites ``kwargs["system"]`` as a
    content-block list, annotates ``anth_tools[-1]``, and rewrites
    the final message's content into block form (if needed) to
    carry the tail marker.
    """
    if cache_ctrl is None:
        return
    tail_marked = _mark_message_tail(messages, cache_ctrl)
    # Empty text blocks can't be cached (or sent): drop them.
    system_parts = [part for part in system_parts if part]
    if system_parts:
        # Build content blocks for each system part; mark the LAST
        # N with cache_control. Anthropic supports 4 breakpoints
        # total; reserve 1 for tools and 1 for the message tail
        # when they're in play, cap at 3 regardless.
        reserved = (1 if anth_tools else 0) + (1 if tail_marked else 0)
        max_system_markers = min(3, 4 - reserved)
        n_parts = len(system_parts)
        n_marked = min(max_system_markers, n_parts)
        first_marked = n_parts - n_marked

        blocks: list[dict[str, Any]] = []
        for i, part in enumerate(system_parts):
            block: dict[str, Any] = {"type": "text", "text": part}
            if i >= first_marked:
                block["cache_control"] = cache_ctrl
            blocks.append(block)
        kwargs["system"] = blocks
    if anth_tools:
        # Annotate the LAST tool with cache_control; caches every
        # tool definition up to and including this one.
        anth_tools[-1] = {**anth_tools[-1], "cache_control": cache_ctrl}
        kwargs["tools"] = anth_tools


def _mark_message_tail(
    messages: list[dict[str, Any]] | None,
    cache_ctrl: dict[str, Any],
) -> bool:
    """Place ``cache_control`` on the last content block of the final
    message so the whole conversation prefix is cached. Rewrites a
    plain-string ``content`` into block form when needed. Returns
    ``True`` when a marker was placed (so the caller's breakpoint
    accounting stays under the API's limit of 4)."""
    if not messages:
        return False
    final = messages[-1]
    content = final.get("content")
    if isinstance(content, str):
        if not content:
            return False
        final["content"] = [
            {"type": "text", "text": content, "cache_control": cache_ctrl}
        ]
        return True
    if isinstance(content, list) and content:
        last = content[-1]
        # Thinking blocks can't carry cache_control; everything else
        # we emit (text / image / tool_use / tool_result) can.
        if isinstance(last, dict) and last.get("type") not in (
            "thinking",
            "redacted_thinking",
        ):
            content[-1] = {**last, "cache_control": cache_ctrl}
            return True
    return False

DEFAULT_MAX_TOKENS = 4096

# The default on requests where the model thinks adaptively: thinking is
# billed against ``max_tokens`` too, and 4096 can be gone before the
# answer starts. Below the size where the SDK insists on streaming.
DEFAULT_THINKING_MAX_TOKENS = 16_000

# Stop reasons of a reply that must be discarded (stop-reason docs): its
# tool calls are partial or don't match their schema, so they never
# reach the agent loop.
_DISCARDED_STOP_REASONS = frozenset({"schema_enforcement_failed", "refusal"})

# When extended thinking is enabled, ``max_tokens`` must exceed
# ``thinking.budget_tokens`` (the budget is carved out of it). We
# guarantee at least this much headroom for the visible response.
_THINKING_MAX_TOKENS_HEADROOM = 4096

# How many responses' worth of thinking blocks the adapter remembers
# for replay (keyed by tool_use id). Eviction is LRU: every replay
# hit in ``_to_anthropic_messages`` moves the entry to the end, so
# blocks still referenced by a live conversation's history stay
# resident while dead conversations' entries age out first. The cap
# only bites once more than this many *live* replayed turns exist
# across every conversation sharing this model instance — a
# residual limitation, since the adapter has no conversation
# identity to scope the cache by (entries are keyed only by
# tool_use id).
_THINKING_CACHE_MAX = 4096

_THINKING_TYPES = ("thinking", "redacted_thinking")


def _reconcile_thinking_kwargs(kwargs: dict[str, Any]) -> None:
    """Fix up request kwargs when extended thinking is enabled.

    The API rejects requests where (a) ``budget_tokens`` >=
    ``max_tokens`` — the thinking budget is carved out of the output
    budget — or (b) ``temperature`` is set to anything but 1 while
    thinking is on. Mutates ``kwargs`` in place:

    * raises ``max_tokens`` to ``budget_tokens + headroom`` unless
      the caller already asked for more, and
    * drops ``temperature`` entirely (the API default of 1 is the
      only legal value with thinking).
    """
    thinking = kwargs.get("thinking")
    if not isinstance(thinking, dict) or not thinking:
        return
    # Temperature must be unset (or exactly 1) with thinking on.
    kwargs.pop("temperature", None)
    extra = kwargs.get("extra_body")
    if isinstance(extra, dict):
        extra.pop("temperature", None)
        if not extra:
            kwargs.pop("extra_body")
    budget = thinking.get("budget_tokens")
    if isinstance(budget, int):
        floor = budget + _THINKING_MAX_TOKENS_HEADROOM
        current = kwargs.get("max_tokens")
        if not isinstance(current, int) or current < floor:
            kwargs["max_tokens"] = floor


def _temperature_kwargs(method: Any, temperature: float) -> dict[str, Any]:
    """Request kwargs carrying ``temperature``, or nothing at the default.

    1.0 is the API default and means "not set": we never send it, as
    current models reject any non-default value and anthropic SDK 1.x
    removed ``temperature`` from ``messages.create`` / ``stream``
    (passing it is a ``TypeError``). A caller who sets another value
    gets it as a keyword where the SDK still has one, else in
    ``extra_body``.
    """
    if temperature == 1.0:
        return {}
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return {"temperature": temperature}
    if "temperature" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        return {"temperature": temperature}
    return {"extra_body": {"temperature": temperature}}


def _fit_to_sdk(method: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Move request fields the installed SDK's ``method`` doesn't take
    as keywords (API features newer than the SDK, e.g.
    ``output_config`` on anthropic 0.x) into ``extra_body``."""
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    fitted: dict[str, Any] = {}
    extra = dict(kwargs.get("extra_body") or {})
    for key, value in kwargs.items():
        if key == "extra_body":
            continue
        if key in params:
            fitted[key] = value
        else:
            extra[key] = value
    if extra:
        fitted["extra_body"] = extra
    return fitted


def _claude_version(model_name: str) -> tuple[str, int, int] | None:
    """``("opus", 5, 6)`` for ``claude-opus-5-6[-date]``; ``None`` for
    names that aren't ``claude-<family>-<major>[-<minor>]``."""
    m = re.match(
        r"claude-(fable|mythos|opus|sonnet|haiku)-(\d{1,2})(?!\d)(?:-(\d{1,2})(?!\d))?",
        canonical_model_name(model_name).lower(),
    )
    return None if m is None else (m[1], int(m[2]), int(m[3] or 0))


def _thinks_by_default(model_name: str) -> bool:
    """Does the model think when the request doesn't mention thinking?
    True from Claude 5 on."""
    version = _claude_version(model_name)
    return version is not None and version[1] >= 5


def _checks_thinking_prefix(model_name: str) -> bool:
    """Does the API reject a replayed thinking block when anything
    before it changed? (Preserved-thinking docs: from 5.1 on.)"""
    version = _claude_version(model_name)
    return version is not None and version[1:] >= (5, 1)


def _rejects_forced_tools(model_name: str) -> bool:
    """Is ``tool_choice`` ``any`` / ``tool`` a 400 on this model?
    (Define-tools docs: from 5.1 on, except Haiku.)"""
    version = _claude_version(model_name)
    return version is not None and version[0] != "haiku" and version[1:] >= (5, 1)


class _Prefix:
    """Running fingerprint of a request (system, tools, then each
    message as sent). A thinking block is only valid behind the request
    prefix it was written for, so replay compares fingerprints."""

    def __init__(self, known: dict[str, str]) -> None:
        self._known = known
        self._hash = hashlib.sha256()

    def add(self, part: Any) -> None:
        self._hash.update(
            json.dumps(part, sort_keys=True, default=str).encode("utf-8", "surrogatepass")
        )
        self._hash.update(b"\0")

    def digest(self) -> str:
        return self._hash.hexdigest()

    def matches(self, key: str) -> bool:
        return self._known.get(key) == self.digest()


@dataclass
class _PartialTool:
    id: str = ""
    name: str = ""
    args_json: str = ""


@dataclass
class _PartialThinking:
    """Accumulates a streamed thinking block (content + signature)."""

    thinking: str = ""
    signature: str = ""


class AnthropicModel:
    """Talks to Claude via :class:`anthropic.AsyncAnthropic`."""

    # See ``OpenAIModel.supports_native_structured_output``. On models
    # with JSON outputs (Claude 4.5 and later) ``output_schema`` is sent
    # as ``output_config.format``: the reply is constrained to the
    # schema and real tools stay callable. Older models, and schemas
    # the API's JSON-schema subset can't express, fall back to a
    # synthetic ``__output__`` tool.
    supports_native_structured_output: bool = True

    def __init__(
        self,
        model: str = "claude-opus-4-7",
        *,
        client: Any = None,
        api_key: str | None = None,
        max_tokens: int | None = None,
        secrets: Any | None = None,
        cost_per_mtoken: tuple[float, float]
        | tuple[float, float, float]
        | None = None,
        request_timeout_s: float | None = None,
    ) -> None:
        self.name = model
        # ``None``: 4096, or 16000 when the model thinks adaptively.
        self._max_tokens = max_tokens or DEFAULT_MAX_TOKENS
        self._max_tokens_given = max_tokens is not None
        # Per-call wall clock (seconds). Threaded into the SDK as the
        # per-request ``timeout=`` option AND enforced with an anyio
        # deadline (``complete``: fail_after around the call;
        # ``stream``: a shared deadline charged against every SSE
        # event await), so a hung stream can't block forever.
        # Timeouts raise ``TransientModelError`` — retryable /
        # fallback-worthy.
        self._request_timeout_s = request_timeout_s
        # Optional ``(input_rate, output_rate)`` USD-per-million-token
        # override — takes precedence over the built-in pricing table
        # (negotiated rates, or models the table doesn't know).
        self._cost_per_mtoken = cost_per_mtoken
        # Extended-thinking replay cache: maps the FIRST tool_use id
        # of a response to its content blocks in their original order
        # (thinking blocks whole, tool_use blocks by id). The API wants
        # the signed thinking blocks back where they were when the
        # turn contains tool_use; ``Message`` doesn't carry them, so
        # the adapter remembers them here and ``_to_anthropic_messages``
        # replays them. Bounded LRU (see _THINKING_CACHE_MAX):
        # replay hits refresh an entry, so entries still referenced
        # by a live conversation's history survive eviction.
        self._thinking: dict[str, list[dict[str, Any]]] = {}
        # Per entry: the fingerprint of the request it answered (only
        # for models that check it; see ``_checks_thinking_prefix``).
        self._thinking_prefix: dict[str, str] = {}
        if client is not None:
            self._clients = LoopClients(None)
            self._client = client
        else:
            try:
                from anthropic import AsyncAnthropic
            except ImportError as exc:  # pragma: no cover — depends on user env
                raise ImportError(
                    "Anthropic SDK not installed. "
                    "Install with: pip install 'loomflow[anthropic]'"
                ) from exc
            # Resolution order: api_key= → secrets.lookup_sync →
            # os.environ. Same precedence as OpenAIModel — see the
            # comment there for rationale.
            resolved_key = api_key
            if resolved_key is None and secrets is not None:
                resolved_key = secrets.lookup_sync("ANTHROPIC_API_KEY")
            if resolved_key is None:
                resolved_key = os.environ.get("ANTHROPIC_API_KEY")

            def build() -> Any:
                kwargs: dict[str, Any] = {}
                try:
                    from anthropic import DefaultAsyncHttpxClient
                except ImportError:  # an SDK too old to export it
                    pass
                else:
                    kwargs["http_client"] = loop_bound_http(DefaultAsyncHttpxClient)
                # Retries happen once, in loomflow's RetryingModel; the
                # SDK's own (2 by default) would multiply them.
                return AsyncAnthropic(api_key=resolved_key, max_retries=0, **kwargs)

            self._clients = LoopClients(build)
            self._client = self._clients.first

    def _client_for_loop(self) -> Any:
        """The client to use on the running event loop (see
        :class:`~loomflow.core._loop_clients.LoopClients`)."""
        return self._clients.get(self._client)

    async def count_tokens(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDef] | None = None,
        effort: str | None = None,
        strict_effort: bool = False,
    ) -> int:
        """Native token count via Anthropic's
        ``messages.count_tokens`` beta endpoint — exact, no
        round-trip cost beyond a single API call.

        Mirrors the same ``messages`` / ``tools`` shaping the
        ``complete`` and ``stream`` paths use, so the count is
        what the actual completion would be billed for. Pass the
        same ``effort`` the real call will use: thinking blocks
        are replayed into the request only when thinking is
        enabled for that request (they're stripped when it's
        off), so the count matches the real construction either
        way. :func:`loomflow.model.count_tokens.count_tokens`
        discovers this method via ``hasattr`` and prefers it over
        the tiktoken / char-based fallbacks.
        """
        anth_tools = [_to_anthropic_tool(t) for t in (tools or [])]
        system_parts, anth_messages, _ = self._convert(
            messages, anth_tools, self._thinking_map_for(effort, strict_effort)
        )
        kwargs: dict[str, Any] = {
            "model": self.name,
            "messages": anth_messages,
        }
        if system_parts:
            kwargs["system"] = "\n\n".join(system_parts)
        if anth_tools:
            kwargs["tools"] = anth_tools
        # The ``count_tokens`` endpoint is on the ``messages``
        # namespace and returns ``{"input_tokens": N}``. Older
        # SDKs route it through ``messages.beta.count_tokens``;
        # we try the modern path first and fall back.
        try:
            resp = await self._client_for_loop().messages.count_tokens(**kwargs)
        except (AttributeError, TypeError):
            resp = await self._client_for_loop().beta.messages.count_tokens(
                **kwargs
            )
        return int(getattr(resp, "input_tokens", 0))

    def _structured_output(
        self,
        output_schema: Any | None,
        anth_tools: list[dict[str, Any]],
        *,
        thinking: bool,
    ) -> tuple[dict[str, Any] | None, str, dict[str, Any] | None]:
        """How to ask for ``output_schema``: ``(output_config.format,
        synthetic tool name, tool_choice)``.

        Models with JSON outputs get ``output_config.format`` and no
        tool_choice, so real tools stay callable. Otherwise a
        synthetic ``__output__`` tool is appended to ``anth_tools``:
        forced when it's the only tool, required-among-tools
        (``any``) when there are others, and left to the model
        (``auto``) when thinking is on, since a forced tool_choice
        can't be combined with manual extended thinking, and on models
        that reject a forced tool_choice altogether.
        """
        if output_schema is None:
            return None, "", None
        if _supports_json_outputs(self.name):
            schema = _json_output_schema(output_schema)
            if schema is not None:
                return {"type": "json_schema", "schema": schema}, "", None
        synthetic = _schema_as_tool(output_schema)
        if synthetic is None:
            return None, "", None
        others = bool(anth_tools)
        anth_tools.append(synthetic)
        name = str(synthetic["name"])
        if thinking or _rejects_forced_tools(self.name):
            return None, name, None
        if others:
            return None, name, {"type": "any"}
        return None, name, {"type": "tool", "name": name}

    def _effort_kwargs(
        self, effort: str | None, strict_effort: bool
    ) -> dict[str, Any]:
        """Translate ``effort`` into Anthropic request kwargs (the
        ``thinking`` / ``output_config`` shape for this model)."""
        from ._effort import anthropic_kwargs

        return anthropic_kwargs(effort, self.name, strict=strict_effort)

    def _thinking_map_for(
        self, effort: str | None, strict_effort: bool
    ) -> dict[str, list[dict[str, Any]]] | None:
        """The thinking replay cache — but only when this request
        thinks: because ``effort`` asks for it, or because the model
        does so by default. Older models require the signed blocks when
        thinking is ON and reject them when it is OFF, so replay is
        gated on the actual request configuration."""
        thinking = self._effort_kwargs(effort, strict_effort).get("thinking")
        return self._thinking if thinking or _thinks_by_default(self.name) else None

    def _convert(
        self,
        messages: list[Message],
        anth_tools: list[dict[str, Any]],
        thinking_map: dict[str, list[dict[str, Any]]] | None,
    ) -> tuple[list[str], list[dict[str, Any]], str | None]:
        """``_to_anthropic_messages`` plus, for models that check it,
        the fingerprint of the request (else ``None``)."""
        prefix: _Prefix | None = None
        if thinking_map is not None and _checks_thinking_prefix(self.name):
            prefix = _Prefix(self._thinking_prefix)
            prefix.add([m.content for m in messages if m.role == Role.SYSTEM])
            prefix.add(anth_tools)
        system_parts, out = _to_anthropic_messages(
            messages, thinking_map=thinking_map, prefix=prefix
        )
        return system_parts, out, None if prefix is None else prefix.digest()

    def _output_cap(
        self, max_tokens: int | None, effort_kwargs: dict[str, Any]
    ) -> int:
        """``max_tokens`` for a request: the caller's, else the default
        (higher when the model thinks adaptively)."""
        if max_tokens:
            return max_tokens
        adaptive = (effort_kwargs.get("thinking") or {}).get("type") == "adaptive"
        if not self._max_tokens_given and (adaptive or _thinks_by_default(self.name)):
            return DEFAULT_THINKING_MAX_TOKENS
        return self._max_tokens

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
        """Single-shot non-streaming completion.

        Calls ``client.messages.create(...)`` (no ``stream=True``,
        no ``stream`` context manager) — Anthropic returns the full
        ``Message`` in one HTTP response. We walk its ``content``
        blocks once to assemble ``(text, tool_calls, usage,
        stop_reason)``. Used by the non-streaming hot path
        (``agent.run()``); ``agent.stream()`` keeps using
        :meth:`stream`.

        ``output_schema`` (when set) is implemented via the
        forced-tool-call pattern Anthropic recommends for structured
        output: a synthetic ``__output__`` tool is appended to the
        tool list with the schema as its ``input_schema``, and
        ``tool_choice`` forces the model to invoke it. The model's
        constrained tool-args are extracted and returned as the
        message ``text`` (a JSON string the agent loop can parse).

        Falls back to consuming :meth:`stream` if the underlying
        client doesn't expose a working ``messages.create`` (test
        fakes that only support streaming). Real SDK errors — rate
        limits, auth, 4xx/5xx — propagate so :class:`RetryingModel`
        can classify them.
        """
        # Reasoning-effort translation, resolved FIRST because it
        # decides whether thinking is on for this request — which
        # gates thinking-block replay in the message conversion
        # below (the API rejects thinking blocks when thinking is
        # off, and requires them leading tool_use turns when on).
        effort_kwargs = self._effort_kwargs(effort, strict_effort)
        anth_tools = [_to_anthropic_tool(t) for t in (tools or [])]
        json_format, synthetic_tool_name, tool_choice = self._structured_output(
            output_schema, anth_tools, thinking=bool(effort_kwargs.get("thinking"))
        )
        system_parts, anth_messages, request_prefix = self._convert(
            messages, anth_tools, self._thinking_map_for(effort, strict_effort)
        )

        create = getattr(getattr(self._client_for_loop(), "messages", None), "create", None)
        kwargs: dict[str, Any] = {
            "model": self.name,
            "messages": anth_messages,
            "max_tokens": self._output_cap(max_tokens, effort_kwargs),
            **_temperature_kwargs(create, temperature),
        }
        if system_parts:
            # Default: join into one string (caching-off shape).
            # ``_apply_anthropic_cache_control`` below rewrites this
            # into a content-block list when caching is enabled.
            kwargs["system"] = "\n\n".join(system_parts)
        if anth_tools:
            kwargs["tools"] = anth_tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        # Reasoning-effort kwargs (resolved above). Adapter picks the
        # regime (adaptive + output_config.effort, or budget_tokens)
        # from the model name; drops the kwarg with a warning on
        # models that don't support it.
        kwargs.update(effort_kwargs)
        if json_format is not None:
            kwargs["output_config"] = {
                **kwargs.get("output_config", {}),
                "format": json_format,
            }
        # Thinking constraints: budget_tokens < max_tokens, and
        # temperature must stay at the API default.
        _reconcile_thinking_kwargs(kwargs)

        # Prompt cache injection (no-op when caching is disabled).
        # Must run AFTER ``kwargs["tools"]`` / ``kwargs["system"]``
        # are set, since the helper rewrites them with cache_control
        # markers when enabled.
        cache_ctrl = _cache_control_for(prompt_caching)
        _apply_anthropic_cache_control(
            kwargs, system_parts, anth_tools, cache_ctrl,
            messages=anth_messages,
        )

        # Per-request timeout: SDK-native option (HTTP-layer
        # connect/read timeouts) plus an anyio wall clock below —
        # belt and suspenders. Timeout surfaces as a classified
        # TransientModelError so retry/fallback layers react.
        timeout_s = self._request_timeout_s
        if timeout_s is not None:
            kwargs["timeout"] = timeout_s

        async def via_stream() -> tuple[str, list[ToolCall], Usage, str]:
            return await _consume_anthropic_stream(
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

        if create is None:
            # Clients without ``messages.create`` (stream-only fakes)
            # go through the streaming path. Anything a real call
            # raises propagates to the retry layer: catching
            # TypeError here once hid an SDK signature break.
            return await via_stream()
        kwargs = _fit_to_sdk(create, kwargs)
        _studio.request_sent(kwargs)
        try:
            if timeout_s is not None:
                with anyio.fail_after(timeout_s):
                    response = await create(**kwargs)
            else:
                response = await create(**kwargs)
        except TimeoutError as exc:
            raise timeout_error(self.name, timeout_s, exc) from exc
        except ValueError as exc:
            # Before sending, the SDK refuses a non-streaming request
            # whose ``max_tokens`` could take over ten minutes.
            if "Streaming is" not in str(exc):
                raise
            return await via_stream()

        # If the SDK actually returned a stream object instead of a
        # Message (some test fakes), drain the stream path.
        if hasattr(response, "__aiter__") and not hasattr(response, "content"):
            return await via_stream()

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        layout: list[dict[str, Any]] = []  # see ``_remember_thinking``
        blocks = list(getattr(response, "content", None) or [])
        for block in blocks:
            btype = getattr(block, "type", None)
            if btype == "text":
                text_parts.append(getattr(block, "text", "") or "")
                layout.append({"type": "text", "text": text_parts[-1]})
            elif btype == "thinking":
                _studio.thinking(getattr(block, "thinking", "") or "")
                layout.append(
                    {
                        "type": "thinking",
                        "thinking": getattr(block, "thinking", "") or "",
                        "signature": getattr(block, "signature", "") or "",
                    }
                )
            elif btype == "redacted_thinking":
                # Opaque pass-through — the encrypted payload must be
                # replayed verbatim.
                layout.append(
                    {
                        "type": "redacted_thinking",
                        "data": getattr(block, "data", "") or "",
                    }
                )
            elif btype == "tool_use":
                tool_name = getattr(block, "name", "") or ""
                args_raw = getattr(block, "input", None)
                args: dict[str, Any] = (
                    dict(args_raw) if isinstance(args_raw, dict) else {}
                )
                # Synthetic structured-output tool: the args ARE the
                # schema-validated output. Surface as text so the
                # agent loop's parser sees a JSON string and the
                # validate-with-retry path succeeds first try.
                if synthetic_tool_name and tool_name == synthetic_tool_name:
                    text_parts.append(json.dumps(args))
                    layout.append({"type": "text", "text": text_parts[-1]})
                    continue
                layout.append({"type": "tool_use", "id": getattr(block, "id", "") or ""})
                tool_calls.append(
                    ToolCall(
                        id=getattr(block, "id", "") or "",
                        tool=tool_name,
                        args=args,
                    )
                )
        # A reply cut off by ``max_tokens`` while the model was writing
        # a tool call ends on an incomplete ``tool_use`` block whose
        # input is partial. Flag it so the dispatcher doesn't run the
        # tool with missing arguments.
        if (
            tool_calls
            and getattr(response, "stop_reason", None) == "max_tokens"
            and getattr(blocks[-1], "type", None) == "tool_use"
            and (getattr(blocks[-1], "id", "") or "") == tool_calls[-1].id
        ):
            tool_calls[-1] = tool_calls[-1].model_copy(
                update={
                    "args": {},
                    "args_error": (
                        "this tool call was cut off by the output token "
                        "limit before its arguments were complete"
                    ),
                }
            )
        if getattr(response, "stop_reason", None) in _DISCARDED_STOP_REASONS:
            tool_calls = []
        self._remember_thinking(layout, tool_calls, request_prefix)

        u = getattr(response, "usage", None)
        in_tok = getattr(u, "input_tokens", 0) or 0
        out_tok = getattr(u, "output_tokens", 0) or 0
        # Anthropic uses ``separate buckets`` semantics:
        # ``input_tokens`` = tokens AFTER the last cache breakpoint
        # (charged at full rate); ``cache_read_input_tokens`` =
        # cache hits (0.1x); ``cache_creation_input_tokens`` =
        # tokens written into cache on this call (1.25x for 5m,
        # 2x for 1h). Total prompt processed =
        # in_tok + cache_read + cache_write. We forward this shape
        # directly through Usage.
        cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
        ttl = getattr(prompt_caching, "ttl", "5m") if prompt_caching else "5m"
        usage = Usage(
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
                cache_ttl=ttl,
                override=self._cost_per_mtoken,
            ),
        )
        stop_reason = (
            getattr(response, "stop_reason", None) or "end_turn"
        )
        return "".join(text_parts), tool_calls, usage, str(stop_reason)

    def _remember_thinking(
        self,
        blocks: list[dict[str, Any]],
        tool_calls: list[ToolCall],
        prefix: str | None = None,
    ) -> None:
        """Cache a response's block layout under its first tool_use id
        so ``_to_anthropic_messages`` can replay its thinking on the
        next request. ``prefix`` is the fingerprint of the request it
        answered. No-op when the response had no thinking or no tool
        calls (turns without tool_use never need replay). Bounded LRU
        eviction (replay hits refresh entries — see
        ``_to_anthropic_messages``) keeps long sessions from growing
        the cache without evicting blocks a live conversation still
        replays on every request."""
        if not tool_calls or not any(b["type"] in _THINKING_TYPES for b in blocks):
            return
        key = tool_calls[0].id
        if not key:
            return
        # Insert at the end (dicts preserve insertion order) so the
        # while-loop below always evicts the least-recently-used
        # entry first.
        self._thinking.pop(key, None)
        self._thinking[key] = blocks
        if prefix is not None:
            self._thinking_prefix[key] = prefix
        while len(self._thinking) > _THINKING_CACHE_MAX:
            oldest = next(iter(self._thinking))
            self._thinking.pop(oldest)
            self._thinking_prefix.pop(oldest, None)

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
        # Effort resolved FIRST: thinking-block replay below is
        # gated on whether thinking is enabled for THIS request
        # (see the matching comment in ``complete``).
        effort_kwargs = self._effort_kwargs(effort, strict_effort)
        anth_tools = [_to_anthropic_tool(t) for t in (tools or [])]
        json_format, synthetic_tool_name, tool_choice = self._structured_output(
            output_schema, anth_tools, thinking=bool(effort_kwargs.get("thinking"))
        )
        system_parts, anth_messages, request_prefix = self._convert(
            messages, anth_tools, self._thinking_map_for(effort, strict_effort)
        )

        kwargs: dict[str, Any] = {
            "model": self.name,
            "messages": anth_messages,
            "max_tokens": self._output_cap(max_tokens, effort_kwargs),
            **_temperature_kwargs(self._client_for_loop().messages.stream, temperature),
        }
        if system_parts:
            # Default: caching-off shape (single joined string). The
            # cache-control helper rewrites this to a multi-block list
            # when caching is enabled.
            kwargs["system"] = "\n\n".join(system_parts)
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if anth_tools:
            kwargs["tools"] = anth_tools
        kwargs.update(effort_kwargs)
        if json_format is not None:
            kwargs["output_config"] = {
                **kwargs.get("output_config", {}),
                "format": json_format,
            }
        # Thinking constraints: budget_tokens < max_tokens, and
        # temperature must stay at the API default.
        _reconcile_thinking_kwargs(kwargs)

        # Prompt cache injection (no-op when caching is disabled).
        cache_ctrl = _cache_control_for(prompt_caching)
        _apply_anthropic_cache_control(
            kwargs, system_parts, anth_tools, cache_ctrl,
            messages=anth_messages,
        )

        # Per-request timeout: forward the SDK-native option and set
        # up a shared wall-clock deadline for the event loop below
        # (``iter_with_deadline`` kills a hung SSE stream by bounding
        # every next-event await against it).
        timeout_s = self._request_timeout_s
        if timeout_s is not None:
            kwargs["timeout"] = timeout_s
        deadline = deadline_from(timeout_s)

        partials: dict[int, _PartialTool] = {}
        thinking_partials: dict[int, _PartialThinking] = {}
        layout: list[dict[str, Any]] = []  # see ``_remember_thinking``
        text_index: int | None = None  # block the last text in it is from
        pending_tool_calls: list[ToolCall] = []
        ended = False
        agg_input = 0
        agg_cache_read = 0
        agg_cache_write = 0
        agg_output = 0
        finish_reason: str | None = None

        kwargs = _fit_to_sdk(self._client_for_loop().messages.stream, kwargs)
        _studio.request_sent(kwargs)
        async with self._client_for_loop().messages.stream(**kwargs) as stream:
            async for event in iter_with_deadline(
                stream, deadline, self.name, timeout_s
            ):
                etype = getattr(event, "type", None)

                if etype == "message_start":
                    msg = getattr(event, "message", None)
                    usage = getattr(msg, "usage", None) if msg is not None else None
                    if usage is not None:
                        agg_input = getattr(usage, "input_tokens", 0) or 0
                        agg_output = getattr(usage, "output_tokens", 0) or 0
                        # Cache stats are emitted on ``message_start``
                        # in the streaming event sequence (the API
                        # decides cache hit/miss before producing
                        # tokens). Pull them once here.
                        agg_cache_read = (
                            getattr(usage, "cache_read_input_tokens", 0) or 0
                        )
                        agg_cache_write = (
                            getattr(usage, "cache_creation_input_tokens", 0)
                            or 0
                        )

                elif etype == "content_block_start":
                    block = event.content_block
                    btype = getattr(block, "type", None)
                    if btype == "tool_use":
                        partials[event.index] = _PartialTool(
                            id=getattr(block, "id", "") or "",
                            name=getattr(block, "name", "") or "",
                        )
                    elif btype == "thinking":
                        thinking_partials[event.index] = _PartialThinking(
                            thinking=getattr(block, "thinking", "") or "",
                            signature=getattr(block, "signature", "") or "",
                        )
                    elif btype == "redacted_thinking":
                        # Arrives whole in content_block_start; the
                        # encrypted payload is replayed verbatim.
                        layout.append(
                            {
                                "type": "redacted_thinking",
                                "data": getattr(block, "data", "") or "",
                            }
                        )

                elif etype == "content_block_delta":
                    delta = event.delta
                    dtype = getattr(delta, "type", None)
                    if dtype == "text_delta":
                        text = getattr(delta, "text", "") or ""
                        if text:
                            if text_index == event.index:
                                layout[-1]["text"] += text
                            else:
                                layout.append({"type": "text", "text": text})
                                text_index = event.index
                            yield ModelChunk(kind="text", text=text)
                    elif dtype == "thinking_delta":
                        thought = getattr(delta, "thinking", "") or ""
                        tp = thinking_partials.get(event.index)
                        if tp is not None:
                            tp.thinking += thought
                        if thought:
                            yield ModelChunk(kind="thinking", text=thought)
                    elif dtype == "signature_delta":
                        tp = thinking_partials.get(event.index)
                        if tp is not None:
                            tp.signature += (
                                getattr(delta, "signature", "") or ""
                            )
                    elif dtype == "input_json_delta":
                        partial = partials.get(event.index)
                        if partial is not None:
                            partial.args_json += (
                                getattr(delta, "partial_json", "") or ""
                            )

                elif etype == "content_block_stop":
                    tp = thinking_partials.pop(event.index, None)
                    if tp is not None:
                        layout.append(
                            {
                                "type": "thinking",
                                "thinking": tp.thinking,
                                "signature": tp.signature,
                            }
                        )
                    partial = partials.pop(event.index, None)
                    if partial is not None:
                        # Unusable arguments (cut off by ``max_tokens``,
                        # or not an object) are flagged on the call, not
                        # replaced by ``{}``: the dispatcher won't run it.
                        args, args_error = parse_tool_args(partial.args_json)
                        call = ToolCall(
                            id=partial.id,
                            tool=partial.name,
                            args=args,
                            args_error=args_error,
                        )
                        layout.append({"type": "tool_use", "id": partial.id})
                        # Held until the stop reason is known: a reply
                        # to discard must not have its tools run.
                        pending_tool_calls.append(call)

                elif etype == "message_stop":
                    ended = True

                elif etype == "message_delta":
                    ended = True
                    usage = getattr(event, "usage", None)
                    if usage is not None:
                        # Delta usage is cumulative for the message
                        # (Anthropic streaming docs): it replaces what
                        # ``message_start`` reported rather than adding.
                        out = getattr(usage, "output_tokens", None)
                        if out is not None:
                            agg_output = out
                        agg_input = getattr(usage, "input_tokens", None) or agg_input
                        agg_cache_read = (
                            getattr(usage, "cache_read_input_tokens", None)
                            or agg_cache_read
                        )
                        agg_cache_write = (
                            getattr(usage, "cache_creation_input_tokens", None)
                            or agg_cache_write
                        )
                    delta = getattr(event, "delta", None)
                    if delta is not None:
                        sr = getattr(delta, "stop_reason", None)
                        if sr:
                            finish_reason = sr

        if finish_reason is None:
            # No end of message: the connection was cut, which must not
            # pass for a normal stop.
            finish_reason = "end_turn" if ended else "incomplete"
        if finish_reason in _DISCARDED_STOP_REASONS:
            pending_tool_calls = []
        self._remember_thinking(layout, pending_tool_calls, request_prefix)
        for call in pending_tool_calls:
            yield ModelChunk(kind="tool_call", tool_call=call)

        ttl = (
            getattr(prompt_caching, "ttl", "5m")
            if prompt_caching else "5m"
        )
        yield ModelChunk(
            kind="finish",
            finish_reason=finish_reason,
            usage=Usage(
                input_tokens=agg_input,
                cached_input_tokens=agg_cache_read,
                cache_write_tokens=agg_cache_write,
                output_tokens=agg_output,
                cost_usd=estimate_cost(
                    self.name,
                    agg_input,
                    agg_output,
                    cached_input_tokens=agg_cache_read,
                    cache_write_tokens=agg_cache_write,
                    cache_ttl=ttl,
                    override=self._cost_per_mtoken,
                ),
            ),
        )


async def _consume_anthropic_stream(
    chunks: AsyncIterator[ModelChunk],
) -> tuple[str, list[ToolCall], Usage, str]:
    """Drain a ``ModelChunk`` stream into the same return tuple as
    :meth:`AnthropicModel.complete`. Used when the non-streaming
    transport path is unavailable (test fakes / niche SDKs)."""
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    usage = Usage()
    finish_reason = "end_turn"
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


# ---------------------------------------------------------------------------
# Message conversion
# ---------------------------------------------------------------------------


def _to_anthropic_messages(
    messages: list[Message],
    *,
    thinking_map: dict[str, list[dict[str, Any]]] | None = None,
    prefix: _Prefix | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Convert our messages to ``(system_parts, [anthropic_message, ...])``.

    Anthropic requires ``system`` as a top-level field and structures
    tool calls as ``tool_use`` content blocks on the assistant turn,
    with ``tool_result`` blocks returned in the next user turn.

    Returns ``system_parts`` as a list (one string per Role.SYSTEM
    message) so the cache-control helper can emit one content block
    per semantic chunk (instructions / memory / recall) with its own
    cache_control marker. Callers that don't enable caching join
    with ``\\n\\n`` to recover the old single-string shape.

    ``thinking_map`` is the adapter's replay cache (first tool_use
    id -> the response's blocks in order). When the model thinks, the
    signed thinking blocks go back into the assistant turn that carries
    tool_use, where they were.

    ``prefix`` (models that check it) has system and tools already
    added; every message is added as it is built. A turn's thinking is
    left out when what comes before it isn't what the model saw when it
    wrote it (compacted history, other tools): the API would answer 400.
    """
    system_parts: list[str] = []
    out: list[dict[str, Any]] = []
    pending_results: list[dict[str, Any]] = []

    def emit(message: dict[str, Any]) -> None:
        out.append(message)
        if prefix is not None:
            prefix.add(message)

    for m in messages:
        if m.role == Role.SYSTEM:
            system_parts.append(m.content)
            continue

        # Flush queued tool_results into a user turn before emitting any
        # non-tool message that follows.
        if m.role != Role.TOOL and pending_results:
            emit({"role": "user", "content": pending_results})
            pending_results = []

        if m.role == Role.USER:
            if m.images:
                # Vision: Anthropic wants content as a list of blocks —
                # the text, then each image as a base64 source block.
                blocks_u: list[dict[str, Any]] = []
                if m.content:
                    blocks_u.append({"type": "text", "text": m.content})
                for img in m.images:
                    blocks_u.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": img.media_type,
                            "data": img.data,
                        },
                    })
                emit({"role": "user", "content": blocks_u})
            else:
                emit({"role": "user", "content": m.content})

        elif m.role == Role.ASSISTANT:
            blocks: list[dict[str, Any]] = []
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            for tc in m.tool_calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.tool,
                        "input": tc.args,
                    }
                )
            if thinking_map and m.tool_calls:
                key = m.tool_calls[0].id
                replay = thinking_map.get(key)
                if replay:
                    # LRU touch: an entry replayed on this request is
                    # hot (it recurs on EVERY request while its
                    # conversation lives) — move it to the end so
                    # eviction in ``_remember_thinking`` drops cold
                    # entries from finished conversations first.
                    thinking_map[key] = thinking_map.pop(key)
                    if prefix is None:
                        blocks = _with_thinking(blocks, m.content, replay, exact=False)
                    elif prefix.matches(key):
                        blocks = _with_thinking(blocks, m.content, replay, exact=True)
            emit(
                {"role": "assistant", "content": blocks if blocks else m.content}
            )

        elif m.role == Role.TOOL:
            result_block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": m.tool_call_id or "",
                "content": m.content,
            }
            # ``Message`` doesn't carry ToolResult.ok; the agent loop
            # renders failures with a stable "ERROR:" / "DENIED:"
            # prefix (see ``_format_tool_message`` in
            # architecture/react.py). Surface that as the API-level
            # ``is_error`` flag so the model treats it as a failure.
            if m.content.startswith(("ERROR:", "DENIED:")):
                result_block["is_error"] = True
            pending_results.append(result_block)

    if pending_results:
        emit({"role": "user", "content": pending_results})

    return system_parts, out


def _with_thinking(
    blocks: list[dict[str, Any]],
    text: str,
    layout: list[dict[str, Any]],
    *,
    exact: bool,
) -> list[dict[str, Any]]:
    """An assistant turn's ``blocks`` (text, then tool_use) with the
    thinking of ``layout``, its original block order, put back.

    When the turn no longer matches ``layout`` (its text or tool calls
    were edited), the order is unknown: the thinking leads the turn, or
    with ``exact`` is left out."""
    tools = {b["id"]: b for b in blocks if b["type"] == "tool_use"}
    if (
        [b["id"] for b in layout if b["type"] == "tool_use"] == list(tools)
        and "".join(b["text"] for b in layout if b["type"] == "text") == text
    ):
        return [
            tools[b["id"]] if b["type"] == "tool_use" else dict(b)
            for b in layout
            if b["type"] != "text" or b["text"]
        ]
    if exact:
        return blocks
    return [dict(b) for b in layout if b["type"] in _THINKING_TYPES] + blocks


def _to_anthropic_tool(t: ToolDef) -> dict[str, Any]:
    return {
        "name": t.name,
        "description": t.description,
        "input_schema": t.input_schema or {"type": "object", "properties": {}},
    }


#: Models with JSON outputs (``output_config.format``), per the
#: structured-outputs docs.
_JSON_OUTPUT_MODELS = (
    "claude-fable",
    "claude-mythos",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-opus-4-5",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
    "claude-sonnet-4-5",
    "claude-haiku-5",
    "claude-haiku-4-5",
)

# JSON-schema keywords the API rejects; their values are moved into the
# field's description (the agent loop still validates the reply
# against the full schema).
_UNSUPPORTED_JSON_KEYWORDS = (
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "maxItems",
    "uniqueItems",
    "minProperties",
    "maxProperties",
    "patternProperties",
)
_SUPPORTED_FORMATS = frozenset(
    {"date-time", "time", "date", "duration", "email", "hostname",
     "uri", "ipv4", "ipv6", "uuid"}
)
_UNSUPPORTED_REGEX = re.compile(r"\(\?[=!<]|\\[bB1-9]")


def _supports_json_outputs(model_name: str) -> bool:
    return canonical_model_name(model_name).lower().startswith(_JSON_OUTPUT_MODELS)


def _json_output_schema(output_schema: Any) -> dict[str, Any] | None:
    """``output_schema``'s JSON schema in the subset the API accepts, or
    ``None`` when it can't be expressed there (not a Pydantic model,
    recursive, or a free-form ``dict`` field)."""
    if not (isinstance(output_schema, type) and hasattr(output_schema, "model_json_schema")):
        return None
    schema = output_schema.model_json_schema()
    if _is_recursive(schema):
        return None
    try:
        subset: dict[str, Any] = _to_json_output_subset(schema)
    except _Inexpressible:
        return None
    return subset


class _Inexpressible(Exception):
    pass


def _is_recursive(schema: dict[str, Any]) -> bool:
    defs = {**schema.get("$defs", {}), **schema.get("definitions", {})}

    def refs(node: Any) -> set[str]:
        found: set[str] = set()
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/"):
                found.add(ref.rsplit("/", 1)[-1])
            for value in node.values():
                found |= refs(value)
        elif isinstance(node, list):
            for value in node:
                found |= refs(value)
        return found

    edges = {name: refs(body) for name, body in defs.items()}

    def reaches(start: str, target: str, seen: set[str]) -> bool:
        for nxt in edges.get(start, ()):
            if nxt == target or (nxt not in seen and reaches(nxt, target, seen | {nxt})):
                return True
        return False

    return any(reaches(name, name, {name}) for name in edges)


def _to_json_output_subset(node: Any) -> Any:
    if isinstance(node, list):
        return [_to_json_output_subset(v) for v in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    notes: list[str] = []
    for key, value in node.items():
        if key in _UNSUPPORTED_JSON_KEYWORDS:
            notes.append(f"{key}: {json.dumps(value)}")
        elif key == "format" and value not in _SUPPORTED_FORMATS:
            notes.append(f"format: {value}")
        elif key == "pattern" and isinstance(value, str) and _UNSUPPORTED_REGEX.search(value):
            notes.append(f"pattern: {value}")
        elif key == "minItems" and isinstance(value, int) and value > 1:
            notes.append(f"minItems: {value}")
            out["minItems"] = 1
        elif key == "oneOf":
            out["anyOf"] = _to_json_output_subset(value)
        elif key == "allOf" and isinstance(value, list) and len(value) == 1:
            # Pydantic's ``allOf: [{"$ref": ...}]`` wrapper; ``allOf``
            # with ``$ref`` isn't supported, the plain ``$ref`` is.
            out.update(_to_json_output_subset(value[0]))
        elif key == "additionalProperties" and value not in (False, None):
            if value is True or isinstance(value, dict) and value:
                raise _Inexpressible  # a free-form / dict[str, X] field
        elif key in ("properties", "$defs", "definitions") and isinstance(value, dict):
            out[key] = {k: _to_json_output_subset(v) for k, v in value.items()}
        else:
            out[key] = _to_json_output_subset(value)
    if out.get("type") == "object" or "properties" in out:
        out["additionalProperties"] = False
    if notes:
        description = out.get("description", "")
        out["description"] = (description + " " if description else "") + (
            "(" + "; ".join(notes) + ")"
        )
    return out


def _schema_as_tool(output_schema: Any | None) -> dict[str, Any] | None:
    """Translate a Pydantic ``BaseModel`` into a synthetic Anthropic
    tool whose ``input_schema`` IS the requested output schema.

    Combined with ``tool_choice={"type": "tool", "name": ...}`` on
    the request, this forces the model to emit a single tool_use
    block whose ``input`` is a JSON object matching the schema —
    Anthropic's idiomatic structured-output pattern. The agent loop
    parses that JSON via the existing validate-with-retry path,
    which now almost never has to retry.

    Returns ``None`` when the supplied object isn't a Pydantic
    model (defensive — the protocol types this loosely as ``Any``).
    """
    if output_schema is None:
        return None
    # Tagged unions are handled by prompt-augmentation + validate-
    # with-retry in the agent loop. Native forced-tool-call pattern
    # only fits a single concrete schema.
    if not (isinstance(output_schema, type) and hasattr(output_schema, "model_json_schema")):
        return None
    schema_method = getattr(output_schema, "model_json_schema", None)
    if not callable(schema_method):
        return None
    return {
        "name": "__output__",
        "description": (
            "Emit the final response. The provided arguments must be "
            "a JSON object matching the schema; this is your only "
            "way to return a result for this turn."
        ),
        "input_schema": schema_method(),
    }
