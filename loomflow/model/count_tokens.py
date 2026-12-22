"""Token counting — provider-native → tiktoken → char-based fallback.

The foundation 0.10.19's auto-compact will build on. Today's
visible use case: ``/cost``-style UIs that want to show
"how close are we to the context window?" without making an
extra round-trip just to find out.

Design: a single top-level :func:`count_tokens` helper that
takes a :class:`~loomflow.core.protocols.Model` and a list of
:class:`Message`. Three-tier fallback chain:

1. **Provider-native.** If the model adapter has a
   ``count_tokens(messages, tools=)`` method (Anthropic's
   ``client.messages.count_tokens(...)``, OpenAI's tiktoken
   wrapping, etc.) we use it — exact byte-accurate counts.

2. **tiktoken.** If tiktoken is installed (it is under the
   ``loader`` extra), we tokenize with the model's encoding:
   ``o200k_base`` for GPT-4o and later OpenAI models (GPT-4.1,
   GPT-5.x, GPT-6.x, o-series), ``cl100k_base`` for everything
   else — accurate enough for budgeting decisions, and the right
   order of magnitude for other providers.

3. **Char-based estimate.** Last resort, no deps. ``len(text)
   // 4`` is the rule-of-thumb token count for English-ish
   prose; we use it when both upstream tiers fail (or when the
   user runs without the ``loader`` extra). Always returns
   something — counts are foundational; raising would propagate
   into compact/snip decision sites that have no graceful fall-
   back.

The Model protocol is NOT modified. ``count_tokens`` on adapters
is duck-typed via ``hasattr`` — old custom Model impls that
don't implement it inherit the fallback automatically.

Tools are included in the estimate: serialised ``ToolDef``
JSON-schema bytes count toward the prompt under both Anthropic
and OpenAI tokenizers, so omitting them would systematically
under-count by 200-1000 tokens for tool-heavy agents. So are the
tool calls in assistant messages (name + JSON arguments) and
images (:data:`IMAGE_TOKEN_ESTIMATE` each — the encoded bytes
aren't what the provider bills).
"""

from __future__ import annotations

import json
import threading
import time
from typing import TYPE_CHECKING

import anyio
import anyio.to_thread

from ..core.types import Message

if TYPE_CHECKING:
    from ..core.protocols import Model
    from ..core.types import ToolDef


# Token-per-char ratio for the char-based fallback. 4 is the
# canonical estimate for English prose under cl100k_base; code
# averages closer to 3, but 4 is the conservative cross-content
# default (under-estimating tokens leads to overflowing context;
# over-estimating just leaves headroom). Tune via
# ``count_tokens(..., chars_per_token=N)`` if your traffic skews.
DEFAULT_CHARS_PER_TOKEN = 4

# Tokens per attached image. Anthropic bills about width*height/750
# (~1,600 for a 1.15-megapixel image, its resize target); OpenAI's
# high-detail tiles land in the same range. Without decoding the
# image this is the honest middle.
IMAGE_TOKEN_ESTIMATE = 1_600

# OpenAI models tokenised with o200k_base (tiktoken's model map).
_O200K_PREFIXES = ("gpt-4o", "gpt-4.1", "gpt-4.5", "gpt-5", "gpt-6", "o1", "o3", "o4", "chat-latest")


# Longest a count may wait for tiktoken. Its first use of an encoding
# downloads a file (no timeout of its own); past this bound the
# char-based estimate answers instead.
TIKTOKEN_TIMEOUT_S = 2.0

# How long a failed encoding load is remembered before the next try.
_LOAD_RETRY_S = 60.0


class _EncodingLoad:
    """One background load of a tiktoken encoding, shared by every
    count that needs it."""

    def __init__(self, name: str) -> None:
        self.done = threading.Event()
        self.ok = False
        self.waited_out = False  # someone already waited the full bound
        self.failed_at = 0.0
        # A daemon thread: a stuck download must not hold up a cancelled
        # run, use up anyio's worker threads, or block interpreter exit.
        threading.Thread(
            target=self._run, args=(name,), name="loomflow-tiktoken", daemon=True
        ).start()

    def _run(self, name: str) -> None:
        try:
            import tiktoken

            tiktoken.get_encoding(name)
            self.ok = True
        except Exception:  # noqa: BLE001 — absent, offline: estimate instead
            self.failed_at = time.monotonic()
        finally:
            self.done.set()


_LOADS: dict[str, _EncodingLoad] = {}
_LOADS_LOCK = threading.Lock()


async def _encoding_ready(name: str) -> bool:
    """Is tiktoken's ``name`` encoding loaded? Starts the load if need
    be and waits for it, up to :data:`TIKTOKEN_TIMEOUT_S`; while a load
    that already took longer is still going, answers at once."""
    with _LOADS_LOCK:
        load = _LOADS.get(name)
        if load is None or (
            load.done.is_set()
            and not load.ok
            and time.monotonic() - load.failed_at > _LOAD_RETRY_S
        ):
            load = _LOADS[name] = _EncodingLoad(name)
    if not load.done.is_set() and not load.waited_out:
        await anyio.to_thread.run_sync(
            load.done.wait, TIKTOKEN_TIMEOUT_S, abandon_on_cancel=True
        )
        if not load.done.is_set():
            load.waited_out = True
    return load.done.is_set() and load.ok


def _encoding_name(model_name: str) -> str:
    from ._names import canonical_model_name

    name = canonical_model_name(model_name).lower().rsplit("/", 1)[-1]
    return "o200k_base" if name.startswith(_O200K_PREFIXES) else "cl100k_base"


async def count_tokens(
    model: Model,
    messages: list[Message],
    *,
    tools: list[ToolDef] | None = None,
    chars_per_token: int = DEFAULT_CHARS_PER_TOKEN,
) -> int:
    """Estimate input tokens for ``messages`` (+ optional ``tools``).

    See module docstring for the three-tier fallback chain. The
    return is always a positive int; the helper never raises.
    Auto-compact / snip / budget-display sites can rely on this
    invariant.

    Args:
        model: any :class:`Model` instance. The adapter MAY
            implement ``count_tokens(messages, tools=)`` for an
            exact native count; if not, the helper falls through
            to tiktoken / char-based estimates without consulting
            the adapter further.
        messages: the message list to count. System messages
            count too — they're real input tokens.
        tools: optional tool definitions. Counted as their
            serialised JSON-schema body — matches what both major
            providers wire-encode.
        chars_per_token: char-based fallback divisor. Default 4
            (cl100k_base average for English prose).
    """
    # Tier 1: provider-native ``count_tokens`` on the adapter.
    native = getattr(model, "count_tokens", None)
    if callable(native):
        try:
            value = await native(messages, tools=tools)
            # Preserve native zeros — providers like Anthropic
            # may legitimately return 0 for empty inputs, but
            # the ``max(1, ...)`` floor only applies to estimates;
            # we trust the provider when it answers.
            return int(value)
        except Exception:  # noqa: BLE001 — fall through to estimates
            pass

    # Tier 2: tiktoken (cl100k_base — GPT-4 / Claude-3+ family).
    # Apply the ``max(1, ...)`` floor so callers can use the
    # returned count in budget percentage math without div-zero.
    # Encoding is CPU-bound and O(conversation length) — for 100k+
    # token conversations it takes long enough to stall every other
    # run sharing the event loop, so it's offloaded to a worker
    # thread. The cheap char-based tier below stays inline.
    # Both the load and the encoding are cancellable and bounded, so a
    # count can't hold a run past its deadline.
    name = str(getattr(model, "name", "") or "")
    try:
        if await _encoding_ready(_encoding_name(name)):
            with anyio.move_on_after(TIKTOKEN_TIMEOUT_S):
                estimate = await anyio.to_thread.run_sync(
                    _tiktoken_estimate, messages, tools, name, abandon_on_cancel=True
                )
                return max(1, estimate)
    except Exception:  # noqa: BLE001 — tiktoken absent or borked
        pass

    # Tier 3: char-based estimate. Always succeeds, already
    # floored to >=1 in the helper.
    return _char_estimate(messages, tools, chars_per_token)


def _tiktoken_estimate(
    messages: list[Message], tools: list[ToolDef] | None, model_name: str = ""
) -> int:
    """Count via ``tiktoken`` with the model's encoding.

    Raises if ``tiktoken`` isn't installed or the encoding can't
    be fetched — the caller catches and falls through to the
    char-based estimate."""
    # Lazy import — tiktoken is an extra, not a base dep.
    import tiktoken  # type: ignore[import-not-found, import-untyped]

    enc = tiktoken.get_encoding(_encoding_name(model_name))
    total = 0
    for m in messages:
        total += len(enc.encode(m.content or ""))
        if m.tool_calls:
            total += len(enc.encode(_tool_calls_text(m)))
        total += IMAGE_TOKEN_ESTIMATE * len(m.images)
        # The provider wire format adds 3-5 tokens of role
        # markers per message. ``4`` is the standard estimate
        # used by tiktoken's own ``num_tokens_from_messages``
        # cookbook example.
        total += 4
    if tools:
        # Tool defs serialise as JSON; encode the whole array.
        tools_payload = json.dumps(
            [_tool_dict(t) for t in tools], separators=(",", ":")
        )
        total += len(enc.encode(tools_payload))
    return total


def _char_estimate(
    messages: list[Message],
    tools: list[ToolDef] | None,
    chars_per_token: int,
) -> int:
    """Pure-Python char-based estimate. No deps. Always succeeds.

    ``chars_per_token`` defaults to 4 — the rule-of-thumb for
    English prose under cl100k_base. ``8`` per-message overhead
    approximates the role-markers + JSON envelope on the wire.
    """
    total_chars = 0
    per_message_overhead = 8
    for m in messages:
        total_chars += len(m.content or "") + per_message_overhead
        if m.tool_calls:
            total_chars += len(_tool_calls_text(m))
        total_chars += IMAGE_TOKEN_ESTIMATE * chars_per_token * len(m.images)
    if tools:
        # Same JSON-serialisation logic as the tiktoken path so
        # the two estimates stay in the same ballpark.
        tools_payload = json.dumps(
            [_tool_dict(t) for t in tools], separators=(",", ":")
        )
        total_chars += len(tools_payload)
    return max(1, total_chars // chars_per_token)


def _tool_calls_text(message: Message) -> str:
    """An assistant message's tool calls as the provider sends them."""
    return json.dumps(
        [{"name": c.tool, "arguments": c.args} for c in message.tool_calls],
        separators=(",", ":"),
        default=str,
    )


def _tool_dict(tool: ToolDef) -> dict[str, object]:
    """Render a :class:`ToolDef` as a flat dict for serialisation
    in the token estimate. Mirrors how Anthropic + OpenAI wire-
    encode tool definitions (name + description + input_schema).
    """
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.input_schema,
    }
