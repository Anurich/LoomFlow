"""Cost estimation for model calls.

Every model adapter that knows the (input_tokens, output_tokens) of
a call routes through :func:`estimate_cost` to attach a USD figure
to :class:`~loomflow.core.types.Usage`. Without this, every
``result.cost_usd`` is ``0.0`` and the ``StandardBudget(max_cost_usd=)``
cap is unenforceable.

Snapshots, not facts. Provider pricing changes; the table below
captures the official list prices as of **December 2026**
(the providers' own pricing pages; ``scripts/check_prices.py``
compares the table with them). Two ways to keep up:

* Override at the call site — adapters accept a ``cost_per_mtoken=``
  constructor kwarg (an ``(input_rate, output_rate)`` tuple in USD
  per million tokens, optionally with a third ``cached_input_rate``
  element) which flows through :func:`estimate_cost`'s ``override=``
  parameter and takes precedence over the table. For users with
  negotiated rates / enterprise discounts, models the table doesn't
  know, or gateways whose cached rate isn't a standard fraction of
  the input rate.
* Update :data:`PRICING_PER_MTOKEN` and ship a patch release.

Models the table doesn't recognise fall through to a longest-prefix
match (so ``gpt-4.1-mini-2026-05-13`` still gets the
``gpt-4.1-mini`` rate). If even that misses, the call returns
``0.0`` and emits a one-time warning per unknown model — quiet
enough for production noise, loud enough to surface a typo.

Long-context tiers (Claude Haiku 5.5 above 100K prompt tokens; GPT-5.4
and later above 272K) bill the whole request at the higher rate.
DeepSeek's V4 models are billed at their peak-hour rate, an upper
bound (off-peak is half).
"""

from __future__ import annotations

import re
import warnings
from typing import TypeVar

from ._names import canonical_model_name

_T = TypeVar("_T")

# Prices in USD per **1 million tokens**, as ``(input, output)`` or
# ``(input, output, cached_input)``. Without the third element cache
# hits bill at the provider's multiplier below; with it, at that
# absolute rate. Cache-write tokens bill via the write multipliers.
PRICING_PER_MTOKEN: dict[str, tuple[float, float] | tuple[float, float, float]] = {
    # ----- OpenAI ---------------------------------------------------------
    # Cached input from the official table; "pro" models have no
    # cached rate (cache hits bill at the input rate).
    "gpt-6.3-astra":    (8.00,   40.00, 0.40),
    "gpt-6.2-astra":    (8.00,   40.00, 0.40),
    "gpt-6.2-sol":      (2.00,   10.00, 0.10),
    "gpt-6.1-terra":    (1.00,    5.00, 0.05),
    "gpt-6-astra":      (10.00,  50.00, 1.00),
    "gpt-6.1-sol":      (2.00,   10.00, 0.10),
    "gpt-6-sol":        (2.00,   10.00, 0.20),
    "gpt-6-luna":       (0.10,    0.50, 0.01),
    "gpt-5.6":          (5.00,   30.00, 0.50),  # alias of gpt-5.6-sol
    "gpt-5.6-sol":      (5.00,   30.00, 0.50),
    "gpt-5.6-terra":    (2.00,   12.00, 0.20),
    "gpt-5.6-luna":     (0.20,    1.20, 0.02),
    "gpt-5.5":          (5.00,   30.00, 0.50),
    "gpt-5.5-pro":      (30.00, 180.00, 30.00),
    "gpt-5.4":          (2.50,   15.00, 0.25),
    "gpt-5.4-mini":     (0.75,    4.50, 0.075),
    "gpt-5.4-nano":     (0.20,    1.25, 0.02),
    "gpt-5.4-pro":      (30.00, 180.00, 30.00),
    "gpt-5.3":          (1.75,   14.00, 0.175),
    "gpt-5.3-codex":    (1.75,   14.00, 0.175),
    "gpt-5.2":          (1.75,   14.00, 0.175),
    "gpt-5.2-pro":      (21.00, 168.00, 21.00),
    "gpt-5.1":          (1.25,   10.00, 0.125),
    "gpt-5-search-api": (1.25,   10.00, 0.125),
    "gpt-5":            (1.25,   10.00, 0.125),
    "gpt-5-pro":        (15.00, 120.00, 15.00),
    "gpt-5-mini":       (0.25,    2.00, 0.025),
    "gpt-5-nano":       (0.05,    0.40, 0.005),
    "chat-latest":      (5.00,   30.00, 0.50),
    # Limited-access models. The law and healthcare variants cost the
    # same as their base model and match it by prefix.
    "gpt-6.2-cyber":    (40.00, 200.00, 2.00),
    "gpt-6-cyber":      (20.00, 100.00, 2.00),
    "gpt-5.6-cyber":    (12.50,  75.00, 1.25),
    "gpt-5.5-cyber":    (12.50,  75.00, 1.25),
    "gpt-6-rosalind":   (10.00,  50.00, 1.00),
    "gpt-rosalind":     (5.00,   25.00, 0.50),
    "gpt-4.1":          (2.00,    8.00, 0.50),
    "gpt-4.1-mini":     (0.40,    1.60, 0.10),
    "gpt-4.1-nano":     (0.10,    0.40, 0.025),
    "gpt-4o":           (2.50,   10.00, 1.25),
    "gpt-4o-2024-05-13": (5.00,  15.00, 5.00),
    "gpt-4o-mini":      (0.15,    0.60, 0.075),
    "gpt-4-turbo":      (10.00,  30.00, 10.00),
    "gpt-4":            (30.00,  60.00, 30.00),
    "gpt-3.5-turbo":    (0.50,    1.50, 0.50),
    # Reasoning models
    "o1":               (15.00,  60.00, 7.50),
    "o1-pro":           (150.00, 600.00, 150.00),
    "o1-preview":       (15.00,  60.00, 7.50),
    "o1-mini":          (3.00,   12.00, 1.50),
    "o3-pro":           (20.00,  80.00, 20.00),
    "o3":               (2.00,    8.00, 0.50),
    "o3-mini":          (1.10,    4.40, 0.55),
    "o4-mini":          (1.10,    4.40, 0.275),

    # ----- Anthropic ------------------------------------------------------
    # Cache hits are 0.1x input except Opus/Sonnet 5.5 and 5.6 (0.05x)
    # and Fable/Mythos 5.1 and 5.2 (0.025x). Haiku 5.5's >100K tier is
    # below.
    "claude-fable-5-2":  (8.00,  40.00, 0.20),
    "claude-mythos-5-2": (8.00,  40.00, 0.20),
    "claude-fable-5-1":  (10.00, 50.00, 0.25),
    "claude-mythos-5-1": (10.00, 50.00, 0.25),
    "claude-fable-5":    (10.00, 50.00),
    "claude-mythos-5":   (10.00, 50.00),
    "claude-fable":      (10.00, 50.00),
    "claude-mythos":     (10.00, 50.00),
    "claude-mythos-preview": (25.00, 125.00),
    "claude-opus-5-6":  (4.00,  20.00, 0.20),
    "claude-opus-5-5":  (4.00,  20.00, 0.20),
    "claude-opus-5":    (5.00,  25.00),
    "claude-opus-4-8":  (5.00,  25.00),
    "claude-opus-4-7":  (5.00,  25.00),
    "claude-opus-4-6":  (5.00,  25.00),
    "claude-opus-4-5":  (5.00,  25.00),
    "claude-opus-4-1":  (15.00, 75.00),
    "claude-opus-4-0":  (15.00, 75.00),
    "claude-opus-4-20250514": (15.00, 75.00),
    "claude-opus":      (5.00,  25.00),  # generic — conservative current-gen rate
    "claude-sonnet-5-6": (2.00, 10.00, 0.10),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-sonnet-5":  (2.00,  10.00),
    "claude-sonnet-4-6":(3.00,  15.00),
    "claude-sonnet-4-5":(3.00,  15.00),
    "claude-sonnet-4-0":(3.00,  15.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-sonnet":    (3.00,  15.00),
    "claude-haiku-5-5": (0.10,   0.50),
    "claude-haiku-4-5": (1.00,   5.00),
    "claude-haiku":     (1.00,   5.00),
    "claude-3-5-sonnet":(3.00,  15.00),
    "claude-3-5-haiku": (0.80,   4.00),
    "claude-3-opus":    (15.00, 75.00),
    "claude-3-haiku":   (0.25,   1.25),

    # ----- TypeSafe (System One decisions — loomflow.decisions) -----------
    # $42 per billion input tokens; output free. Prefix entry covers
    # the aliases (jev-latest / jev-preview) and pinned versions
    # (jev-1.13.0, jev-1.14.0). Image tokens bill as input tokens.
    "jev":               (0.042,  0.00),

    # ----- DeepSeek -------------------------------------------------------
    # V4 models at their peak-hour rate (off-peak is half): an upper
    # bound, so budget caps never under-count. ``deepseek-v4-flash``
    # is the retired name, now served and billed as ``deepseek-flash``.
    "deepseek-flash":    (0.30,   1.20, 0.006),
    "deepseek-v4-flash": (0.30,   1.20, 0.006),
    "deepseek-v4-pro":   (1.32,   3.96, 0.044),
    "deepseek-chat":     (0.28,   0.42),
    "deepseek-reasoner": (0.28,   0.42),

    # ----- Gemini ---------------------------------------------------------
    # Text, image and video input; a few models charge more for audio.
    # 3.8 / 3.6 Flash are at their price from 1 January 2027 (half until
    # then), an upper bound. The Gemini API serves and bills the retired
    # 2.5 Pro, 3.7 Flash, 3.5 Flash and 2.5 Flash as their replacements;
    # where Vertex AI still charges the old price, the higher one is here.
    "gemini-4-carbon":   (4.00,  20.00, 0.20),
    "gemini-4-neon":     (3.00,  15.00, 0.15),
    "gemini-4-hydrogen": (1.50,   7.50, 0.075),
    "gemini-helium":     (1.50,   7.50, 0.075),
    "gemini-3.8-flash":  (1.50,   7.50, 0.15),
    "gemini-3.7-flash":  (1.50,   7.50, 0.15),
    "gemini-3.6-flash":  (1.50,   7.50, 0.15),
    "gemini-3.5-flash":  (1.50,   9.00, 0.15),
    "gemini-3.5-flash-lite": (0.30, 2.50, 0.03),
    "gemini-3.1-flash-lite": (0.25, 1.50, 0.025),
    "gemini-3.1-pro-preview": (2.00, 12.00, 0.20),
    "gemini-3-flash-preview": (0.50, 3.00, 0.05),
    "gemini-2.5-pro":    (1.50,  10.00, 0.15),
    "gemini-2.5-flash":  (0.30,   2.50, 0.03),
    "gemini-2.5-flash-lite": (0.10, 0.40, 0.01),
    "gemini-2.0-flash":  (0.10,   0.40),
    "gemini-1.5-pro":    (1.25,   5.00),
    "gemini-1.5-flash":  (0.075,  0.30),

    # ----- Mistral --------------------------------------------------------
    # Cached input is 0.1x unless listed.
    "mistral-large":     (0.70,   2.10, 0.07),
    "mistral-medium":    (1.50,   7.50),
    "mistral-small":     (0.15,   0.60),
    "mistral-5-flash":   (0.21,   0.60, 0.025),
    "mistral-5-0-flash": (0.21,   0.60, 0.025),
    "mistral-5-nano":    (0.105,  0.30, 0.0125),
    "mistral-5-0-nano":  (0.105,  0.30, 0.0125),
    "ministral-14b":     (0.20,   0.20),
    "ministral-8b":      (0.15,   0.15),
    "ministral-3b":      (0.10,   0.10),

    # ----- Cohere ---------------------------------------------------------
    # The bare names are aliases of the older 2024 releases.
    "command-a-03-2025": (2.50,  10.00),
    "command-r-plus-08-2024": (2.50, 10.00),
    "command-r-plus":    (3.00,  15.00),
    "command-r-08-2024": (0.15,   0.60),
    "command-r":         (0.50,   1.50),
    "command-r7b":       (0.0375, 0.15),
}

# Long-context tiers: ``model prefix -> (prompt token threshold,
# (input, output, cached_input))``. A request whose prompt (input +
# cached + cache-write tokens) exceeds the threshold bills entirely at
# the tier's rates.
LONG_CONTEXT_PER_MTOKEN: dict[str, tuple[int, tuple[float, float, float]]] = {
    "claude-haiku-5-5": (100_000, (0.50, 2.50, 0.05)),
    "gpt-6.3-astra":    (272_000, (16.00, 60.00, 0.80)),
    "gpt-6.2-astra":    (272_000, (16.00, 60.00, 0.80)),
    "gpt-6.2-sol":      (272_000, (4.00, 15.00, 0.20)),
    "gpt-6.1-terra":    (272_000, (2.00, 7.50, 0.10)),
    "gpt-6-astra":      (272_000, (20.00, 75.00, 2.00)),
    "gpt-6.1-sol":      (272_000, (4.00, 15.00, 0.20)),
    "gpt-6-sol":        (272_000, (4.00, 15.00, 0.40)),
    "gpt-6-luna":       (272_000, (0.20, 0.75, 0.02)),
    "gpt-5.6":          (272_000, (10.00, 45.00, 1.00)),
    "gpt-5.6-sol":      (272_000, (10.00, 45.00, 1.00)),
    "gpt-5.6-terra":    (272_000, (4.00, 18.00, 0.40)),
    "gpt-5.6-luna":     (272_000, (0.40, 1.80, 0.04)),
    "gpt-5.5":          (272_000, (10.00, 45.00, 1.00)),
    "gpt-5.5-pro":      (272_000, (60.00, 270.00, 60.00)),
    "gpt-5.4":          (272_000, (5.00, 22.50, 0.50)),
    "gpt-5.4-pro":      (272_000, (60.00, 270.00, 60.00)),
    "gpt-6.2-cyber":    (272_000, (80.00, 300.00, 4.00)),
    "gpt-6-cyber":      (272_000, (40.00, 150.00, 4.00)),
    "gpt-6-rosalind":   (272_000, (20.00, 75.00, 2.00)),
    "gemini-3.1-pro-preview": (200_000, (4.00, 18.00, 0.40)),
    "gemini-2.5-pro":   (200_000, (2.50, 15.00, 0.25)),
}

# Models of a long-context family that have no tier themselves.
_NO_LONG_CONTEXT = ("gpt-5.4-mini", "gpt-5.4-nano", "gpt-5.5-cyber", "gpt-5.6-cyber")


# Track models we've already warned about so the log isn't flooded.
_WARNED_UNKNOWN: set[str] = set()


# ---------------------------------------------------------------------------
# Cache-read / cache-write multipliers, per provider
# ---------------------------------------------------------------------------
#
# Cache-read: cached prompt tokens cost this fraction of the base input
# rate. OpenAI gives 50%; Anthropic, Gemini and Mistral give 90%.
#
# Cache-write: writing tokens to the cache costs this multiple of the
# base input rate. OpenAI charges for writes only from GPT-5.6 on (see
# _CACHE_WRITE_OVERRIDE). Anthropic charges 1.25x for 5-minute TTL and
# 2x for 1-hour TTL.

_CACHE_READ_MULTIPLIER: dict[str, float] = {
    "openai": 0.5,
    "anthropic": 0.1,
    "gemini": 0.1,
    "deepseek": 0.1,  # official context-caching hit rate
    "mistral": 0.1,
    "litellm": 0.5,   # routed; conservative
}

_CACHE_WRITE_MULTIPLIER: dict[str, dict[str, float]] = {
    "openai": {"5m": 0.0, "1h": 0.0},     # except _CACHE_WRITE_OVERRIDE
    "anthropic": {"5m": 1.25, "1h": 2.0},
    "gemini": {"5m": 0.0, "1h": 0.0},     # cache storage billed separately
    "deepseek": {"5m": 0.0, "1h": 0.0},   # writes bill as normal input
    "mistral": {"5m": 0.0, "1h": 0.0},
    "litellm": {"5m": 1.25, "1h": 2.0},   # assume Anthropic-style
}

# Per-model cache-read multipliers for table entries that don't carry
# an absolute cached rate (e.g. a dated or user-added ``gpt-5.x``):
#   * GPT-5.x / GPT-6.x — cached input costs 10% of the input rate.
#   * GPT-4.1 — 25%.
# Matched by longest-prefix on the model name (like the pricing
# table). Anything unmatched falls back to the provider default.
_CACHE_READ_OVERRIDE: dict[str, float] = {
    "gpt-6": 0.1,
    "gpt-5": 0.1,
    "gpt-4.1": 0.25,
}

# OpenAI bills cache writes only on GPT-6 and GPT-5.6, at 1.25x input.
_CACHE_WRITE_OVERRIDE: dict[str, float] = {
    "gpt-6": 1.25,
    "gpt-5.6": 1.25,
}


def bills_cache_writes(model: str) -> bool:
    """Does this model bill cache writes at their own rate (GPT-5.6 on,
    and Claude behind a gateway)? Where it doesn't, written tokens are
    ordinary input tokens."""
    return (
        _provider_for(model) == "anthropic"
        or _prefix_lookup(_CACHE_WRITE_OVERRIDE, _canonical_model(model)) is not None
    )


def _cache_read_multiplier(model: str, provider: str) -> float:
    """Cache-read discount for a model: a per-model override
    (longest-prefix) when one applies, else the provider default."""
    best: str | None = None
    for key in _CACHE_READ_OVERRIDE:
        if model.startswith(key) and (best is None or len(key) > len(best)):
            best = key
    if best is not None:
        return _CACHE_READ_OVERRIDE[best]
    return _CACHE_READ_MULTIPLIER.get(provider, 0.5)


# Bedrock ids: ``[bedrock/[region or arn/]][scope.]vendor.model``, e.g.
# ``bedrock/us.anthropic.claude-opus-5-6``.
_BEDROCK_ID = re.compile(
    r"^(?:bedrock/(?:.*/)?)?(?:(?P<scope>[a-z-]+)\.)?(?:anthropic|openai)\."
    r"(?P<model>(?:claude|gpt)-.+)$",
    re.IGNORECASE,
)

# Other routes that charge the vendor's own prices, with the models they
# do so for. Hosts that set their own (Groq, Together AI, ...) are left
# out: a wrong price is worse than the unknown-model warning.
_CLOUD_ROUTES: dict[str, tuple[str, ...]] = {
    "azure/": ("gpt-", "o1", "o3", "o4"),
    "azure_ai/": ("claude-", "gpt-"),
    "vertex_ai/": ("claude-", "gemini-"),
    "gemini/": ("gemini-",),
    "mistral/": ("mistral-", "ministral-"),
    "cohere/": ("command-",),
    "cohere_chat/": ("command-",),
}

# Claude models from before Bedrock's regional surcharge (Claude 4.5 on).
_NO_REGIONAL_SURCHARGE = (
    "claude-3",
    "claude-opus-4-0",
    "claude-opus-4-1",
    "claude-opus-4-2025",
    "claude-sonnet-4-0",
    "claude-sonnet-4-2025",
)


def _canonical_model(model: str) -> str:
    """The pricing-table name for a gateway or cloud id (see
    :func:`~loomflow.model._names.canonical_model_name`); a ``:variant``
    suffix is kept, since a variant may be priced differently."""
    bedrock = _BEDROCK_ID.match(model)
    if bedrock is not None:
        return bedrock["model"].lower()
    for route, families in _CLOUD_ROUTES.items():
        rest = model[len(route) :].lower()
        if model.startswith(route) and rest.startswith(families):
            # Vertex pins versions with ``@``: ``claude-opus-4@20250514``.
            return rest.replace("@", "-")
    return canonical_model_name(model, strip_variant=False)


def _regional_multiplier(model: str) -> float:
    """What Bedrock adds to the vendor's price: nothing on ``global.``
    endpoints, 10% on regional ones, 20% in GovCloud. Vertex AI's
    regional surcharge can't be seen in the model name."""
    bedrock = _BEDROCK_ID.match(model)
    if (
        bedrock is None
        or (bedrock["scope"] or "").lower() == "global"
        or bedrock["model"].lower().startswith(_NO_REGIONAL_SURCHARGE)
    ):
        return 1.0
    return 1.2 if "us-gov" in model.lower() else 1.1


def _provider_for(model: str) -> str:
    """Map a model name onto its provider family for cache-rate
    lookup. Detection is name-prefix based — the same heuristic used
    by ``_resolve_model`` in :mod:`loomflow.agent.api`.
    """
    model = _canonical_model(model)
    if not model:
        return "openai"
    if model.startswith("claude-"):
        return "anthropic"
    if model.startswith(("gpt-", "o1", "o3", "o4", "chat-latest")):
        return "openai"
    if model.startswith("gemini-"):
        return "gemini"
    if model.startswith("deepseek"):
        return "deepseek"
    if model.startswith(("mistral-", "ministral-")):
        return "mistral"
    return "openai"  # safe default for the longest-prefix fallback path


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_ttl: str = "5m",
    override: tuple[float, float] | tuple[float, float, float] | None = None,
) -> float:
    """Return the USD cost of a model call given its token buckets.

    Argument semantics (Anthropic-style **separate buckets**):

    * ``input_tokens`` — full-rate (cache miss / caching disabled).
    * ``cached_input_tokens`` — cache hits, at the provider's
      discount multiplier (OpenAI 0.5x, Anthropic / Gemini 0.1x).
    * ``cache_write_tokens`` — tokens being written into cache on
      this call: Anthropic (1.25x for 5m TTL, 2x for 1h) and OpenAI
      from GPT-5.6 on (1.25x); earlier OpenAI models don't bill writes.
    * ``output_tokens`` — completion at the model's output rate.
    * ``cache_ttl`` — ``"5m"`` (default) or ``"1h"``. Affects only
      the cache-write rate.
    * ``override`` — optional ``(input_rate, output_rate)`` or
      ``(input_rate, output_rate, cached_input_rate)`` in USD per
      million tokens. Wired from the adapters' ``cost_per_mtoken=``
      constructor kwarg; skips the table lookup (and the
      unknown-model warning) entirely. The 3-tuple form bills cache
      hits at the given **absolute** rate instead of the provider's
      multiplier — for gateways / resellers whose cached rate isn't
      a standard fraction of the input rate.

    Gateway ids are looked up under the vendor's own name
    (``anthropic/claude-haiku-5.5`` → ``claude-haiku-5-5``; see
    :func:`_canonical_model`), and OpenRouter's ``:free`` variants
    cost nothing.

    Lookup order:

    1. The ``override`` tuple, when supplied.
    2. Exact match against :data:`PRICING_PER_MTOKEN`.
    3. **Longest-prefix** match (``gpt-4.1-mini-2026-05-13`` →
       ``gpt-4.1-mini``).
    4. Miss → return ``0.0`` and warn once per unknown model.

    Without an override, a prompt larger than the model's
    :data:`LONG_CONTEXT_PER_MTOKEN` threshold bills at that tier.
    """
    if not model:
        return 0.0
    if override is None and model.endswith(":free"):
        return 0.0
    multiplier = 1.0
    if override is None:
        multiplier = _regional_multiplier(model)
        model = _canonical_model(model)
    pricing = override
    if pricing is None:
        pricing = PRICING_PER_MTOKEN.get(model)
    if pricing is None:
        pricing = _longest_prefix_match(model)
    if pricing is None:
        if model not in _WARNED_UNKNOWN:
            _WARNED_UNKNOWN.add(model)
            warnings.warn(
                f"cost estimation: unknown model {model!r}. Every call "
                "will be reported as $0.00 in usage, so budget caps "
                "like StandardBudget(max_cost_usd=...) are NOT "
                "enforced for this model. Pass cost_per_mtoken=(in, "
                "out) to the model adapter, or add the model to "
                "loomflow.model._pricing.PRICING_PER_MTOKEN.",
                stacklevel=3,
            )
        return 0.0
    if override is None:
        tier = _prefix_lookup(LONG_CONTEXT_PER_MTOKEN, model)
        prompt_tokens = input_tokens + cached_input_tokens + cache_write_tokens
        if (
            tier is not None
            and prompt_tokens > tier[0]
            and not model.startswith(_NO_LONG_CONTEXT)
        ):
            pricing = tier[1]
    # A 3-tuple carries an absolute cached-input rate; the 2-tuple
    # form falls back to the provider's cache-read multiplier.
    cached_rate: float | None = None
    if len(pricing) == 3:
        in_rate, out_rate, cached_rate = pricing
    else:
        in_rate, out_rate = pricing

    provider = _provider_for(model)
    if cached_rate is None:
        cached_rate = in_rate * _cache_read_multiplier(model, provider)
    write_override = _prefix_lookup(_CACHE_WRITE_OVERRIDE, _canonical_model(model))
    write_mult = (
        write_override
        if write_override is not None
        else _CACHE_WRITE_MULTIPLIER.get(provider, {}).get(cache_ttl, 1.25)
    )

    total = (
        input_tokens * in_rate
        + cached_input_tokens * cached_rate
        + cache_write_tokens * (in_rate * write_mult)
        + output_tokens * out_rate
    )
    return total * multiplier / 1_000_000.0


def _prefix_lookup(table: dict[str, _T], model: str) -> _T | None:
    """The value of the longest key in ``table`` that ``model`` starts with."""
    best: str | None = None
    for key in table:
        if model.startswith(key) and (best is None or len(key) > len(best)):
            best = key
    return table[best] if best is not None else None


def _longest_prefix_match(
    model: str,
) -> tuple[float, float] | tuple[float, float, float] | None:
    """Find the longest key in the pricing table that ``model`` starts
    with. Returns ``None`` if no key is a prefix.

    Examples (assuming the table):

    * ``"gpt-4.1-mini-2026-05-13"`` → matches ``"gpt-4.1-mini"``
    * ``"claude-opus-4-7-20251022"`` → matches ``"claude-opus-4-7"``
    * ``"foo-bar"`` → no match
    """
    best: str | None = None
    for key in PRICING_PER_MTOKEN:
        if model.startswith(key) and (best is None or len(key) > len(best)):
            best = key
    return PRICING_PER_MTOKEN[best] if best is not None else None
