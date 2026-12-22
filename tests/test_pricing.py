"""Cost-estimation tests.

Guards the regression we just fixed where every model adapter
emitted ``cost_usd=0.0`` because no pricing table existed. Now:

* Every model adapter routes through :func:`estimate_cost`.
* The table covers production model IDs as of May 2026.
* Date-suffixed snapshots (``gpt-4.1-mini-2026-05-13``) hit the
  base rate via longest-prefix match.
* Unknown models return 0.0 + emit a one-time warning.
"""

from __future__ import annotations

import warnings

import pytest

from loomflow.model._pricing import (
    _WARNED_UNKNOWN,
    PRICING_PER_MTOKEN,
    estimate_cost,
)


def test_known_model_exact_match() -> None:
    """gpt-4.1-mini at $0.40 in / $1.60 out per 1M:
    1000 in + 500 out = (1000*0.40 + 500*1.60) / 1_000_000
                      = (400 + 800) / 1_000_000 = $0.0012"""
    cost = estimate_cost("gpt-4.1-mini", 1000, 500)
    assert cost == pytest.approx(0.0012, abs=1e-9)


def test_snapshot_id_falls_back_to_base_via_longest_prefix() -> None:
    """OpenAI's date-suffixed snapshot IDs (which the API returns)
    should hit the base model's price via longest-prefix match
    so users don't have to add every snapshot date to the table."""
    cost_base = estimate_cost("gpt-4.1-mini", 10_000, 5_000)
    cost_snap = estimate_cost("gpt-4.1-mini-2026-05-13", 10_000, 5_000)
    assert cost_base == cost_snap
    assert cost_base > 0  # sanity


def test_longest_prefix_picks_more_specific_over_generic() -> None:
    """``claude-opus-4-7`` is more specific than ``claude-opus``;
    both are in the table, and the longer key should win."""
    # claude-opus-4-7 and claude-opus both happen to share the same
    # (5.00, 25.00) pricing — verify by tweaking one in-place so the
    # two keys disagree, then confirm the longer key wins.
    saved = PRICING_PER_MTOKEN["claude-opus-4-7"]
    try:
        PRICING_PER_MTOKEN["claude-opus-4-7"] = (99.0, 99.0)
        # 1000 in + 1000 out at $99/$99 per 1M tokens:
        #   (1000 * 99 + 1000 * 99) / 1_000_000 = 198_000 / 1e6 = $0.198
        cost = estimate_cost("claude-opus-4-7-20251022", 1_000, 1_000)
        assert cost == pytest.approx(0.198, abs=1e-9)
    finally:
        PRICING_PER_MTOKEN["claude-opus-4-7"] = saved


def test_zero_tokens_returns_zero() -> None:
    assert estimate_cost("gpt-4.1-mini", 0, 0) == 0.0


def test_empty_model_returns_zero() -> None:
    assert estimate_cost("", 100, 100) == 0.0


def test_unknown_model_returns_zero_and_warns_once() -> None:
    """Unknown models should not crash — return 0.0 + emit a
    single warning per model name (no flood of warnings)."""
    _WARNED_UNKNOWN.discard("totally-fake-model-xyz")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert estimate_cost("totally-fake-model-xyz", 1000, 500) == 0.0
        # Second call: still zero, but NO new warning (one-time guard).
        assert estimate_cost("totally-fake-model-xyz", 2000, 1000) == 0.0
    msgs = [str(w.message) for w in caught]
    matched = [m for m in msgs if "totally-fake-model-xyz" in m]
    assert len(matched) == 1, f"expected exactly 1 warning, got {len(matched)}: {msgs}"


# ---------------------------------------------------------------------------
# Adapter integration — usage objects must carry non-zero cost when
# tokens are non-zero and the model is recognised.
# ---------------------------------------------------------------------------


def test_openai_adapter_attaches_cost_to_usage() -> None:
    """The OpenAI adapter's ``complete()`` path must compute cost
    from the (input_tokens, output_tokens) pair returned by the
    API. Regression fixture for the original bug: $0.0000 even
    when tokens were non-zero."""
    pytest.importorskip("openai")
    from loomflow.model.openai import OpenAIModel

    class _FakeUsage:
        prompt_tokens = 1000
        completion_tokens = 500

    class _FakeMessage:
        content = "hi"
        tool_calls = None

    class _FakeChoice:
        message = _FakeMessage()
        finish_reason = "stop"

    class _FakeResponse:
        usage = _FakeUsage()
        choices = [_FakeChoice()]

    class _FakeCompletions:
        async def create(self, **_kwargs: object) -> _FakeResponse:
            return _FakeResponse()

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeClient:
        chat = _FakeChat()

    # Construct the adapter with a fake API key + inject the fake client.
    model = OpenAIModel("gpt-4.1-mini", api_key="sk-fake")
    model._client = _FakeClient()  # type: ignore[attr-defined]  # noqa: SLF001

    import asyncio

    text, _calls, usage, _finish = asyncio.run(
        model.complete(messages=[])
    )
    assert text == "hi"
    assert usage.input_tokens == 1000
    assert usage.output_tokens == 500
    # gpt-4.1-mini: $0.40 in + $1.60 out per 1M = $0.0012
    assert usage.cost_usd == pytest.approx(0.0012, abs=1e-9)


def test_table_covers_currently_used_models() -> None:
    """Smoke test: the models our resolvers + examples reference
    by default must be priced. Catches accidental table drift
    after model renames."""
    required = [
        "gpt-4.1-mini",  # examples / Discord bot default
        "gpt-4o",
        "gpt-4o-mini",
        "claude-opus-4-7",  # README mentions this
        "claude-haiku-4-5",
    ]
    missing = [m for m in required if m not in PRICING_PER_MTOKEN]
    assert not missing, f"pricing table missing core models: {missing}"


# ---------------------------------------------------------------------------
# Models behind a cloud, and current Gemini / Mistral / Cohere prices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("vertex_ai/claude-opus-5-6", (4.0, 20.0)),
        ("vertex_ai/claude-opus-5-6@default", (4.0, 20.0)),
        ("vertex_ai/claude-opus-4@20250514", (15.0, 75.0)),
        ("vertex_ai/gemini-4-neon", (3.0, 15.0)),
        ("azure/gpt-6-luna", (0.10, 0.50)),
        ("azure_ai/claude-opus-5-6", (4.0, 20.0)),
        ("gemini/gemini-3.8-flash", (1.50, 7.50)),
        ("mistral/mistral-large-latest", (0.70, 2.10)),
        ("command-a-03-2025", (2.50, 10.0)),
        ("command-r-plus-08-2024", (2.50, 10.0)),
        ("command-r7b-12-2024", (0.0375, 0.15)),
        ("vertex_ai/gemini-2.5-pro", (1.50, 10.0)),
        ("gpt-5.6", (5.0, 30.0)),
        ("claude-mythos-preview", (25.0, 125.0)),
        # Bedrock: vendor price on global endpoints, +10% regional, +20% GovCloud.
        ("bedrock/global.anthropic.claude-opus-5-6", (4.0, 20.0)),
        ("bedrock/us.anthropic.claude-opus-5-6", (4.4, 22.0)),
        ("bedrock/eu.anthropic.claude-sonnet-4-5-20250929-v1:0", (3.3, 16.5)),
        ("bedrock/us-east-1/anthropic.claude-haiku-5-5", (0.11, 0.55)),
        ("bedrock/us-gov.anthropic.claude-opus-5-6", (4.8, 24.0)),
        ("bedrock/us-gov-west-1/anthropic.claude-opus-5-6", (4.8, 24.0)),
        ("bedrock/global.openai.gpt-6-luna", (0.10, 0.50)),
        (
            "bedrock/arn:aws:bedrock:eu-west-1:1:inference-profile/eu.anthropic.claude-opus-5-6",
            (4.4, 22.0),
        ),
        # Older Claude models have no regional surcharge.
        ("bedrock/anthropic.claude-3-haiku-20240307-v1:0", (0.25, 1.25)),
    ],
)
def test_models_behind_a_cloud_are_priced(model: str, expected: tuple[float, float]) -> None:
    """These counted as $0, so ``max_cost_usd`` never stopped them."""
    cost_in = estimate_cost(model, 1_000, 0) * 1_000
    cost_out = estimate_cost(model, 0, 1_000) * 1_000
    assert (cost_in, cost_out) == pytest.approx(expected)


@pytest.mark.parametrize(
    "model", ["groq/llama-3.1-70b", "together_ai/mistral-large", "azure/my-deployment"]
)
def test_hosts_with_their_own_prices_still_warn(model: str) -> None:
    from loomflow.model import _pricing

    _pricing._WARNED_UNKNOWN.discard(model)
    with pytest.warns(UserWarning, match="unknown model"):
        assert estimate_cost(model, 1_000, 1_000) == 0.0


def test_an_explicit_price_gets_no_regional_surcharge() -> None:
    model = "bedrock/us.anthropic.claude-opus-5-6"
    assert estimate_cost(model, 1_000_000, 0, override=(4.0, 20.0)) == pytest.approx(4.0)


def test_long_prompts_and_cache_hits_behind_a_cloud() -> None:
    haiku = "bedrock/us.anthropic.claude-haiku-5-5"
    assert estimate_cost(haiku, 200_000, 0) == pytest.approx(0.2 * 0.50 * 1.1)
    assert estimate_cost("gemini/gemini-3.1-pro-preview", 250_000, 0) == pytest.approx(1.0)
    assert estimate_cost("mistral-small-latest", 0, 0, cached_input_tokens=1_000_000) == (
        pytest.approx(0.015)
    )


def test_limited_access_models_do_not_take_the_base_models_price() -> None:
    assert estimate_cost("gpt-5.5-cyber-preview", 300_000, 0) == pytest.approx(0.3 * 12.50)
    assert estimate_cost("gpt-5.6-cyber", 300_000, 0) == pytest.approx(0.3 * 12.50)
    assert estimate_cost("gpt-6.2-cyber", 1_000, 0) == pytest.approx(0.04)


def test_claude_cache_writes_through_litellm_cost_more_than_input() -> None:
    """The usage LiteLLM reports for Claude: written tokens are part of
    ``prompt_tokens`` and were billed as ordinary input."""
    from types import SimpleNamespace

    from loomflow.model.litellm import LiteLLMModel

    model = LiteLLMModel("vertex_ai/claude-opus-5-6", client=object())
    usage = model._usage(
        SimpleNamespace(
            prompt_tokens=2_400,
            completion_tokens=10,
            prompt_tokens_details=SimpleNamespace(cached_tokens=300, cache_write_tokens=2_000),
        )
    )
    assert (usage.input_tokens, usage.cached_input_tokens, usage.cache_write_tokens) == (
        100,
        300,
        2_000,
    )
    expected = (100 * 4.0 + 300 * 0.20 + 2_000 * 5.0 + 10 * 20.0) / 1e6
    assert usage.cost_usd == pytest.approx(expected)
