"""LiteLLM-backed model adapter — one adapter, every provider.

`LiteLLM <https://github.com/BerriAI/litellm>`_ normalises 100+
provider APIs to OpenAI's chat-completion shape, including:

* Anthropic (``claude-*``) — though :class:`AnthropicModel` is a
  faster direct path
* OpenAI (``gpt-*``) — same; :class:`OpenAIModel` is the direct path
* Cohere (``command-a-03-2025``, ``command-r-plus-08-2024``)
* Mistral (``mistral-large``, ``mistral-small``, ...)
* AWS Bedrock (``bedrock/global.anthropic.claude-...``)
* Google Vertex AI (``vertex_ai/gemini-4-neon``)
* Together AI (``together_ai/...``)
* Groq, Replicate, Ollama, …

Because LiteLLM produces OpenAI-shaped streaming chunks, this adapter
can subclass :class:`OpenAIModel` and reuse its entire chunk
aggregation / tool-call delta accumulation logic. The only
difference: where :class:`OpenAIModel` calls
``self._client.chat.completions.create``, this one routes through
``litellm.acompletion``.

Usage::

    from loomflow import Agent
    from loomflow.model.litellm import LiteLLMModel

    agent = Agent(
        "...",
        model=LiteLLMModel("mistral-large", api_key="..."),
    )

The string-based resolver in :mod:`loomflow.agent.api` recognises
several common LiteLLM prefixes (``mistral-``, ``command-``,
``bedrock/``, ``vertex_ai/``, ``together_ai/``, ``ollama/``,
``gemini/``) so passing the bare model spec works too.
"""

from __future__ import annotations

from typing import Any

from .openai import OpenAIModel

# Families LiteLLM can't place by name alone, and its provider for each.
_FAMILY_PROVIDERS = {
    "mistral-": "mistral",
    "ministral-": "mistral",
    "command-": "cohere_chat",
}
# Mistral's API has no undated name for these, only ``-latest``.
_MISTRAL_SHORT_NAMES = ("mistral-large", "mistral-medium", "mistral-small")


def _routed_name(model: str) -> str:
    """The name LiteLLM needs for a bare Mistral or Cohere one:
    ``mistral-large`` → ``mistral/mistral-large-latest``. It rejects most
    of them without a provider. Other names come back unchanged."""
    for family, provider in _FAMILY_PROVIDERS.items():
        if model.startswith(family):
            if model in _MISTRAL_SHORT_NAMES:
                model += "-latest"
            return f"{provider}/{model}"
    return model


class _LiteLLMCompletions:
    """OpenAI-shaped ``completions`` surface backed by ``litellm.acompletion``."""

    def __init__(self, defaults: dict[str, Any]) -> None:
        self._defaults = defaults

    async def create(self, **kwargs: Any) -> Any:
        from litellm import acompletion  # type: ignore[import-not-found, import-untyped]

        merged = {**self._defaults, **kwargs}
        if "custom_llm_provider" not in merged:
            merged["model"] = _routed_name(merged["model"])
        return await acompletion(**merged)


class _LiteLLMChat:
    def __init__(self, completions: _LiteLLMCompletions) -> None:
        self.completions = completions


class _LiteLLMClient:
    """A duck-typed ``openai.AsyncOpenAI`` that routes through LiteLLM.

    Exposes ``client.chat.completions.create`` so :class:`OpenAIModel`'s
    inherited :meth:`stream` works without modification.
    """

    def __init__(self, **defaults: Any) -> None:
        self.chat = _LiteLLMChat(_LiteLLMCompletions(defaults))


class LiteLLMModel(OpenAIModel):
    """Talks to any LiteLLM-supported provider.

    Inherits chunk normalisation, tool-call delta aggregation, and
    message-conversion from :class:`OpenAIModel` because LiteLLM
    produces OpenAI-shaped outputs.
    """

    # Unlike real OpenAI endpoints, many LiteLLM-routed providers
    # (Ollama, older Mistral/Cohere deployments, some Bedrock
    # models, ...) reject ``response_format=json_schema`` with a
    # hard error rather than ignoring it. Keep the agent loop's
    # prompt-augmentation + validate-with-retry fallback instead —
    # slower but works everywhere LiteLLM routes.
    supports_native_structured_output: bool = False

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        client: Any | None = None,
        secrets: Any | None = None,
        cost_per_mtoken: tuple[float, float]
        | tuple[float, float, float]
        | None = None,
        request_timeout_s: float | None = None,
        **litellm_kwargs: Any,
    ) -> None:
        if client is None:
            try:
                import litellm  # type: ignore[import-not-found, import-untyped]  # noqa: F401
            except ImportError as exc:  # pragma: no cover — depends on user env
                raise ImportError(
                    "LiteLLM is not installed. "
                    "Install with: pip install 'loomflow[litellm]'"
                ) from exc

            defaults: dict[str, Any] = dict(litellm_kwargs)
            # Try the Secrets backend before letting LiteLLM fall
            # back to its own ``os.environ`` lookup. We try the
            # provider-prefixed env var first (Mistral, Cohere,
            # Bedrock, ...) and stop at the first match.
            resolved_key = api_key
            if resolved_key is None and secrets is not None:
                for env_var in _candidate_env_vars(model):
                    candidate = secrets.lookup_sync(env_var)
                    if candidate is not None:
                        resolved_key = candidate
                        break
            if resolved_key is not None:
                defaults["api_key"] = resolved_key
            elif secrets is not None:
                for key, value in _provider_credentials(model, secrets, defaults).items():
                    defaults.setdefault(key, value)
            client = _LiteLLMClient(**defaults)

        # Skip OpenAIModel's openai-SDK import path by passing the
        # client we just built. ``api_key`` is included as a kwarg
        # purely to satisfy OpenAIModel's signature; LiteLLM itself
        # picks up provider-specific keys from environment variables
        # or the ``api_key=`` we shoved into the defaults above.
        # ``request_timeout_s`` rides OpenAIModel's implementation:
        # the inherited ``complete`` / ``stream`` put ``timeout=``
        # into the request kwargs (LiteLLM's ``acompletion`` accepts
        # it and forwards per provider) and enforce the same anyio
        # wall-clock deadline over the chunk iteration.
        super().__init__(
            model,
            client=client,
            api_key=api_key,
            cost_per_mtoken=cost_per_mtoken,
            request_timeout_s=request_timeout_s,
        )

    def _response_format(self, output_schema: Any | None) -> dict[str, Any] | None:
        """Never emit ``response_format=json_schema`` through LiteLLM
        — many routed providers reject it with a hard error. The
        agent loop's prompt-augmentation + validate-with-retry path
        (see ``supports_native_structured_output = False`` above)
        handles structured output safely instead."""
        return None

    def _effort_kwargs(
        self, effort: str | None, strict_effort: bool
    ) -> dict[str, Any]:
        """LiteLLM normalises ``reasoning_effort`` across providers
        (Anthropic, Gemini, Bedrock, …), so we pass the value through
        regardless of model name. ``xhigh`` / ``max`` clamp to
        ``high`` because LiteLLM's enum tracks OpenAI's. Effort is
        never warn-dropped here — LiteLLM's own backend decides
        whether the provider supports the kwarg."""
        if effort is None:
            return {}
        mapped = {
            "minimal": "minimal",
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "high",
            "max": "high",
        }.get(effort, "medium")
        return {"reasoning_effort": mapped}


def _candidate_env_vars(model_spec: str) -> list[str]:
    """Map a LiteLLM model spec to the env-var names it would
    look up by default. Returned in priority order — caller stops
    at first hit. Conservative: when in doubt we just return
    ``[]`` and let LiteLLM's own resolution kick in."""
    spec_lower = model_spec.lower()
    if spec_lower.startswith(("mistral-", "ministral-", "mistral/")):
        return ["MISTRAL_API_KEY"]
    if spec_lower.startswith(("command-", "cohere/", "cohere_chat/")):
        return ["COHERE_API_KEY"]
    if spec_lower.startswith("bedrock/"):
        # Only a Bedrock API key works as ``api_key`` (LiteLLM sends it
        # as a bearer token). AWS credentials go in as their own
        # arguments: see ``_provider_credentials``.
        return ["AWS_BEARER_TOKEN_BEDROCK"]
    if spec_lower.startswith("gemini/"):
        return ["GEMINI_API_KEY", "GOOGLE_API_KEY"]
    if spec_lower.startswith("groq/"):
        return ["GROQ_API_KEY"]
    if spec_lower.startswith("together_ai/"):
        return ["TOGETHER_API_KEY", "TOGETHERAI_API_KEY"]
    if spec_lower.startswith("replicate/"):
        return ["REPLICATE_API_KEY", "REPLICATE_API_TOKEN"]
    if spec_lower.startswith("azure/"):
        return ["AZURE_OPENAI_API_KEY", "AZURE_API_KEY"]
    return []


_AWS_CREDENTIAL_KWARGS = {
    "aws_access_key_id": "AWS_ACCESS_KEY_ID",
    "aws_secret_access_key": "AWS_SECRET_ACCESS_KEY",
    "aws_session_token": "AWS_SESSION_TOKEN",
}


def _provider_credentials(
    model_spec: str, secrets: Any, given: dict[str, Any]
) -> dict[str, Any]:
    """Credentials that aren't an API key, from the Secrets backend, as
    the LiteLLM arguments they belong in: the AWS credential set for
    Bedrock, the service-account file (or its JSON) for Vertex AI.

    ``{}`` leaves LiteLLM to its own lookup: when the set is
    incomplete, or the caller already passed AWS arguments (``given``).
    """
    spec_lower = model_spec.lower()
    if spec_lower.startswith("bedrock/"):
        if any(k.startswith("aws_") and k != "aws_region_name" for k in given):
            return {}
        found = {
            kwarg: secrets.lookup_sync(env_var)
            for kwarg, env_var in _AWS_CREDENTIAL_KWARGS.items()
        }
        if not found["aws_access_key_id"] or not found["aws_secret_access_key"]:
            return {}
        return {k: v for k, v in found.items() if v}
    if spec_lower.startswith("vertex_ai/"):
        credentials = secrets.lookup_sync("GOOGLE_APPLICATION_CREDENTIALS")
        return {"vertex_credentials": credentials} if credentials else {}
    return {}
