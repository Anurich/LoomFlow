"""Exception hierarchy.

All harness-raised exceptions inherit from :class:`LoomError` so
callers can catch the family without binding to specific subtypes.
"""

from __future__ import annotations


class LoomError(Exception):
    """Base class for all harness errors."""


class ConfigError(LoomError):
    """Invalid or unresolvable configuration passed to ``Agent``."""


class BudgetExceeded(LoomError):
    """A run was halted because a budget limit was hit."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class RateLimitExceeded(LoomError):
    """A per-tenant QPS rate limit refused a step (``mode="raise"``).

    Raised by :class:`~loomflow.governance.rate_limit
    .TokenBucketRateLimiter` when the caller opted into
    ``mode="raise"`` and the tenant's bucket is empty — the step was
    blocked *before* any provider call was made. Distinct from
    :class:`RateLimitError`, which is the *provider's* 429 surfacing
    through a model adapter; catch that for upstream quota problems
    and this for the framework's own admission gate.

    ``retry_after`` (seconds) is the limiter's estimate of when the
    next token accrues, so callers can surface a "retry in Ns" hint.
    """

    def __init__(
        self,
        reason: str,
        *,
        user_id: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.user_id = user_id
        self.retry_after = retry_after


class PermissionDenied(LoomError):
    """A tool call was denied by the permission layer or a user hook."""

    def __init__(self, tool: str, reason: str) -> None:
        super().__init__(f"{tool}: {reason}")
        self.tool = tool
        self.reason = reason


class ToolError(LoomError):
    """A tool invocation failed at the tool's own boundary."""


class SandboxError(LoomError):
    """The sandbox refused or failed to execute a tool."""


class RuntimeJournalError(LoomError):
    """The durable runtime journal is unreadable or inconsistent."""


class MemoryStoreError(LoomError):
    """The memory backend failed an operation."""


class MCPError(LoomError):
    """An MCP transport, handshake, or protocol error."""


class FreshnessError(LoomError):
    """A certified value failed its freshness policy."""


class LineageError(LoomError):
    """A certified value failed its lineage policy."""


class CancelledByUser(LoomError):
    """A user-driven interruption (signal, timeout) ended the run."""


class RunInProgress(LoomError):
    """Another run with the same ``idempotency_key`` is still going.

    Raised by :meth:`Agent.run` instead of starting a second run. Try
    again once the first finishes: you then get its result back. Over
    HTTP (``POST /run`` with an ``Idempotency-Key`` header) it is a
    409. ``taken_over`` is True when this run had started but lost the
    key to another process (its lease ran out, e.g. the process
    stalled) and was stopped so the two don't run side by side.
    """

    def __init__(self, key: str, *, session_id: str, taken_over: bool = False) -> None:
        if taken_over:
            message = (
                f"stopped: another process took over idempotency key {key!r} "
                "after this run's lease ran out"
            )
        else:
            message = f"a run with idempotency key {key!r} is still in progress"
        super().__init__(message)
        self.key = key
        self.session_id = session_id
        self.taken_over = taken_over


class IdempotencyKeyMismatch(LoomError):
    """The ``idempotency_key`` was already used for a different request
    (another prompt or ``session_id``). Use a new key for a new request.
    Over HTTP it is a 422."""

    def __init__(self, key: str) -> None:
        super().__init__(
            f"idempotency key {key!r} was already used with a different prompt or session_id"
        )
        self.key = key


class AgentPauseError(LoomError):
    """``Agent.resume(answer=...)`` was given an answer it can't use:
    the session has no paused run waiting for one, or the answer
    doesn't say which of several open requests it is for."""


class RunTimeout(LoomError):
    """The run exceeded the wall-clock limit set via ``Agent(timeout=)``.

    Distinct from :class:`TransientModelError` timeouts (a single
    model call timing out, which the retry layer handles) — this is
    the whole-run ceiling: setup, every model call, every tool call,
    and teardown together took longer than ``seconds``.
    """

    def __init__(self, seconds: float) -> None:
        super().__init__(
            f"agent run exceeded its wall-clock timeout of {seconds}s"
        )
        self.seconds = seconds


def _short_validation_cause(cause: BaseException | None, limit: int = 3) -> str:
    """One-line summary of a Pydantic ``ValidationError`` for an error
    message: the first few ``field: problem`` pairs. ``""`` for any
    other cause."""
    errors = getattr(cause, "errors", None)
    if not callable(errors):
        return ""
    try:
        items = list(errors())
    except Exception:  # noqa: BLE001 — a summary must never mask the real error
        return ""
    parts: list[str] = []
    for item in items[:limit]:
        loc = ".".join(str(p) for p in item.get("loc", ())) or "(root)"
        parts.append(f"{loc}: {item.get('msg', 'invalid')}")
    if len(items) > limit:
        parts.append(f"and {len(items) - limit} more")
    return "; ".join(parts)


class OutputValidationError(LoomError):
    """The model's final answer did not validate against the supplied
    ``output_schema``.

    Raised by :meth:`Agent.run` when the caller passed
    ``output_schema=`` and the model's final assistant text could
    not be parsed/validated as the requested Pydantic model — even
    after the optional one-shot "retry with the validation error"
    turn.

    Carries the raw model output (``raw``), the underlying Pydantic
    :class:`pydantic.ValidationError` (``cause``, also exposed via
    ``__cause__``), and the schema that was being targeted
    (``schema``) so callers can build whatever recovery strategy
    they need (re-prompt with extra examples, fall back to
    free-text, etc.).
    """

    def __init__(
        self,
        message: str,
        *,
        raw: str,
        schema: type,
        cause: BaseException | None = None,
    ) -> None:
        detail = _short_validation_cause(cause)
        if detail:
            message = f"{message.rstrip().rstrip('.')}: {detail}"
        super().__init__(message)
        self.raw = raw
        self.schema = schema
        self.cause = cause


# ---------------------------------------------------------------------------
# Model-call error taxonomy
# ---------------------------------------------------------------------------
#
# Every model SDK has its own exception types (``openai.RateLimitError``,
# ``anthropic.APIStatusError``, etc.) — the framework normalises them
# into the hierarchy below so callers + the retry layer can react
# uniformly.
#
#     ModelError                           — base (catch-all model failure)
#     ├── TransientModelError              — retry-able
#     │   ├── RateLimitError               — 429 / token budget hit; carries retry_after
#     │   └── (anything else transient)    — 5xx, network blips, timeouts
#     └── PermanentModelError              — don't retry
#         ├── AuthenticationError          — 401 / bad API key
#         ├── InvalidRequestError          — 400 / malformed prompt or args
#         └── ContentFilterError           — safety system rejected request/response
#
# All inherit from :class:`LoomError` so existing
# ``except LoomError`` catches keep working.


class ModelError(LoomError):
    """A call to the underlying model adapter failed.

    Base of the model-error taxonomy: catch this to handle every
    model failure regardless of whether it is transient or
    permanent. The SDK exception that triggered the classification
    is attached via ``__cause__`` (and ``cause``) so debug code
    can still inspect the raw error.
    """

    def __init__(self, message: str, *, cause: BaseException | None = None) -> None:
        super().__init__(message)
        self.cause = cause


class TransientModelError(ModelError):
    """A model call failed in a way that may succeed on retry.

    Covers HTTP 5xx responses, network errors, timeouts, and
    provider-side rate limits. The retry layer treats this family
    as retryable and applies backoff.

    ``retry_after`` (in seconds) carries a provider-supplied hint
    when one is available — e.g. an ``Retry-After`` HTTP header on
    a 429 response. The retry layer respects the larger of the
    policy's computed backoff and ``retry_after`` so we never wait
    less than the provider asked for.
    """

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message, cause=cause)
        self.retry_after = retry_after


class RateLimitError(TransientModelError):
    """The provider returned a 429 / quota-exhausted response.

    Carries ``retry_after`` when the provider supplied one. Subclass
    of :class:`TransientModelError` so generic transient handlers
    cover it; catch ``RateLimitError`` specifically when you need
    to surface "slow down" to the caller (e.g. propagate a 429 to
    your own clients). Distinct from :class:`RateLimitExceeded`,
    which is the framework's OWN per-tenant QPS gate firing before
    any provider call is made."""


class PermanentModelError(ModelError):
    """A model call failed in a way that retrying will not fix.

    Wrong API key, malformed request, content-filter rejection,
    deprecated model name, etc. The retry layer raises these
    immediately without backoff so callers can fail fast and
    surface the real problem.
    """


class AuthenticationError(PermanentModelError):
    """Invalid, missing, or revoked API credentials."""


class InvalidRequestError(PermanentModelError):
    """The request was malformed or violated the provider's API
    contract — bad parameters, oversized prompt, unknown model
    name, etc. Fix the request, don't retry."""


class ContentFilterError(PermanentModelError):
    """The provider's safety system blocked the request or response.

    Typically a permanent failure for the same prompt; users may
    rephrase but the framework should not silently retry."""
