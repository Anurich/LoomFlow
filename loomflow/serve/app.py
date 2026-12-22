"""Pure-ASGI deployment surface for a loomflow Agent (G12).

``create_app(agent)`` returns a plain ASGI-3 callable — no FastAPI or
Starlette dependency, keeping the core dependency-light ethos. Because
it speaks the raw ``scope / receive / send`` protocol, it runs under
any ASGI server (uvicorn, hypercorn, daphne) and can be **mounted
inside** a FastAPI/Starlette app when you want to compose it with an
existing service::

    from fastapi import FastAPI
    from loomflow.serve import create_app

    api = FastAPI()
    api.mount("/agent", create_app(agent))   # any ASGI app mounts

Routes:

* ``POST /run``    — JSON ``{prompt, user_id?, session_id?, tone?}`` →
  the :class:`~loomflow.RunResult` as JSON. An ``Idempotency-Key``
  header makes it safe to retry (``agent.run(idempotency_key=...)``):
  a repeat gets the first run's result with an
  ``Idempotent-Replayed: true`` header, a repeat while that run is
  still going gets 409 ``run_in_progress``, and the same key with a
  different body gets 422 ``idempotency_key_mismatch``. ``/stream``
  and ``/resume`` reject the header (400).
  A client that disconnects cancels its run, unless it sent an
  ``Idempotency-Key``: that run goes on, and a retry with the key gets
  its result.
* ``POST /stream`` — same body → ``text/event-stream`` of agent
  :class:`~loomflow.Event`\\ s (each frame's ``event:`` is the event
  kind, e.g. ``model_chunk`` or ``error``), terminated by an
  ``event: done`` frame carrying the final result payload. If the run
  fails after the stream started, an ``event: stream_error`` frame
  (``{"error": ..., "message": ..., "error_id": ...}``) precedes
  ``done``; it's named apart from agent ``error`` events, whose
  payload is an Event.
  A client disconnect cancels the underlying run (the stream
  generator is closed, which triggers the agent's break-to-cancel
  contract).
* ``POST /resume`` — ``{session_id, prompt?, from_checkpoint?, user_id?,
  answer?}`` → same shape as ``/run``, via ``agent.resume(...)``.
  A run that waits for a person (``pause_for_approval``) answers
  ``/run`` with ``"paused": true`` and its ``"requests"``; send the
  person's ``answer`` here to continue it. ``409 not_paused`` when
  nothing is waiting for one, or the answer doesn't say which of
  several requests it is for.
* ``GET /health``  — liveness + version.

The ``output_schema`` request field is accepted but **ignored in v1**
(structured output over the wire needs a schema registry; planned).

Concurrency model: the app holds ONE shared Agent — multi-tenant by
design — and each request simply awaits ``agent.run(...)`` with the
caller's ``user_id`` as the tenancy partition. No worker pool, no
long-lived state: serverless-friendly.

Authentication
--------------

**Without** ``auth=`` **the app is open and** ``user_id`` **is
self-asserted**: it is read from the request body, so any client can
claim to be any user (and so reach that user's memory, workspace,
permissions and budget). That is acceptable on loopback for local
development only. For anything else pass an ``auth`` hook (see
:mod:`loomflow.serve.auth`)::

    from loomflow.serve import bearer_token_auth, create_app

    app = create_app(agent, auth=bearer_token_auth({"tok-a": "alice"}))

With ``auth`` set, every route except ``GET /health`` requires it
(401 otherwise); the authenticated identity is the ``user_id`` and a
body ``user_id`` that differs is rejected with 403.

Errors
------

When the agent raises, the client gets a generic 500 body
``{"error": "internal_error", "message": ..., "error_id": ...}`` and
the exception is logged on the ``loomflow.serve`` logger under the
same ``error_id`` — exception text routinely carries connection
strings, paths and upstream payloads. ``create_app(..., debug=True)``
puts the exception type and message back in the response for local
development.
"""

from __future__ import annotations

import inspect
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, MutableMapping
from contextlib import suppress
from typing import Any, Protocol, TypeVar, cast

import anyio

from .. import __version__
from ..core.errors import AgentPauseError, IdempotencyKeyMismatch, RunInProgress
from ..core.ids import new_id
from ..core.types import Event, EventKind, RunResult
from ..runtime.journaled import NothingToResumeError
from .auth import AuthHook, Identity, authenticate, resolve_user_id, route_path, warn_if_open

#: ``POST /resume`` had no ``answer`` (JSON ``null`` is an answer).
_NO_ANSWER: Any = object()

__all__ = ["ASGIApp", "MAX_BODY_BYTES", "ServableAgent", "create_app"]

_log = logging.getLogger("loomflow.serve")
_T = TypeVar("_T")

# --- ASGI-3 protocol aliases (h11-level dicts; no framework types) ---
ASGIMessage = MutableMapping[str, Any]
Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[ASGIMessage]]
Send = Callable[[ASGIMessage], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

_Handler = Callable[[Scope, Receive, Send, "Identity | None"], Awaitable[None]]

MAX_BODY_BYTES = 1024 * 1024
"""Request-body cap. Larger bodies get a 413 before any JSON parsing."""


class ServableAgent(Protocol):
    """The structural surface the ASGI app needs from an agent.

    The concrete :class:`loomflow.Agent` satisfies it; any duck-typed
    stand-in with these methods (plus a ``resume`` coroutine method,
    accessed reflectively — see :func:`_call_resume`) also works.
    """

    async def run(
        self,
        prompt: str,
        *,
        user_id: str | None = ...,
        session_id: str | None = ...,
        response_tone: str | None = ...,
    ) -> RunResult: ...

    def stream(
        self,
        prompt: str,
        *,
        user_id: str | None = ...,
        session_id: str | None = ...,
        response_tone: str | None = ...,
    ) -> AsyncIterator[Event]: ...


class _ClientDisconnect(Exception):
    """Raised internally when the client goes away mid-request."""


# ---------------------------------------------------------------------------
# Small protocol helpers
# ---------------------------------------------------------------------------


async def _read_body(receive: Receive) -> bytes | None:
    """Drain the request body. ``None`` means the 1MB cap was exceeded."""
    chunks: list[bytes] = []
    total = 0
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            raise _ClientDisconnect
        body = bytes(message.get("body", b""))
        total += len(body)
        if total > MAX_BODY_BYTES:
            return None
        chunks.append(body)
        if not message.get("more_body", False):
            return b"".join(chunks)


async def _until_disconnect(receive: Receive, run: Callable[[], Awaitable[_T]]) -> _T:
    """``await run()``, cancelled when the client goes away first
    (:class:`_ClientDisconnect` then). The body must have been read."""
    results: list[_T] = []
    error: Exception | None = None
    async with anyio.create_task_group() as tg:

        async def _watch() -> None:
            while (await receive())["type"] != "http.disconnect":
                pass
            tg.cancel_scope.cancel()

        tg.start_soon(_watch)
        try:
            results.append(await run())
        except Exception as exc:  # noqa: BLE001 — re-raised below, outside the group
            error = exc
        tg.cancel_scope.cancel()
    if error is not None:
        raise error
    if not results:
        raise _ClientDisconnect
    return results[0]


async def _send_json(
    send: Send,
    status: int,
    payload: Mapping[str, Any],
    *,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps(dict(payload)).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


async def _send_error(send: Send, status: int, error: str, message: str) -> None:
    await _send_json(send, status, {"error": error, "message": message})


def _opt_str(data: Mapping[str, Any], key: str) -> str | None:
    """Optional string field: non-string / empty values read as absent."""
    value = data.get(key)
    return value if isinstance(value, str) and value else None


_IDEMPOTENCY_HEADER = b"idempotency-key"
_MAX_IDEMPOTENCY_KEY = 255


def _idempotency_key(scope: Scope) -> tuple[bool, str | None]:
    """``(True, key or None)`` from the ``Idempotency-Key`` header, or
    ``(False, None)`` when the header is there but unusable (empty,
    too long, or not printable ASCII)."""
    for name, value in scope.get("headers") or ():
        if bytes(name).lower() != _IDEMPOTENCY_HEADER:
            continue
        raw = bytes(value)
        if not 0 < len(raw) <= _MAX_IDEMPOTENCY_KEY or not all(0x20 <= b < 0x7F for b in raw):
            return False, None
        return True, raw.decode("ascii")
    return True, None


def _result_payload(result: RunResult) -> dict[str, Any]:
    """Wire shape for a :class:`RunResult` (``model_dump``-style)."""
    return {
        "output": result.output,
        "session_id": result.session_id,
        "usage": {
            "input_tokens": result.tokens_in,
            "cached_input_tokens": result.cached_tokens_in,
            "cache_write_tokens": result.cache_write_tokens,
            "output_tokens": result.tokens_out,
            "total_tokens": result.total_tokens,
            "cost_usd": result.cost_usd,
            "turns": result.turns,
        },
        "interrupted": result.interrupted,
        "interruption_reason": result.interruption_reason,
        "replayed": bool(getattr(result, "replayed", False)),
        # Waiting for a person (``pause_for_approval``): answer the
        # requests through ``POST /resume`` with an ``answer``.
        "paused": bool(getattr(result, "paused", False)),
        "requests": [r.model_dump() for r in getattr(result, "requests", [])],
    }


def _error_body(exc: BaseException, *, debug: bool, where: str) -> dict[str, str]:
    """Client-safe description of an agent failure.

    The exception is logged (with traceback) under a fresh
    ``error_id``; the client only gets that id plus a generic message
    unless ``debug`` is on. Exception text is not client-safe: it
    routinely carries DSNs, file paths and upstream response bodies.
    """
    cause = _unwrap_exception(exc)
    error_id = new_id("err")
    _log.error(
        "%s failed [error_id=%s]: %s: %s",
        where,
        error_id,
        type(cause).__name__,
        cause,
        exc_info=(type(cause), cause, cause.__traceback__),
    )
    if debug:
        return {"error": type(cause).__name__, "message": str(cause), "error_id": error_id}
    return {
        "error": "internal_error",
        "message": f"internal error (error_id={error_id}); see the server log",
        "error_id": error_id,
    }


def _unwrap_exception(exc: BaseException) -> BaseException:
    """Peel single-member ExceptionGroups (anyio task-group wrapping)."""
    while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    return exc


async def _parse_json_object(receive: Receive, send: Send) -> dict[str, Any] | None:
    """Read + parse the body as a JSON object, or respond 413/400 and
    return ``None``."""
    raw = await _read_body(receive)
    if raw is None:
        await _send_error(
            send,
            413,
            "payload_too_large",
            f"request body exceeds {MAX_BODY_BYTES} bytes",
        )
        return None
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):  # RecursionError: nested too deep
        await _send_error(send, 400, "bad_request", "request body is not valid JSON")
        return None
    if not isinstance(data, dict):
        await _send_error(send, 400, "bad_request", "request body must be a JSON object")
        return None
    return data


async def _call_resume(
    agent: ServableAgent,
    *,
    session_id: str,
    prompt: str | None,
    user_id: str | None,
    from_checkpoint: str | None,
    answer: Any = _NO_ANSWER,
) -> RunResult:
    """Invoke ``agent.resume`` defensively across both known signatures.

    Feature detection (via ``inspect.signature``) instead of version
    pinning, because ``resume`` is being upgraded in-flight:

    * **thin resume** (current): ``resume(session_id, prompt, *,
      user_id=None, ...)`` — ``prompt`` is required, no
      ``from_checkpoint``.
    * **checkpoint resume** (upgraded): ``resume(prompt=None, *,
      session_id, from_checkpoint="latest", ...)``.

    Both are callable with keyword args ``session_id=`` / ``prompt=``,
    so we always pass keywords and gate the optional kwargs:

    * ``from_checkpoint`` is passed only when the signature declares it
      (or takes ``**kwargs``); silently dropped against the thin resume
      — the thin path has no checkpoints to select from.
    * ``prompt`` is passed when the caller supplied one; when absent
      and the signature *requires* a prompt (thin resume), an empty
      string is substituted so the round-trip still works.
    * ``user_id`` is passed only when supplied AND accepted.
    """
    resume = cast(Any, agent).resume
    params: Mapping[str, inspect.Parameter]
    try:
        params = inspect.signature(resume).parameters
    except (TypeError, ValueError):  # builtins / exotic callables
        params = {}
    accepts_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    def _supports(name: str) -> bool:
        return accepts_var_kw or name in params

    kwargs: dict[str, Any] = {"session_id": session_id}
    if prompt is not None:
        kwargs["prompt"] = prompt
    else:
        prompt_param = params.get("prompt")
        if prompt_param is not None and prompt_param.default is inspect.Parameter.empty:
            kwargs["prompt"] = ""  # thin resume: prompt is required
    if user_id is not None and _supports("user_id"):
        kwargs["user_id"] = user_id
    if from_checkpoint is not None and _supports("from_checkpoint"):
        kwargs["from_checkpoint"] = from_checkpoint
    if answer is not _NO_ANSWER:
        kwargs["answer"] = answer  # a paused run's answer: never dropped
    result = await resume(**kwargs)
    return cast(RunResult, result)


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app(
    agent: ServableAgent,
    *,
    require_user_id: bool = False,
    auth: AuthHook | None = None,
    debug: bool = False,
    scheduler: Any = None,
) -> ASGIApp:
    """Wrap ``agent`` in a framework-free ASGI application.

    ``require_user_id=True`` makes the app reject any ``/run`` /
    ``/stream`` / ``/resume`` request whose body lacks a ``user_id``
    with a 422 — the multi-tenant deployment posture where anonymous
    runs must not share the default partition. (It does not
    authenticate anyone: without ``auth`` the id is self-asserted.)

    ``auth`` authenticates each request — a sync or async callable
    taking an :class:`~loomflow.serve.auth.AuthRequest` and returning
    the caller's identity (see :mod:`loomflow.serve.auth`;
    :func:`~loomflow.serve.auth.bearer_token_auth` is the built-in
    one). Unauthenticated requests get 401; the identity becomes the
    run's ``user_id`` and a different body ``user_id`` is a 403.
    Without it the app is open and ``user_id`` is self-asserted.

    ``debug=True`` returns exception types and messages to the client
    (local development only); by default agent failures answer with a
    generic message and an ``error_id`` that is also in the log.

    ``scheduler`` (a :class:`~loomflow.schedule.Scheduler`) runs from
    the server's startup to its shutdown (ASGI lifespan; uvicorn and
    hypercorn send it). Every worker and server may run one: each due
    job still runs once. On shutdown its runs are handed back, and the
    next server to poll continues them.
    """
    warned_open: list[bool] = []

    async def _user_id_for(
        data: Mapping[str, Any], identity: Identity | None, send: Send
    ) -> tuple[bool, str | None]:
        """``(ok, user_id)``; on ``ok=False`` a response was sent."""
        allowed, user_id = resolve_user_id(identity, _opt_str(data, "user_id"))
        if not allowed:
            await _send_error(
                send,
                403,
                "forbidden",
                "'user_id' does not match the authenticated identity",
            )
            return False, None
        if require_user_id and user_id is None:
            await _send_error(
                send, 422, "missing_user_id", "'user_id' is required by this deployment"
            )
            return False, None
        return True, user_id

    async def _parse_run_request(
        receive: Receive, send: Send, identity: Identity | None
    ) -> tuple[str, str | None, str | None, str | None] | None:
        """Shared /run + /stream body handling.

        Returns ``(prompt, user_id, session_id, tone)`` or ``None``
        when an error response has already been sent.
        """
        data = await _parse_json_object(receive, send)
        if data is None:
            return None
        prompt = data.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            await _send_error(send, 400, "bad_request", "missing or empty 'prompt'")
            return None
        ok, user_id = await _user_id_for(data, identity, send)
        if not ok:
            return None
        return prompt, user_id, _opt_str(data, "session_id"), _opt_str(data, "tone")

    async def _handle_run(
        scope: Scope, receive: Receive, send: Send, identity: Identity | None
    ) -> None:
        ok, key = _idempotency_key(scope)
        if not ok:
            await _send_error(
                send,
                400,
                "bad_request",
                f"Idempotency-Key must be 1 to {_MAX_IDEMPOTENCY_KEY} printable ASCII characters",
            )
            return
        parsed = await _parse_run_request(receive, send, identity)
        if parsed is None:
            return
        prompt, user_id, session_id, tone = parsed
        # Only pass the key when the client sent one, so a duck-typed
        # agent without ``idempotency_key`` keeps working.
        extra: dict[str, Any] = {} if key is None else {"idempotency_key": key}

        async def _run() -> RunResult:
            return await agent.run(
                prompt, user_id=user_id, session_id=session_id, response_tone=tone, **extra
            )

        try:
            result = await (_run() if key is not None else _until_disconnect(receive, _run))
        except _ClientDisconnect:
            raise
        except RunInProgress as exc:
            await _send_json(
                send,
                409,
                {"error": "run_in_progress", "message": str(exc), "session_id": exc.session_id},
            )
            return
        except IdempotencyKeyMismatch as exc:
            await _send_error(send, 422, "idempotency_key_mismatch", str(exc))
            return
        except Exception as exc:  # noqa: BLE001 — wire boundary: no tracebacks
            await _send_json(send, 500, _error_body(exc, debug=debug, where="POST /run"))
            return
        replayed = bool(getattr(result, "replayed", False))
        await _send_json(
            send,
            200,
            _result_payload(result),
            extra_headers=[(b"idempotent-replayed", b"true")] if replayed else None,
        )

    async def _reject_idempotency_key(scope: Scope, send: Send, route: str) -> bool:
        """400 (and True) when ``route`` got an ``Idempotency-Key``: only
        ``POST /run`` honours it, and ignoring it silently would let a
        retried request run twice."""
        ok, key = _idempotency_key(scope)
        if ok and key is None:
            return False
        await _send_error(
            send, 400, "bad_request", f"Idempotency-Key is only supported on POST /run, not {route}"
        )
        return True

    async def _handle_stream(
        scope: Scope, receive: Receive, send: Send, identity: Identity | None
    ) -> None:
        if await _reject_idempotency_key(scope, send, "POST /stream"):
            return
        parsed = await _parse_run_request(receive, send, identity)
        if parsed is None:
            return
        prompt, user_id, session_id, tone = parsed
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"text/event-stream"),
                    (b"cache-control", b"no-cache"),
                    (b"x-accel-buffering", b"no"),
                ],
            }
        )

        final_result: Any = None
        disconnected = False

        async def _frame(name: str, data: str) -> None:
            await send(
                {
                    "type": "http.response.body",
                    "body": f"event: {name}\ndata: {data}\n\n".encode(),
                    "more_body": True,
                }
            )

        try:
            async with anyio.create_task_group() as tg:

                async def _watch_disconnect() -> None:
                    nonlocal disconnected
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            disconnected = True
                            # Cancelling the group aborts the async-for
                            # below; closing the generator cancels the
                            # producer (break-to-cancel contract).
                            tg.cancel_scope.cancel()
                            return

                tg.start_soon(_watch_disconnect)
                events = agent.stream(
                    prompt,
                    user_id=user_id,
                    session_id=session_id,
                    response_tone=tone,
                )
                try:
                    async for event in events:
                        if event.kind is EventKind.COMPLETED:
                            final_result = event.payload.get("result")
                        if event.kind is EventKind.ERROR and not debug:
                            # Same rule as the 500 body: exception
                            # text is not client-safe.
                            event = event.model_copy(
                                update={
                                    "payload": {
                                        "type": "internal_error",
                                        "message": "internal error; see the server log",
                                    }
                                }
                            )
                        await _frame(event.kind.value, event.model_dump_json())
                finally:
                    # Close the generator explicitly (break-to-cancel:
                    # this cancels the producing run), shielded so a
                    # disconnect-triggered cancellation can't skip it.
                    aclose = getattr(events, "aclose", None)
                    if aclose is not None:
                        with anyio.CancelScope(shield=True):
                            await aclose()
                    tg.cancel_scope.cancel()  # release the watcher
        except Exception as exc:  # noqa: BLE001 — headers sent; emit an error frame
            body = _error_body(exc, debug=debug, where="POST /stream")
            with suppress(Exception):
                await _frame("stream_error", json.dumps(body))
        if disconnected:
            return  # nobody is listening; the run was cancelled above
        with suppress(Exception):
            await _frame("done", json.dumps(final_result) if final_result is not None else "{}")
            await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def _handle_resume(
        scope: Scope, receive: Receive, send: Send, identity: Identity | None
    ) -> None:
        if await _reject_idempotency_key(scope, send, "POST /resume"):
            return
        data = await _parse_json_object(receive, send)
        if data is None:
            return
        session_id = data.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            await _send_error(send, 400, "bad_request", "missing or empty 'session_id'")
            return
        ok, user_id = await _user_id_for(data, identity, send)
        if not ok:
            return
        try:
            result = await _call_resume(
                agent,
                session_id=session_id,
                prompt=_opt_str(data, "prompt"),
                user_id=user_id,
                from_checkpoint=_opt_str(data, "from_checkpoint"),
                answer=data["answer"] if "answer" in data else _NO_ANSWER,
            )
        except NothingToResumeError as exc:
            await _send_json(send, 404, {"error": "nothing_to_resume", "message": str(exc)})
            return
        except AgentPauseError as exc:
            # Nothing waiting for an answer, or an answer that doesn't
            # say which request it is for: the message is ours to show.
            await _send_json(send, 409, {"error": "not_paused", "message": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001 — wire boundary: no tracebacks
            await _send_json(send, 500, _error_body(exc, debug=debug, where="POST /resume"))
            return
        await _send_json(send, 200, _result_payload(result))

    async def _handle_health(
        scope: Scope, receive: Receive, send: Send, identity: Identity | None
    ) -> None:
        await _send_json(send, 200, {"status": "ok", "version": __version__})

    routes: dict[str, dict[str, _Handler]] = {
        "/run": {"POST": _handle_run},
        "/stream": {"POST": _handle_stream},
        "/resume": {"POST": _handle_resume},
        "/health": {"GET": _handle_health},
    }

    async def _handle_lifespan(receive: Receive, send: Send) -> None:
        if scheduler is None:
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        # The scheduler runs alongside the server, from startup until
        # shutdown, in this (long-lived) lifespan call.
        async with anyio.create_task_group() as tg:
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    tg.start_soon(scheduler.run)
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    tg.cancel_scope.cancel()
                    break
        await send({"type": "lifespan.shutdown.complete"})

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await _handle_lifespan(receive, send)
            return
        if scope["type"] != "http":
            return  # websockets etc. are out of scope for v1
        path = route_path(scope)  # below the mount point, if mounted
        method = str(scope.get("method", "GET")).upper()
        by_method = routes.get(path)
        if by_method is None:
            await _send_error(send, 404, "not_found", f"no route for {path}")
            return
        handler = by_method.get(method)
        if handler is None:
            allow = ", ".join(sorted(by_method))
            await _send_json(
                send,
                405,
                {
                    "error": "method_not_allowed",
                    "message": f"{method} not allowed for {path}",
                },
                extra_headers=[(b"allow", allow.encode("ascii"))],
            )
            return
        identity: Identity | None = None
        if auth is None:
            warn_if_open(scope, warned_open)
        elif path != "/health":
            # Authenticate BEFORE reading the body: unauthenticated
            # callers get no parsing, no validation detail, no run.
            identity = await authenticate(auth, scope)
            if identity is None:
                await _send_json(
                    send,
                    401,
                    {"error": "unauthorized", "message": "authentication required"},
                    extra_headers=[(b"www-authenticate", b"Bearer")],
                )
                return
        try:
            await handler(scope, receive, send, identity)
        except _ClientDisconnect:
            return  # client went away before we could respond

    return app
