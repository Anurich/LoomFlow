"""``Agent.run(idempotency_key=...)``: one run per key.

The first call with a key runs. Later calls with the same key get that
run's saved result back (``RunResult.replayed`` is True) instead of
running again. While the run is going, its process holds the key with
a lease it renews every third of ``Tuning.idempotency_lease_s``; a call
that arrives meanwhile raises :class:`~loomflow.RunInProgress`.

If the run fails, or its process dies and the lease runs out, the next
call with the key continues the same session. On a durable runtime
(``SqliteRuntime`` / ``PostgresRuntime``) the steps that finished
replay from the journal instead of running again; on the default
``InProcRuntime`` the run starts over (and the keys live only in that
process's memory).

The key is scoped to the run's ``user_id``. The same key with a
different prompt or ``session_id`` raises
:class:`~loomflow.IdempotencyKeyMismatch`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

import anyio
from pydantic import TypeAdapter

from ..core.errors import ConfigError, IdempotencyKeyMismatch, RunInProgress
from ..core.ids import new_id
from ..core.types import RunResult
from ..runtime.journal import IdempotencyStore, journal_scope

_log = logging.getLogger("loomflow.agent")

MAX_KEY_LENGTH = 255
"""Longest accepted ``idempotency_key``, in characters."""


def check_key(key: object) -> str:
    """``key`` if it is a usable idempotency key, else raise."""
    if not isinstance(key, str):
        raise TypeError(f"idempotency_key must be a string, not {type(key).__name__}")
    if not key or len(key) > MAX_KEY_LENGTH:
        raise ValueError(
            f"idempotency_key must be 1 to {MAX_KEY_LENGTH} characters, got {len(key)}"
        )
    return key


def _fingerprint(prompt: str, session_id: str | None) -> str:
    """What a key's request is: two calls with one key must match."""
    payload = json.dumps({"prompt": prompt, "session_id": session_id}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8", "surrogatepass")).hexdigest()


def _dump(result: RunResult) -> str:
    try:
        return result.model_dump_json()
    except Exception:  # noqa: BLE001 — ``parsed`` held something JSON can't carry
        return result.model_dump_json(exclude={"parsed"})


def _load(blob: str, output_schema: Any) -> RunResult:
    """A saved result, marked ``replayed``. ``parsed`` comes back as
    plain JSON; with an ``output_schema`` it is validated into that
    type again, as the original run returned it."""
    result = RunResult.model_validate_json(blob)
    update: dict[str, Any] = {"replayed": True}
    if output_schema is not None and result.parsed is not None:
        try:
            update["parsed"] = TypeAdapter(output_schema).validate_python(result.parsed)
        except Exception:  # noqa: BLE001 — the schema changed since; keep the JSON
            _log.warning(
                "replayed result no longer matches output_schema; parsed is left as JSON"
            )
    return result.model_copy(update=update)


async def run_once(
    *,
    runtime: Any,
    key: str,
    prompt: str,
    user_id: str | None,
    session_id: str | None,
    output_schema: Any,
    lease_s: float,
    run: Callable[[str], Awaitable[RunResult]],
) -> RunResult:
    """Run ``run(session_id)`` at most once per ``(user_id, key)``.

    See the module docstring for the rules.
    """
    store = getattr(runtime, "idempotency_store", None)
    if not isinstance(store, IdempotencyStore):
        raise ConfigError(
            f"idempotency_key needs a runtime that keeps run keys, and "
            f"{type(runtime).__name__} doesn't. InProcRuntime (the default), "
            "SqliteRuntime and PostgresRuntime all do."
        )

    scoped = journal_scope(key, user_id)
    owner = new_id("lease")
    claimed_at = time.time()
    claim = await store.claim_run(
        scoped,
        fingerprint=_fingerprint(prompt, session_id),
        session_id=session_id or new_id("sess"),
        owner=owner,
        lease_s=lease_s,
        now=claimed_at,
    )
    if claim.outcome == "finished":
        if claim.result is None:  # pragma: no cover — stores always return it
            raise RuntimeError("finished run key without a result")
        return _load(claim.result, output_schema)
    if claim.outcome == "in_progress":
        raise RunInProgress(key, session_id=claim.session_id)
    if claim.outcome == "mismatch":
        raise IdempotencyKeyMismatch(key)

    # "started" or "resumed": the key is ours until the lease runs out.
    run_scope = anyio.CancelScope()
    lost = False

    async def keep_lease() -> None:
        nonlocal lost
        held_until = claimed_at + lease_s
        while True:
            await anyio.sleep(lease_s / 3)
            try:
                renewed = await store.renew_run(
                    scoped, owner=owner, lease_s=lease_s, now=time.time()
                )
            except Exception:  # noqa: BLE001 — a store hiccup; try again until the lease ends
                _log.warning("could not renew the lease on idempotency key %r", key, exc_info=True)
                if time.time() < held_until:
                    continue
                renewed = False
            if not renewed:
                # Another process may run this key now: stop, so the
                # two don't run side by side.
                lost = True
                run_scope.cancel()
                return
            held_until = time.time() + lease_s

    result: RunResult | None = None
    error: BaseException | None = None
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(keep_lease)
            try:
                with run_scope:
                    result = await run(claim.session_id)
            except BaseException as exc:  # noqa: BLE001 — re-raised below, unwrapped
                # Raised outside the task group so callers see the run's
                # own exception, not an ExceptionGroup around it.
                error = exc
            tg.cancel_scope.cancel()
    except BaseException as exc:  # noqa: BLE001 — e.g. cancelled while the group exits
        if error is None:
            error = exc

    if error is not None or result is None:
        if not lost:
            # Free the key so the next call resumes the run right away.
            with anyio.CancelScope(shield=True):
                try:
                    await store.release_run(scoped, owner=owner, now=time.time())
                except Exception:  # noqa: BLE001 — the lease still runs out on its own
                    _log.warning(
                        "could not release idempotency key %r", key, exc_info=True
                    )
        if error is not None:
            raise error
        raise RunInProgress(key, session_id=claim.session_id, taken_over=True)

    with anyio.CancelScope(shield=True):
        try:
            saved = await store.finish_run(
                scoped, owner=owner, result=_dump(result), now=time.time()
            )
        except Exception:  # noqa: BLE001 — the caller still gets the result
            _log.error(
                "run with idempotency key %r finished but its result could not be "
                "saved; a later call with the key will run it again",
                key,
                exc_info=True,
            )
        else:
            if not saved:
                _log.warning(
                    "run with idempotency key %r finished after another process took "
                    "the key over; its result was not saved",
                    key,
                )
    return result
