"""``Agent.run(idempotency_key=...)`` and ``POST /run`` ``Idempotency-Key``.

One run per key: a repeat returns the saved result, a repeat while the
run goes raises ``RunInProgress``, a different request with the key
raises ``IdempotencyKeyMismatch``, and a failed or abandoned run is
continued under the same session (on a durable runtime its finished
steps replay instead of running again).
"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import anyio
import pytest
from pydantic import BaseModel

from loomflow import (
    Agent,
    IdempotencyKeyMismatch,
    RunInProgress,
    RunResult,
    RunTimeout,
    ScriptedModel,
    ScriptedTurn,
    Tuning,
    tool,
)
from loomflow.agent._idempotency import _fingerprint
from loomflow.core.types import ToolCall
from loomflow.model.scripted import ScriptExhaustedError
from loomflow.runtime import (
    IdempotencyStore,
    InMemoryJournalStore,
    InProcRuntime,
    PostgresJournalStore,
    SqliteJournalStore,
    SqliteRuntime,
    journal_scope,
)
from loomflow.serve import create_app
from loomflow.serve.app import ASGIApp

pytestmark = pytest.mark.anyio


def _text(text: str) -> ScriptedTurn:
    return ScriptedTurn(text=text)


def _call(name: str, args: dict[str, Any], call_id: str = "c1") -> ScriptedTurn:
    return ScriptedTurn(tool_calls=[ToolCall(id=call_id, tool=name, args=args)])


# ---------------------------------------------------------------------------
# Agent.run
# ---------------------------------------------------------------------------


async def test_same_key_runs_once_and_replays_the_result() -> None:
    model = ScriptedModel([_text("reminders sent")])
    agent = Agent("x", model=model)

    first = await agent.run("send reminders", idempotency_key="reminders-2026-12-03")
    second = await agent.run("send reminders", idempotency_key="reminders-2026-12-03")

    assert first.output == "reminders sent" and not first.replayed
    assert second.replayed
    assert second.output == first.output
    assert second.session_id == first.session_id
    assert second.run_id == first.run_id
    assert len(model.calls) == 1  # the model was not asked again


async def test_keys_are_scoped_per_user() -> None:
    model = ScriptedModel([_text("for alice"), _text("for bob")])
    agent = Agent("x", model=model)

    a = await agent.run("go", idempotency_key="k", user_id="alice")
    b = await agent.run("go", idempotency_key="k", user_id="bob")

    assert (a.output, b.output) == ("for alice", "for bob")
    assert not b.replayed
    assert (await agent.run("go", idempotency_key="k", user_id="alice")).replayed


async def test_key_reused_for_another_request_raises() -> None:
    agent = Agent("x", model=ScriptedModel([_text("ok")]))
    await agent.run("send reminders", idempotency_key="k")

    with pytest.raises(IdempotencyKeyMismatch):
        await agent.run("send invoices", idempotency_key="k")
    with pytest.raises(IdempotencyKeyMismatch):
        await agent.run("send reminders", idempotency_key="k", session_id="other")


async def test_repeat_while_running_raises_run_in_progress() -> None:
    started = anyio.Event()
    release = anyio.Event()

    @tool
    async def send_emails() -> str:
        """Send the emails."""
        started.set()
        await release.wait()
        return "sent"

    model = ScriptedModel([_call("send_emails", {}), _text("done")])
    agent = Agent("x", model=model, tools=[send_emails])
    results: list[RunResult] = []

    async def first() -> None:
        results.append(await agent.run("go", idempotency_key="nightly"))

    async with anyio.create_task_group() as tg:
        tg.start_soon(first)
        with anyio.fail_after(5):
            await started.wait()
        with pytest.raises(RunInProgress) as info:
            await agent.run("go", idempotency_key="nightly")
        assert not info.value.taken_over
        release.set()

    assert info.value.session_id == results[0].session_id
    assert (await agent.run("go", idempotency_key="nightly")).replayed


async def test_failed_run_is_continued_under_the_same_session() -> None:
    runtime = InProcRuntime()
    failing = Agent("x", model=ScriptedModel([]), runtime=runtime)
    with pytest.raises(ScriptExhaustedError):
        await failing.run("go", idempotency_key="k")
    row = runtime.idempotency_store._run_keys[journal_scope("k", None)]

    working = Agent("x", model=ScriptedModel([_text("second try")]), runtime=runtime)
    result = await working.run("go", idempotency_key="k")

    assert result.output == "second try" and not result.replayed
    assert result.session_id == row.session_id


async def test_after_a_crash_finished_steps_are_not_repeated(tmp_path: Path) -> None:
    """The invoice story: the run dies after sending the emails; the
    retry (another process, same journal) doesn't send them again."""
    sent: list[str] = []

    @tool
    async def send_email(to: str) -> str:
        """Send one email."""
        sent.append(to)
        return f"sent to {to}"

    db = tmp_path / "journal.db"
    first = Agent(
        "x",
        model=ScriptedModel([_call("send_email", {"to": "a@example.com"})]),
        tools=[send_email],
        runtime=SqliteRuntime(db),
    )
    with pytest.raises(ScriptExhaustedError):  # dies after the tool ran
        await first.run("remind", idempotency_key="reminders")
    assert sent == ["a@example.com"]

    retry_model = ScriptedModel([_text("all reminded")])
    retry = Agent("x", model=retry_model, tools=[send_email], runtime=SqliteRuntime(db))
    result = await retry.run("remind", idempotency_key="reminders")

    assert result.output == "all reminded"
    assert sent == ["a@example.com"]  # not sent twice
    assert len(retry_model.calls) == 1  # the first model turn replayed


async def test_abandoned_key_is_taken_over_once_its_lease_runs_out() -> None:
    runtime = InProcRuntime()
    store = runtime.idempotency_store
    key = journal_scope("k", None)
    # A process that claimed the key and then died: nobody renews it.
    await store.claim_run(
        key,
        fingerprint=_fingerprint("go", None),
        session_id="sess-dead",
        owner="dead",
        lease_s=0.2,
        now=time.time(),
    )
    agent = Agent("x", model=ScriptedModel([_text("took over")]), runtime=runtime)

    with pytest.raises(RunInProgress):
        await agent.run("go", idempotency_key="k")
    await anyio.sleep(0.3)
    result = await agent.run("go", idempotency_key="k")

    assert result.output == "took over"
    assert result.session_id == "sess-dead"


async def test_run_that_loses_its_key_is_stopped() -> None:
    started = anyio.Event()

    @tool
    async def slow() -> str:
        """Takes a while."""
        started.set()
        await anyio.sleep(30)
        return "done"

    runtime = InProcRuntime()
    agent = Agent(
        "x",
        model=ScriptedModel([_call("slow", {}), _text("finished")]),
        tools=[slow],
        runtime=runtime,
        tuning=Tuning(idempotency_lease_s=0.3, tool_timeout=None),
    )

    async def steal() -> None:
        await started.wait()
        runtime.idempotency_store._run_keys[journal_scope("k", None)].owner = "thief"

    began = time.monotonic()
    caught: list[RunInProgress] = []
    async with anyio.create_task_group() as tg:
        tg.start_soon(steal)
        try:
            await agent.run("go", idempotency_key="k")
        except RunInProgress as exc:
            caught.append(exc)
    assert caught and caught[0].taken_over
    assert time.monotonic() - began < 5


async def test_timeout_raises_run_timeout_and_frees_the_key() -> None:
    @tool
    async def slow() -> str:
        """Takes a while."""
        await anyio.sleep(30)
        return "done"

    runtime = InProcRuntime()
    slow_agent = Agent(
        "x",
        model=ScriptedModel([_call("slow", {})]),
        tools=[slow],
        runtime=runtime,
        timeout=0.2,
    )
    with pytest.raises(RunTimeout):  # the run's own exception, not a group
        await slow_agent.run("go", idempotency_key="k")

    retry = Agent("x", model=ScriptedModel([_text("ok")]), runtime=runtime)
    assert (await retry.run("go", idempotency_key="k")).output == "ok"


class Reminder(BaseModel):
    count: int


async def test_replay_returns_parsed_output_as_the_schema_type() -> None:
    agent = Agent("x", model=ScriptedModel([_text('{"count": 3}')]))

    first = await agent.run("go", idempotency_key="k", output_schema=Reminder)
    again = await agent.run("go", idempotency_key="k", output_schema=Reminder)

    assert first.parsed == Reminder(count=3)
    assert again.replayed and isinstance(again.parsed, Reminder)
    assert again.parsed == Reminder(count=3)


async def test_run_sync_takes_the_key() -> None:
    model = ScriptedModel([_text("once")])
    agent = Agent("x", model=model)

    def both() -> tuple[RunResult, RunResult]:
        return (
            agent.run_sync("go", idempotency_key="k"),
            agent.run_sync("go", idempotency_key="k"),
        )

    first, second = await anyio.to_thread.run_sync(both)
    assert not first.replayed and second.replayed
    assert len(model.calls) == 1


@pytest.mark.parametrize(
    ("key", "error"),
    [("", ValueError), ("x" * 256, ValueError), (123, TypeError)],
)
async def test_bad_keys_are_rejected(key: Any, error: type[Exception]) -> None:
    agent = Agent("x", model=ScriptedModel([_text("unused")]))
    with pytest.raises(error):
        await agent.run("go", idempotency_key=key)


async def test_lease_must_be_positive() -> None:
    with pytest.raises(ValueError, match="idempotency_lease_s"):
        Agent("x", model="echo", tuning=Tuning(idempotency_lease_s=0))


async def test_runtime_without_run_keys_raises_config_error() -> None:
    from loomflow import ConfigError

    class NoKeys(InProcRuntime):
        idempotency_store = None  # type: ignore[assignment]

    agent = Agent("x", model=ScriptedModel([_text("unused")]), runtime=NoKeys())
    with pytest.raises(ConfigError, match="idempotency_key"):
        await agent.run("go", idempotency_key="k")


async def test_runs_without_a_key_are_unchanged() -> None:
    model = ScriptedModel([_text("one"), _text("two")])
    agent = Agent("x", model=model)
    assert (await agent.run("go")).output == "one"
    assert (await agent.run("go")).output == "two"


# ---------------------------------------------------------------------------
# Stores
# ---------------------------------------------------------------------------


@pytest.fixture(params=["memory", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> IdempotencyStore:
    if request.param == "memory":
        return InMemoryJournalStore()
    return SqliteJournalStore(tmp_path / "j.db")


async def test_store_claim_rules(store: IdempotencyStore) -> None:
    now = 1_000.0
    claim = await store.claim_run(
        "k", fingerprint="f", session_id="s1", owner="a", lease_s=10, now=now
    )
    assert (claim.outcome, claim.session_id) == ("started", "s1")

    busy = await store.claim_run(
        "k", fingerprint="f", session_id="s2", owner="b", lease_s=10, now=now + 1
    )
    assert (busy.outcome, busy.session_id) == ("in_progress", "s1")
    other = await store.claim_run(
        "k", fingerprint="g", session_id="s2", owner="b", lease_s=10, now=now + 1
    )
    assert other.outcome == "mismatch"

    assert await store.renew_run("k", owner="a", lease_s=10, now=now + 5)
    assert not await store.renew_run("k", owner="b", lease_s=10, now=now + 5)
    # Renewed at +5 for 10s: still held at +12.
    held = await store.claim_run(
        "k", fingerprint="f", session_id="s2", owner="b", lease_s=10, now=now + 12
    )
    assert held.outcome == "in_progress"

    # Lease ran out: b takes over and continues a's session.
    taken = await store.claim_run(
        "k", fingerprint="f", session_id="s2", owner="b", lease_s=10, now=now + 16
    )
    assert (taken.outcome, taken.session_id) == ("resumed", "s1")
    assert not await store.finish_run("k", owner="a", result="late", now=now + 17)
    assert await store.finish_run("k", owner="b", result='{"r": 1}', now=now + 17)

    done = await store.claim_run(
        "k", fingerprint="f", session_id="s3", owner="c", lease_s=10, now=now + 18
    )
    assert (done.outcome, done.session_id, done.result) == ("finished", "s1", '{"r": 1}')
    assert not await store.renew_run("k", owner="b", lease_s=10, now=now + 18)


async def test_store_release_frees_the_key_at_once(store: IdempotencyStore) -> None:
    await store.claim_run("k", fingerprint="f", session_id="s", owner="a", lease_s=60, now=0)
    await store.release_run("k", owner="b", now=1)  # not the holder: no effect
    still = await store.claim_run(
        "k", fingerprint="f", session_id="x", owner="b", lease_s=60, now=2
    )
    assert still.outcome == "in_progress"

    await store.release_run("k", owner="a", now=3)
    again = await store.claim_run(
        "k", fingerprint="f", session_id="x", owner="b", lease_s=60, now=4
    )
    assert (again.outcome, again.session_id) == ("resumed", "s")


async def test_store_prune_by_age_removes_run_keys(store: IdempotencyStore) -> None:
    old = datetime(2026, 1, 1, tzinfo=UTC)
    await store.claim_run(
        "old", fingerprint="f", session_id="s", owner="a", lease_s=1, now=old.timestamp()
    )
    await store.claim_run(
        "new", fingerprint="f", session_id="s", owner="a", lease_s=1, now=time.time()
    )
    assert isinstance(store, InMemoryJournalStore | SqliteJournalStore)

    await store.prune(session_id="s")  # a session filter leaves run keys alone
    await store.prune(before=old + timedelta(days=1))

    gone = await store.claim_run(
        "old", fingerprint="f", session_id="s2", owner="b", lease_s=1, now=time.time()
    )
    kept = await store.claim_run(
        "new", fingerprint="f", session_id="s2", owner="b", lease_s=60, now=time.time()
    )
    assert gone.outcome == "started"
    assert kept.session_id == "s"


async def test_sqlite_two_processes_claiming_one_key_start_it_once(tmp_path: Path) -> None:
    """Two connections to one file stand in for two processes."""
    db = tmp_path / "shared.db"
    stores = [SqliteJournalStore(db), SqliteJournalStore(db)]
    outcomes: list[str] = []

    async def claim(i: int) -> None:
        c = await stores[i % 2].claim_run(
            "nightly", fingerprint="f", session_id=f"s{i}", owner=f"o{i}", lease_s=60,
            now=time.time(),
        )
        outcomes.append(c.outcome)

    async with anyio.create_task_group() as tg:
        for i in range(20):
            tg.start_soon(claim, i)

    assert outcomes.count("started") == 1
    assert outcomes.count("in_progress") == 19


async def test_postgres_schema_includes_run_keys() -> None:
    assert any("CREATE TABLE IF NOT EXISTS run_keys" in s for s in PostgresJournalStore.schema_sql())


@pytest.mark.skipif(not os.environ.get("JEEVES_TEST_PG_DSN"), reason="JEEVES_TEST_PG_DSN not set")
async def test_postgres_claim_rules_live() -> None:
    store = await PostgresJournalStore.connect(os.environ["JEEVES_TEST_PG_DSN"])
    try:
        await store.init_schema()
        key = f"k-{uuid.uuid4()}"
        now = time.time()
        first = await store.claim_run(
            key, fingerprint="f", session_id="s1", owner="a", lease_s=10, now=now
        )
        assert first.outcome == "started"
        assert (await store.claim_run(
            key, fingerprint="f", session_id="s2", owner="b", lease_s=10, now=now + 1
        )).outcome == "in_progress"
        assert (await store.claim_run(
            key, fingerprint="g", session_id="s2", owner="b", lease_s=10, now=now + 1
        )).outcome == "mismatch"
        assert await store.renew_run(key, owner="a", lease_s=10, now=now + 5)
        assert not await store.renew_run(key, owner="b", lease_s=10, now=now + 5)
        taken = await store.claim_run(
            key, fingerprint="f", session_id="s2", owner="b", lease_s=10, now=now + 16
        )
        assert (taken.outcome, taken.session_id) == ("resumed", "s1")
        assert not await store.finish_run(key, owner="a", result="late", now=now + 17)
        assert await store.finish_run(key, owner="b", result='{"r": 1}', now=now + 17)
        done = await store.claim_run(
            key, fingerprint="f", session_id="s3", owner="c", lease_s=10, now=now + 18
        )
        assert (done.outcome, done.result) == ("finished", '{"r": 1}')

        # Many concurrent claims on a new key: exactly one starts.
        race = f"race-{uuid.uuid4()}"
        outcomes: list[str] = []

        async def claim(i: int) -> None:
            c = await store.claim_run(
                race, fingerprint="f", session_id=f"s{i}", owner=f"o{i}", lease_s=60,
                now=time.time(),
            )
            outcomes.append(c.outcome)

        async with anyio.create_task_group() as tg:
            for i in range(20):
                tg.start_soon(claim, i)
        assert outcomes.count("started") == 1
        assert outcomes.count("in_progress") == 19

        await store.prune(before=datetime.now(UTC) + timedelta(seconds=1))
        fresh = await store.claim_run(
            key, fingerprint="f", session_id="s9", owner="z", lease_s=1, now=time.time()
        )
        assert fresh.outcome == "started"  # pruned
    finally:
        await store.aclose()


@pytest.mark.skipif(not os.environ.get("JEEVES_TEST_PG_DSN"), reason="JEEVES_TEST_PG_DSN not set")
async def test_postgres_crash_retry_on_another_host_live() -> None:
    """Two runtimes with their own pools stand in for two machines."""
    from loomflow.runtime import PostgresRuntime

    dsn = os.environ["JEEVES_TEST_PG_DSN"]
    sent: list[str] = []

    @tool
    async def send_email(to: str) -> str:
        """Send one email."""
        sent.append(to)
        return "sent"

    host_a = await PostgresRuntime.connect(dsn)
    host_b = await PostgresRuntime.connect(dsn)
    key = f"reminders-{uuid.uuid4()}"
    try:
        await host_a.init_schema()
        first = Agent(
            "x",
            model=ScriptedModel([_call("send_email", {"to": "a@example.com"})]),
            tools=[send_email],
            runtime=host_a,
        )
        with pytest.raises(ScriptExhaustedError):
            await first.run("remind", idempotency_key=key)

        retry_model = ScriptedModel([_text("done")])
        retry = Agent("x", model=retry_model, tools=[send_email], runtime=host_b)
        result = await retry.run("remind", idempotency_key=key)
        again = await Agent("x", model=ScriptedModel([]), runtime=host_a).run(
            "remind", idempotency_key=key
        )

        assert result.output == "done" and sent == ["a@example.com"]
        assert again.replayed and again.output == "done"
    finally:
        await host_a.aclose()
        await host_b.aclose()


# ---------------------------------------------------------------------------
# POST /run Idempotency-Key
# ---------------------------------------------------------------------------


class _Response:
    def __init__(self) -> None:
        self.status: int | None = None
        self.headers: dict[bytes, bytes] = {}
        self.body = b""

    def json(self) -> Any:
        return json.loads(self.body)


async def _request(
    app: ASGIApp,
    path: str,
    json_body: Any,
    headers: list[tuple[bytes, bytes]] | None = None,
) -> _Response:
    scope: dict[str, Any] = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": headers or [],
        "scheme": "http",
        "client": ("127.0.0.1", 1234),
    }
    incoming = [{"type": "http.request", "body": json.dumps(json_body).encode(), "more_body": False}]
    never = anyio.Event()
    response = _Response()

    async def receive() -> dict[str, Any]:
        if incoming:
            return incoming.pop(0)
        await never.wait()
        return {"type": "http.disconnect"}  # pragma: no cover

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.start":
            response.status = int(message["status"])
            response.headers = {bytes(k).lower(): bytes(v) for k, v in message.get("headers", [])}
        elif message["type"] == "http.response.body":
            response.body += bytes(message.get("body", b""))

    with anyio.fail_after(10):
        await app(scope, receive, send)
    return response


def _key(value: bytes) -> list[tuple[bytes, bytes]]:
    return [(b"Idempotency-Key", value)]


async def test_http_repeat_gets_the_saved_result() -> None:
    model = ScriptedModel([_text("sent")])
    app = create_app(Agent("x", model=model))

    first = await _request(app, "/run", {"prompt": "remind"}, _key(b"reminders-1"))
    second = await _request(app, "/run", {"prompt": "remind"}, _key(b"reminders-1"))

    assert first.status == second.status == 200
    assert b"idempotent-replayed" not in first.headers
    assert second.headers[b"idempotent-replayed"] == b"true"
    assert second.json()["replayed"] is True and first.json()["replayed"] is False
    assert second.json()["session_id"] == first.json()["session_id"]
    assert len(model.calls) == 1


async def test_http_maps_in_progress_and_mismatch() -> None:
    class Stub:
        def __init__(self, exc: Exception) -> None:
            self.exc = exc

        async def run(self, prompt: str, **kwargs: Any) -> RunResult:
            raise self.exc

        def stream(self, prompt: str, **kwargs: Any) -> Any:  # pragma: no cover
            raise NotImplementedError

    busy = await _request(
        create_app(Stub(RunInProgress("k", session_id="sess-1"))),
        "/run",
        {"prompt": "go"},
        _key(b"k"),
    )
    assert busy.status == 409
    assert busy.json()["error"] == "run_in_progress"
    assert busy.json()["session_id"] == "sess-1"

    clash = await _request(
        create_app(Stub(IdempotencyKeyMismatch("k"))), "/run", {"prompt": "go"}, _key(b"k")
    )
    assert clash.status == 422
    assert clash.json()["error"] == "idempotency_key_mismatch"


@pytest.mark.parametrize("value", [b"", b"x" * 256, "été".encode()])
async def test_http_rejects_bad_keys(value: bytes) -> None:
    app = create_app(Agent("x", model=ScriptedModel([_text("unused")])))
    resp = await _request(app, "/run", {"prompt": "go"}, _key(value))
    assert resp.status == 400


@pytest.mark.parametrize("path", ["/stream", "/resume"])
async def test_http_other_routes_refuse_the_header(path: str) -> None:
    app = create_app(Agent("x", model=ScriptedModel([_text("unused")])))
    resp = await _request(app, path, {"prompt": "go", "session_id": "s"}, _key(b"k"))
    assert resp.status == 400
    assert "only supported on POST /run" in resp.json()["message"]


async def test_http_without_header_does_not_pass_a_key() -> None:
    seen: dict[str, Any] = {}

    class Plain:
        async def run(
            self,
            prompt: str,
            *,
            user_id: str | None = None,
            session_id: str | None = None,
            response_tone: str | None = None,
        ) -> RunResult:
            seen["called"] = True
            now = datetime.now(UTC)
            return RunResult(
                session_id="s", output="ok", turns=1, started_at=now, finished_at=now
            )

        def stream(self, prompt: str, **kwargs: Any) -> Any:  # pragma: no cover
            raise NotImplementedError

    resp = await _request(create_app(Plain()), "/run", {"prompt": "go"})
    assert resp.status == 200 and seen["called"]
