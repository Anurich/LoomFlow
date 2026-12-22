"""Journal-based durable runtime.

Wraps a :class:`JournalStore` with the :class:`Runtime` protocol. The
contract: every ``step()`` and ``stream_step()`` call inside an open
``session(session_id)`` context records its result under a journal key
built from the step *name* plus a **fingerprint of the step's inputs**
(``"<name>@<sha256[:16]>"``). On a subsequent call with the same
session, name AND inputs, the cached result is returned without
re-executing the underlying function. If the inputs differ — e.g.
``run()`` is invoked again against an old ``session_id`` with a new
prompt — the fingerprint differs, so the step executes fresh: input
changed → cache invalidated. (The stale entry stays in the store until
:meth:`JournalStore.prune`.)

Fingerprints are computed by stable serialization of the positional and
keyword arguments: Pydantic values via ``model_dump_json``, containers
recursively (mappings key-sorted), scalars via ``repr``, and a
``repr``-with-memory-addresses-stripped fallback for everything else.

When :meth:`step` is passed an ``idempotency_key`` it takes over as
the whole journal key, namespaced under ``idem:``. The ReAct loop
passes the call's position and content (``tool_call_<turn>_<slot>``
plus a hash of the tool name and args), so on resume the same call
replays — even when its ``call_id`` differs because the model was
asked again — while a retry in a later turn, or an intentional second
identical call, runs.

Runs and epochs:
    A run's steps replay only into that same run resumed. An
    ``Agent.run`` keys its steps under a namespace of its own and
    records it under its *request* (the prompt, and the idempotency key
    when it has one; see :func:`agent_session`). A later run of the same
    request on the session continues that namespace only when the
    earlier run did not finish and is no longer going: a crash, an
    error, a cancellation or a pause, with no other run finished on the
    session since (an idempotency key lifts that last condition). A different
    prompt never sees it, and neither does the same prompt after a
    clean finish. A run still going in another process is left alone
    too. On the same machine its process id tells; on another one its
    heartbeat does: a run writes one every few seconds, and a retry
    continues the run only once that has stopped for
    ``_HEARTBEAT_DEAD_S``. So a retry on another machine right after a
    crash can wait that long before it starts. A run that ended with an
    error or a pause says so, and is continued at once.
    ``Agent.resume`` (:func:`resuming_last_run`) continues the session's
    most recent run.
    Code that opens a ``session`` itself, without a request, gets the
    session's *epoch* as its namespace: it advances when the outermost
    ``session`` context exits without an exception. Steps an
    ``Agent.run`` of loomflow 0.27.0 or earlier wrote under an epoch
    don't say which prompt they were for, so agent runs ignore them
    (only a run paused for approval, which saved its prompt, still
    continues from them).
    A run opened inside another run — a sub-agent, a debater, an
    Agent node of a Workflow (see :func:`journal_container`) — keys its
    steps under the enclosing run (and how
    many times that run has opened the sub-session), so resuming the
    outer run replays the sub-runs' work as well, and two calls to one
    persistent worker in a run stay distinct.
    Each ``(session, user)`` runs one outermost run at a time in this
    process: a second concurrent run waits for the first to end.

Delivery semantics — **at-least-once**, not exactly-once:
    A step's side effect completes *before* its journal entry is
    written. A crash in the window between side-effect completion and
    the journal write re-executes the step on resume. Steps with
    non-idempotent side effects must tolerate duplication (or be given
    an ``idempotency_key`` honoured by the downstream system).

Streaming granularity:
    ``stream_step()`` buffers chunks and journals them only after the
    underlying stream is fully drained. Resume therefore works
    *between* steps, not mid-stream: a run that dies mid-stream replays
    that stream from the start. If the consumer abandons the stream
    before draining it (or the producer raises), nothing is journaled —
    partial streams are never recorded as complete.

Session tracking uses :class:`contextvars.ContextVar`. anyio's
structured concurrency propagates contextvars to spawned tasks, so
parallel tool dispatches under ``_dispatch_tools`` still see the right
session id without explicit threading.

When ``step()`` is called outside any open session, the journal is
bypassed and the function runs directly — the runtime degrades
gracefully into the same behavior as :class:`InProcRuntime`.
"""

from __future__ import annotations

import contextvars
import hashlib
import logging
import os
import platform
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Literal

import anyio
from pydantic import BaseModel

from ..core.context import get_run_context
from ..core.errors import RuntimeJournalError
from ..core.ids import new_id
from ._signals import DEFAULT_MAX_PENDING, DEFAULT_PENDING_TTL_S, SessionTable, SignalMailbox
from .journal import (
    Checkpoint,
    CheckpointMeta,
    IdempotencyStore,
    InMemoryJournalStore,
    JournalStore,
    journal_scope,
)

_current_session_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_jeeves_runtime_session",
    default=None,
)

#: Journal key holding a scope's current run epoch.
EPOCH_KEY = "__run_epoch__"
_log = logging.getLogger(__name__)

#: Journal key holding the epoch of the scope's most recent run.
LAST_RUN_KEY = "__last_run_epoch__"

#: Prefix of an agent run's own namespace. It goes at the end of the
#: run's keys, so scanning a journal by step name keeps working.
_AGENT_RUN_NS = "jrun"
#: Journal key naming the scope's most recent agent run's request.
LAST_REQUEST_KEY = "__last_request__"
#: Prefix of the journal key holding a request's run record.
RUN_RECORD_PREFIX = "__run__:"
#: Prefix of the journal key a run's heartbeat goes under.
_HEARTBEAT_PREFIX = "__beat__:"
#: How often a run writes its heartbeat.
_HEARTBEAT_S = 5.0
#: A run on another machine whose heartbeat stood still this long is
#: dead. Watched, not computed from its timestamp: clocks differ.
_HEARTBEAT_DEAD_S = 15.0
#: Unless the timestamp is older than any clock difference explains.
_HEARTBEAT_OLD_S = 120.0
#: How often a waiting retry looks at the heartbeat.
_HEARTBEAT_POLL_S = 0.5
#: How long a process may take from claiming a dead run to recording
#: itself as its owner.
_TAKEOVER_LEASE_S = 30.0

#: How an agent run picks its namespace: ``"last"`` continues the
#: scope's most recent run, finished or not; ``"unfinished"`` continues
#: it only if it did not finish; ``"paused"`` is the default rule plus
#: runs an earlier release paused.
ResumeMode = Literal["last", "unfinished", "paused"]
_resume_mode_var: contextvars.ContextVar[ResumeMode | None] = contextvars.ContextVar(
    "_loom_resume_mode", default=None
)
#: The request (prompt) of the agent run opening a session.
_request_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_loom_run_request", default=None
)
#: The idempotency key of the outermost agent run in this context.
_request_key_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_loom_run_request_key", default=None
)


class NothingToResumeError(RuntimeJournalError):
    """``Agent.resume(session_id=...)`` without a prompt found neither a
    checkpoint nor a recorded run for the session and user."""


@contextmanager
def resuming_last_run(mode: ResumeMode = "last") -> Iterator[None]:
    """Sessions opened inside this context continue the scope's most
    recent run instead of starting a new one: with ``"last"``, the
    default, replaying its steps even if it finished. ``Agent.resume``
    uses it."""
    token = _resume_mode_var.set(mode)
    try:
        yield
    finally:
        _resume_mode_var.reset(token)


@contextmanager
def request_key(key: str | None) -> Iterator[None]:
    """The idempotency key of the run started inside this context: runs
    with different keys are different requests, whatever their prompt."""
    token = _request_key_var.set(key)
    try:
        yield
    finally:
        _request_key_var.reset(token)


@asynccontextmanager
async def agent_session(runtime: Any, session_id: str, prompt: str) -> AsyncIterator[Any]:
    """``runtime.session(session_id)`` for an agent run of ``prompt``,
    so a journaled runtime replays only the same request's steps."""
    token = _request_var.set(prompt)
    try:
        async with runtime.session(session_id) as sess:
            yield sess
    finally:
        _request_var.reset(token)


def _request_id(prompt: str, key: str | None = None) -> str:
    payload = f"{len(prompt)}:{prompt}" + ("" if key is None else f"|{key}")
    return hashlib.sha256(payload.encode("utf-8", "surrogatepass")).hexdigest()[:32]


async def last_prompt(runtime: Any, scope: str) -> str | None:
    """The prompt of the most recent agent run journaled under
    ``scope``; ``None`` when there is none (or no journal)."""
    store = getattr(runtime, "store", None)
    if not isinstance(store, JournalStore):
        return None
    entry = await store.get_step(scope, LAST_REQUEST_KEY)
    if entry is None or not isinstance(entry.value, dict):
        return None
    prompt = entry.value.get("prompt")
    return prompt if isinstance(prompt, str) else None


# ---- is a run's process still there? --------------------------------------

#: Namespaces of the agent runs going in this process.
_live_runs: set[str] = set()


def _process_start(pid: int) -> str | None:
    """When ``pid`` started, where /proc tells (Linux): a pid alone is
    reused, above all after a container restarts. ``""`` = no such
    process, or a zombie; ``None`` = can't tell."""
    if platform.system() != "Linux":
        return None
    try:
        with open(f"/proc/{pid}/stat", encoding="latin-1") as f:
            fields = f.read().rpartition(")")[2].split()
        return "" if fields[0] == "Z" else fields[19]
    except FileNotFoundError:
        return ""
    except (OSError, IndexError):
        return None


def _this_process() -> dict[str, Any]:
    pid = os.getpid()
    return {"host": _machine(), "pid": pid, "start": _process_start(pid)}


def _machine() -> str:
    """Names what a process id is unique in: the host, and on Linux the
    boot and the pid namespace too (containers can share a hostname)."""
    parts = [platform.node()]
    if platform.system() == "Linux":
        try:
            with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as f:
                parts.append(f.read().strip())
            parts.append(os.readlink("/proc/self/ns/pid"))
        except OSError:
            pass
    return "|".join(parts)


def _boot(machine: Any) -> str:
    """The boot id in a :func:`_machine` name; empty when it has none."""
    parts = str(machine).split("|")
    return parts[1] if len(parts) == 3 else ""


def _still_running(owner: Mapping[str, Any], ns: str) -> bool:
    """Whether the process ``owner``, on this machine, is still going
    and still has the run ``ns``."""
    pid = owner.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        return False
    if pid == os.getpid():
        return ns in _live_runs
    started = _process_start(pid)
    if started is not None:
        return bool(started) and started == owner.get("start")
    if os.name == "nt":  # os.kill(pid, 0) isn't a probe there
        return False
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class _OpenRun:
    """A run in progress: the key namespace its steps use."""

    def __init__(
        self,
        scope: str,
        session_id: str,
        ns: str,
        parent: _OpenRun | None,
        *,
        epoch: int = 0,
        next_epoch: int = 0,
        container: bool = False,
        request: str | None = None,
        takeovers: int = 0,
    ) -> None:
        self.scope = scope
        self.session_id = session_id
        self.ns = ns
        self.parent = parent
        self.epoch = epoch
        self.next_epoch = next_epoch
        # A container (a Workflow run) only groups the runs opened
        # inside it: each becomes a child run, even on its own session.
        self.container = container
        # An agent run's request (its prompt); None for a session opened
        # without one.
        self.request = request
        # How often this run was continued after its process was gone.
        self.takeovers = takeovers
        # What it is recorded under: the request it is, or continues.
        self.request_id: str | None = None
        self.recorded_prompt: str | None = None
        self.children: dict[str, int] = {}
        self.touched = False

    def ancestors(self) -> Iterator[_OpenRun]:
        run: _OpenRun | None = self
        while run is not None:
            yield run
            run = run.parent


#: The innermost run open in this context (any runtime instance).
_open_run_var: contextvars.ContextVar[_OpenRun | None] = contextvars.ContextVar(
    "_loom_open_run", default=None
)


@contextmanager
def journal_container(
    session_id: str, user_id: str | None, *, label: str, run_id: str
) -> Iterator[None]:
    """Group the runs opened inside this context — a Workflow's Agent
    nodes — as child runs of one parent: each keys its steps under its
    own namespace (siblings never replay each other's tool calls), they
    don't wait on each other, and inside an outer run (a workflow used
    as a tool) the group nests under it so resuming that run replays
    them. A top-level group is keyed by ``run_id``: a workflow is not
    itself durable, so a later workflow run replays nothing."""
    parent = _open_run_var.get()
    scope = journal_scope(session_id, user_id)
    if parent is not None:
        k = parent.children.get(label, 0) + 1
        parent.children[label] = k
        ns = hashlib.sha256(f"{parent.ns}|{label}|{k}".encode()).hexdigest()[:16]
    else:
        ns = f"c-{run_id}"
    token = _open_run_var.set(_OpenRun(scope, session_id, ns, parent, container=True))
    try:
        yield
    finally:
        _open_run_var.reset(token)


class _ScopeLock:
    def __init__(self) -> None:
        self.lock = anyio.Lock()
        self.users = 0


# CPython default reprs embed the object's memory address
# ("<Foo object at 0x104f3b010>"), which changes every process. Strip
# it so fallback tokens stay stable across a crash-resume boundary.
_MEM_ADDR_RE = re.compile(r" at 0x[0-9a-fA-F]+")


def _stable_token(value: Any) -> str:
    """Deterministic, process-stable string form of a step argument."""
    if isinstance(value, BaseModel):
        return f"{type(value).__name__}:{value.model_dump_json()}"
    if isinstance(value, Mapping):
        items = sorted(
            (_stable_token(k), _stable_token(v)) for k, v in value.items()
        )
        return "{" + ",".join(f"{k}:{v}" for k, v in items) + "}"
    if isinstance(value, list | tuple):
        return "[" + ",".join(_stable_token(v) for v in value) + "]"
    if isinstance(value, set | frozenset):
        return "set[" + ",".join(sorted(_stable_token(v) for v in value)) + "]"
    if value is None or isinstance(value, str | bytes | bool | int | float):
        return repr(value)
    return _MEM_ADDR_RE.sub("", repr(value))


def _scope(session_id: str) -> str:
    """Journal scope for ``session_id`` under the current run's user."""
    return journal_scope(session_id, get_run_context().user_id)


def _step_key(
    name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    idempotency_key: str | None = None,
) -> str:
    """Journal key: explicit idempotency key, or name + fingerprint.

    An explicit ``idempotency_key`` becomes the whole key (under the
    ``idem:`` namespace) so logically identical steps dedupe across
    turns regardless of their positional ``name``. Otherwise the key
    is the name plus a stable hash of the inputs, so the same step
    name with changed inputs re-executes instead of replaying stale
    results.
    """
    if idempotency_key is not None:
        return f"idem:{idempotency_key}"
    payload = _stable_token(args) + "|" + _stable_token(kwargs)
    digest = hashlib.sha256(
        payload.encode("utf-8", "surrogatepass")
    ).hexdigest()
    return f"{name}@{digest[:16]}"


class JournaledSession:
    """The handle yielded by :meth:`JournaledRuntime.session`.

    Carries a per-session :class:`SignalMailbox`: ``deliver`` enqueues
    a named signal, ``wait_signal`` parks until one arrives, and
    ``poll_signal`` is the non-blocking pop. The mailbox lives only in
    process memory — signals are not journaled and are dropped when
    the session's last open context exits.
    """

    def __init__(self, session_id: str) -> None:
        self.id = session_id
        self._mailbox = SignalMailbox()

    async def deliver(self, name: str, payload: Any) -> None:
        self._mailbox.deliver(name, payload)

    async def wait_signal(self, name: str) -> Any:
        return await self._mailbox.wait(name)

    def poll_signal(self, name: str) -> Any | None:
        return self._mailbox.poll(name)


class JournaledRuntime:
    """Runtime that journals every step's result for replay.

    Pass any :class:`JournalStore` (in-memory for tests, sqlite for
    durable single-process use, future Postgres/DBOS adapters for
    multi-process / multi-host).

    ``max_checkpoints_per_session`` only applies when no ``store`` is
    given (it configures the default :class:`InMemoryJournalStore`);
    an explicit store carries its own retention setting.
    """

    name = "journaled"

    def __init__(
        self,
        store: JournalStore | None = None,
        *,
        max_checkpoints_per_session: int = 20,
        max_pending_signal_sessions: int | None = DEFAULT_MAX_PENDING,
        pending_signal_ttl_s: float | None = DEFAULT_PENDING_TTL_S,
    ) -> None:
        self._store: JournalStore = (
            store
            if store is not None
            else InMemoryJournalStore(
                max_checkpoints_per_session=max_checkpoints_per_session
            )
        )
        self._sessions: SessionTable[JournaledSession] = SessionTable(
            JournaledSession,
            max_pending=max_pending_signal_sessions,
            pending_ttl_s=pending_signal_ttl_s,
        )
        self._scope_locks: dict[str, _ScopeLock] = {}

    @property
    def store(self) -> JournalStore:
        return self._store

    @property
    def idempotency_store(self) -> IdempotencyStore | None:
        """Where ``Agent.run(idempotency_key=...)`` keeps its run keys:
        the journal store, when it supports them (every built-in store
        does). ``None`` for a custom store without them."""
        store = self._store
        return store if isinstance(store, IdempotencyStore) else None

    # ---- session lifecycle ----------------------------------------------

    @asynccontextmanager
    async def session(self, session_id: str) -> AsyncIterator[JournaledSession]:
        """Open (or re-enter) a session for one run.

        The outermost run on a ``(session, current user)`` scope waits
        for any other run on it, and on a clean exit advances the
        scope's epoch. A run opened inside another run (a sub-agent)
        keys its steps under the parent run instead — so resuming the
        parent replays the sub-agent's work too — and doesn't advance
        anything. See the module docstring. In-memory session state —
        the signal mailbox — is discarded when the last open context
        for this ``session_id`` exits. Journal/checkpoint data lives
        in the store and is unaffected."""
        scope = _scope(session_id)
        parent = _open_run_var.get()
        request = _request_var.get()
        if (
            parent is not None
            and not parent.container
            and parent.scope == scope
            and parent.session_id == session_id
            and (request is None or request == parent.request)
        ):
            # Re-entering the open run (nested contexts on one session).
            async with self._enter(session_id) as sess:
                yield sess
            return
        if parent is not None:
            # Per request: when the outer run is resumed and asks its
            # sub-agent something else, the old answer must not replay.
            child = scope if request is None else f"{scope}|{_request_id(request)}"
            k = parent.children.get(child, 0) + 1
            parent.children[child] = k
            ns = hashlib.sha256(
                f"{parent.ns}|{child}|{k}".encode("utf-8", "surrogatepass")
            ).hexdigest()[:16]
            run = _OpenRun(scope, session_id, ns, parent, request=request)
            if any(r.scope == scope for r in parent.ancestors()):
                # An ancestor holds this scope's lock: don't wait on it.
                async with self._run(run, session_id) as sess:
                    yield sess
                return

        holder = self._scope_locks.setdefault(scope, _ScopeLock())
        holder.users += 1
        try:
            async with holder.lock:
                if parent is None and request is not None:
                    run = await self._open_agent_run(scope, session_id, request)
                elif parent is None:
                    entry = await self._store.get_step(scope, EPOCH_KEY)
                    next_epoch = entry.value if entry is not None else 0
                    epoch = next_epoch
                    if _resume_mode_var.get() == "last":
                        last = await self._store.get_step(scope, LAST_RUN_KEY)
                        if last is not None:
                            epoch = last.value
                    run = _OpenRun(
                        scope,
                        session_id,
                        str(epoch) if epoch else "",
                        None,
                        epoch=epoch,
                        next_epoch=next_epoch,
                    )
                async with self._run(run, session_id) as sess:
                    yield sess
        finally:
            holder.users -= 1
            if holder.users == 0:
                self._scope_locks.pop(scope, None)

    async def _record(self, scope: str, request_id: str) -> dict[str, Any] | None:
        entry = await self._store.get_step(scope, RUN_RECORD_PREFIX + request_id)
        value = entry.value if entry is not None else None
        return value if isinstance(value, dict) and isinstance(value.get("ns"), str) else None

    async def _open_agent_run(self, scope: str, session_id: str, request: str) -> _OpenRun:
        """The run for ``request``: the one to continue, else a new one
        with a namespace no other run shares."""
        mode = _resume_mode_var.get()
        request_key = _request_key_var.get()
        request_id = _request_id(request, request_key)
        entry = await self._store.get_step(scope, EPOCH_KEY)
        epoch = entry.value if entry is not None else 0
        record: dict[str, Any] | None = None
        continued = (request_id, request)
        if mode in ("last", "unfinished"):
            last = await self._store.get_step(scope, LAST_REQUEST_KEY)
            last_value = last.value if last is not None else None
            last_id = last_value.get("id") if isinstance(last_value, dict) else None
            if isinstance(last_id, str) and isinstance(last_value, dict):
                record = await self._record(scope, last_id)
                if record is not None:
                    # Continued, it stays the run of its own request:
                    # once it finishes, that request is finished too.
                    continued = (last_id, str(last_value.get("prompt", request)))
        else:
            record = await self._record(scope, request_id)
            if (
                record is not None
                and request_key is None
                and record.get("epoch") != epoch
            ):
                # Another run on the session finished since: this is a
                # new request, however alike. (An idempotency key says
                # it is the same one.)
                record = None
            if record is None and mode == "paused":
                # Paused by 0.27.0 or earlier: its steps are under the
                # epoch, which hasn't advanced since (see load_pause).
                old = await self._store.get_step(scope, LAST_RUN_KEY)
                if old is not None and old.value == epoch:
                    record = {"ns": str(epoch) if epoch else "", "done": False}
        run = _OpenRun(
            scope, session_id, new_id(_AGENT_RUN_NS), None,
            epoch=epoch, next_epoch=epoch, request=request,
        )
        run.request_id, run.recorded_prompt = request_id, request
        if (
            record is not None
            and (mode == "last" or not record.get("done"))
            and not await self._is_live(scope, record)
            and await self._take_over(scope, record)
        ):
            run.ns = record["ns"]
            run.request_id, run.recorded_prompt = continued
            run.takeovers = int(record.get("takeovers", 0)) + 1
            run.touched = True
            # At once, so nobody else takes it over from here on.
            await self._write_record(run, done=False)
        return run

    async def _is_live(self, scope: str, record: Mapping[str, Any]) -> bool:
        """Whether the run in ``record`` is still going. For a run on
        another machine this can take ``_HEARTBEAT_DEAD_S``."""
        owner = record.get("owner")
        if not isinstance(owner, Mapping):  # it ended, and said so
            return False
        ns = record["ns"]
        if owner.get("host") == _machine():
            return _still_running(owner, ns)

        async def beat() -> tuple[Any, Any]:
            entry = await self._store.get_step(scope, _HEARTBEAT_PREFIX + ns)
            value = entry.value if entry is not None else None
            if isinstance(value, dict):
                return value.get("n"), value.get("at")
            return None, record.get("at")

        first, at = await beat()
        still_for = time.time() - at if isinstance(at, (int, float)) else 0.0
        if still_for > _HEARTBEAT_OLD_S:
            return False
        # A restarted container is on the same boot, so on the same
        # clock: how long the heartbeat has stood still is known.
        same_clock = _boot(owner.get("host")) == _boot(_machine()) != ""
        known = min(max(still_for, 0.0), _HEARTBEAT_DEAD_S) if same_clock else 0.0
        deadline = anyio.current_time() + _HEARTBEAT_DEAD_S - known
        while anyio.current_time() < deadline:
            await anyio.sleep(_HEARTBEAT_POLL_S)
            if (await beat())[0] != first:
                return True
            now = await self._store.get_step(scope, self._record_key(record))
            value = now.value if now is not None else None
            if isinstance(value, dict) and value != record:
                # It ended meanwhile, or another retry took it over. The
                # request was sent while it ran, so it isn't a retry of
                # a dead run.
                return True
        return False

    async def _heartbeat(self, run: _OpenRun) -> None:
        """Say every few seconds that ``run`` is going."""
        n = 0
        while True:
            await anyio.sleep(_HEARTBEAT_S)
            if not run.touched:
                continue
            n += 1
            try:
                await self._store.put_step(
                    run.scope,
                    _HEARTBEAT_PREFIX + run.ns,
                    {"n": f"{run.takeovers}.{n}", "at": time.time()},
                )
            except Exception:  # noqa: BLE001 — the next one may get through
                _log.debug("could not write a run's heartbeat", exc_info=True)

    @staticmethod
    def _record_key(record: Mapping[str, Any]) -> str:
        return RUN_RECORD_PREFIX + str(record.get("id"))

    async def _take_over(self, scope: str, record: Mapping[str, Any]) -> bool:
        """Claim an ended run's namespace: of several processes retrying
        it at once, one continues it and the others start afresh."""
        store = self.idempotency_store
        if store is None:
            return True
        claim = await store.claim_run(
            f"__takeover__:{scope}:{record['ns']}:{record.get('takeovers', 0)}",
            fingerprint="",
            session_id="",
            owner=new_id("lease"),
            lease_s=_TAKEOVER_LEASE_S,
            now=time.time(),
        )
        return claim.outcome in ("started", "resumed")

    async def _write_record(self, run: _OpenRun, *, done: bool, ended: bool = False) -> None:
        """Record ``run`` under its request. ``ended``: it stopped
        without finishing, so a retry may continue it at once."""
        assert run.request_id is not None
        await self._store.put_step(
            run.scope,
            RUN_RECORD_PREFIX + run.request_id,
            {
                "id": run.request_id,
                "ns": run.ns,
                "done": done,
                "epoch": run.epoch,
                "takeovers": run.takeovers,
                "owner": None if done or ended else _this_process(),
                "at": time.time(),
            },
        )
        if not done and not ended:
            await self._store.put_step(
                run.scope, LAST_REQUEST_KEY, {"id": run.request_id, "prompt": run.recorded_prompt}
            )

    @asynccontextmanager
    async def _run(self, run: _OpenRun, session_id: str) -> AsyncIterator[JournaledSession]:
        token = _open_run_var.set(run)
        error: BaseException | None = None
        if run.request_id is not None:
            _live_runs.add(run.ns)
        try:
            async with self._enter(session_id) as sess:
                if run.request_id is None:
                    yield sess
                else:
                    async with anyio.create_task_group() as tg:
                        tg.start_soon(self._heartbeat, run)
                        try:
                            yield sess
                        except BaseException as exc:  # noqa: BLE001 — re-raised below
                            # Outside the task group, so callers see the
                            # run's own exception, not a group around it.
                            error = exc
                        tg.cancel_scope.cancel()
        except BaseException as exc:  # noqa: BLE001 — re-raised below
            if error is None:
                error = exc
        finally:
            _open_run_var.reset(token)
            if run.request_id is not None:
                _live_runs.discard(run.ns)
        if run.touched and run.parent is None:
            with anyio.CancelScope(shield=True):
                try:
                    await self._close_run(run, clean=error is None)
                except Exception:
                    if error is None:
                        raise
                    _log.warning("could not record how a run ended", exc_info=True)
        if error is not None:
            raise error

    async def _close_run(self, run: _OpenRun, *, clean: bool) -> None:
        """Record that ``run`` finished, or (not ``clean``) that it
        stopped and can be continued."""
        if run.request_id is not None:
            record = await self._record(run.scope, run.request_id)
            # Unless another process's run of the same request recorded
            # itself since.
            if record is not None and record["ns"] == run.ns:
                await self._write_record(run, done=clean, ended=not clean)
        if clean:
            await self._store.put_step(
                run.scope, EPOCH_KEY, max(run.next_epoch, run.epoch + 1)
            )

    @asynccontextmanager
    async def _enter(self, session_id: str) -> AsyncIterator[JournaledSession]:
        token = _current_session_var.set(session_id)
        sess = self._sessions.acquire(session_id)
        try:
            yield sess
        finally:
            _current_session_var.reset(token)
            self._sessions.release(session_id, keep_signals=False)

    async def _run_key(self, scope: str, key: str) -> str:
        """``key`` within the open run's namespace (an outermost run's
        epoch 0 is unprefixed, so journals written before epochs
        existed still resume)."""
        run = _open_run_var.get()
        if run is None or run.scope != scope:
            return key
        root = run
        while root.parent is not None:
            root = root.parent
        if root is not run and root.request_id is not None and not root.touched:
            # An agent run whose own steps haven't started (a debate, a
            # router): its sub-agents' steps are already its work.
            root.touched = True
            await self._write_record(root, done=False)
        if not run.touched:
            run.touched = True
            if run.request_id is not None:
                await self._write_record(run, done=False)
            elif run.parent is None and not run.container:
                await self._store.put_step(scope, LAST_RUN_KEY, run.epoch)
        if run.ns.startswith(_AGENT_RUN_NS):
            return f"{key}#{run.ns}"
        return f"{run.ns}/{key}" if run.ns else key

    # ---- signals ----------------------------------------------------------

    async def signal(self, session_id: str, name: str, payload: Any) -> None:
        """Deliver a named signal to a session's FIFO mailbox.

        Signals sent while the session isn't open are queued for it —
        up to ``max_pending_signal_sessions`` sessions, for
        ``pending_signal_ttl_s`` — and dropped when its last open
        context exits.
        """
        await self._sessions.for_signal(session_id).deliver(name, payload)

    async def wait_for_signal(
        self, session_id: str, name: str, *, timeout_s: float | None = None
    ) -> Any:
        """Park until a matching signal arrives; return its payload.
        ``TimeoutError`` after ``timeout_s`` seconds (default: wait)."""
        return await self._sessions.wait(session_id, name, timeout_s)

    def poll_signal(self, session_id: str, name: str) -> Any | None:
        """Pop a queued signal if present; never blocks."""
        sess = self._sessions.get(session_id)
        return None if sess is None else sess.poll_signal(name)

    # ---- checkpoints -------------------------------------------------------

    async def put_checkpoint(self, cp: Checkpoint) -> None:
        """Persist a transcript snapshot; store retention prunes the
        session's oldest beyond its configured limit."""
        await self._store.put_checkpoint(cp)

    async def get_checkpoint(
        self, session_id: str, checkpoint_id: str
    ) -> Checkpoint | None:
        return await self._store.get_checkpoint(session_id, checkpoint_id)

    async def get_latest_checkpoint(
        self, session_id: str
    ) -> Checkpoint | None:
        return await self._store.get_latest_checkpoint(session_id)

    async def list_checkpoints(
        self, session_id: str, limit: int = 50
    ) -> list[CheckpointMeta]:
        return await self._store.list_checkpoints(session_id, limit=limit)

    # ---- step ------------------------------------------------------------

    async def step(
        self,
        name: str,
        fn: Callable[..., Awaitable[Any]],
        *args: Any,
        idempotency_key: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run ``fn`` once per ``(session, user, journal_key)`` and journal it.

        Steps are stored under :func:`~loomflow.runtime.journal.journal_scope`
        of the open session and the current run's ``user_id``, so one
        user's results never replay into another user's run.

        The journal key is ``name`` plus a fingerprint of
        ``args``/``kwargs``: same session + name + inputs ⇒ cached
        result is returned without re-executing; changed inputs ⇒ the
        step runs fresh and records a new entry. When
        ``idempotency_key`` is supplied it becomes the whole key
        (under the ``idem:`` namespace) so two calls with the same key
        dedupe to a single execution regardless of their positional
        ``name``. Either way the key is scoped to the current run
        (see the module docstring): a finished run never replays into
        a later one.

        At-least-once: a crash after ``fn`` completes but before the
        journal write re-executes ``fn`` on resume.
        """
        session_id = _current_session_var.get()
        if session_id is None:
            return await fn(*args, **kwargs)

        scope = _scope(session_id)
        key = await self._run_key(scope, _step_key(name, args, kwargs, idempotency_key))
        cached = await self._store.get_step(scope, key)
        if cached is not None:
            return cached.value

        result = await fn(*args, **kwargs)
        await self._store.put_step(scope, key, result)
        return result

    # ---- stream_step -----------------------------------------------------

    def stream_step(
        self,
        name: str,
        fn: Callable[..., AsyncIterator[Any]],
        *args: Any,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        return self._stream_replay_or_record(name, fn, *args, **kwargs)

    async def _stream_replay_or_record(
        self,
        name: str,
        fn: Callable[..., AsyncIterator[Any]],
        *args: Any,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        """Replay a journaled stream or record a fresh one.

        Chunks are buffered and journaled in one write *after* the
        underlying stream is fully drained — resume granularity is
        per-step, never mid-stream. If the consumer abandons the
        stream early (``GeneratorExit`` at a ``yield``) or the
        producer raises, the ``put_stream`` below is never reached,
        so a partial stream is never recorded as complete.
        """
        session_id = _current_session_var.get()
        if session_id is None:
            async for chunk in fn(*args, **kwargs):
                yield chunk
            return

        scope = _scope(session_id)
        key = await self._run_key(scope, _step_key(name, args, kwargs))
        cached = await self._store.get_stream(scope, key)
        if cached is not None:
            for chunk in cached:
                yield chunk
            return

        recorded: list[Any] = []
        async for chunk in fn(*args, **kwargs):
            recorded.append(chunk)
            yield chunk
        await self._store.put_stream(scope, key, recorded)
