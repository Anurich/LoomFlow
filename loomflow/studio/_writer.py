"""The background thread that writes what is recorded to the file.

Runs never touch the disk: they hand finished traces, scores and
experiments to :meth:`Writer.submit`, and register the trace they are
recording with :meth:`Writer.watch`. The thread opens (and upgrades)
the file, writes what it was handed in batches, and every half second
writes the steps that started or ended in the traces still running.

It outlives trouble with the file. While another process holds the
write lock, or the disk is full, records wait and are tried again. A
record that can't be stored doesn't take the others in its batch with
it. A file that was deleted or replaced is opened anew.
"""

from __future__ import annotations

import atexit
import logging
import os
import sqlite3
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _state, _store
from ._content import plain
from ._store import StudioStore, _Connection

if TYPE_CHECKING:
    from ._recorder import SpanRecord, TraceState

_LOG = logging.getLogger("loomflow.studio")

QUEUE_SIZE = 10_000
"""Records that may wait to be written; later ones are dropped."""
BATCH = 200
LIVE_FIRST = 0.25
"""Seconds before a new trace is first written: most runs of a fast
model are over by then, and written once."""
LIVE_EVERY = 0.5
"""Seconds between writes of the traces that are running."""
HEARTBEAT = 3.0
"""Seconds between signs of life of a running trace with no news."""
PRUNE_EVERY = 3600.0
"""Seconds between deletions of old runs, when ``keep_days`` is set."""
PATIENCE = 10.0
"""Seconds to keep trying to open a file before giving up on it."""
REOPEN_AFTER = 30.0
"""Seconds before a file that was given up on is tried again."""
MAX_WAIT = 2.0


# Writes one record; told whether to make it plain data first. Returns
# the steps it wrote, each with the revision written.
_Record = Callable[[_Connection, bool], "list[tuple[SpanRecord, int]]"]


class _Unwritable(Exception):
    """The file can't be written now; the record may be fine."""


def _waits(exc: BaseException) -> bool:
    """Whether trying again later may help: a lock, a full disk."""
    text = str(exc)
    return isinstance(exc, sqlite3.OperationalError) and any(
        sign in text for sign in ("locked", "busy", "disk is full")
    )


def _is_the_file(exc: BaseException) -> bool:
    """Whether the file, not the record, is what failed."""
    if isinstance(exc, OSError):
        return True
    if type(exc) is sqlite3.DatabaseError:
        return True  # not a database, malformed
    return isinstance(exc, sqlite3.OperationalError) and "column" not in str(exc)


class Writer:
    """Writes one Studio file; one per file per process."""

    def __init__(self, path: Path, *, keep_days: Callable[[], float | None]) -> None:
        # Absolute: the process may change its folder later.
        self.path = path.expanduser().absolute()
        self._keep_days = keep_days
        self._conn: _Connection | None = None
        self._inode: tuple[int, int] | None = None
        # Counts the files this path has been: what was written to one
        # that is gone has to be written again.
        self.epoch = 0
        self._warned: set[str] = set()
        self._given_up_at: float | None = None
        self._last_prune: float | None = None
        # The thread that is forking the process, while it holds ``_io``.
        self._forked_by: int | None = None
        self._reset()

    def _reset(self) -> None:
        self._cond = threading.Condition()
        # Held while SQLite is in use, so a fork finds it at rest.
        self._io = threading.Lock()
        self._items: deque[tuple[Any, ...]] = deque()
        self._live: dict[str, TraceState] = {}
        # Traces that ended with steps still going in the background.
        self._late: dict[str, TraceState] = {}
        # Evals going on: they show signs of life while a judge scores
        # a run that has ended, too.
        self._evals: set[str] = set()
        self._evals_beat = 0.0
        self._unfinished = 0
        self._idle = False
        self._tick_at = 0.0
        self._flush_asked = 0
        self._flush_done = 0
        self._stopping = False
        self._deadline: float | None = None
        self._thread: threading.Thread | None = None

    def before_fork(self) -> None:
        """A child mustn't inherit an open SQLite connection, nor one
        of SQLite's locks held by the writer thread it doesn't get.
        Close ours; the writer opens it again."""
        if self._io.acquire(timeout=2.0):
            self._forked_by = threading.get_ident()
            self._disconnect()

    def after_fork(self, *, child: bool) -> None:
        """In a child (a gunicorn or multiprocessing worker) what was
        waiting is the parent's to write: start over."""
        if not child:
            if self._forked_by == threading.get_ident():
                self._forked_by = None
                self._io.release()
            return
        if self._conn is not None:
            _leaked.append(self._conn)  # not ours to close
            self._conn = None
        self._forked_by = None
        self._last_prune = None
        self._reset()

    # ---- called by runs ------------------------------------------------

    def submit(self, op: tuple[Any, ...]) -> None:
        """Queue a write. Never blocks on the disk: when the queue is
        full the record is dropped, with one warning."""
        with self._cond:
            if len(self._items) >= QUEUE_SIZE:
                full = True
            else:
                full = False
                if op[0] == "experiment_start":
                    if not self._live and not self._evals:
                        self._tick_at = time.monotonic() + LIVE_FIRST
                    self._evals.add(op[1]["id"])
                elif op[0] == "experiment_finish":
                    self._evals.discard(op[1])
                self._items.append(op)
                self._unfinished += 1
                self._cond.notify_all()
        if full:
            self.warn_once(
                "full",
                f"Studio has {QUEUE_SIZE} records waiting to be written to {self.path}; dropping new"
                " ones. The disk may be full or slow, or another process holds the file.",
            )
        self._ensure_thread()

    def watch(self, state: TraceState) -> None:
        """Write ``state``'s steps as they happen, until :meth:`finish`."""
        with self._cond:
            if not self._live and not self._evals:
                self._tick_at = time.monotonic() + LIVE_FIRST
            self._live[state.trace_id] = state
            if self._idle:
                self._cond.notify_all()
        self._ensure_thread()

    def finish(self, state: TraceState) -> None:
        """Write ``state`` for good (again, if a step ended late)."""
        self._live.pop(state.trace_id, None)
        if state.open > 0:
            self._late[state.trace_id] = state
        else:
            self._late.pop(state.trace_id, None)
        self.submit(("finish", state))

    def warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            _LOG.warning(message)

    # ---- waiting and stopping ------------------------------------------

    def flush(self, timeout: float = 5.0) -> bool:  # noqa: ASYNC109 — blocking by design
        """Wait until everything recorded so far is written, steps of
        running traces included. ``False`` if ``timeout`` passes first."""
        deadline = time.monotonic() + timeout
        with self._cond:
            if not self._unfinished and not self._live:
                return True
            self._flush_asked += 1
            asked = self._flush_asked
            self._cond.notify_all()
        self._ensure_thread()
        with self._cond:
            while self._flush_done < asked:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(remaining)
        return True

    def close(self, timeout: float = 5.0) -> None:  # noqa: ASYNC109 — blocking by design
        """Write what's queued, then stop the thread and close the
        connection (which checkpoints the WAL into the main file)."""
        thread = self._thread
        if thread is None:
            return
        with self._cond:
            self._stopping = True
            self._deadline = time.monotonic() + timeout
            self._cond.notify_all()
        thread.join(timeout + 0.5)
        if self._unfinished:
            self.warn_once(
                "left", f"Studio stopped with {self._unfinished} records not written to {self.path}."
            )

    def end_live(self) -> None:
        """The process is exiting: runs still going stop with it."""
        for state in [*self._live.values(), *self._late.values()]:
            state.stopped("process_exit", "the process ended before this step did")
            self.finish(state)

    def _ensure_thread(self) -> None:
        thread = self._thread
        if thread is not None and thread.is_alive():
            return  # one that is stopping empties the queue first
        with self._cond:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stopping = False
            self._deadline = None
            thread = threading.Thread(target=self._loop, name="loomflow-studio-writer", daemon=True)
            try:
                thread.start()
            except RuntimeError as exc:  # the interpreter is shutting down
                self.warn_once("start", f"Studio couldn't start its writer: {exc}")
                return
            self._thread = thread
        _register_exit_flush()

    # ---- the thread ----------------------------------------------------

    def _loop(self) -> None:
        while True:
            batch: list[tuple[Any, ...]] = []
            with self._cond:
                while not (self._items or self._stopping or self._flush_done < self._flush_asked):
                    wait = self._tick_at - time.monotonic() if self._live or self._evals else None
                    if wait is not None and wait <= 0:
                        break
                    self._idle = wait is None
                    self._cond.wait(wait)
                    self._idle = False
                while self._items and len(batch) < BATCH:
                    batch.append(self._items.popleft())
                more = bool(self._items)
                stop = self._stopping and not more
                asked = self._flush_asked
            try:
                if batch:
                    self._write(batch)
                flushing = self._flush_done < asked and not more
                if (self._live or self._evals) and (flushing or time.monotonic() >= self._tick_at):
                    began = time.monotonic()
                    self._write_live(everything=flushing)
                    now = time.monotonic()
                    self._tick_at = now + min(max(LIVE_EVERY, 10 * (now - began)), MAX_WAIT)
                self._maybe_prune()
            except Exception as exc:  # noqa: BLE001 — the thread must live on
                self.warn_once("thread", f"Studio's writer hit an unexpected problem: {exc!r}")
            with self._cond:
                self._unfinished -= len(batch)
                if not more:
                    self._flush_done = asked
                self._cond.notify_all()
                if stop and not self._items and self._flush_done >= self._flush_asked:
                    with self._io:
                        self._disconnect()
                    self._thread = None
                    self._stopping = False
                    return

    # ---- the connection ------------------------------------------------

    def _open(self) -> _Connection:
        if self.path.is_dir():
            raise IsADirectoryError(f"{self.path} is a folder")
        return StudioStore(self.path).writer()

    def _connection(self) -> _Connection:
        if self._conn is not None and self._inode != _inode(self.path):
            self._disconnect()  # deleted or replaced while we had it open
        if self._conn is None:
            conn = self._open()
            # Short: our own loop waits for a lock, and can be stopped.
            conn.execute("PRAGMA busy_timeout = 1000")
            self._conn = conn
            found = _inode(self.path)
            if found != self._inode:
                self._inode = found
                self.epoch += 1
            self._given_up_at = None
            try:
                StudioStore.prepare_search(conn)
            except sqlite3.OperationalError as exc:
                if _waits(exc):
                    self._disconnect()
                    raise
                self.warn_once("search", f"Studio couldn't build its search index: {exc!r}")
        return self._conn

    def _disconnect(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def _transaction(self, work: Callable[[_Connection], None]) -> None:
        """Run ``work`` in one transaction, waiting out a lock or a full
        disk and reopening the file when that is what fails. Raises
        :class:`_Unwritable` when the file can't be used, and whatever
        ``work`` raised when the record is at fault."""
        if self._given_up_at is not None and time.monotonic() - self._given_up_at < REOPEN_AFTER:
            raise _Unwritable
        delay = 0.05
        failing_since: float | None = None
        while True:
            try:
                with self._io:
                    conn = self._connection()
                    try:
                        conn.execute("BEGIN IMMEDIATE")
                        work(conn)
                        conn.commit()
                    except BaseException:
                        if conn.in_transaction:
                            conn.rollback()
                        raise
                return
            except Exception as exc:  # noqa: BLE001 — sorted below
                waits = _waits(exc)
                if not waits and not _is_the_file(exc):
                    raise
                now = time.monotonic()
                if waits:
                    if "full" in str(exc):
                        self.warn_once(
                            "disk", f"Studio can't write to {self.path}: the disk is full. Trying again."
                        )
                else:
                    with self._io:
                        self._disconnect()
                    failing_since = failing_since if failing_since is not None else now
                    hopeless = type(exc) is sqlite3.DatabaseError or isinstance(exc, OSError)
                    if hopeless or now - failing_since > (1.0 if self._stopping else PATIENCE):
                        self._given_up_at = now
                        self.warn_once(
                            "open",
                            f"Studio can't record to {self.path}: {exc}. Runs go on without being recorded.",
                        )
                        raise _Unwritable from exc
                if self._deadline is not None and now + delay >= self._deadline:
                    raise _Unwritable from exc
                if self._stopping:
                    time.sleep(delay)
                else:
                    with self._cond:
                        self._cond.wait_for(lambda: self._stopping, delay)
                delay = min(delay * 2, MAX_WAIT)

    # ---- writing -------------------------------------------------------

    def _write(self, batch: list[tuple[Any, ...]]) -> None:
        self._write_all([partial(self._apply, op) for op in batch])

    def _write_live(self, *, everything: bool) -> None:
        now = time.time()
        due = [
            state for state in list(self._live.values())
            if everything or now - state.beat >= HEARTBEAT or state.changed()
        ]
        records: list[_Record] = [partial(self._write_trace, state, True) for state in due]
        evals = list(self._evals) if now - self._evals_beat >= HEARTBEAT else []
        if evals:
            records.append(partial(self._beat, evals, now))
        if records and self._write_all(records):
            for state in due:
                state.beat = now
            if evals:
                self._evals_beat = now

    @staticmethod
    def _beat(evals: list[str], now: float, conn: _Connection, fix: bool) -> list[tuple[SpanRecord, int]]:
        conn.executemany(
            "UPDATE traces SET heartbeat_at = ? WHERE trace_id ="
            " (SELECT trace_id FROM traces WHERE experiment_id = ? ORDER BY started_at DESC LIMIT 1)",
            [(now, exp_id) for exp_id in evals],
        )
        return []

    def _write_all(self, records: list[_Record]) -> bool:
        """Write the records in one transaction. If one can't be stored,
        write each on its own: as it is, else made plain, else not at
        all. ``False`` when the file can't be used."""
        saved: list[tuple[SpanRecord, int]] = []

        def together(conn: _Connection) -> None:
            saved.clear()
            for record in records:
                saved.extend(record(conn, False))

        try:
            self._transaction(together)
        except _Unwritable:
            return False
        except Exception:  # noqa: BLE001 — find out which one
            saved = []
            for record in records:
                saved.extend(self._write_one(record))
        for span, rev in saved:
            span.saved = rev
        return True

    def _write_one(self, record: _Record) -> list[tuple[SpanRecord, int]]:
        done: list[tuple[SpanRecord, int]] = []

        def alone(fix: bool, conn: _Connection) -> None:
            done[:] = record(conn, fix)

        for fix in (False, True):
            try:
                self._transaction(partial(alone, fix))
                return done
            except _Unwritable:
                break
            except Exception as exc:  # noqa: BLE001 — this record is beyond us
                if fix:
                    self.warn_once("write", f"Studio couldn't write a record to {self.path}: {exc!r}")
        return []

    def _apply(self, op: tuple[Any, ...], conn: _Connection, fix: bool) -> list[tuple[SpanRecord, int]]:
        kind = op[0]
        if kind == "finish":
            return self._write_trace(op[1], False, conn, fix)
        if fix:
            op = tuple(plain(part) for part in op)
        if kind == "score":
            StudioStore.add_score(conn, op[1])
        elif kind == "late_step":
            StudioStore.add_late_step(conn, op[1], op[2])
        elif kind == "experiment_start":
            StudioStore.start_experiment(conn, op[1])
        elif kind == "experiment_case":
            StudioStore.add_experiment_case(conn, op[1])
        elif kind == "experiment_finish":
            StudioStore.finish_experiment(conn, op[1], op[2], op[3])
        elif kind == "trace":
            StudioStore.write_trace(conn, op[1], op[2], op[3])
        return []

    def _write_trace(
        self, state: TraceState, running: bool, conn: _Connection, fix: bool
    ) -> list[tuple[SpanRecord, int]]:
        """The trace's row and the steps that changed since the last
        write. Returns those steps, with the revision written."""
        if state.epoch != self.epoch:
            state.epoch = self.epoch
            for span in list(state.spans.values()):
                span.saved = -1
        row = state.row(running=running)  # first: it completes agents' totals
        everything = [(span, span.rev, span.row()) for span in list(state.spans.values())]
        changed = [(span, rev, data) for span, rev, data in everything if span.saved != rev]
        rows = [data for _, _, data in changed]
        agents = list(state.agents.values())
        # Search reads the whole trace, once it has ended.
        text = None if running else [data for _, _, data in everything]
        if fix:
            row, rows, agents, text = plain(row), plain(rows), plain(agents), plain(text)
        StudioStore.write_trace(conn, row, rows, agents, search=text)
        return [(span, rev) for span, rev, _ in changed]

    def _maybe_prune(self) -> None:
        """Delete runs older than ``keep_days``, if set: when recording
        starts, then hourly."""
        now = time.monotonic()
        if self._conn is None or (self._last_prune is not None and now - self._last_prune < PRUNE_EVERY):
            return
        self._last_prune = now
        days = self._keep_days()
        if days is None:
            return
        try:
            with self._io:
                StudioStore.prune(self._conn or self._connection(), time.time() - days * 86400)
        except Exception as exc:  # noqa: BLE001 — next hour, then
            self.warn_once("prune", f"Studio couldn't delete old runs from {self.path}: {exc!r}")


def _inode(path: Path) -> tuple[int, int] | None:
    try:
        found = os.stat(path)
    except OSError:
        return None
    return found.st_dev, found.st_ino


# ---- process exit ----------------------------------------------------------

_exit_registered: int | None = None  # the process that registered it


def _register_exit_flush() -> None:
    """Write what's queued when the process ends. Once per process: in
    a forked worker, the handler its parent registered may be cleared
    or never run."""
    global _exit_registered
    if _exit_registered == os.getpid():
        return
    _exit_registered = os.getpid()
    atexit.register(_flush_all_at_exit)
    process = sys.modules.get("multiprocessing.process")
    if process is not None and process.parent_process() is not None:
        # A multiprocessing child skips atexit on some Python versions,
        # and runs these always.
        from multiprocessing.util import Finalize

        Finalize(None, _flush_all_at_exit, exitpriority=0)


def _flush_all_at_exit() -> None:
    for recorder in _state.all_recorders():
        recorder.writer.end_live()
        recorder.close(timeout=5.0)


_leaked: list[_Connection] = []
_forking = threading.local()


def _before_fork() -> None:
    _state.before_fork()
    # The web app's threads open connections too.
    _forking.held = _store.opening.acquire(timeout=2.0)


def _after_fork(child: bool) -> None:
    if child:
        _store.opening = threading.Lock()
    elif getattr(_forking, "held", False):
        _store.opening.release()
    _state.after_fork(child=child)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=lambda: _after_fork(False),
        after_in_child=lambda: _after_fork(True),
    )
