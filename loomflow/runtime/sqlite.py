"""Convenience subclass: ``JournaledRuntime`` rooted at a sqlite file.

Usage::

    runtime = SqliteRuntime("./jeeves-journal.db")
    agent = Agent("...", runtime=runtime)

The DB file (and any missing parent directories) is created on first
use. Each ``Agent.run()`` opens its own ``runtime.session(session_id)``
context, so multiple concurrent runs share the same sqlite file
without conflicting on rows.

**The file grows until you prune it.** Nothing in it is ever deleted on
its own, because loomflow can't know which sessions you still want to
resume or replay: every step of every run stays (about 6 rows for a
two-turn run; the model steps hold the replies, the tool steps the
results), and so do idempotency keys. Only checkpoints are bounded, to
``max_checkpoints_per_session``. Delete what's old from a scheduled
task, keeping longer than you may still resume a run, wait for an
approval, or see a request retried with its key::

    await runtime.store.prune(before=datetime.now(UTC) - timedelta(days=30))

(The same goes for ``PostgresRuntime``.) Opening a file over 1 GB logs a
reminder.
"""

from __future__ import annotations

from pathlib import Path

from .journal import Serializer, SqliteJournalStore
from .journaled import JournaledRuntime


class SqliteRuntime(JournaledRuntime):
    """:class:`JournaledRuntime` with a :class:`SqliteJournalStore`."""

    name = "sqlite"

    def __init__(
        self,
        path: str | Path,
        *,
        max_checkpoints_per_session: int = 20,
        serializer: Serializer = "json",
    ) -> None:
        store = SqliteJournalStore(
            path,
            max_checkpoints_per_session=max_checkpoints_per_session,
            serializer=serializer,
        )
        super().__init__(store=store)
        self._path = store.path

    @property
    def path(self) -> Path:
        return self._path
