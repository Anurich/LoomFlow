"""Durable runtime adapters.

* :class:`InProcRuntime` — no durability; just runs every step.
* :class:`JournaledRuntime` — generic journal-backed runtime that
  caches step results and replays them on a second call to the same
  ``(session_id, step_name)``. Pair with any :class:`JournalStore`.
* :class:`SqliteRuntime` — convenience: ``JournaledRuntime`` rooted
  at a sqlite file. Durable across process restarts.

:class:`PostgresRuntime` is the same journal on Postgres, for
multi-process / multi-host deployments.
"""

from .inproc import InProcRuntime, InProcSession
from .journal import (
    Checkpoint,
    CheckpointMeta,
    IdempotencyStore,
    InMemoryJournalStore,
    JournalEntry,
    JournalStore,
    PostgresJournalStore,
    RunClaim,
    SqliteJournalStore,
    journal_scope,
)
from .journaled import JournaledRuntime, JournaledSession, NothingToResumeError
from .postgres import PostgresRuntime
from .resolver import resolve_runtime
from .sqlite import SqliteRuntime

__all__ = [
    "Checkpoint",
    "CheckpointMeta",
    "IdempotencyStore",
    "InMemoryJournalStore",
    "InProcRuntime",
    "InProcSession",
    "JournalEntry",
    "JournalStore",
    "JournaledRuntime",
    "JournaledSession",
    "NothingToResumeError",
    "PostgresJournalStore",
    "PostgresRuntime",
    "RunClaim",
    "SqliteJournalStore",
    "SqliteRuntime",
    "journal_scope",
    "resolve_runtime",
]
