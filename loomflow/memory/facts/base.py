"""Bi-temporal fact store.

The store holds :class:`Fact` instances — semantic ``(subject,
predicate, object)`` claims extracted from episodes by a
:class:`Consolidator`.

Bi-temporal contract:

* ``valid_from`` / ``valid_until`` are when the fact was true *in the
  world*. ``valid_until = None`` means "still valid now".
* ``recorded_at`` is when *we* learned the fact (when the consolidator
  ran).

On :meth:`InMemoryFactStore.append`, conflicts are resolved by
*supersession*: if there's an existing currently-valid fact with the
same ``(subject, predicate)`` but different ``object``, its
``valid_until`` is set to the new fact's ``valid_from``. This is the
Zep-style temporal graph behaviour — old beliefs aren't deleted, they
get "closed off" so we can still reason about what was true at any
historical moment.

This module holds the :class:`FactStore` protocol and the helpers every
store shares; the stores themselves are next to it (``inmemory``,
``sqlite``, ``chroma``, ``postgres``, ``redis``, ``neo4j``).
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from ...core.types import Fact


@runtime_checkable
class FactStore(Protocol):
    """Storage surface for bi-temporal facts."""

    async def append(self, fact: Fact) -> str: ...

    async def query(
        self,
        *,
        subject: str | None = None,
        predicate: str | None = None,
        object_: str | None = None,
        valid_at: datetime | None = None,
        limit: int = 10,
        user_id: str | None = None,
    ) -> list[Fact]: ...

    async def recall_text(
        self,
        query: str,
        *,
        limit: int = 5,
        valid_at: datetime | None = None,
        user_id: str | None = None,
    ) -> list[Fact]: ...

    async def all_facts(self) -> list[Fact]: ...

    async def delete(
        self,
        *,
        user_id: str | None = None,
        before: datetime | None = None,
    ) -> int: ...

    async def count(self, *, user_id: str | None = None) -> int: ...

    async def aclose(self) -> None: ...


# ---------------------------------------------------------------------------
# Cross-backend GDPR helpers
# ---------------------------------------------------------------------------


async def count_facts(store: Any, *, user_id: str | None) -> int:
    """Count facts in a store's ``user_id`` partition via the
    :meth:`FactStore.count` method when the store implements it,
    falling back to a bounded ``query`` scan for third-party stores
    that predate the protocol method."""
    counter = getattr(store, "count", None)
    if callable(counter):
        return int(await counter(user_id=user_id))
    return len(await store.query(user_id=user_id, limit=100_000))


def delete_blocks(
    blocks: Any,
    *,
    user_id: str | None,
    before: datetime | None = None,
) -> int:
    """Erase ``user_id``'s working blocks from an in-process
    ``{user_id: {name: MemoryBlock}}`` map (a dict or ``BoundedDict``):
    all of them, or only those last updated before ``before``. Returns
    how many were removed."""
    user_blocks: dict[str, Any] | None = blocks.get(user_id)
    if not user_blocks:
        return 0
    if before is None:
        blocks.pop(user_id, None)
        return len(user_blocks)
    if before.tzinfo is None:
        before = before.replace(tzinfo=UTC)
    stale = [name for name, b in user_blocks.items() if b.updated_at < before]
    for name in stale:
        del user_blocks[name]
    return len(stale)


async def delete_facts(
    store: Any,
    *,
    user_id: str | None,
    before: datetime | None = None,
) -> int:
    """Delete facts in a store's ``user_id`` partition via the
    :meth:`FactStore.delete` method. Stores that don't implement
    ``delete`` (third-party, pre-protocol) return ``0`` — memory
    backends no longer poke store privates on their behalf."""
    deleter = getattr(store, "delete", None)
    if callable(deleter):
        return int(await deleter(user_id=user_id, before=before))
    return 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def as_utc(when: datetime) -> datetime:
    """A naive datetime read as UTC (aware ones pass through)."""
    return when.replace(tzinfo=UTC) if when.tzinfo is None else when


def plan_supersession(
    incoming: Fact, candidates: Iterable[Fact]
) -> tuple[dict[str, datetime], datetime | None]:
    """Valid-time supersession, the Zep / Graphiti rule.

    ``candidates`` are stored facts; those with the same user, subject
    and predicate but a different object whose validity overlaps
    ``incoming``'s are contradicted by it:

    * one that started no later than ``incoming`` ends where
      ``incoming`` begins;
    * one that started later (``incoming`` is a backfilled, older
      claim) makes ``incoming`` end where it begins.

    Arrival order doesn't matter, and no interval is ever closed
    before it opens. Returns ``({existing id: its new valid_until},
    incoming's valid_until)``. Only valid time is tracked: there is no
    separate transaction-time "expired at" (``recorded_at`` records
    when a fact was learned, and a closed interval is updated in place).
    """
    closes: dict[str, datetime] = {}
    incoming_until = incoming.valid_until
    for existing in candidates:
        if (
            existing.id == incoming.id
            or existing.user_id != incoming.user_id
            or existing.subject != incoming.subject
            or existing.predicate != incoming.predicate
            or existing.object == incoming.object
            or not _overlaps(existing, incoming)
        ):
            continue
        if existing.valid_from <= incoming.valid_from:
            if existing.valid_until is None or existing.valid_until > incoming.valid_from:
                closes[existing.id] = incoming.valid_from
        elif incoming_until is None or incoming_until > existing.valid_from:
            incoming_until = existing.valid_from
    return closes, incoming_until


def _overlaps(a: Fact, b: Fact) -> bool:
    a_ends_after_b_starts = a.valid_until is None or a.valid_until > b.valid_from
    b_ends_after_a_starts = b.valid_until is None or b.valid_until > a.valid_from
    return a_ends_after_b_starts and b_ends_after_a_starts


def _is_valid_at(fact: Fact, when: datetime) -> bool:
    when = as_utc(when)
    if when < fact.valid_from:
        return False
    if fact.valid_until is None:
        return True
    return when < fact.valid_until


def _triple_text(fact: Fact) -> str:
    """Canonical string for embedding: ``subject predicate object``."""
    return f"{fact.subject} {fact.predicate} {fact.object}"


def _tokenize(text: str) -> set[str]:
    """Lowercase, alpha-numeric token set; underscores split too.

    Tokens shorter than 2 characters and a small stop-word list are
    dropped so naive queries like ``"the user's name"`` still surface
    the right facts.
    """
    out: set[str] = set()
    buf: list[str] = []
    for ch in text.lower():
        if ch.isalnum():
            buf.append(ch)
        else:
            if buf:
                token = "".join(buf)
                if len(token) >= 2 and token not in _STOP_WORDS:
                    out.add(token)
            buf = []
    if buf:
        token = "".join(buf)
        if len(token) >= 2 and token not in _STOP_WORDS:
            out.add(token)
    return out


_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "this",
        "that",
        "what",
        "tell",
        "you",
        "are",
        "is",
        "be",
        "of",
        "to",
        "in",
        "on",
        "an",
        "or",
        "me",
        "my",
        "us",
        "our",
        "by",
        "as",
        "at",
        "it",
        "its",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "can",
    }
)
