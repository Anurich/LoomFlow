"""Bi-temporal fact store.

The store holds :class:`Fact` instances — semantic ``(subject,
predicate, object)`` claims extracted from episodes by a
:class:`Consolidator`.

Bi-temporal contract:

* ``valid_from`` / ``valid_until`` are when the fact was true *in the
  world*. ``valid_until = None`` means "still valid now".
* ``recorded_at`` is when *we* learned the fact (when the consolidator
  ran).

On ``append``, a contradicted fact is *superseded*: its
``valid_until`` is set to the new fact's ``valid_from``. Old beliefs
aren't deleted, they get "closed off" (the Zep-style temporal graph
behaviour), so we can still reason about what was true at any
historical moment.

A second value only contradicts the first when the predicate can hold
one value at a time. Someone lives in one city, so ``lives_in Tokyo``
ends ``lives_in Paris``; but a nut allergy doesn't end a penicillin
allergy. Two things make a new fact end the old one:

* its predicate is **single-valued**: one of
  :data:`SINGLE_VALUED_PREDICATES` (``lives_in``, ``works_at``,
  ``name_is``, ``age`` …), or of the set given to the store as
  ``single_valued_predicates=`` (``"all"`` makes every predicate
  single-valued, which is how versions before 0.28.0 behaved);
* it is a :class:`ReplacingFact`: the claim itself says the earlier
  value no longer holds ("I switched from Slack to Teams"). The
  consolidator asks the model for this.

Facts extracted from the same episode never supersede each other: they
were stated together.

This module holds the :class:`FactStore` protocol and the helpers every
store shares; the stores themselves are next to it (``inmemory``,
``sqlite``, ``chroma``, ``postgres``, ``redis``, ``neo4j``).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

from ...core.types import Fact, _normalize_predicate
from ...embeddings.hash import HashEmbedder

#: Predicates that hold one value at a time: a new value ends the old
#: one. Anything else keeps every value it is given.
SINGLE_VALUED_PREDICATES: frozenset[str] = frozenset(
    {
        # identity
        "name", "name_is", "is_named", "full_name", "first_name", "last_name",
        "nickname", "age", "age_is", "is_aged", "birthday", "birthday_is",
        "birth_date", "date_of_birth", "born_on", "born_in", "gender", "pronouns",
        # place
        "lives_in", "lives_at", "resides_in", "located_in", "is_located_in", "based_in",
        "home_city", "home_address", "address", "address_is", "current_city",
        "current_location", "timezone", "time_zone", "timezone_is",
        # work and status
        "works_at", "works_for", "is_employed_by", "employed_by", "employer", "current_employer",
        "job_title", "title_is", "role", "role_is", "has_role", "occupation", "profession",
        "works_as", "salary", "salary_is", "reports_to", "manager", "manager_is",
        "marital_status", "relationship_status", "married_to", "status", "status_is",
        # contact and settings
        "email", "email_is", "email_address", "phone", "phone_number", "phone_number_is",
        "preferred_name", "preferred_language", "native_language",
        "favorite_color", "favourite_colour", "favorite_food", "favourite_food",
        # things
        "deadline", "deadline_is", "due_date", "price", "price_is", "version", "version_is",
        "current_version", "owner", "owned_by",
    }
)

#: What a store's ``single_valued_predicates=`` accepts: predicate
#: names, ``"all"``, or ``None`` for :data:`SINGLE_VALUED_PREDICATES`.
SingleValued = Iterable[str] | Literal["all"] | None


class ReplacingFact(Fact):
    """A :class:`~loomflow.core.types.Fact` that ends every other value
    of the same user, subject and predicate from the moment it holds,
    whether or not the predicate is single-valued.

    Only the append looks at the class: a store reads it back as a
    plain ``Fact``.
    """


def resolve_single_valued(spec: SingleValued) -> frozenset[str] | None:
    """``single_valued_predicates=`` as a set of canonical names;
    ``None`` means every predicate is single-valued."""
    if spec is None:
        return SINGLE_VALUED_PREDICATES
    if isinstance(spec, str):
        if spec == "all":
            return None
        raise ValueError(
            f"single_valued_predicates={spec!r}: pass a collection of predicate names or 'all'"
        )
    return frozenset(_normalize_predicate(name) for name in spec)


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


def is_keyword_only(embedder: Any) -> bool:
    """Whether ``embedder`` is the hash one, whose vectors say nothing
    about meaning: ranking by them is random, so recall ranks by shared
    words instead."""
    return type(embedder) is HashEmbedder


def fact_key(fact: Fact) -> tuple[Any, ...]:
    """What makes two recalled facts say the same thing. Every closed
    fact is its own piece of history."""
    claim = (fact.user_id, fact.subject.casefold(), fact.predicate, fact.object.casefold())
    return claim if fact.valid_until is None else (*claim, fact.id)


def unique_facts(ranked: Iterable[Fact], limit: int) -> list[Fact]:
    """The first ``limit`` facts, a claim that was learned several
    times counting once."""
    out: dict[tuple[Any, ...], Fact] = {}
    for fact in ranked:
        if len(out) >= limit:
            break
        out.setdefault(fact_key(fact), fact)
    return list(out.values())


async def fetch_unique(fetch: Callable[[int], Awaitable[list[Fact]]], limit: int) -> list[Fact]:
    """:func:`unique_facts` over a query that takes its own limit:
    asks for more until enough distinct facts came back or there are
    no more."""
    if limit <= 0:
        return []
    size = limit
    while True:
        found = await fetch(size)
        unique = unique_facts(found, limit)
        if len(unique) >= limit or len(found) < size:
            return unique
        size *= 4


def rank_facts_by_words(query: str, facts: Iterable[Fact], limit: int) -> list[Fact]:
    """Facts sharing the most words with ``query`` first (the shorter
    fact on a tie), then the most recently learned of the others."""
    words = _tokenize(query)

    def order(fact: Fact) -> tuple[int, int, float]:
        text = _triple_text(fact)
        overlap = len(words & _tokenize(text))
        return -overlap, len(text) if overlap else 0, -fact.recorded_at.timestamp()

    return unique_facts(sorted(facts, key=order), limit)


def can_supersede(fact: Fact, single_valued: frozenset[str] | None) -> bool:
    """Whether appending ``fact`` may end other facts."""
    return (
        isinstance(fact, ReplacingFact)
        or single_valued is None
        or fact.predicate in single_valued
    )


def plan_supersession(
    incoming: Fact,
    candidates: Iterable[Fact],
    single_valued: frozenset[str] | None = SINGLE_VALUED_PREDICATES,
) -> tuple[dict[str, datetime], datetime | None]:
    """Valid-time supersession, the Zep / Graphiti rule.

    Applies when ``incoming`` is a :class:`ReplacingFact` or its
    predicate is in ``single_valued`` (``None``: every predicate is);
    otherwise nothing is closed. Facts sharing a source episode never
    contradict each other.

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
    if not can_supersede(incoming, single_valued):
        return closes, incoming_until
    episodes = set(incoming.sources)
    for existing in candidates:
        if (
            existing.id == incoming.id
            or existing.user_id != incoming.user_id
            or existing.subject != incoming.subject
            or existing.predicate != incoming.predicate
            or existing.object == incoming.object
            or not episodes.isdisjoint(existing.sources)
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
