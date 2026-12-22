"""Reopening facts an earlier version ended by mistake.

Before 0.27.1 every predicate held one value, so learning a nut allergy
ended the penicillin allergy. :func:`reopen_superseded_facts` finds the
facts that were ended that way and makes them current again.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import TYPE_CHECKING, Any

from ...core.types import Fact, _normalize_predicate
from .base import as_utc, resolve_single_valued

if TYPE_CHECKING:
    from .base import FactStore


async def reopen_superseded_facts(
    store: FactStore,
    *,
    predicates: Iterable[str] | None = None,
    user_ids: Iterable[str | None] | None = None,
    apply: bool = False,
) -> list[Fact]:
    """The facts another value ended although their predicate can hold
    several; with ``apply=True``, makes them current again.

    ``store`` is a fact store, or a memory that has one (``memory.facts``,
    or a memory given as a URL). A fact is listed when it ended at the
    exact moment another value of the same user, subject and predicate
    began, its predicate isn't single-valued in this store, and the same
    claim isn't current already.

    Look at the list before applying it. A change the user really made
    ("I switched from Slack to Teams") was stored the same way as a
    mistake, so it is listed too. ``predicates`` narrows it to those
    that only ever add up::

        found = await reopen_superseded_facts(store, predicates=["allergic_to"])
        for fact in found:
            print(fact.user_id, fact.format())
        await reopen_superseded_facts(store, predicates=["allergic_to"], apply=True)

    ``user_ids`` narrows it to some users (``None`` is the anonymous
    one). Running it again finds nothing new.
    """
    facts_store = await _fact_store(store)
    single_valued = getattr(facts_store, "_single_valued", resolve_single_valued(None))
    if single_valued is None:  # "all": ending the old value is the rule here
        return []
    wanted = None if predicates is None else {_normalize_predicate(p) for p in predicates}
    users = None if user_ids is None else set(user_ids)

    facts = [f for f in await facts_store.all_facts() if users is None or f.user_id in users]
    begins: dict[tuple[Any, ...], set[str]] = {}
    current: set[tuple[Any, ...]] = set()
    for fact in facts:
        begins.setdefault((*_topic(fact), _instant(fact.valid_from)), set()).add(fact.object)
        if fact.valid_until is None:
            current.add((*_topic(fact), fact.object))

    found = [
        fact
        for fact in facts
        if fact.valid_until is not None
        and fact.predicate not in single_valued
        and (wanted is None or fact.predicate in wanted)
        and (*_topic(fact), fact.object) not in current
        and begins.get((*_topic(fact), _instant(fact.valid_until)), set()) - {fact.object}
    ]
    if apply and found:
        reopen = getattr(facts_store, "reopen", None)
        if reopen is None:
            raise TypeError(
                f"{type(facts_store).__name__} has no reopen(fact_ids) method, "
                "so its facts can't be reopened"
            )
        await reopen([fact.id for fact in found])
    return found


def _topic(fact: Fact) -> tuple[Any, ...]:
    return fact.user_id, fact.subject, fact.predicate


def _instant(when: datetime) -> int:
    """Stores keep times as floats: compare to a tenth of a millisecond."""
    return round(as_utc(when).timestamp() * 10_000)


async def _fact_store(store: Any) -> Any:
    if hasattr(store, "all_facts"):
        return store
    resolve = getattr(store, "_resolve", None)  # a memory that connects on first use
    memory = await resolve() if resolve is not None else store
    facts = getattr(memory, "facts", None)
    if facts is None or not hasattr(facts, "all_facts"):
        raise TypeError(f"{type(store).__name__} is not a fact store and has none")
    return facts
