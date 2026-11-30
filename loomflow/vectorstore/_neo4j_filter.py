"""Metadata layout and filter translation for the Neo4j vector store.

Pure Python (no driver), so the generated Cypher is unit tested.

# Layout

Neo4j properties hold scalars and same-typed lists of scalars — no
``None``, no nested values, no mixed lists — so a chunk's metadata is
stored three ways on its node (``metadata`` is the configurable
``metadata_property``):

* ``metadata`` — the whole dict as JSON text. This is what reads
  return, so every value round-trips.
* ``metadata.<key>`` — a native copy of each value Neo4j can hold
  (str / bool / int / finite float, or a list of one of those). These
  are what server-side filters compare, and Cypher's own comparison is
  already as strict as the shared contract: ``2020 = "2020"`` and
  ``1 = true`` are false, ``1 = 1.0`` is true.
* ``metadata#keys`` / ``metadata#opaque`` — every key (so ``$exists``
  is right for a key whose value is ``None``), and the keys whose value
  has no native copy.

The ``.`` and ``#`` can't appear in the store's own property names
(those are validated as plain identifiers), so no metadata key can
collide with ``id`` / ``text`` / ``embedding`` or with each other.

# Translation

:func:`translate_filter` turns a filter into a Cypher predicate over
the native copies. Keys and operands are parameters (a property is
read as ``node[$name]``), so any key is safe. A filter it can't express
with the contract's semantics raises :class:`Untranslatable`, and the
store evaluates that filter in Python instead. That is: an operand
that is a list or dict, a number outside 64 bits, a key containing a
NUL byte (not a legal property name), and ``$gt``-style comparison
with a string holding a character at or above U+D800 — the contract
orders strings by code point, Cypher by UTF-16 code unit, and the two
only agree below the surrogate range.

:func:`search_predicate` is the stricter subset the ``SEARCH`` clause
accepts inside a vector index: ``AND`` of equality / range / ``IN`` /
null tests on properties the index was created with.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from typing import Any

from ._filter import COMPARISON_OPERATORS, FilterError

_ORDERING = {"$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}
_INT64 = 2**63


class Untranslatable(Exception):
    """The filter can't be expressed in Cypher with the shared
    semantics; evaluate it in Python."""


def native_scalar(value: Any) -> bool:
    """Can Neo4j store ``value`` as-is and compare it the way the
    filter contract does?"""
    if isinstance(value, bool | str):
        return True
    if isinstance(value, int):
        return -_INT64 <= value < _INT64
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _orderable(value: Any) -> bool:
    """Can ``value`` be the operand of ``<`` / ``>`` in Cypher with the
    contract's result? Numbers, and strings whose every character is
    below the surrogate range (see the module docstring)."""
    if isinstance(value, str):
        return all(ord(ch) < 0xD800 for ch in value)
    return _number(value) and native_scalar(value)


def _native(value: Any) -> bool:
    if isinstance(value, list):
        kinds = {type(item) for item in value}
        return len(kinds) <= 1 and all(native_scalar(item) for item in value)
    return native_scalar(value)


def keys_property(metadata_property: str) -> str:
    return f"{metadata_property}#keys"


def opaque_property(metadata_property: str) -> str:
    return f"{metadata_property}#opaque"


def flatten_metadata(metadata: Mapping[str, Any], metadata_property: str) -> dict[str, Any]:
    """The node properties derived from ``metadata`` (see the module
    docstring): native copies plus the two bookkeeping lists."""
    props: dict[str, Any] = {}
    opaque: list[str] = []
    for key, value in metadata.items():
        if value is None:
            continue
        if _native(value) and "\x00" not in key:
            props[f"{metadata_property}.{key}"] = value
        else:
            opaque.append(key)
    props[keys_property(metadata_property)] = list(metadata)
    props[opaque_property(metadata_property)] = opaque
    return props


class _Params:
    def __init__(self, prefix: str) -> None:
        self._prefix = prefix
        self.values: dict[str, Any] = {}

    def add(self, value: Any) -> str:
        name = f"{self._prefix}{len(self.values)}"
        self.values[name] = value
        return f"${name}"


def _is_operator_form(condition: Any) -> bool:
    return (
        isinstance(condition, Mapping)
        and bool(condition)
        and all(isinstance(k, str) and k.startswith("$") for k in condition)
    )


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


# ---------------------------------------------------------------------------
# General translation (exact search with a WHERE)
# ---------------------------------------------------------------------------


def translate_filter(
    filter: Mapping[str, Any],
    *,
    metadata_property: str,
    alias: str = "node",
    param_prefix: str = "f",
) -> tuple[str, dict[str, Any], list[str]]:
    """``(predicate, params, keys)`` for ``filter``.

    ``predicate`` is a Cypher boolean over ``alias`` that is never
    null; ``keys`` are the metadata keys it reads (the store uses them
    to also fetch nodes whose value for one of those keys has no native
    copy, and re-checks those in Python). Raises :class:`FilterError`
    for a malformed filter and :class:`Untranslatable` for one Cypher
    can't express.
    """
    params = _Params(param_prefix)
    keys: list[str] = []
    keys_ref = f"{alias}.`{keys_property(metadata_property)}`"

    def field(key: str, condition: Any) -> str:
        if "\x00" in key:
            raise Untranslatable(f"key {key!r}")
        if key not in keys:
            keys.append(key)
        value = f"{alias}[{params.add(f'{metadata_property}.{key}')}]"

        def eq(expected: Any) -> str:
            if expected is None:
                return f"{value} IS NULL"
            if not native_scalar(expected):
                raise Untranslatable(f"operand {expected!r}")
            # ``[] + x`` is ``[x]`` for a scalar and ``x`` for a list, so
            # one expression covers "equals" and "has the element".
            return f"coalesce({params.add(expected)} IN ([] + {value}), false)"

        def member(expected: Any) -> str:
            if not isinstance(expected, list | tuple):
                raise FilterError("$in / $nin expects a list")
            scalars = [item for item in expected if item is not None]
            if not all(native_scalar(item) for item in scalars):
                raise Untranslatable(f"operand {expected!r}")
            parts: list[str] = []
            if scalars:
                parts.append(
                    f"coalesce(any(x IN ([] + {value}) WHERE x IN {params.add(scalars)}), false)"
                )
            if len(scalars) != len(expected):
                parts.append(f"{value} IS NULL")
            return "(" + " OR ".join(parts) + ")" if parts else "false"

        if not _is_operator_form(condition):
            if isinstance(condition, list | tuple):
                return member(condition)
            return eq(condition)

        parts: list[str] = []
        for op, expected in condition.items():
            if op == "$eq":
                parts.append(eq(expected))
            elif op == "$ne":
                parts.append(f"NOT ({eq(expected)})")
            elif op in _ORDERING:
                if _orderable(expected):
                    parts.append(
                        f"coalesce({value} {_ORDERING[op]} {params.add(expected)}, false)"
                    )
                elif _number(expected) or isinstance(expected, str):
                    raise Untranslatable(f"operand {expected!r}")
                else:
                    parts.append("false")
            elif op == "$in":
                parts.append(member(expected))
            elif op == "$nin":
                parts.append(f"NOT {member(expected)}")
            elif op == "$exists":
                present = f"coalesce({params.add(key)} IN {keys_ref}, false)"
                parts.append(present if expected else f"NOT {present}")
            elif op not in COMPARISON_OPERATORS:
                raise FilterError(f"Unknown field operator: {op}")
        return "(" + " AND ".join(parts) + ")"

    def node(expr: Mapping[str, Any]) -> str:
        parts: list[str] = []
        for key, value in expr.items():
            if key in ("$and", "$or"):
                if not isinstance(value, list):
                    raise FilterError(f"{key} expects a list of subfilters")
                subs = [node(sub) for sub in value]
                if key == "$and":
                    parts.append("(" + " AND ".join(subs) + ")" if subs else "true")
                else:
                    parts.append("(" + " OR ".join(subs) + ")" if subs else "false")
            elif key == "$not":
                if not isinstance(value, Mapping):
                    raise FilterError("$not expects a subfilter dict")
                parts.append(f"NOT {node(value)}")
            elif not isinstance(key, str):
                raise Untranslatable(f"key {key!r}")
            elif key.startswith("$"):
                raise FilterError(f"Unknown operator at top level: {key}")
            else:
                parts.append(field(key, value))
        return "(" + " AND ".join(parts) + ")" if parts else "true"

    return node(filter), params.values, keys


# ---------------------------------------------------------------------------
# In-index translation (the SEARCH clause's WHERE)
# ---------------------------------------------------------------------------


def search_predicate(
    filter: Mapping[str, Any],
    *,
    filterable: Collection[str],
    metadata_property: str,
    alias: str = "node",
    param_prefix: str = "f",
) -> tuple[str, dict[str, Any]] | None:
    """``(predicate, params)`` if ``filter`` can run inside the vector
    index, else ``None``.

    The ``SEARCH`` clause takes property predicates joined by ``AND``
    only, on properties the index was created with, and per property
    either one exact test or one range. So: equality, ``None``,
    ``$in`` without ``None``, ``$ne: None`` and ``$gt`` / ``$gte`` /
    ``$lt`` / ``$lte`` on ``filterable`` keys, under ``$and``. The
    store only lets scalars be written under a filterable key, which is
    what makes the index's plain ``=`` equal to the contract's
    element-wise equality.
    """
    params = _Params(param_prefix)
    # key -> kinds of test seen ("exact" / "lower" / "upper")
    seen: dict[str, list[str]] = {}
    parts: list[str] = []

    def add(key: str, kind: str, text: str) -> bool:
        kinds = seen.setdefault(key, [])
        if "exact" in kinds or kind in kinds or (kind == "exact" and kinds):
            return False
        kinds.append(kind)
        parts.append(text)
        return True

    def field(key: str, condition: Any) -> bool:
        if key not in filterable:
            return False
        prop = f"{alias}.`{metadata_property}.{key}`"

        def exact(expected: Any) -> bool:
            if expected is None:
                return add(key, "exact", f"{prop} IS NULL")
            if not native_scalar(expected):
                return False
            return add(key, "exact", f"{prop} = {params.add(expected)}")

        def member(expected: Any) -> bool:
            if (
                not isinstance(expected, list | tuple)
                or not expected
                or not all(item is not None and native_scalar(item) for item in expected)
            ):
                return False
            return add(key, "exact", f"{prop} IN {params.add(list(expected))}")

        if not _is_operator_form(condition):
            if isinstance(condition, list | tuple):
                return member(condition)
            return exact(condition)
        for op, expected in condition.items():
            if op == "$eq":
                ok = exact(expected)
            elif op == "$in":
                ok = member(expected)
            elif op == "$ne" and expected is None:
                ok = add(key, "exact", f"{prop} IS NOT NULL")
            elif op in _ORDERING and _orderable(expected):
                kind = "lower" if op in ("$gt", "$gte") else "upper"
                ok = add(key, kind, f"{prop} {_ORDERING[op]} {params.add(expected)}")
            else:
                ok = False
            if not ok:
                return False
        return True

    def node(expr: Mapping[str, Any]) -> bool:
        for key, value in expr.items():
            if key == "$and":
                if not isinstance(value, list) or not all(
                    isinstance(sub, Mapping) and node(sub) for sub in value
                ):
                    return False
            elif not isinstance(key, str) or key.startswith("$"):
                return False
            elif not field(key, value):
                return False
        return True

    if not node(filter) or not parts:
        return None
    return " AND ".join(parts), params.values
