"""Vector helpers shared by memory and the vector stores: cosine
similarity, and the float32 / pgvector forms vectors are stored in."""

from __future__ import annotations

import math
import operator
import struct
from collections.abc import Callable
from typing import Any

from .mismatch import EmbedderMismatchError


def _python_dot(a: list[float], b: list[float]) -> float:
    return float(sum(map(operator.mul, a, b)))


# ``math.sumprod`` (Python 3.12+) does the loop in C.
_dot: Callable[[list[float], list[float]], float] = getattr(math, "sumprod", _python_dot)


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two equal-length vectors, range ``[-1, 1]``.

    Returns ``0.0`` for empty or zero-norm inputs (which would
    otherwise produce ``nan``). Vectors of different lengths come from
    different embedders and have no similarity at all: that raises
    :class:`EmbedderMismatchError` rather than scoring ``0.0`` and
    quietly ranking everything as irrelevant. The one copy, shared by
    memory recall and the vector stores.
    """
    if not a or not b:
        return 0.0
    if len(a) != len(b):
        raise EmbedderMismatchError(
            f"cannot compare a {len(a)}-dimensional vector with a "
            f"{len(b)}-dimensional one: the stored embeddings were "
            "produced by a different embedder than the one in use. "
            "Use the embedder the data was written with, or re-embed "
            "the stored data with the new one."
        )
    dot, na, nb = _dot(a, b), _dot(a, a), _dot(b, b)
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def pack_float32(values: list[float]) -> bytes:
    """Pack a list of floats into a contiguous float32 byte string.

    Empty input returns ``b""`` rather than zero-length pack so the
    distinction between "no embedding" (``b""``) and "all-zero
    embedding" stays visible.
    """
    if not values:
        return b""
    return struct.pack(f"{len(values)}f", *values)


def unpack_float32(blob: bytes) -> list[float]:
    """Unpack a float32 byte string into a Python list."""
    if not blob:
        return []
    n = len(blob) // 4
    return list(struct.unpack(f"{n}f", blob))


def vector_to_list(value: Any) -> list[float] | None:
    """An embedding read back from a database as ``list[float]``:
    pgvector's ``Vector`` (``to_list``), a numpy array (``tolist``),
    pgvector's text form (``"[1,2,3]"``) or any sequence."""
    if value is None:
        return None
    if isinstance(value, list):
        return [float(x) for x in value]
    for method in ("to_list", "tolist"):
        convert = getattr(value, method, None)
        if callable(convert):
            return [float(x) for x in convert()]
    if isinstance(value, str):
        text = value.strip().removeprefix("[").removesuffix("]")
        return [float(x) for x in text.split(",")] if text else []
    return [float(x) for x in value]
