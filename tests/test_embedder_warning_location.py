"""The HashEmbedder fallback warning points at the caller's own line.

It fires from different depths (``resolve_embedder()``, ``memory="sqlite"``
through ``resolve_memory`` or ``Agent``, a backend built without an
embedder), so a fixed ``stacklevel`` pointed at the wrong frame for
some of them (``<sys>:0`` for a direct ``resolve_embedder()``).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import loomflow.embeddings.resolver as resolver
from loomflow import Agent
from loomflow.embeddings import resolve_embedder
from loomflow.memory import SqliteMemory, resolve_memory


@pytest.fixture(autouse=True)
def _fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LOOMFLOW_EMBEDDER", raising=False)
    monkeypatch.setattr(resolver, "_HASH_FALLBACK_WARNED", False)


def _fallback_warning(call: Callable[[], Any]) -> warnings.WarningMessage:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    [w] = [w for w in caught if "falling back to HashEmbedder" in str(w.message)]
    return w


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda: resolve_embedder(), id="resolve_embedder()"),
        pytest.param(lambda: resolve_memory("sqlite"), id="resolve_memory('sqlite')"),
        pytest.param(lambda: Agent("hi", model="echo", memory="sqlite"), id="Agent(memory='sqlite')"),
        pytest.param(lambda: SqliteMemory(":memory:"), id="SqliteMemory() without embedder"),
    ],
)
def test_the_fallback_warning_points_at_the_callers_line(call: Callable[[], Any]) -> None:
    w = _fallback_warning(call)
    # The lambda is the caller: its own line, not the helper that runs it.
    assert (Path(w.filename).name, w.lineno) == (Path(__file__).name, call.__code__.co_firstlineno), f"{w.filename}:{w.lineno}"
