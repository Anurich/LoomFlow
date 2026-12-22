"""HTTP clients that survive more than one event loop.

A pooled HTTP connection belongs to the event loop that opened it, and
every Agent.run_sync runs on a new loop. A client kept from the last
call then fails with "Event loop is closed". :class:`LoopClients`
gives each loop a client of its own.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any


def _running_loop() -> Any:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:  # none running, or not asyncio (trio)
        return None


class LoopClients:
    """The clients an adapter built itself, one per event loop.

    ``build`` makes a client. It is called once up front, so a missing
    key still fails where the adapter is created; that first client
    serves the first loop, and later loops get one of their own.
    ``build=None`` is for a client the caller passed in, which is
    always used as it is.
    """

    def __init__(self, build: Callable[[], Any] | None) -> None:
        self._build = build
        self.first: Any = build() if build is not None else None
        self._unused = True
        self._by_loop: dict[Any, Any] = {}

    def get(self, current: Any) -> Any:
        """The client for the running loop. ``current`` is the adapter's
        client attribute: when someone replaced it, theirs is used."""
        if self._build is None or current is not self.first:
            return current
        loop = _running_loop()
        if loop is None:
            return current
        client = self._by_loop.get(loop)
        if client is None:
            for old in [known for known in self._by_loop if known.is_closed()]:
                self._by_loop.pop(old, None)
            client = self.first if self._unused else self._build()
            self._unused = False
            self._by_loop[loop] = client
        return client


def loop_bound_http(base: Any) -> Any:
    """An instance of ``base`` (an SDK's default async httpx client)
    that, when dropped, closes its connections only on the loop that
    opened them. The SDKs' own try on whichever loop is running, which
    fails with "Event loop is closed" in an unrelated task."""

    class _LoopBound(base):  # type: ignore[misc]
        _loop: Any = None

        async def send(self, *args: Any, **kwargs: Any) -> Any:
            self._loop = _running_loop()
            return await super().send(*args, **kwargs)

        def __del__(self) -> None:
            try:
                loop = _running_loop()
                if loop is not None and loop is self._loop and not self.is_closed:
                    loop.create_task(self.aclose())
            except Exception:  # noqa: BLE001 — shutting down
                pass

    return _LoopBound()
