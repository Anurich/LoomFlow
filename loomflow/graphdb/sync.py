"""Neo4j from code that isn't async.

:class:`~loomflow.graphdb.Neo4jGraph` and the stores built on it are
async. :class:`SyncNeo4jGraph` runs them on one background event loop
of its own, so plain threads can call them::

    from loomflow.graphdb import SyncNeo4jGraph

    with SyncNeo4jGraph("neo4j://localhost:7687", username="neo4j", password="...") as db:
        rows = db.query("MATCH (p:Person) RETURN p.name AS name", read_only=True)
        with db.transaction() as tx:
            tx.run("CREATE (:Order {id: $id})", {"id": 7})
            tx.run("MATCH (s:Stock {sku: $sku}) SET s.left = s.left - 1", {"sku": "a"})

        store = Neo4jVectorStore(embedder, graph=db.graph)
        hits = db.run(store.search("refund policy", k=4))

The driver belongs to that loop: everything built on ``db.graph`` must
be awaited through :meth:`SyncNeo4jGraph.run`, never on another loop.
Calls from any number of threads are safe; each blocks its own thread
until the result is back.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Coroutine, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, TypeVar

from ..core.errors import ConfigError
from ._cypher import GraphError, ServerInfo
from .neo4j import GraphSchema, GraphTransaction, Neo4jGraph

__all__ = ["SyncGraphTransaction", "SyncNeo4jGraph"]

_T = TypeVar("_T")


class SyncGraphTransaction:
    """An open write transaction (see :meth:`SyncNeo4jGraph.transaction`)."""

    def __init__(self, owner: SyncNeo4jGraph, tx: GraphTransaction) -> None:
        self._owner = owner
        self._tx = tx

    def run(
        self,
        cypher: str,
        params: Mapping[str, Any] | None = None,
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run one statement in the transaction; return its rows."""
        return self._owner.run(self._tx.run(cypher, params, limit=limit))


class SyncNeo4jGraph:
    """A :class:`~loomflow.graphdb.Neo4jGraph` for code that isn't async.

    Takes the same arguments as ``Neo4jGraph``, or an existing one as
    ``graph=`` (not yet used on another event loop). :meth:`close` (or
    leaving the ``with`` block) closes the graph and stops the loop.
    """

    def __init__(self, url: str | None = None, *, graph: Neo4jGraph | None = None, **kwargs: Any):
        if graph is not None and (url is not None or kwargs):
            raise ConfigError("pass either graph= or the Neo4jGraph arguments, not both")
        self.graph: Neo4jGraph = graph if graph is not None else Neo4jGraph(url, **kwargs)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="loomflow-neo4j", daemon=True
        )
        self._thread.start()
        self._closed = False

    # ---- running coroutines ------------------------------------------------

    def run(self, coro: Coroutine[Any, Any, _T], *, timeout: float | None = None) -> _T:  # noqa: ASYNC109 — a blocking wait
        """Run ``coro`` on the graph's loop and return its result,
        blocking the calling thread (at most ``timeout`` seconds, then
        the coroutine is cancelled and ``TimeoutError`` raised)."""
        problem: str | None = None
        if self._closed:
            problem = "this SyncNeo4jGraph is closed"
        elif threading.current_thread() is self._thread:
            problem = "called from the graph's own event loop: await the graph directly there"
        else:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                problem = (
                    "called from a running event loop, which it would block: "
                    "use Neo4jGraph and await it instead"
                )
        if problem is not None:
            coro.close()
            raise GraphError(problem)
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout)
        except TimeoutError:
            future.cancel()
            raise

    # ---- the graph ---------------------------------------------------------

    def verify(self) -> ServerInfo:
        """Connect, check the credentials and the server version."""
        return self.run(self.graph.verify())

    def query(
        self,
        cypher: str,
        params: Mapping[str, Any] | None = None,
        *,
        read_only: bool = False,
        timeout: float | None = None,  # noqa: ASYNC109 — the server-side limit
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """:meth:`Neo4jGraph.query`, blocking."""
        return self.run(
            self.graph.query(cypher, params, read_only=read_only, timeout=timeout, limit=limit)
        )

    def schema(self, *, refresh: bool = False) -> GraphSchema:
        """:meth:`Neo4jGraph.schema`, blocking."""
        return self.run(self.graph.schema(refresh=refresh))

    def schema_text(self, *, refresh: bool = False) -> str:
        """:meth:`Neo4jGraph.schema_text`, blocking."""
        return self.run(self.graph.schema_text(refresh=refresh))

    def add_triples(self, triples: Any, **kwargs: Any) -> dict[str, int]:
        """:meth:`Neo4jGraph.add_triples`, blocking."""
        return self.run(self.graph.add_triples(triples, **kwargs))

    @contextmanager
    def transaction(self, *, timeout: float | None = None) -> Iterator[SyncGraphTransaction]:  # noqa: ASYNC109 — the server-side limit
        """Several statements as one write transaction: committed when
        the block ends, rolled back if it raises
        (:meth:`Neo4jGraph.transaction`)."""
        manager = self.graph.transaction(timeout=timeout)
        tx = self.run(manager.__aenter__())
        try:
            yield SyncGraphTransaction(self, tx)
        except BaseException as exc:
            # Rolls back, then raises ``exc`` again (or what the
            # rollback raised).
            if not self.run(manager.__aexit__(type(exc), exc, exc.__traceback__)):
                raise
        else:
            self.run(manager.__aexit__(None, None, None))

    # ---- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        """Close the graph and stop the loop. Idempotent."""
        if self._closed:
            return
        try:
            self.run(self.graph.aclose())
        finally:
            self._closed = True
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5)
            if not self._loop.is_running():
                self._loop.close()

    def __enter__(self) -> SyncNeo4jGraph:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
