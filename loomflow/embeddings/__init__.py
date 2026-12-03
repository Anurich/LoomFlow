"""Embeddings: turning text into vectors.

One place for everything that does it, whoever needs it: memory
(semantic recall), vector stores (RAG search), semantic chunking and
the Neo4j stores all take an :class:`Embedder`::

    from loomflow.embeddings import OpenAIEmbedder
    from loomflow.vectorstore import InMemoryVectorStore

    store = InMemoryVectorStore(embedder=OpenAIEmbedder())

Embedders:

* :class:`HashEmbedder` — deterministic, no key, no network. For tests
  and development: it matches identical text, not meaning.
* :class:`OpenAIEmbedder` / :class:`VoyageEmbedder` /
  :class:`CohereEmbedder` — real semantic embeddings, batched into
  provider-sized requests.
* Your own: anything with ``async embed(text)`` and
  ``async embed_batch(texts)`` (the :class:`Embedder` protocol).

:func:`resolve_embedder` picks one by name (``"openai"``) or from the
environment (``LOOMFLOW_EMBEDDER``, then ``OPENAI_API_KEY``).
:class:`EmbedderMismatchError` is raised when stored vectors meet a
different embedder than the one that wrote them.
"""

from ..core.protocols import Embedder
from .cohere import CohereEmbedder
from .hash import HashEmbedder
from .mismatch import EmbedderMismatchError
from .openai import OpenAIEmbedder
from .resolver import resolve_embedder
from .voyage import VoyageEmbedder

__all__ = [
    "CohereEmbedder",
    "Embedder",
    "EmbedderMismatchError",
    "HashEmbedder",
    "OpenAIEmbedder",
    "VoyageEmbedder",
    "resolve_embedder",
]
