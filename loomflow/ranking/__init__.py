"""Ranking building blocks shared by memory recall and vector search.

* :mod:`~loomflow.ranking.bm25` — Okapi BM25 lexical scoring.
* :mod:`~loomflow.ranking.fusion` — Reciprocal Rank Fusion, and the
  ``alpha``-weighted fusion behind every ``search_hybrid``.
* :mod:`~loomflow.ranking.mmr` — Maximal Marginal Relevance, behind
  ``search(diversity=...)``.

Internal: not part of the public API yet, so names here may change
between releases.
"""
