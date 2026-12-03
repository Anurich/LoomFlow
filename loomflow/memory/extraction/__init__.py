"""Learning facts from conversations.

* :class:`Consolidator` — asks a model to pull ``(subject, predicate,
  object)`` facts out of episodes and stores them.
* :class:`AutoExtractMemory` — wraps a memory so every remembered
  episode is consolidated in the background.
* :class:`ConsolidationWorker` — consolidates on a timer instead.
"""

from .auto_extract import AutoExtractMemory
from .consolidator import Consolidator
from .worker import ConsolidationWorker

__all__ = ["AutoExtractMemory", "ConsolidationWorker", "Consolidator"]
