"""Which tool a name in a model's call really means (private).

Policies, hooks and approvals go by a tool's listed name and its
``destructive`` flag, but a host may answer to names it doesn't list:
an MCP registry lists ``delete_file`` and also runs
``fs__delete_file``. :func:`find_tool` gives such a call its listed
definition before anything is checked, and says when it can't tell, so
the caller can treat the call as destructive.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from enum import Enum
from typing import Any, Final

from .types import ToolDef


class _Unsure(Enum):
    UNSURE = "unsure"


UNSURE: Final = _Unsure.UNSURE
"""The host may run a tool under this name without having listed it."""

Found = ToolDef | None | _Unsure


async def find_tool(host: Any, name: str) -> Found:
    """The definition of the tool ``host`` runs for ``name`` (its
    ``name`` may differ), ``None`` when it has no such tool, or
    :data:`UNSURE`. Lists the tools again: a call may use one that an
    earlier call of the same reply added."""
    for tool in await host.list_tools():
        if tool.name == name:
            found: ToolDef = tool
            return found
    look = _own_lookup(host)
    return UNSURE if look is None else await look(name)


def _own_lookup(host: Any) -> Callable[[str], Awaitable[Found]] | None:
    """``host._find_tool``, if the class whose ``call`` runs is the one
    that defines it: a subclass or a proxy with a ``call`` of its own may
    take names that the inherited lookup doesn't know."""
    for cls in type(host).__mro__:
        if "call" in vars(cls):
            return host._find_tool if "_find_tool" in vars(cls) else None
    return None
