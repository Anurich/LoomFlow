"""What Studio keeps of a run's text, and what it leaves out.

Everything recorded passes through :class:`Content` first. It applies
the ``redact`` function and ``capture_content``, cuts very long text,
and turns values into plain JSON data. Nothing here raises: recording
must never break a run, so what can't be handled is replaced by a
short note saying so, never by the original text.

What each setting hides is described in :func:`loomflow.studio.enable`.
"""

from __future__ import annotations

import math
import os
import re
import traceback
from collections.abc import Callable, Mapping, Sequence
from typing import Any

MAX_TEXT = 32_000
"""Characters kept of any one string (a prompt, a reply, a tool result)."""
MAX_MESSAGES = 60
"""Messages kept per model call: the first ones (the system prompt and
the user's first message) and the most recent."""
MAX_HEAD = 10
"""Of those, at most this many from the start of the conversation."""

REDACT_FAILED = "[not recorded: the redact function failed]"
UNREADABLE = "[not recorded: the value could not be read]"

# Ids loomflow makes itself. A redact function may take one for a phone
# or card number, which would break the link between a session's runs.
_OWN_ID = re.compile(r"(?:sess|wf_session|eval|run)_[0-9A-Za-z]{26}")
_HERE = os.path.dirname(__file__)
_ERROR_TYPE = re.compile(r"[A-Za-z_][\w.]*")

# Step attributes that hold names and settings, not text from a run.
_PLAIN_ATTRIBUTES = frozenset({
    "model", "tool", "step", "call_id", "architecture", "pattern", "workflow", "error.type", "purpose",
    "loom.permission", "loom.approval", "fingerprint", "agent_key", "run_id",
})


def clean(text: str) -> str:
    """``text`` without the half characters (lone surrogates) that
    neither SQLite nor a web page can encode."""
    if text.isascii():
        return text
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def plain(value: Any, depth: int = 0) -> Any:
    """``value`` as data JSON and SQLite accept, whatever it was. The
    last resort for a record that couldn't be written as it is."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return clean(str(value))
    if isinstance(value, int):
        return int(value) if -(2**63) <= value < 2**63 else float(value) if abs(value) < 1e300 else str(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if depth < 20:
        if isinstance(value, Mapping):
            return {clean(_str(k)): plain(v, depth + 1) for k, v in list(value.items())}
        if isinstance(value, list | tuple | set | frozenset):
            return [plain(v, depth + 1) for v in list(value)]
    return clean(_str(value))


def _str(value: Any) -> str:
    try:
        return str(value)
    except Exception:  # noqa: BLE001 — a value's own __str__ may fail
        return UNREADABLE


def _shorten(text: str, *, tail: bool = False) -> str:
    if len(text) <= MAX_TEXT:
        return text
    more = len(text) - MAX_TEXT
    if tail:
        return f"[{more} more characters] …{text[-MAX_TEXT:]}"
    return f"{text[:MAX_TEXT]}… [{more} more characters]"


class Content:
    """Applies one recorder's content settings. Each trace has its own,
    which remembers what it has already processed: a model call sends
    the whole conversation again, and it is redacted only once."""

    def __init__(
        self,
        *,
        capture: bool,
        redact: Callable[[str], str] | None,
        warn: Callable[[str, str], None],
    ) -> None:
        self.capture = capture
        self.redact = redact
        self._warn = warn
        self._texts: dict[str, str] = {}
        self._messages: dict[int, tuple[Any, dict[str, Any]]] = {}

    # ---- text ----------------------------------------------------------

    def text(self, value: Any) -> str | None:
        """A run's own text (a prompt, a reply): redacted and cut, or
        ``None`` when content isn't captured."""
        return self.label(value) if self.capture else None

    def label(self, value: Any, *, tail: bool = False) -> str | None:
        """Text you give Studio yourself (a tag, a comment, an id):
        redacted, but kept when content isn't captured."""
        if value is None:
            return None
        text = value if isinstance(value, str) else _str(value)
        if self.redact is not None and text:
            text = self._redacted(text)
        return _shorten(clean(text), tail=tail)

    def _redacted(self, text: str) -> str:
        known = self._texts.get(text)
        if known is not None:
            return known
        assert self.redact is not None
        try:
            out = self.redact(text)
            if not isinstance(out, str):
                raise TypeError(f"it returned {type(out).__name__}, not a string")
        except Exception as exc:  # noqa: BLE001 — the user's function
            # The exception's message may quote the text: name its type.
            detail = str(exc) if isinstance(exc, TypeError) and "not a string" in str(exc) else type(exc).__name__
            self._warn(
                "redact",
                f"Studio's redact function failed ({detail}); storing a placeholder instead of the text.",
            )
            return REDACT_FAILED
        if len(self._texts) >= 2000:
            self._texts.clear()
        self._texts[text] = out
        return out

    def session(self, value: Any) -> str | None:
        """A session id: yours is redacted, one loomflow made is not."""
        if value is None or self.redact is None or _OWN_ID.fullmatch(_str(value)):
            return None if value is None else clean(_str(value))
        return self.label(value)

    # ---- errors --------------------------------------------------------

    def error(self, exc: BaseException) -> str:
        """``Type: message``, or only the type when content isn't
        captured (messages often quote the input)."""
        name = type(exc).__name__
        if not self.capture:
            return name
        message = self.label(_str(exc))
        return f"{name}: {message}" if message else name

    def error_text(self, error: Any) -> str | None:
        """An error that is text already, treated like :meth:`error`."""
        if error is None or self.capture:
            return self.label(error)
        found = _ERROR_TYPE.match(_str(error))
        return found[0] if found is not None else "error"

    def traceback(self, exc: BaseException) -> str | None:
        """The formatted traceback (its end, if it is very long)."""
        if not self.capture:
            return None
        try:
            tb = exc.__traceback__
            while tb is not None and tb.tb_frame.f_code.co_filename.startswith(_HERE):
                tb = tb.tb_next  # the recorder's own frame around the step
            text = "".join(traceback.format_exception(type(exc), exc, tb))
        except Exception:  # noqa: BLE001 — an exception's own __str__ may fail
            return None
        return self.label(text, tail=True)

    # ---- data ----------------------------------------------------------

    def data(self, value: Any) -> Any:
        """A JSON-safe copy of ``value`` with its text, keys included,
        kept as :meth:`text` keeps it."""
        return self.labels(value) if self.capture else None

    def labels(self, value: Any) -> Any:
        """:meth:`data` for what is kept when content isn't captured."""
        try:
            return self._data(value, 0)
        except Exception:  # noqa: BLE001 — a mapping or model may fail when read
            return UNREADABLE

    def _data(self, value: Any, depth: int) -> Any:
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, str):
            return self.label(value)
        if isinstance(value, int | float):
            if self.redact is not None:
                shown = str(value)
                kept = self.label(shown)
                if kept != shown:
                    return kept
            return value if isinstance(value, int) or math.isfinite(value) else str(value)
        if depth >= 6:
            return self.label(repr(value))
        if isinstance(value, Mapping):
            out: dict[str, Any] = {}
            for key, item in list(value.items())[:200]:
                name = self.label(_str(key)) or ""
                if name in out:  # two keys redacted to the same text
                    name = f"{name} ({len(out) + 1})"
                out[name] = self._data(item, depth + 1)
            return out
        if isinstance(value, list | tuple | set | frozenset):
            return [self._data(v, depth + 1) for v in list(value)[:200]]
        dump = getattr(value, "model_dump", None)
        if callable(dump):
            try:
                return self._data(dump(mode="json"), depth + 1)
            except Exception:  # noqa: BLE001
                pass
        return self.label(value)

    def attributes(self, attrs: Mapping[str, Any]) -> dict[str, Any]:
        """A step's attributes. Names and numbers are kept; free text
        among them is treated like the rest."""
        out = {k: v for k, v in attrs.items() if v is not None}
        if not self.capture:
            out.pop("loom.permission.reason", None)
        if self.redact is None:
            return out
        for key, value in out.items():
            if key in ("session_id", "gen_ai.conversation.id"):
                out[key] = self.session(value)
            elif key not in _PLAIN_ATTRIBUTES and not key.startswith("gen_ai."):
                out[key] = self.labels(value)
        return out

    # ---- messages ------------------------------------------------------

    def messages(self, messages: Sequence[Any]) -> dict[str, Any]:
        """The ``messages`` of a model call, and how many there were. In
        a long conversation the middle is left out: ``messages_omitted``
        of them, after the first ``messages_head``."""
        sent = list(messages)
        total = len(sent)
        if total <= MAX_MESSAGES:
            return {"messages": [self.message(m) for m in sent], "messages_total": total}
        head = 0
        while head < MAX_HEAD - 1 and _role(sent[head]) == "system":
            head += 1
        if _role(sent[head]) == "user":
            head += 1
        kept = [*sent[:head], *sent[total - (MAX_MESSAGES - head):]]
        return {
            "messages": [self.message(m) for m in kept],
            "messages_total": total,
            "messages_omitted": total - len(kept),
            "messages_head": head,
        }

    def message(self, message: Any) -> dict[str, Any]:
        known = self._messages.get(id(message))
        if known is not None and known[0] is message:
            return known[1]
        out: dict[str, Any] = {
            "role": _role(message),
            "content": self.text(getattr(message, "content", None)),
        }
        if getattr(message, "tool_call_id", None):
            out["tool_call_id"] = message.tool_call_id
        if getattr(message, "name", None):
            out["name"] = self.label(message.name)
        calls = getattr(message, "tool_calls", ()) or ()
        if calls:
            out["tool_calls"] = self.calls(calls)
        images = getattr(message, "images", ()) or ()
        if images:
            out["images"] = len(images)
        if len(self._messages) >= 5000:
            self._messages.clear()
        self._messages[id(message)] = (message, out)
        return out

    def calls(self, calls: Sequence[Any]) -> list[dict[str, Any]]:
        """Tool calls a model asked for."""
        return [
            {"tool": getattr(c, "tool", None), "args": self.data(getattr(c, "args", None))}
            for c in calls
        ]


def _role(message: Any) -> Any:
    role = getattr(message, "role", None)
    return getattr(role, "value", role)
