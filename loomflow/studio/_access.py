"""Studio's one shared token: a login form, then a cookie.

A Studio that listens beyond this computer shows prompts, replies and
tool payloads, and with ``agents=`` runs agents on your keys, so it can
be given a token (``loom studio --token``, ``LOOMFLOW_STUDIO_TOKEN``,
``create_app(access_token=)``). The browser sends it once; from then on
an ``HttpOnly``, ``SameSite=Strict`` cookie with a random session id
stands for it, until it's 12 hours old or Studio stops.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ._html import e

TOKEN_ENV = "LOOMFLOW_STUDIO_TOKEN"
MIN_LENGTH = 12
SESSION_SECONDS = 12 * 3600
FREE_TRIES = 3
"""Wrong tokens an address may send before it has to wait."""
MAX_WAIT = 60.0
_MAX_KEPT = 1000


def _digest(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).digest()


@dataclass
class Access:
    """Who may use the app. ``now`` is a parameter only for tests."""

    token: str
    _sessions: dict[str, float] = field(default_factory=dict, repr=False)
    # address -> (wrong tries, the time it may try again)
    _wrong: dict[str, tuple[int, float]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if len(self.token) < MIN_LENGTH:
            raise ValueError(
                f"the Studio token needs at least {MIN_LENGTH} characters: it is all that keeps others out. "
                'Make one with: python -c "import secrets; print(secrets.token_urlsafe())"'
            )

    def allows(self, headers: Mapping[str, str], cookie: str) -> bool:
        """Whether the request's cookie is a session of ours."""
        # By hand: ``http.cookies`` gives up at the first value it doesn't
        # like, and another app on this host may have set one.
        for part in headers.get("cookie", "").split(";"):
            name, _, value = part.strip().partition("=")
            if name != cookie:
                continue
            ends = self._sessions.get(hashlib.sha256(value.encode("utf-8", "replace")).hexdigest())
            if ends is not None and ends > time.monotonic():
                return True
        return False

    def wait(self, address: str) -> float:
        """Seconds until ``address`` may try a token again."""
        return max(self._wrong.get(address, (0, 0.0))[1] - time.monotonic(), 0.0)

    def enter(self, address: str, given: str) -> str | None:
        """A new session id for the right token, else ``None``."""
        if not hmac.compare_digest(_digest(given), _digest(self.token)):
            tries = self._wrong.pop(address, (0, 0.0))[0] + 1
            pause = min(2.0 ** (tries - FREE_TRIES), MAX_WAIT) if tries >= FREE_TRIES else 0.0
            self._wrong[address] = (tries, time.monotonic() + pause)
            _trim(self._wrong)
            return None
        self._wrong.pop(address, None)
        session = secrets.token_urlsafe(32)
        # Only a digest is kept, so looking one up tells nothing by its timing.
        self._sessions[hashlib.sha256(session.encode()).hexdigest()] = time.monotonic() + SESSION_SECONDS
        _trim(self._sessions)
        return session


def _trim(kept: dict[str, Any]) -> None:
    while len(kept) > _MAX_KEPT:
        del kept[next(iter(kept))]


def cookie_name(port: Any) -> str:
    """Cookies don't tell ports apart, and two Studios may share a host."""
    return f"loomflow_studio_{port}" if isinstance(port, int) else "loomflow_studio"


def set_cookie(name: str, session: str, *, path: str, secure: bool) -> bytes:
    return (f"{name}={session}; Path={path or '/'}; Max-Age={SESSION_SECONDS}; HttpOnly; SameSite=Strict"
            f"{'; Secure' if secure else ''}").encode("latin-1")


def safe_next(path: str) -> str:
    """A page of this app to go on to: never another site."""
    if not path.startswith("/") or path.startswith("//") or "\\" in path or not path.isprintable():
        return "/traces"
    return path


def login_page(next_path: str, *, error: str | None = None) -> str:
    problem = f'<div class="notice" role="alert">{e(error)}</div>' if error else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Log in · Loomflow Studio</title><link rel="stylesheet" href="/static/studio.css"></head>
<body><main class="try-login"><h1>Loomflow Studio</h1>
<p class="lede">This Studio needs its token: the one it was started with.</p>{problem}
<form class="stack" method="post" action="/login"><input type="hidden" name="next" value="{e(next_path)}">
<label for="l-token">Token</label>
<input id="l-token" type="password" name="access" autocomplete="current-password" required autofocus>
<div><button class="btn primary" type="submit">Log in</button></div>
<p class="hint">It's the <span class="mono">--token</span> or <span class="mono">{TOKEN_ENV}</span> of the
<span class="mono">loom studio</span> command.</p></form></main></body></html>"""
