"""The web app's one script, served from the app itself. Every page works
without it: it only saves reloading (a run that is still going) and adds
keyboard shortcuts. It never builds HTML from recorded text."""

from __future__ import annotations

_RUNS = ""

_TRY = ""

JS = _RUNS + _TRY
