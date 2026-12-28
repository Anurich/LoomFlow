"""Small SQL helpers the store's writes and queries share."""

from __future__ import annotations

import json
import sqlite3
from typing import Any


def _dumps(value: Any) -> str | None:
    return None if value is None else json.dumps(value, default=str, separators=(",", ":"))


def _loads(text: str | None) -> Any:
    return None if text is None else json.loads(text)


def _meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return None if row is None else str(row[0])


def _set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    # A file an older loomflow wrote lacks the newer tables until a
    # writer opens it; the read-only web app mustn't fail on that.
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (name,)).fetchone() is not None


def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    """Whether ``table`` has ``column``: a file an older version wrote,
    opened read-only, lacks the newer ones."""
    return any(r[1] == column for r in conn.execute(f"PRAGMA table_info({table})"))


def _fts_query(text: str) -> str | None:
    """``text`` as an FTS5 query: every word has to appear, matching
    the start of a word (``refund`` finds "refunded")."""
    terms = [t for t in text.split() if any(c.isalnum() for c in t)]
    if not terms:
        return None
    return " ".join('"' + t.replace('"', '""') + '"*' for t in terms)
