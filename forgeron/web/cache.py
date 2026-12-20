"""Cache disque (SQLite) des requêtes web : économise le réseau et les quotas d'API."""

from __future__ import annotations

import hashlib
import sqlite3
import time
from pathlib import Path


class WebCache:
    def __init__(self, path: Path | None):
        self.path = path
        self._db: sqlite3.Connection | None = None
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                self._db = sqlite3.connect(str(path), timeout=5, check_same_thread=False)
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, url TEXT, status INTEGER,"
                    " content_type TEXT, body TEXT, created REAL)"
                )
                self._db.commit()
            except sqlite3.Error:
                self._db = None

    @staticmethod
    def make_key(*parts: object) -> str:
        h = hashlib.sha256()
        for p in parts:
            h.update(repr(p).encode("utf-8", "replace"))
            h.update(b"\x00")
        return h.hexdigest()

    def get(self, key: str, ttl_seconds: float) -> tuple[str, int, str, str] | None:
        if self._db is None or ttl_seconds <= 0:
            return None
        try:
            row = self._db.execute(
                "SELECT url, status, content_type, body, created FROM cache WHERE key = ?", (key,)
            ).fetchone()
        except sqlite3.Error:
            return None
        if not row or time.time() - row[4] > ttl_seconds:
            return None
        return row[0], row[1], row[2], row[3]

    def set(self, key: str, url: str, status: int, content_type: str, body: str) -> None:
        if self._db is None:
            return
        try:
            self._db.execute(
                "INSERT OR REPLACE INTO cache (key, url, status, content_type, body, created) VALUES (?, ?, ?, ?, ?, ?)",
                (key, url, status, content_type, body, time.time()),
            )
            self._db.commit()
        except sqlite3.Error:
            pass

    def clear(self) -> int:
        if self._db is None:
            return 0
        cur = self._db.execute("DELETE FROM cache")
        self._db.commit()
        return cur.rowcount

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None
