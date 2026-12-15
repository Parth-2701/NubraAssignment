from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from app.errors import IdempotencyConflictError

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS idempotency_keys (
    key TEXT PRIMARY KEY,
    payload_hash TEXT NOT NULL,
    state TEXT NOT NULL,
    status_code INTEGER,
    body_json TEXT,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_idempotency_expires ON idempotency_keys (expires_at);
"""


def hash_payload(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class IdempotencyStore:
    def __init__(self, path: Path | None = None, ttl_s: float = 3600.0):
        self.path = path
        self.ttl_s = ttl_s
        self._thread_lock = threading.Lock()
        self._events: dict[str, asyncio.Event] = {}
        if path is None:
            self._conn = sqlite3.connect(":memory:", timeout=30.0, isolation_level=None, check_same_thread=False)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(path), timeout=30.0, isolation_level=None, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=30000;")
        with self._thread_lock:
            self._conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        with self._thread_lock:
            self._conn.close()

    async def acquire_or_replay(self, key: str, payload_hash: str) -> tuple[str, int, dict[str, Any] | None]:
        while True:
            action, status, body, event = self._try_begin(key, payload_hash)
            if action in ("execute", "replay"):
                return action, status, body
            if event is not None:
                await event.wait()
            else:
                await asyncio.sleep(0.05)

    def _try_begin(self, key: str, payload_hash: str) -> tuple[str, int, dict[str, Any] | None, asyncio.Event | None]:
        now = time.time()
        with self._thread_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("DELETE FROM idempotency_keys WHERE expires_at <= ?", (now,))
                row = self._conn.execute(
                    "SELECT payload_hash, state, status_code, body_json FROM idempotency_keys WHERE key = ?",
                    (key,),
                ).fetchone()
                if row is not None:
                    existing_hash, state, status_code, body_json = row
                    if existing_hash != payload_hash:
                        self._conn.execute("ROLLBACK")
                        raise IdempotencyConflictError("Idempotency-Key reused with a different request payload")
                    if state == "done" and status_code is not None and body_json is not None:
                        self._conn.execute("COMMIT")
                        return "replay", int(status_code), json.loads(body_json), None
                    event = self._events.get(key)
                    self._conn.execute("COMMIT")
                    return "wait", 0, None, event

                self._conn.execute(
                    """
                    INSERT INTO idempotency_keys (key, payload_hash, state, status_code, body_json, created_at, expires_at)
                    VALUES (?, ?, 'in_progress', NULL, NULL, ?, ?)
                    """,
                    (key, payload_hash, now, now + self.ttl_s),
                )
                self._events[key] = asyncio.Event()
                self._conn.execute("COMMIT")
                return "execute", 0, None, None
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def complete(self, key: str, status_code: int, body: dict[str, Any]) -> None:
        now = time.time()
        with self._thread_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            self._conn.execute(
                """
                UPDATE idempotency_keys
                SET state = 'done', status_code = ?, body_json = ?, expires_at = ?
                WHERE key = ?
                """,
                (status_code, json.dumps(body, ensure_ascii=False), now + self.ttl_s, key),
            )
            self._conn.execute("COMMIT")
            event = self._events.pop(key, None)
        if event is not None:
            event.set()

    def abort(self, key: str) -> None:
        with self._thread_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            self._conn.execute("DELETE FROM idempotency_keys WHERE key = ? AND state = 'in_progress'", (key,))
            self._conn.execute("COMMIT")
            event = self._events.pop(key, None)
        if event is not None:
            event.set()