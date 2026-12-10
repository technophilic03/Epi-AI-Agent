"""Shared NCBI pacing and bounded caches of public bibliographic records."""
from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
import time
from typing import Any

import httpx

_LOGGER = logging.getLogger(__name__)


class PubMedCoordinationError(RuntimeError):
    pass


class PubMedCoordinator:
    def __init__(self, path: Path, *, request=httpx.get, monotonic=time.monotonic,
                 sleep=time.sleep, clock=time.time):
        self.path = Path(path)
        self.rate_path = self.path.with_suffix('.rate')
        self._request = request
        self.monotonic, self.sleep, self.clock = monotonic, sleep, clock
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(self.path, timeout=2) as connection:
                connection.execute('''CREATE TABLE IF NOT EXISTS records (
                    scope TEXT NOT NULL, key_hash TEXT NOT NULL, expires_at REAL NOT NULL,
                    payload TEXT NOT NULL, PRIMARY KEY(scope, key_hash))''')
        except (OSError, sqlite3.Error):
            _LOGGER.warning('PubMed cache storage is unavailable; retrieval will remain rate limited.')

    def request(self, url, **kwargs):
        deadline = self.monotonic() + 10
        try:
            descriptor = os.open(self.rate_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            with os.fdopen(descriptor, 'r+', encoding='ascii') as state:
                while True:
                    try:
                        fcntl.flock(state.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if self.monotonic() >= deadline:
                            raise PubMedCoordinationError('PubMed is busy; try the request again later.')
                        self.sleep(min(0.05, max(0, deadline - self.monotonic())))
                # Hold the lock through HTTP completion: another client cannot
                # dispatch while a delayed or failed request is still running.
                previous = state.read(64).strip()
                now = self.monotonic()
                if previous:
                    last = float(previous)
                    if not math.isfinite(last) or last < 0:
                        raise ValueError('invalid pacing state')
                    # A lower monotonic value denotes a machine reboot.
                    delay = max(0, last + 0.35 - now) if last <= now else 0
                    if now + delay > deadline:
                        raise PubMedCoordinationError('PubMed is busy; try the request again later.')
                    if delay:
                        self.sleep(delay)
                else:
                    # Empty state may be a first request or an interrupted
                    # write. Both cases must wait conservatively.
                    self.sleep(0.35)
                state.seek(0)
                state.truncate()
                state.write(repr(self.monotonic()))
                state.flush()
                os.fsync(state.fileno())
                try:
                    return self._request(url, **kwargs)
                finally:
                    # Pace from completion as well: a pause during fsync or
                    # network dispatch must not leave a stale start timestamp.
                    state.seek(0)
                    state.truncate()
                    state.write(repr(self.monotonic()))
                    state.flush()
                    os.fsync(state.fileno())
        except (OSError, ValueError):
            raise PubMedCoordinationError('PubMed request coordination is unavailable; try again later.') from None

    @staticmethod
    def _key(key):
        return hashlib.sha256(json.dumps(key, ensure_ascii=True, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    def get_record(self, scope: str, key: Any):
        try:
            with sqlite3.connect(self.path, timeout=2) as connection:
                row = connection.execute('SELECT payload FROM records WHERE scope=? AND key_hash=? AND expires_at>?',
                    (scope, self._key(key), self.clock())).fetchone()
            return json.loads(row[0]) if row else None
        except (OSError, sqlite3.Error, ValueError):
            return None

    def put_record(self, scope: str, key: Any, value: Any, ttl: float):
        try:
            payload = json.dumps(value, ensure_ascii=False, allow_nan=False)
            if len(payload.encode()) > 128 * 1024:
                return
            now = self.clock()
            with sqlite3.connect(self.path, timeout=2) as connection:
                connection.execute('DELETE FROM records WHERE expires_at<=?', (now,))
                connection.execute('INSERT OR REPLACE INTO records VALUES (?, ?, ?, ?)',
                    (scope, self._key(key), now + ttl, payload))
                count = connection.execute('SELECT COUNT(*) FROM records').fetchone()[0]
                if count > 1000:
                    connection.execute('DELETE FROM records WHERE rowid IN (SELECT rowid FROM records ORDER BY expires_at LIMIT ?)',
                        (count - 1000,))
        except (OSError, sqlite3.Error, ValueError, TypeError):
            _LOGGER.warning('PubMed could not cache a public record.')
