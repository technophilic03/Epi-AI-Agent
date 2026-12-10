"""Best-effort, conversation-scoped estimates independent of budget reservations.

Only call metadata and estimated USD amounts are persisted. Provider usage is
never inferred from prompts, and unknown usage is reported as incomplete.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import json
import logging
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable
from uuid import uuid4

from langchain_core.messages import AIMessage

from utils.ai_budget import ModelPrice

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConversationModelPrice:
    input: str
    output: str
    cache_read: str | None = None
    cache_creation: str | None = None
    long_context_threshold: int | None = None
    long_input: str | None = None
    long_output: str | None = None
    long_cache_read: str | None = None
    long_cache_creation: str | None = None


def conversation_price_for(profile) -> ConversationModelPrice | None:
    """Select only reviewed regional/native or US geographic USD routes."""
    served = profile.served_model_id
    base = served.removeprefix("us.")
    if profile.provider != "bedrock" or profile.bedrock_region != "us-east-1":
        return None
    try:
        prices = json.loads((Path(__file__).resolve().parents[1] /
                             "config/conversation_cost_prices.json").read_text())
        row = prices["models"].get(base)
        if row is None or served not in {base, "us." + base}:
            return None
        return ConversationModelPrice(**row)
    except (OSError, ValueError, TypeError, KeyError):
        _LOGGER.warning("Conversation model pricing is unavailable")
        return None


def estimate_model_cost(price: ConversationModelPrice | ModelPrice | None,
                        usage: dict[str, Any]) -> Decimal | None:
    if price is None:
        return None
    counts = (usage.get("input_tokens"), usage.get("output_tokens"))
    if any(type(value) is not int or value < 0 for value in counts):
        return None
    details = usage.get("input_token_details") or {}
    if not isinstance(details, dict):
        return None
    read, creation = (details.get("cache_read", 0), details.get("cache_creation", 0))
    if any(type(value) is not int or value < 0 for value in (read, creation)):
        return None
    if creation + read > counts[0]:
        return None
    if isinstance(price, ModelPrice):
        return None if read or creation else price.cost(*counts)
    long = price.long_context_threshold is not None and counts[0] > price.long_context_threshold
    input_rate = price.long_input if long else price.input
    output_rate = price.long_output if long else price.output
    read_rate = price.long_cache_read if long else price.cache_read
    creation_rate = price.long_cache_creation if long else price.cache_creation
    if (input_rate is None or output_rate is None or (read and read_rate is None)
            or (creation and creation_rate is None)):
        return None
    try:
        rates = [Decimal(input_rate), Decimal(output_rate), Decimal(read_rate or "0"),
                 Decimal(creation_rate or "0")]
        if any(not rate.is_finite() or rate < 0 for rate in rates):
            return None
        return ((counts[0] - read - creation) * rates[0] + counts[1] * rates[1]
                + read * rates[2] + creation * rates[3]) / Decimal(1_000_000)
    except (ValueError, ArithmeticError):
        return None


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _summary(*, started: str | None = None, unavailable: bool = False) -> dict[str, Any]:
    return {
        'currency': 'USD', 'estimated_total_usd': None if unavailable else 0.0,
        'model_cost_usd': 0.0, 'embedding_cost_usd': 0.0, 'search_cost_usd': 0.0,
        'tracked_calls': 0, 'pending_calls': 0, 'unpriced_calls': 0,
        'is_partial': unavailable, 'tracking_started_at': started,
        'message': 'Cost information is unavailable.' if unavailable else None,
    }


class ConversationCostStore:
    def __init__(self, path: Path, *, now: Callable[[], str] = _now):
        self.path = Path(path)
        self.now = now
        self.tracking_started_at: str | None = None
        self._lost: set[tuple[str, str]] = set()
        self._lock = threading.Lock()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as connection:
                connection.execute('BEGIN IMMEDIATE')
                connection.execute('CREATE TABLE IF NOT EXISTS conversation_cost_metadata '
                                   '(key TEXT PRIMARY KEY, value TEXT NOT NULL)')
                connection.execute('INSERT OR IGNORE INTO conversation_cost_metadata VALUES (?, ?)',
                                   ('tracking_started_at', now()))
                self.tracking_started_at = connection.execute(
                    "SELECT value FROM conversation_cost_metadata WHERE key='tracking_started_at'").fetchone()[0]
                connection.execute('''CREATE TABLE IF NOT EXISTS conversation_ai_calls (
                    id TEXT PRIMARY KEY, owner_user_id TEXT NOT NULL, thread_id TEXT NOT NULL,
                    kind TEXT NOT NULL CHECK(kind IN ('model', 'embedding')),
                    model_id TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT,
                    cost_usd TEXT, status TEXT NOT NULL CHECK(status IN ('pending', 'priced', 'unknown'))
                )''')
                connection.execute('''CREATE TABLE IF NOT EXISTS conversation_search_calls (
                    id TEXT PRIMARY KEY, owner_user_id TEXT NOT NULL, thread_id TEXT NOT NULL,
                    kind TEXT NOT NULL CHECK(kind = 'search'),
                    model_id TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT,
                    cost_usd TEXT, status TEXT NOT NULL CHECK(status IN ('pending', 'priced', 'unknown'))
                )''')
                schema = connection.execute("SELECT sql FROM sqlite_master WHERE name='conversation_ai_calls'").fetchone()[0]
                if "'search'" in schema:
                    # Preserve even early candidate databases while restoring
                    # the old table contract for safe application rollback.
                    connection.execute("INSERT OR IGNORE INTO conversation_search_calls SELECT * FROM conversation_ai_calls WHERE kind='search'")
                    connection.execute('''CREATE TABLE conversation_ai_calls_search_migration (
                        id TEXT PRIMARY KEY, owner_user_id TEXT NOT NULL, thread_id TEXT NOT NULL,
                        kind TEXT NOT NULL CHECK(kind IN ('model', 'embedding')),
                        model_id TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT,
                        cost_usd TEXT, status TEXT NOT NULL CHECK(status IN ('pending', 'priced', 'unknown'))
                    )''')
                    connection.execute("INSERT INTO conversation_ai_calls_search_migration SELECT * FROM conversation_ai_calls WHERE kind!='search'")
                    connection.execute('DROP TABLE conversation_ai_calls')
                    connection.execute('ALTER TABLE conversation_ai_calls_search_migration RENAME TO conversation_ai_calls')
                connection.execute('CREATE TABLE IF NOT EXISTS conversation_cost_gaps '
                                   '(owner_user_id TEXT, thread_id TEXT, PRIMARY KEY(owner_user_id, thread_id))')
                connection.execute('CREATE INDEX IF NOT EXISTS conversation_ai_scope '
                                   'ON conversation_ai_calls(owner_user_id, thread_id)')
                connection.execute('CREATE INDEX IF NOT EXISTS conversation_search_scope '
                                   'ON conversation_search_calls(owner_user_id, thread_id)')
        except (OSError, sqlite3.Error):
            _LOGGER.warning('Conversation cost storage is unavailable')

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=1)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def tracker(self, owner_user_id: str, thread_id: str) -> ConversationCostTracker:
        if not owner_user_id or not thread_id:
            raise ValueError('Conversation cost tracking requires owner and thread')
        return ConversationCostTracker(self, owner_user_id, thread_id)

    def _lost_call(self, owner: str, thread: str):
        with self._lock:
            self._lost.add((owner, thread))
        _LOGGER.warning('Conversation cost recording is incomplete')

    def summary(self, owner_user_id: str, thread_id: str, *, has_prior_usage: bool = False) -> dict[str, Any]:
        result = _summary(started=self.tracking_started_at)
        try:
            with self._lock:
                lost = (owner_user_id, thread_id) in self._lost
            with self._connect() as connection:
                if lost:
                    connection.execute('INSERT OR IGNORE INTO conversation_cost_gaps VALUES (?, ?)',
                                       (owner_user_id, thread_id))
                gap = connection.execute('SELECT 1 FROM conversation_cost_gaps '
                    'WHERE owner_user_id=? AND thread_id=?', (owner_user_id, thread_id)).fetchone() is not None
                # Calls orphaned by a crash or expired worker are uncertain, not
                # perpetual updating indicators. Active workflows are <10 min.
                cutoff = (datetime.fromisoformat(self.now()) - timedelta(minutes=10)).isoformat()
                rows = []
                for table in ('conversation_ai_calls', 'conversation_search_calls'):
                    connection.execute(f"UPDATE {table} SET status='unknown', finished_at=? "
                        "WHERE owner_user_id=? AND thread_id=? AND status='pending' AND started_at < ?",
                        (self.now(), owner_user_id, thread_id, cutoff))
                    rows.extend(connection.execute(f'SELECT kind, cost_usd, status FROM {table} '
                        'WHERE owner_user_id=? AND thread_id=?', (owner_user_id, thread_id)).fetchall())
            totals = {'model': Decimal(0), 'embedding': Decimal(0), 'search': Decimal(0)}
            priced = 0
            for kind, cost, status in rows:
                if status == 'priced':
                    totals[kind] += Decimal(cost)
                    priced += 1
                elif status == 'pending':
                    result['pending_calls'] += 1
                else:
                    result['unpriced_calls'] += 1
            partial = bool(has_prior_usage or result['unpriced_calls'] or lost or gap)
            result.update(
                model_cost_usd=float(totals['model']), embedding_cost_usd=float(totals['embedding']),
                search_cost_usd=float(totals['search']),
                estimated_total_usd=(None if partial and not priced else float(sum(totals.values()))),
                tracked_calls=len(rows), is_partial=partial,
            )
            if has_prior_usage:
                result['message'] = 'Earlier usage predates cost tracking; this is a partial estimate.'
            elif partial:
                result['message'] = 'Some AI usage has no reported usage or reviewed price; this is a partial estimate.'
            return result
        except (OSError, sqlite3.Error, ValueError, ArithmeticError):
            _LOGGER.warning('Conversation cost summary is unavailable')
            return _summary(started=self.tracking_started_at, unavailable=True)


@dataclass(frozen=True)
class ConversationCostTracker:
    store: ConversationCostStore
    owner_user_id: str
    thread_id: str

    def start(self, kind: str, model_id: str) -> str | None:
        identifier = uuid4().hex
        table = 'conversation_search_calls' if kind == 'search' else 'conversation_ai_calls'
        try:
            with self.store._connect() as connection:
                connection.execute(f'INSERT INTO {table} '
                    '(id, owner_user_id, thread_id, kind, model_id, started_at, status) '
                    "VALUES (?, ?, ?, ?, ?, ?, 'pending')",
                    (identifier, self.owner_user_id, self.thread_id, kind, model_id, self.store.now()))
            return identifier
        except (OSError, sqlite3.Error):
            self.store._lost_call(self.owner_user_id, self.thread_id)
            return None

    def finish(self, identifier: str | None, cost_usd: Decimal | None):
        if identifier is None:
            return
        try:
            if cost_usd is not None and (not cost_usd.is_finite() or cost_usd < 0):
                cost_usd = None
            with self.store._connect() as connection:
                for table in ('conversation_ai_calls', 'conversation_search_calls'):
                    connection.execute(f'UPDATE {table} SET cost_usd=?, status=?, finished_at=? '
                        "WHERE id=? AND owner_user_id=? AND thread_id=? AND status='pending'",
                        (str(cost_usd) if cost_usd is not None else None,
                         'priced' if cost_usd is not None else 'unknown', self.store.now(), identifier,
                         self.owner_user_id, self.thread_id))
        except (OSError, sqlite3.Error, ValueError, ArithmeticError):
            self.store._lost_call(self.owner_user_id, self.thread_id)


@dataclass(frozen=True)
class MeteredModel:
    model: Any
    tracker: ConversationCostTracker
    model_id: str
    price: ConversationModelPrice | ModelPrice | None

    def bind_tools(self, tools, **kwargs):
        return replace(self, model=self.model.bind_tools(tools, **kwargs))

    def _cost(self, answer) -> Decimal | None:
        if not isinstance(answer, AIMessage):
            return None
        try:
            usage = answer.usage_metadata or {}
            input_tokens = usage.get("input_tokens")
            # Converse adapters normalize absent counters to zero. Every app
            # request has input, and generated content cannot have zero usage.
            if type(input_tokens) is not int or input_tokens <= 0:
                return None
            if usage.get("output_tokens") == 0 and (
                answer.content or answer.tool_calls or answer.invalid_tool_calls
            ):
                return None
            if self.model_id == "google.gemma-4-31b":
                from utils.bedrock_mantle import SDK_RETRY_COUNT_HEADER
                headers = answer.response_metadata.get("headers", {})
                if not isinstance(headers, dict) or headers.get(SDK_RETRY_COUNT_HEADER) != "0":
                    return None
            metadata = answer.response_metadata.get("ResponseMetadata", {})
            if not isinstance(metadata, dict):
                return None
            retries = metadata.get("RetryAttempts", 0)
            # A successful response reports usage for the final attempt only.
            # Earlier attempts may have incurred charges before being retried.
            if type(retries) is not int or retries != 0:
                return None
            return estimate_model_cost(self.price, answer.usage_metadata or {})
        except (ValueError, TypeError, ArithmeticError):
            _LOGGER.warning("Conversation model usage cannot be priced")
            return None

    def invoke(self, messages, config=None, **kwargs):
        identifier = self.tracker.start('model', self.model_id)
        cost = None
        try:
            answer = self.model.invoke(messages, config=config, **kwargs)
            cost = self._cost(answer)
            return answer
        finally:
            self.tracker.finish(identifier, cost)

    async def ainvoke(self, messages, config=None, **kwargs):
        identifier = self.tracker.start('model', self.model_id)
        cost = None
        try:
            answer = await self.model.ainvoke(messages, config=config, **kwargs)
            cost = self._cost(answer)
            return answer
        finally:
            self.tracker.finish(identifier, cost)


@dataclass(frozen=True)
class UnpricedEmbedding:
    """Expose an unknown charge for providers whose adapter omits usage."""
    model: Any
    tracker: ConversationCostTracker
    model_id: str

    def name(self):
        return self.model.name()

    def embed_query(self, input):
        return self._invoke(input, self.model.embed_query)

    def __call__(self, input):
        return self._invoke(input, self.model)

    def _invoke(self, input, dispatch):
        texts = [input] if isinstance(input, str) else list(input)
        if not texts:
            return []
        identifier = self.tracker.start('embedding', self.model_id)
        try:
            return dispatch(texts)
        finally:
            self.tracker.finish(identifier, None)
