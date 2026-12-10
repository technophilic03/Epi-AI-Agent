"""Conservative, persistent shared daily AI allowance."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
import json
import sqlite3
from typing import Any, Callable
from uuid import uuid4
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage

MICRODOLLARS = Decimal(1_000_000)
NEW_YORK = ZoneInfo("America/New_York")


class BudgetExceeded(RuntimeError):
    pass


class BudgetUnavailable(RuntimeError):
    pass


def _units(value: Any, *, upward: bool = True) -> int:
    try:
        amount = Decimal(str(value))
        if not amount.is_finite() or amount < 0:
            raise ValueError("AI budget amounts must be finite and nonnegative")
        return int((amount * MICRODOLLARS).to_integral_value(
            rounding=ROUND_CEILING if upward else ROUND_FLOOR))
    except (InvalidOperation, TypeError) as error:
        raise ValueError("Invalid AI budget amount") from error


class BudgetLedger:
    def __init__(self, path: Path, *, daily_limit_usd: Any = "20",
                 exempt_user_ids=(), now: Callable[[], datetime] | None = None):
        self.path = Path(path)
        self.limit = _units(daily_limit_usd, upward=False)
        if self.limit <= 0:
            raise ValueError("Daily AI budget must be positive")
        self.exempt_user_ids = frozenset(exempt_user_ids)
        self.now = now or (lambda: datetime.now(UTC))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS daily_ai_reservations (
                    id TEXT PRIMARY KEY, day TEXT NOT NULL, owner_user_id TEXT NOT NULL,
                    model_id TEXT NOT NULL, reserved INTEGER NOT NULL CHECK(reserved > 0),
                    charged INTEGER NOT NULL CHECK(charged >= 0),
                    settled INTEGER NOT NULL DEFAULT 0 CHECK(settled IN (0, 1))
                )
            """)
            connection.execute("CREATE INDEX IF NOT EXISTS ai_budget_day ON daily_ai_reservations(day)")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def _day(self) -> str:
        current = self.now()
        if current.tzinfo is None:
            raise ValueError("AI budget clock must be timezone aware")
        return current.astimezone(NEW_YORK).date().isoformat()

    def is_exempt(self, owner_user_id: str) -> bool:
        return owner_user_id in self.exempt_user_ids

    def reserve(self, owner_user_id: str, model_id: str, upper_cost_usd: Any) -> str | None:
        if not owner_user_id:
            raise BudgetUnavailable("AI usage has no authenticated owner")
        if self.is_exempt(owner_user_id):
            return None
        amount = _units(upper_cost_usd)
        if amount <= 0:
            raise ValueError("AI reservation must be positive")
        identifier = uuid4().hex
        day = self._day()
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                used = connection.execute(
                    "SELECT COALESCE(SUM(charged), 0) FROM daily_ai_reservations WHERE day = ?",
                    (day,)).fetchone()[0]
                if used + amount > self.limit:
                    raise BudgetExceeded(
                        "The shared daily AI allowance is exhausted or reserved by active work. "
                        "Try again after active work finishes or after midnight New York time.")
                connection.execute(
                    "INSERT INTO daily_ai_reservations(id, day, owner_user_id, model_id, reserved, charged) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (identifier, day, owner_user_id, model_id, amount, amount))
        except sqlite3.Error as error:
            raise BudgetUnavailable("AI budget accounting is unavailable; no new paid call was started") from error
        return identifier

    def settle(self, identifier: str | None, actual_cost_usd: Any) -> None:
        if identifier is None:
            return
        amount = _units(actual_cost_usd)
        exceeded = False
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT reserved, settled FROM daily_ai_reservations WHERE id = ?",
                    (identifier,)).fetchone()
                if row is None:
                    raise BudgetUnavailable("AI usage reservation is missing")
                if row[1]:
                    return
                exceeded = amount > row[0]
                connection.execute(
                    "UPDATE daily_ai_reservations SET charged = ?, settled = 1 WHERE id = ?",
                    (self.limit if exceeded else amount, identifier))
        except sqlite3.Error as error:
            raise BudgetUnavailable("AI usage settlement is unavailable; reservation retained") from error
        if exceeded:
            raise BudgetUnavailable("AI usage exceeded its reviewed bound; paid access is stopped for today")

    def spent_today(self) -> Decimal:
        with self._connect() as connection:
            value = connection.execute(
                "SELECT COALESCE(SUM(charged), 0) FROM daily_ai_reservations WHERE day = ?",
                (self._day(),)).fetchone()[0]
        return Decimal(value) / MICRODOLLARS


@dataclass(frozen=True)
class ModelPrice:
    input_usd_per_million: Any
    output_usd_per_million: Any
    context_tokens: int

    def __post_init__(self):
        for name in ("input_usd_per_million", "output_usd_per_million"):
            value = Decimal(str(getattr(self, name)))
            if not value.is_finite() or value < 0:
                raise ValueError("Invalid reviewed model price")
            object.__setattr__(self, name, value)
        if type(self.context_tokens) is not int or self.context_tokens <= 0:
            raise ValueError("Invalid model context bound")

    def cost(self, input_tokens: int, output_tokens: int) -> Decimal:
        if any(type(value) is not int or value < 0 for value in (input_tokens, output_tokens)):
            raise ValueError("Invalid model token count")
        return (input_tokens * self.input_usd_per_million +
                output_tokens * self.output_usd_per_million) / MICRODOLLARS


@dataclass(frozen=True)
class BudgetPolicy:
    daily_limit_usd: Decimal
    exempt_user_ids: frozenset[str]
    models: dict[str, ModelPrice]

    def price_for(self, profile) -> ModelPrice:
        served = profile.served_model_id
        # Only reviewed native and geographic US targets. Arbitrary inference
        # profiles, provisioned routes, and other regions need a price review.
        base = served.removeprefix("us.")
        if (profile.provider != "bedrock" or profile.bedrock_region != "us-east-1"
                or served not in {base, "us." + base} or base not in self.models):
            raise BudgetUnavailable("This model route has no reviewed daily-budget price")
        return self.models[base]


def load_budget_policy(environ, *, auth_mode: str) -> BudgetPolicy | None:
    enabled = environ.get("REPORT_AGENT_AI_BUDGET_ENABLED", "true" if auth_mode == "cognito" else "false")
    if enabled not in {"true", "false"}:
        raise ValueError("REPORT_AGENT_AI_BUDGET_ENABLED must be true or false")
    if enabled == "false":
        if auth_mode == "cognito":
            raise ValueError("Hosted daily AI budget cannot be disabled")
        return None
    path = Path(environ.get("REPORT_AGENT_AI_BUDGET_POLICY_PATH") or
                Path(__file__).resolve().parents[1] / "config" / "daily_ai_budget.json")
    data = json.loads(path.read_text())
    if data["timezone"] != "America/New_York":
        raise ValueError("Unsupported daily AI budget timezone")
    limit = Decimal(data["daily_limit_usd"])
    if not limit.is_finite() or limit <= 0:
        raise ValueError("Invalid daily AI budget limit")
    owners = data["exempt_user_ids"]
    if not isinstance(owners, list) or any(not isinstance(owner, str) or not owner for owner in owners):
        raise ValueError("Invalid exempt AI budget user IDs")
    return BudgetPolicy(limit, frozenset(owners), {
        model: ModelPrice(price["input"], price["output"], price["context_tokens"])
        for model, price in data["models"].items()
    })


@dataclass(frozen=True)
class BudgetedEmbedding:
    model: Any
    ledger: BudgetLedger
    owner_user_id: str
    model_id: str
    input_usd_per_million: Decimal
    input_token_bound_per_text: int | None = None

    def name(self) -> str:
        return self.model.name()

    def embed_query(self, input):
        return self._embed(input, self.model.embed_query)

    def __call__(self, input):
        return self._embed(input, self.model)

    def _embed(self, input, dispatch: Callable[[list[str]], Any]):
        texts = [input] if isinstance(input, str) else list(input)
        if not texts:
            return []
        if self.input_token_bound_per_text is None:
            # UTF-8 bytes bound OpenAI BPE tokens, including cached inputs.
            tokens = sum(max(1, len(text.encode("utf-8"))) for text in texts)
        else:
            tokens = len(texts) * self.input_token_bound_per_text
        # Reserve all batches before dispatch and retain the charge when
        # provider usage is unknown, including after a failed attempt.
        self.ledger.reserve(self.owner_user_id, self.model_id,
                            tokens * self.input_usd_per_million / MICRODOLLARS)
        return dispatch(texts)


@dataclass(frozen=True)
class BudgetedModel:
    model: Any
    ledger: BudgetLedger
    owner_user_id: str
    model_id: str
    price: ModelPrice
    default_output_tokens: int

    def bind_tools(self, tools, **kwargs):
        return replace(self, model=self.model.bind_tools(tools, **kwargs))

    def _reserve(self, kwargs):
        output_limit = kwargs.get("max_tokens", self.default_output_tokens)
        if type(output_limit) is not int or not 0 < output_limit <= self.price.context_tokens:
            raise BudgetUnavailable("Model output has no reviewed cost bound")
        return self.ledger.reserve(
            self.owner_user_id, self.model_id,
            self.price.cost(self.price.context_tokens, output_limit))

    def _settle(self, identifier, answer):
        if not isinstance(answer, AIMessage) or not answer.usage_metadata:
            return
        usage = answer.usage_metadata
        counts = (usage.get("input_tokens"), usage.get("output_tokens"))
        if any(type(value) is not int or value < 0 for value in counts):
            return
        self.ledger.settle(identifier, self.price.cost(*counts))

    def invoke(self, messages, config=None, **kwargs):
        identifier = self._reserve(kwargs)
        answer = self.model.invoke(messages, config=config, **kwargs)
        self._settle(identifier, answer)
        return answer

    async def ainvoke(self, messages, config=None, **kwargs):
        identifier = self._reserve(kwargs)
        answer = await self.model.ainvoke(messages, config=config, **kwargs)
        self._settle(identifier, answer)
        return answer
