"""Private support feedback, independent of research conversations."""
from __future__ import annotations

from datetime import UTC, datetime
from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Annotated, Callable, Iterator
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, StringConstraints

from api.auth import RequestIdentity


class FeedbackSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: UUID
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10000)]


class FeedbackReceipt(BaseModel):
    id: UUID
    created_at: str


class FeedbackConflict(ValueError):
    pass


class FeedbackStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(mode=0o600, exist_ok=True)
        path.chmod(0o600)
        with self._connect() as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS support_feedback (
                id TEXT NOT NULL, owner_user_id TEXT NOT NULL, email TEXT,
                name TEXT NOT NULL, message TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY (owner_user_id, id)
            )""")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def _receipt(row: sqlite3.Row | None, submission: FeedbackSubmission) -> FeedbackReceipt | None:
        if row is None:
            return None
        if row["name"] != submission.name or row["message"] != submission.message:
            raise FeedbackConflict("Submission ID already used")
        return FeedbackReceipt(id=row["id"], created_at=row["created_at"])

    def existing(self, owner: str, submission: FeedbackSubmission) -> FeedbackReceipt | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM support_feedback WHERE owner_user_id = ? AND id = ?",
                (owner, str(submission.id))).fetchone()
        return self._receipt(row, submission)

    def save(self, owner: str, email: str | None, submission: FeedbackSubmission) -> FeedbackReceipt:
        with self._connect() as connection:
            connection.execute("""INSERT OR IGNORE INTO support_feedback
                (id, owner_user_id, email, name, message, created_at) VALUES (?, ?, ?, ?, ?, ?)""",
                (str(submission.id), owner, email, submission.name, submission.message, datetime.now(UTC).isoformat()))
            row = connection.execute("SELECT * FROM support_feedback WHERE owner_user_id = ? AND id = ?",
                (owner, str(submission.id))).fetchone()
            receipt = self._receipt(row, submission)
            assert receipt is not None
            return receipt


FeedbackEmailResolver = Callable[[str | None, RequestIdentity], str]


def install_feedback_routes(app: FastAPI, require_identity: Callable,
    store: FeedbackStore | None, email_resolver: FeedbackEmailResolver | None) -> None:
    @app.post("/api/feedback", status_code=201, response_model=FeedbackReceipt)
    def submit_feedback(submission: FeedbackSubmission,
        identity: RequestIdentity = Depends(require_identity),
        authorization: Annotated[str | None, Header()] = None) -> FeedbackReceipt:
        if store is None:
            raise HTTPException(503, "Feedback is temporarily unavailable. Please try again.")
        try:
            receipt = store.existing(identity.owner_user_id, submission)
            if receipt is not None:
                return receipt
            email = identity.user.email
            if identity.owner_user_id != "local-user" and not email:
                if email_resolver is None:
                    raise HTTPException(503, "Unable to retrieve your account email. Please try again.")
                try:
                    email = email_resolver(authorization, identity)
                except Exception:
                    raise HTTPException(503, "Unable to retrieve your account email. Please try again.") from None
            return store.save(identity.owner_user_id, email, submission)
        except FeedbackConflict:
            raise HTTPException(409, "Submission ID already used for different feedback.") from None
        except sqlite3.Error:
            raise HTTPException(503, "Feedback could not be saved. Please try again.") from None
