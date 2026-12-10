from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4

from fastapi.testclient import TestClient
from jwt.exceptions import InvalidTokenError
import pytest

from api.auth import AuthenticatedUser, LOCAL_SESSION_ID
from api.server import create_app
from utils.attachment_artifacts import AttachmentLimits


class Verifier:
    def verify(self, authorization):
        if authorization != "Bearer valid":
            raise InvalidTokenError("invalid")
        return AuthenticatedUser("feedback-test-owner")


def make_client(tmp_path, *, hosted=True, resolver=None):
    from api.feedback import FeedbackStore
    runtime = SimpleNamespace(attachment_limits=AttachmentLimits())
    app = create_app(runtime, token_verifier=Verifier() if hosted else None,
        feedback_store=FeedbackStore(tmp_path / "feedback.sqlite3"),
        feedback_email_resolver=resolver)
    return TestClient(app)


def payload(**changes):
    return {"id": str(uuid4()), "name": " Researcher ", "message": " The upload failed. ", **changes}


HEADERS = {"Authorization": "Bearer valid", "X-Epi-Session-Id": LOCAL_SESSION_ID}


def test_feedback_saved_with_server_resolved_identity_and_survives_restart(tmp_path):
    calls = []
    def resolve(authorization, identity):
        calls.append((authorization, identity.owner_user_id))
        return "researcher@example.org"
    data = payload()
    client = make_client(tmp_path, resolver=resolve)
    first = client.post("/api/feedback", json=data, headers=HEADERS)
    assert first.status_code == 201
    assert first.json()["id"] == data["id"]
    assert set(first.json()) == {"id", "created_at"}
    restarted = make_client(tmp_path, resolver=resolve)
    assert restarted.post("/api/feedback", json=data, headers=HEADERS).json() == first.json()
    assert calls == [("Bearer valid", "feedback-test-owner")]
    with sqlite3.connect(tmp_path / "feedback.sqlite3") as connection:
        connection.row_factory = sqlite3.Row
        rows = [dict(row) for row in connection.execute("SELECT * FROM support_feedback")]
    assert len(rows) == 1
    assert rows[0] | {} == {"id": data["id"], "owner_user_id": "feedback-test-owner",
        "email": "researcher@example.org", "name": "Researcher", "message": "The upload failed.",
        "created_at": first.json()["created_at"]}
    assert (tmp_path / "feedback.sqlite3").stat().st_mode & 0o777 == 0o600
    assert client.get("/api/feedback", headers=HEADERS).status_code in {404, 405}
    conflict = client.post("/api/feedback", json={**data, "message": "Changed"}, headers=HEADERS)
    assert conflict.status_code == 409


def test_feedback_requires_sign_in(tmp_path):
    response = make_client(tmp_path).post("/api/feedback", json=payload())
    assert response.status_code == 401
    assert "The upload" not in response.text


@pytest.mark.parametrize("changes", [{"name": "  "}, {"message": "\t\n"}, {"name": "x" * 121},
    {"message": "x" * 10001}, {"email": "forged@example.org"}, {"owner_user_id": "forged"}, {"id": "invalid"}])
def test_feedback_validates_fields_and_rejects_client_identity(tmp_path, changes):
    response = make_client(tmp_path).post("/api/feedback", json=payload(**changes), headers=HEADERS)
    assert response.status_code == 422


def test_email_lookup_failure_does_not_report_success_or_save(tmp_path):
    def unavailable(*_):
        raise RuntimeError("upstream failure")
    client = make_client(tmp_path, resolver=unavailable)
    assert client.post("/api/feedback", json=payload(), headers=HEADERS).status_code == 503
    with sqlite3.connect(tmp_path / "feedback.sqlite3") as connection:
        assert connection.execute("SELECT count(*) FROM support_feedback").fetchone()[0] == 0


def test_local_feedback_and_read_only_export(tmp_path):
    data = payload()
    response = make_client(tmp_path, hosted=False).post("/api/feedback", json=data)
    assert response.status_code == 201
    exported = subprocess.check_output([sys.executable, "scripts/export_feedback.py", "--db",
        str(tmp_path / "feedback.sqlite3")], text=True)
    row = json.loads(exported)
    assert row["owner_user_id"] == "local-user"
    assert row["email"] is None
    assert row["name"] == "Researcher"
    assert row["id"] == data["id"]
