from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Protocol
from uuid import UUID

from fastapi import Header, HTTPException
from jwt.exceptions import InvalidTokenError


LOCAL_SESSION_ID = "00000000-0000-4000-8000-000000000001"


@dataclass(frozen=True)
class AuthenticatedUser:
    owner_user_id: str
    email: str | None = None
    token_expires_at_epoch: int | None = None


@dataclass(frozen=True)
class RequestIdentity:
    user: AuthenticatedUser
    session_id: str

    @property
    def owner_user_id(self) -> str:
        return self.user.owner_user_id


class TokenVerifier(Protocol):
    def verify(self, authorization: str | None) -> AuthenticatedUser:
        raise NotImplementedError


class LocalTokenVerifier:
    def verify(self, authorization: str | None) -> AuthenticatedUser:
        return AuthenticatedUser(owner_user_id="local-user")


def request_identity_dependency(verifier: TokenVerifier):
    def require_identity(
        authorization: Annotated[str | None, Header()] = None,
        x_epi_session_id: Annotated[str | None, Header()] = None,
    ) -> RequestIdentity:
        try:
            user = verifier.verify(authorization)
        except InvalidTokenError as exc:
            raise HTTPException(status_code=401, detail="Unauthorized") from exc

        if x_epi_session_id is None:
            raise HTTPException(status_code=400, detail="Invalid session ID")
        try:
            session_id = UUID(x_epi_session_id)
        except (TypeError, ValueError, AttributeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid session ID") from exc
        if str(session_id) != x_epi_session_id:
            raise HTTPException(status_code=400, detail="Invalid session ID")
        return RequestIdentity(user=user, session_id=x_epi_session_id)

    return require_identity


LOCAL_REQUEST_IDENTITY = RequestIdentity(
    user=AuthenticatedUser(owner_user_id="local-user"),
    session_id=LOCAL_SESSION_ID,
)


def local_request_identity() -> RequestIdentity:
    """Return the fixed identity used by the native local application."""
    return LOCAL_REQUEST_IDENTITY
