# Copyright (c), The Rusoil Software Development Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# author : Konstantin Ustiuzhanin
# date   : 2026-Dec-1
# ==============================================================================
"""Login, logout, status, and an operator's own API tokens.

`doc/access-control.md` is the contract. The shapes here are deliberately boring:
a login returns who you are, a status says what you may do, and a token endpoint
returns a secret exactly once.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.api import auth
from src.api.accounts import identity as identity_module
from src.api.accounts import service
from src.api.accounts.dependencies import get_db
from src.api.accounts.identity import Identity, require_login
from src.api.throttle import AttemptThrottle

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Authentication"])

#: Same idea as the previous token endpoint: slow down guessing, per caller.
_THROTTLE = AttemptThrottle(
    max_failures=int(os.getenv("AUTH_MAX_FAILURES", "5")),
    block_seconds=float(os.getenv("AUTH_LOCKOUT_SECONDS", "300")),
)


class LoginRequest(BaseModel):
    """A username and a password. Both are required; neither is echoed back."""

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class TokenRequest(BaseModel):
    """What an operator asks for: a label and an optional lifetime."""

    label: str = Field(default="api token", max_length=64)
    expires_in_days: Optional[int] = Field(default=None, ge=1, le=3650)


def _client_key(request: Request) -> str:
    return identity_module.client_ip(request) or "unknown"


def _guard_throttle(request: Request) -> None:
    retry_after = _THROTTLE.retry_after(_client_key(request))
    if retry_after > 0:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"too many failed attempts; retry in {int(retry_after)}s",
            headers={"Retry-After": str(int(retry_after))},
        )


def _set_cookie(response: Response, settings, claims_extra: dict) -> None:
    token = auth.encode_token(settings, extra=claims_extra)
    response.set_cookie(
        auth.COOKIE_NAME,
        token,
        max_age=settings.ttl_seconds,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
        path="/",
    )


@router.post("/auth/login", summary="Log in with a username and a password")
def login(
    request: Request,
    payload: LoginRequest,
    response: Response,
    db: Session = Depends(get_db),
) -> dict:
    _guard_throttle(request)
    settings = auth.get_settings()
    operator = service.authenticate(db, payload.username, payload.password)
    if operator is None:
        locked = _THROTTLE.record_failure(_client_key(request))
        if locked:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"too many failed attempts; retry in {int(locked)}s",
                headers={"Retry-After": str(int(locked))},
            )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="wrong username or password"
        )

    _THROTTLE.record_success(_client_key(request))
    session = service.open_session(
        db,
        operator=operator,
        ip=identity_module.client_ip(request),
        user_agent=request.headers.get("user-agent"),
        ttl_seconds=settings.ttl_seconds,
    )
    #: Commit before the response leaves. The dependency commits on teardown, which
    #: happens *after* the body is sent - so the very next request can race it and
    #: see no session at all. (The same race was found in the prompt round-trip.)
    db.commit()
    _set_cookie(response, settings, {"sid": session.id, "sub": operator.username})
    logger.info(
        "login: %s (%s) from %s", operator.username, operator.role, identity_module.client_ip(request)
    )
    return {
        "authenticated": True,
        "username": operator.username,
        "role": operator.role,
        "expires_in": settings.ttl_seconds,
    }


@router.get("/auth/login", summary="Console shortcut: ?token=<AUTH_TOKEN> then redirect")
def login_with_console_token(
    request: Request,
    token: str = Query(..., description="the installation token printed by console.ps1"),
) -> Response:
    """The Jupyter-style link.

    It produces a **station** session: whoever holds the installation token is
    sitting at the machine and may watch, but the cookie it sets cannot
    administer or mint API tokens. Administration always goes through a real
    account, which is the rule access-control.md §2 sets out.
    """
    _guard_throttle(request)
    settings = auth.get_settings()
    if not settings.login_token or not auth.matches_login_token(settings, token):
        locked = _THROTTLE.record_failure(_client_key(request))
        raise HTTPException(
            status_code=(
                status.HTTP_429_TOO_MANY_REQUESTS if locked else status.HTTP_401_UNAUTHORIZED
            ),
            detail=(
                f"too many failed attempts; retry in {int(locked)}s"
                if locked
                else "invalid token"
            ),
        )

    _THROTTLE.record_success(_client_key(request))
    response = RedirectResponse(url=settings.login_redirect, status_code=status.HTTP_303_SEE_OTHER)
    _set_cookie(response, settings, {"station": True, "sub": "station"})
    return response


@router.delete("/auth/login", summary="Log out and revoke this session")
def logout(
    request: Request,
    db: Session = Depends(get_db),
) -> Response:
    identity = identity_module.optional_identity(request, db)
    if identity.session_id:
        session = service.session_by_id(db, identity.session_id)
        if session is not None and session.revoked_at is None:
            service.revoke_session(db, session)
            logger.info("logout: %s from %s", identity.username, identity.ip)
    response = JSONResponse({"authenticated": False})
    response.delete_cookie(auth.COOKIE_NAME, path="/")
    return response


@router.get("/auth/status", summary="Who am I, and what may I do?")
def auth_status(request: Request, db: Session = Depends(get_db)) -> dict:
    identity: Identity = identity_module.optional_identity(request, db)
    body = identity.as_dict()
    body["required"] = True
    #: While this is true the station may create the first administrator and
    #: nothing else can happen; see access-control.md §3.
    body["bootstrap"] = service.count_operators(db, only_active=False) == 0
    body["operator_count"] = service.count_operators(db)
    body["server_time"] = datetime.now(tz=timezone.utc).isoformat()
    return body


@router.get("/auth/operators", summary="Usernames for the login picker")
def picker(
    q: str = Query("", max_length=64, description="case-insensitive substring"),
    db: Session = Depends(get_db),
) -> dict:
    """Usernames only.

    Fetched before anyone logs in, so it must not leak more than the login page
    already shows: no roles, no timestamps, no 'who is online'. There is no
    registration either - an empty list on a fresh install is the honest answer.
    """
    needle = q.strip().lower()
    names = [
        operator.username
        for operator in service.list_operators(db)
        if not needle or needle in operator.username
    ]
    return {"operators": names[:20]}


class PasswordRequest(BaseModel):
    """The two passwords a change needs. Both are checked server-side."""

    current_password: str = Field(min_length=1)
    new_password: str = Field(min_length=1)


@router.post("/account/password", summary="Change the password of this login")
def change_my_password(
    payload: PasswordRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> dict:
    identity = require_login(request, db)
    operator = service.operator_by_username(db, identity.username or "")
    if operator is None:
        raise HTTPException(status_code=401, detail="account not found")
    try:
        service.change_password(
            db,
            operator,
            current_password=payload.current_password,
            new_password=payload.new_password,
            keep_session_id=identity.session_id,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    db.commit()
    return {"changed": True, "sessions_revoked": True}


@router.get("/account/tokens", summary="The API tokens this login owns")
def my_tokens(request: Request, db: Session = Depends(get_db)) -> dict:
    identity = require_login(request, db)
    tokens = service.list_tokens(db, operator_id=_my_operator_id(db, identity))
    return {"tokens": [_token_dict(token) for token in tokens]}


@router.post("/account/tokens", summary="Mint an API token (shown once)")
def create_my_token(
    request: Request,
    payload: TokenRequest,
    db: Session = Depends(get_db),
) -> dict:
    identity = require_login(request, db)
    operator = service.operator_by_id(db, _my_operator_id(db, identity))
    if operator is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="account is gone")
    token, secret = service.mint_token(
        db, operator=operator, label=payload.label, expires_in_days=payload.expires_in_days
    )
    db.commit()
    logger.info("api token %s minted by %s", token.id, operator.username)
    body = _token_dict(token)
    #: Returned exactly once. Only the SHA-256 is stored, so this is the only
    #: moment the caller can copy it.
    body["token"] = secret
    return body


@router.delete("/account/tokens/{token_id}", summary="Revoke one of my API tokens")
def delete_my_token(
    token_id: str,
    request: Request,
    db: Session = Depends(get_db),
) -> dict:
    identity = require_login(request, db)
    token = db.get(_TOKEN_MODEL, token_id)
    if token is None or token.operator_id != _my_operator_id(db, identity):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no such token")
    service.revoke_token(db, token)
    db.commit()
    return {"revoked": token.id}


def _my_operator_id(db: Session, identity: Identity) -> str:
    operator = service.operator_by_username(db, identity.username or "")
    if operator is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="account is gone")
    return operator.id


def _token_dict(token) -> dict:
    return {
        "id": token.id,
        "label": token.label,
        "prefix": token.prefix,
        "created_at": token.created_at.isoformat() if token.created_at else None,
        "last_used_at": token.last_used_at.isoformat() if token.last_used_at else None,
        "expires_at": token.expires_at.isoformat() if token.expires_at else None,
    }


from src.api.storage.accounts_model import ApiToken as _TOKEN_MODEL  # noqa: E402  (kept last)



