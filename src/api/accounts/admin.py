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
"""The administrator's surface: issue logins, see who is connected, revoke.

Everything here is gated by `require_admin`, which refuses the loopback station
identity on purpose - the local console may watch the plant but may not create
accounts or mint API tokens (`doc/access-control.md` §2).
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.api.accounts import identity as identity_module
from src.api.accounts import service
from src.api.accounts.dependencies import get_db
from src.api.accounts.identity import Identity, require_admin

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Administration"], prefix="/admin")

#: Where the monitoring stack lives. Read once at import; an unset variable means
#: "not deployed here", and the UI shows the row greyed out rather than lying.
_LINKS = (
    ("Prometheus", "SERVICE_LINK_PROMETHEUS", "http://prometheus:9090/"),
    ("Grafana", "SERVICE_LINK_GRAFANA", "http://grafana:3000/"),
    ("Loki", "SERVICE_LINK_LOKI", "http://loki:3100/"),
    ("RabbitMQ", "SERVICE_LINK_RABBITMQ", "http://rabbitmq:15672/"),
    ("Object storage", "SERVICE_LINK_RUSTFS", "http://minio:9001/"),
)


class BootstrapRequest(BaseModel):
    """The first administrator, created once from the station itself."""

    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=8, max_length=256)
    display_name: str = Field(default="", max_length=128)


class OperatorRequest(BaseModel):
    """A new login issued by an administrator."""

    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=8, max_length=256)
    display_name: str = Field(default="", max_length=128)
    role: str = Field(default="operator", pattern="^(operator|admin)$")


@router.get("/overview", summary="Links, accounts, live sessions and tokens")
def overview(request: Request, db: Session = Depends(get_db)) -> dict:
    identity: Identity = require_admin(request, db)
    operators = service.list_operators(db)
    sessions = service.list_sessions(db, live_only=True)
    tokens = service.list_tokens(db, live_only=True)
    return {
        "links": [
            {
                "name": name,
                "url": os.getenv(env, "") or default,
                "configured": bool(os.getenv(env)),
            }
            for name, env, default in _LINKS
        ],
        "operators": [
            {
                "id": operator.id,
                "username": operator.username,
                "display_name": operator.display_name,
                "role": operator.role,
                "created_at": _iso(operator.created_at),
                "last_login_at": _iso(operator.last_login_at),
                "active": operator.active,
            }
            for operator in operators
        ],
        "sessions": [
            {
                "id": session.id,
                "username": session.operator.username if session.operator else "",
                "ip": session.ip,
                "user_agent": session.user_agent or "",
                "created_at": _iso(session.created_at),
                "last_seen_at": _iso(session.last_seen_at),
                "expires_at": _iso(session.expires_at),
            }
            for session in sessions
        ],
        "tokens": [
            {
                "id": token.id,
                "username": token.operator.username if token.operator else "",
                "label": token.label,
                "prefix": token.prefix,
                "created_at": _iso(token.created_at),
                "last_used_at": _iso(token.last_used_at),
                "expires_at": _iso(token.expires_at),
            }
            for token in tokens
        ],
        "you": identity.as_dict(),
    }


@router.post("/operators", summary="Issue a new operator or administrator login")
def create_operator(
    request: Request,
    payload: OperatorRequest,
    db: Session = Depends(get_db),
) -> dict:
    identity: Identity = require_admin(request, db)
    try:
        operator = service.create_operator(
            db,
            username=payload.username,
            password=payload.password,
            display_name=payload.display_name,
            role=payload.role,
            created_by=identity.username or "",
        )
    except ValueError as error:
        #: `service` raises ValueError for a duplicate or an invalid field; the
        #: message is written for an administrator to act on.
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
    logger.info("operator %s (%s) created by %s", operator.username, operator.role, identity.username)
    return {"id": operator.id, "username": operator.username, "role": operator.role}


@router.delete("/operators/{operator_id}", summary="Revoke a login and everything it opened")
def revoke_operator(
    operator_id: str,
    request: Request,
    db: Session = Depends(get_db),
) -> dict:
    identity: Identity = require_admin(request, db)
    operator = service.operator_by_id(db, operator_id)
    if operator is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no such operator")
    if operator.username == identity.username:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="refusing to revoke the account you are signed in with",
        )
    service.revoke_operator(db, operator)
    logger.info("operator %s revoked by %s", operator.username, identity.username)
    db.commit()
    return {"revoked": operator.id}


@router.delete("/sessions/{session_id}", summary="Close one live session")
def revoke_session(
    session_id: str,
    request: Request,
    db: Session = Depends(get_db),
) -> dict:
    identity: Identity = require_admin(request, db)
    session = service.session_by_id(db, session_id)
    if session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no such session")
    service.revoke_session(db, session)
    logger.info(
        "session %s (%s, %s) revoked by %s",
        session.id,
        session.operator.username if session.operator else "?",
        session.ip,
        identity.username,
    )
    db.commit()
    return {"revoked": session.id}


@router.delete("/tokens/{token_id}", summary="Revoke an API token")
def revoke_any_token(
    token_id: str,
    request: Request,
    db: Session = Depends(get_db),
) -> dict:
    identity: Identity = require_admin(request, db)
    token = service.token_by_id(db, token_id)
    if token is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no such token")
    service.revoke_token(db, token)
    logger.info("api token %s revoked by %s", token.id, identity.username)
    db.commit()
    return {"revoked": token.id}


@router.post("/bootstrap", summary="Create the first administrator from the station")
def bootstrap(
    request: Request,
    payload: BootstrapRequest,
    db: Session = Depends(get_db),
) -> dict:
    """The only way in on a fresh install.

    Allowed from the loopback station while - and only while - there is no
    account at all. Once one exists the station has no administrative power,
    which is the rule the whole design turns on.
    """
    identity = identity_module.optional_identity(request, db)
    if not identity.is_station:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="the first administrator must be created on the station itself",
        )
    if service.count_operators(db, only_active=False) > 0:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="an administrator already exists; sign in instead",
        )
    operator = service.create_operator(
        db,
        username=payload.username,
        password=payload.password,
        display_name=payload.display_name,
        role="admin",
        created_by="bootstrap",
    )
    logger.warning("bootstrap: first administrator %s created from %s", operator.username, identity.ip)
    return {"id": operator.id, "username": operator.username, "role": operator.role}


def _iso(value) -> Optional[str]:
    return value.isoformat() if value else None


def links() -> List[str]:
    """Names only - used by tests that assert the page lists the services."""
    return [name for name, _env, _default in _LINKS]

