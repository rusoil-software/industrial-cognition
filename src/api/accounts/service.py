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
"""Reading and writing the identity tables.

Everything that touches `operators`, `sessions` or `api_tokens` lives here, so the
routers stay about HTTP and the guard stays about policy. Functions take a
``Session`` and never commit: the request dependency in
`src/api/accounts/dependencies.py` commits on a successful response, which is the
same rule the rest of the API follows.

Two behaviours that are easy to get wrong and are therefore explicit below:

* a revoked operator's sessions and tokens stop working **immediately**, because
  the guard joins on the operator and not only on the session row;
* ``last_used_at`` is written at most once a minute. A token used for a 5 Hz
  poll would otherwise turn every read into a write.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional, Sequence

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from src.api.accounts.secrets import (
    hash_password,
    new_api_token,
    sha256_hex,
    verify_password,
)
from src.api.storage.accounts_model import ApiToken, Operator, Session as LoginSession

__all__ = [
    "SESSION_TTL_SECONDS",
    "authenticate",
    "count_operators",
    "create_operator",
    "list_operators",
    "list_sessions",
    "list_tokens",
    "live_session",
    "live_token",
    "mint_token",
    "open_session",
    "operator_by_id",
    "operator_by_username",
    "revoke_operator",
    "revoke_session",
    "revoke_token",
    "session_by_id",
    "touch_session",
    "touch_token",
]

logger = logging.getLogger(__name__)

#: Default lifetime of a login. `AUTH_TTL_SECONDS` overrides it, and the prod
#: overlay already shortens it to 8 hours.
SESSION_TTL_SECONDS = 12 * 3600

#: How often `last_used_at` is allowed to move. Also the resolution of "when did
#: this script last talk to us", which is the only thing it is for.
TOUCH_GRANULARITY = timedelta(seconds=60)


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


# --------------------------------------------------------------------------- #
# Operators
# --------------------------------------------------------------------------- #
def count_operators(db: Session, *, only_active: bool = True) -> int:
    statement = select(func.count()).select_from(Operator)
    if only_active:
        statement = statement.where(Operator.revoked_at.is_(None))
    return int(db.execute(statement).scalar_one())


def operator_by_id(db: Session, operator_id: str) -> Optional[Operator]:
    return db.get(Operator, operator_id)


def operator_by_username(db: Session, username: str) -> Optional[Operator]:
    normalised = (username or "").strip().lower()
    if not normalised:
        return None
    return db.execute(
        select(Operator).where(Operator.username == normalised)
    ).scalar_one_or_none()


def list_operators(db: Session, *, include_revoked: bool = False) -> Sequence[Operator]:
    statement = select(Operator).order_by(Operator.username)
    if not include_revoked:
        statement = statement.where(Operator.revoked_at.is_(None))
    return list(db.execute(statement).scalars())


def create_operator(
    db: Session,
    *,
    username: str,
    password: str,
    role: str = "operator",
    display_name: Optional[str] = None,
    created_by: Optional[str] = None,
) -> Operator:
    """Create an account. Raises ``ValueError`` on a duplicate or a bad field.

    The caller turns that into a 409/422 with a message an administrator can act
    on - "that username is taken" is actionable, a database IntegrityError is not.
    """
    normalised = (username or "").strip().lower()
    if len(normalised) < 3:
        raise ValueError("username must be at least 3 characters")
    if role not in ("admin", "operator"):
        raise ValueError("role must be 'admin' or 'operator'")
    if len(password or "") < 8:
        raise ValueError("password must be at least 8 characters")
    if operator_by_username(db, normalised) is not None:
        raise ValueError(f"username {normalised!r} already exists")

    operator = Operator(
        username=normalised,
        display_name=(display_name or "").strip() or None,
        role=role,
        password_hash=hash_password(password),
        created_by=created_by,
    )
    db.add(operator)
    db.flush()
    logger.info("operator %s created with role %s", normalised, role)
    return operator


def authenticate(db: Session, username: str, password: str) -> Optional[Operator]:
    """Return the operator for a correct username/password, else ``None``.

    Revoked accounts are rejected here as well as in the guard: a login must not
    create a session that is dead on arrival.
    """
    operator = operator_by_username(db, username)
    if operator is None or not operator.active:
        # Hash anyway when the row is missing, so a wrong username and a wrong
        # password take the same time. The value is discarded.
        verify_password(password, "pbkdf2_sha256$200000$00$00")
        return None
    if not verify_password(password, operator.password_hash):
        return None
    operator.last_login_at = _now()
    return operator


def revoke_operator(db: Session, operator: Operator) -> None:
    """Revoke an account and every credential it owns."""
    operator.revoked_at = _now()
    db.execute(
        update(LoginSession)
        .where(LoginSession.operator_id == operator.id, LoginSession.revoked_at.is_(None))
        .values(revoked_at=_now())
    )
    db.execute(
        update(ApiToken)
        .where(ApiToken.operator_id == operator.id, ApiToken.revoked_at.is_(None))
        .values(revoked_at=_now())
    )


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #
def open_session(
    db: Session,
    *,
    operator: Operator,
    ip: str,
    user_agent: Optional[str] = None,
    ttl_seconds: int = SESSION_TTL_SECONDS,
) -> LoginSession:
    session = LoginSession(
        operator_id=operator.id,
        ip=(ip or "unknown")[:64],
        user_agent=(user_agent or "")[:256] or None,
        expires_at=_now() + timedelta(seconds=ttl_seconds),
    )
    db.add(session)
    db.flush()
    return session


def session_by_id(db: Session, session_id: str) -> Optional[LoginSession]:
    return db.get(LoginSession, session_id)


def live_session(db: Session, session_id: str) -> Optional[LoginSession]:
    """The session when it is usable right now, else ``None``."""
    session = session_by_id(db, session_id)
    if session is None or session.revoked_at is not None:
        return None
    if session.expires_at <= _now():
        return None
    return session


def touch_session(db: Session, session: LoginSession) -> None:
    now = _now()
    if now - session.last_seen_at < TOUCH_GRANULARITY:
        return
    session.last_seen_at = now


def revoke_session(db: Session, session: LoginSession) -> None:
    session.revoked_at = _now()


def change_password(
    db: Session,
    operator: Operator,
    *,
    current_password: str,
    new_password: str,
    keep_session_id: Optional[str] = None,
) -> None:
    """Replace one account's password, keeping the login that asked for it.

    The old password is verified first, so a borrowed browser session cannot be
    turned into permanent ownership. Every other live session belonging to the
    account is revoked: changing a password is how someone reacts to a leaked
    login, and a revocation that leaves the other cookies working is theatre.
    """
    if not verify_password(current_password or "", operator.password_hash):
        raise ValueError("current password is not correct")
    if len(new_password or "") < 8:
        raise ValueError("password must be at least 8 characters")
    if verify_password(new_password, operator.password_hash):
        raise ValueError("the new password must differ from the current one")
    operator.password_hash = hash_password(new_password)
    for session in list_sessions(db, live_only=True):
        if session.operator_id != operator.id:
            continue
        if keep_session_id and session.id == keep_session_id:
            continue
        session.revoked_at = _now()
    logger.info("operator %s changed its password", operator.username)


def list_sessions(db: Session, *, live_only: bool = True) -> Sequence[LoginSession]:
    statement = select(LoginSession).order_by(LoginSession.created_at.desc())
    if live_only:
        now = _now()
        statement = statement.where(
            LoginSession.revoked_at.is_(None), LoginSession.expires_at > now
        )
    return list(db.execute(statement).scalars())


# --------------------------------------------------------------------------- #
# API tokens
# --------------------------------------------------------------------------- #
def mint_token(
    db: Session,
    *,
    operator: Operator,
    label: str,
    expires_in_days: Optional[int] = None,
) -> tuple[ApiToken, str]:
    """Create a token and return it with the secret. The secret is shown once."""
    secret = new_api_token()
    token = ApiToken(
        operator_id=operator.id,
        label=(label or "").strip()[:64] or "api token",
        prefix=secret[:11],
        token_hash=sha256_hex(secret),
        expires_at=(
            _now() + timedelta(days=expires_in_days) if expires_in_days else None
        ),
    )
    db.add(token)
    db.flush()
    return token, secret


def token_by_id(db: Session, token_id: str) -> Optional[ApiToken]:
    """One token row, revoked or not - administrators revoke by id."""
    return db.get(ApiToken, token_id)


def live_token(db: Session, secret: str) -> Optional[ApiToken]:
    digest = sha256_hex(secret or "")
    token = db.execute(
        select(ApiToken).where(ApiToken.token_hash == digest)
    ).scalar_one_or_none()
    if token is None or token.revoked_at is not None:
        return None
    if token.expires_at is not None and token.expires_at <= _now():
        return None
    return token


def touch_token(db: Session, token: ApiToken) -> None:
    now = _now()
    if token.last_used_at is not None and now - token.last_used_at < TOUCH_GRANULARITY:
        return
    token.last_used_at = now


def revoke_token(db: Session, token: ApiToken) -> None:
    token.revoked_at = _now()


def list_tokens(
    db: Session, *, operator_id: Optional[str] = None, live_only: bool = True
) -> Sequence[ApiToken]:
    statement = select(ApiToken).order_by(ApiToken.created_at.desc())
    if operator_id is not None:
        statement = statement.where(ApiToken.operator_id == operator_id)
    if live_only:
        statement = statement.where(ApiToken.revoked_at.is_(None))
    return list(db.execute(statement).scalars())
