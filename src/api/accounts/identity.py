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
"""Who is calling, resolved from one request.

`doc/access-control.md` §2 is the table this implements. The order matters:

1. **session cookie** - a logged-in browser wins even on the station, so an
   administrator working at the machine gets administrator rights;
2. **API token** - `Authorization: Bearer` or `X-API-Key`;
3. **station** - loopback with no credential at all;
4. **anonymous** - everybody else, and the guard sends them to the login page.

The station is identified from ``X-Real-IP`` when the console container proxies
the request (nginx sets it to the socket peer) and from the socket otherwise. That
header is trustworthy here for one reason: the only thing in front of the API is
the console's own nginx, which *overwrites* it rather than appending.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from fastapi import HTTPException, status

from src.api import auth
from src.api.accounts import service

__all__ = [
    "STATION_IPS",
    "Identity",
    "client_ip",
    "is_station_request",
    "optional_identity",
    "require_admin",
    "require_identity",
    "require_login",
    "resolve_identity",
]

logger = logging.getLogger(__name__)

#: Addresses that mean "this is the machine the system runs on".
STATION_IPS = frozenset({"127.0.0.1", "::1", "localhost"})


@dataclass(frozen=True)
class Identity:
    """The answer to "who is calling", and nothing else.

    Capabilities are methods rather than flags on purpose: a route asking
    ``identity.may_administer()`` reads as the rule it enforces, and there is one
    place to change when the rules change.
    """

    kind: str  # "station" | "session" | "token" | "anonymous"
    ip: str
    username: Optional[str] = None
    display_name: Optional[str] = None
    role: Optional[str] = None
    session_id: Optional[str] = None
    token_id: Optional[str] = None

    @property
    def authenticated(self) -> bool:
        return self.kind in ("station", "session", "token")

    @property
    def is_station(self) -> bool:
        return self.kind == "station"

    def may_operate(self) -> bool:
        """May read the cell: the dashboard, the streams, the robot state."""
        return self.authenticated

    def may_administer(self) -> bool:
        """May create operators, revoke sessions and read everybody's tokens.

        Station is excluded even though it is authenticated: an unattended console
        must not be able to mint or revoke credentials (access-control.md §2).
        """
        return self.kind == "session" and self.role == "admin"

    def may_issue_tokens(self) -> bool:
        """May mint an API token for itself. Station is excluded (§2)."""
        return self.kind in ("session", "token") and self.role in ("admin", "operator")

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "authenticated": self.authenticated,
            "username": self.username,
            "display_name": self.display_name or self.username,
            "role": self.role,
            "ip": self.ip,
            "station": self.is_station,
            "may_administer": self.may_administer(),
            "may_issue_tokens": self.may_issue_tokens(),
        }


ANONYMOUS = Identity(kind="anonymous", ip="")


def client_ip(request) -> str:
    """The caller's address, preferring what the console proxy reported."""
    forwarded = (request.headers.get("x-real-ip") or "").strip()
    if forwarded:
        return forwarded
    client = getattr(request, "client", None)
    return getattr(client, "host", "") or ""


def is_station_request(request) -> bool:
    return client_ip(request) in STATION_IPS


_FACTORY = None


def identity_from_request(request) -> Identity:
    """Resolve the caller with a short-lived session of its own.

    Used by the HTTP middleware and the WebSocket handler, which are not
    dependency-injected and must not hold a connection open for the life of the
    request.

    Credentials win over the station shortcut: an administrator who signs in *on*
    the station gets administrator rights, and only an unidentified loopback
    caller is treated as the station. Any other unidentified caller is anonymous.
    """
    global _FACTORY

    query = getattr(request, "query_params", None)
    has_credentials = bool(
        request.headers.get("authorization")
        or request.headers.get("x-api-key")
        or request.cookies.get(auth.COOKIE_NAME)
        or (query is not None and query.get("token"))
    )
    if not has_credentials:
        if is_station_request(request):
            return Identity(kind="station", ip=client_ip(request), role="station")
        return Identity(kind="anonymous", ip=client_ip(request))

    from src.api.storage.database import make_session_factory

    if _FACTORY is None:
        _FACTORY = make_session_factory()
    db = _FACTORY()
    try:
        identity = resolve_identity(request, db)
        db.commit()
        return identity
    except Exception:  # noqa: BLE001 - a broken lookup is "no session", never a 500
        db.rollback()
        return Identity(kind="anonymous", ip=client_ip(request))
    finally:
        db.close()


def resolve_identity(request, db) -> Identity:
    """Resolve the caller. Never raises; an unknown or broken credential is anonymous."""
    ip = client_ip(request)
    settings = auth.get_settings()

    cookie = request.cookies.get(auth.COOKIE_NAME)
    #: Anything the caller presented counts, even if it turns out to be invalid.
    #: `presented` is what stops a bad credential from silently degrading into the
    #: station identity further down.
    presented = bool(cookie) or bool(_bearer_secret(request))
    if cookie:
        try:
            claims = auth.decode_token(settings, cookie)
        except Exception:  # noqa: BLE001 - any bad JWT is simply "no session"
            claims = None
        if claims:
            if claims.get("station"):
                return Identity(kind="station", ip=ip, role="station")
            session_id = claims.get("sid")
            if session_id and db is not None:
                session = service.live_session(db, str(session_id))
                if session is not None:
                    service.touch_session(db, session)
                    operator = service.operator_by_id(db, session.operator_id)
                    return Identity(
                        kind="session",
                        ip=ip,
                        username=operator.username if operator else None,
                        display_name=(operator.display_name or operator.username)
                        if operator
                        else None,
                        role=operator.role if operator else None,
                        session_id=session.id,
                    )

    if db is not None:
        secret = _bearer_secret(request)
        if secret:
            token = service.live_token(db, secret)
            if token is not None:
                operator = service.operator_by_id(db, token.operator_id)
                if operator is not None and operator.active:
                    service.touch_token(db, token)
                    return Identity(
                        kind="token",
                        ip=ip,
                        username=operator.username,
                        display_name=operator.display_name or operator.username,
                        role=operator.role,
                        token_id=token.id,
                    )

    if ip in STATION_IPS and not presented:
        #: Only an *unidentified* loopback caller is the station. A wrong token or a
        #: revoked session is a failed credential, not a reason to fall back to the
        #: machine's own identity - otherwise a revoked token would keep working
        #: from the station and a typo would look like success.
        return Identity(kind="station", ip=ip, role="station")

    return Identity(kind="anonymous", ip=ip)


def _bearer_secret(request) -> Optional[str]:
    header = (request.headers.get("authorization") or "").strip()
    if header.lower().startswith("bearer "):
        value = header[7:].strip()
        if value:
            return value
    api_key = (request.headers.get("x-api-key") or "").strip()
    if api_key:
        return api_key
    #: A WebSocket handshake cannot set headers, so a machine caller may pass its
    #: token in the query string. It is the only place that is accepted, because a
    #: URL ends up in logs and browser history.
    query = getattr(request, "query_params", None)
    if query is not None:
        value = (query.get("token") or "").strip()
        if value:
            return value
    return None


def optional_identity(request, db) -> Identity:
    identity = getattr(request.state, "identity", None)
    if identity is None:
        identity = resolve_identity(request, db)
        request.state.identity = identity
    return identity


def require_identity(request, db) -> Identity:
    """401 unless the caller may read the cell."""
    identity = optional_identity(request, db)
    if not identity.may_operate():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return identity


def require_login(request, db) -> Identity:
    """403 unless the caller is a logged-in account (station is refused)."""
    identity = optional_identity(request, db)
    if identity.kind not in ("session", "token"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="this action needs a login; the station may watch only",
        )
    return identity


def require_admin(request, db) -> Identity:
    """403 unless the caller is an administrator session."""
    identity = optional_identity(request, db)
    if not identity.may_administer():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="administrator login required",
        )
    return identity
