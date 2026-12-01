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
"""Identity tables: who may look at the cell, and from where.

`doc/access-control.md` is the reasoning; this module is the schema it describes.
Three tables, because the three questions have different lifetimes:

* :class:`Operator` - an account. Created by an administrator, revoked rather
  than deleted so the sessions and tokens it owned can still be named in the
  admin table.
* :class:`Session` - one browser, one login. A row exists so a login can be
  revoked *now*; a stateless JWT alone would stay valid until it expired, which
  is the wrong behaviour for a plant where somebody has just walked out.
* :class:`ApiToken` - one credential for one program, hashed.

Secrets are never stored in a recoverable form: ``password_hash`` is PBKDF2 and
``token_hash`` is SHA-256, both produced in `src/api/accounts/secrets.py`.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.api.storage.models import Base

__all__ = ["ApiToken", "Operator", "Session", "ROLES"]

#: The two roles. `station` is not a role: it is an unauthenticated loopback
#: request, and `src/api/accounts/guard.py` treats it as a third identity that
#: can read but not administer.
ROLES = ("admin", "operator")


def _uuid() -> str:
    return str(uuid.uuid4())


class Operator(Base):
    """An account, and the only way to obtain one is an administrator."""

    __tablename__ = "operators"
    __table_args__ = (
        CheckConstraint("role IN ('admin', 'operator')", name="role_known"),
        # Usernames are matched case-insensitively by the login form, so the
        # uniqueness rule has to be the same one the lookup uses. The API stores
        # them lower-cased; the index is the belt to that braces.
        Index("ux_operators_username", "username", unique=True),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    username: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        doc="Lower-cased at write time. What the operator types to log in.",
    )
    display_name: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True, doc="Shown in the admin table; optional."
    )
    role: Mapped[str] = mapped_column(
        String(16), nullable=False, server_default=text("'operator'")
    )
    password_hash: Mapped[str] = mapped_column(
        String(256),
        nullable=False,
        doc="PBKDF2-HMAC-SHA256: pbkdf2_sha256$<iterations>$<salt>$<digest>.",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    created_by: Mapped[Optional[str]] = mapped_column(
        String(36), nullable=True, doc="Operator id of the administrator, when known."
    )
    revoked_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        doc="Revoked accounts keep their row: their sessions and tokens must "
        "still be nameable in the admin table.",
    )
    last_login_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    @property
    def active(self) -> bool:
        return self.revoked_at is None


class Session(Base):
    """One logged-in browser.

    The cookie carries only the id; everything that decides whether the session
    is still good lives here, so revoking is a single UPDATE and takes effect on
    the next request.
    """

    __tablename__ = "sessions"
    __table_args__ = (Index("ix_sessions_operator_id", "operator_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    operator_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("operators.id", ondelete="CASCADE"), nullable=False
    )
    ip: Mapped[str] = mapped_column(
        String(64), nullable=False, doc="Client address as the console proxy reported it."
    )
    user_agent: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    revoked_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    #: Read-only convenience for the administrator page; the row is the authority,
    #: this only saves a second query per listed session.
    operator: Mapped["Operator"] = relationship("Operator", lazy="joined")


class ApiToken(Base):
    """A credential for a program, bound to the operator who minted it."""

    __tablename__ = "api_tokens"
    __table_args__ = (
        Index("ix_api_tokens_operator_id", "operator_id"),
        Index("ux_api_tokens_token_hash", "token_hash", unique=True),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    operator_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("operators.id", ondelete="CASCADE"), nullable=False
    )
    label: Mapped[str] = mapped_column(
        String(64), nullable=False, doc="What it is for, e.g. 'line PLC bridge'."
    )
    prefix: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        doc="First characters of the secret, so two tokens can be told apart in a table.",
    )
    token_hash: Mapped[str] = mapped_column(
        String(64), nullable=False, doc="SHA-256 of the secret; the secret is not stored."
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    last_used_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    revoked_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


    #: The account this token acts for; joined so a listing costs one query.
    operator: Mapped["Operator"] = relationship("Operator", lazy="joined")
