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
"""Request-scoped database session for the account endpoints.

Same shape and same commit-on-success rule as `src/api/settings/dependencies.py`,
repeated for the reason given there: domains do not import each other's plumbing.
"""

from __future__ import annotations

from typing import Iterator

from sqlalchemy.orm import Session

from src.api.storage.database import make_session_factory

__all__ = ["get_db"]

_FACTORY = None


def get_db() -> Iterator[Session]:
    global _FACTORY
    if _FACTORY is None:
        _FACTORY = make_session_factory()
    session = _FACTORY()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
