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
"""Accounts, sessions and API tokens.

`doc/access-control.md` is the contract. The pieces:

- `identity` - who is calling, and what that identity may do.
- `service`  - the rules for operators, sessions and tokens (no HTTP here).
- `secrets`  - password hashing and token generation, standard library only.
- `router`   - login/logout/status, the username picker, my own tokens.
- `admin`    - the administrator's surface, refused to the station identity.
"""

from __future__ import annotations

from src.api.accounts.admin import router as admin_router
from src.api.accounts.identity import (
    Identity,
    optional_identity,
    require_admin,
    require_identity,
    require_login,
    resolve_identity,
)
from src.api.accounts.router import router as accounts_router

__all__ = [
    "Identity",
    "accounts_router",
    "admin_router",
    "optional_identity",
    "require_admin",
    "require_identity",
    "require_login",
    "resolve_identity",
]
