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
"""Hashing and random secrets for accounts.

Deliberately stdlib only (`hashlib`, `hmac`, `secrets`): the API image already
carries `cryptography` for camera passwords and `pyjwt` for session cookies, but
a password KDF is the one thing not worth adding a dependency for - PBKDF2 is in
`hashlib`, needs no compilation, and its parameters are stored with the hash so
they can be raised later without invalidating existing accounts.

Two rules that the rest of the code depends on:

* comparisons of secrets go through :func:`hmac.compare_digest`, never `==`;
* nothing here decides policy. Whether a token is still allowed is a database
  question (`src/api/accounts/service.py`).
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

__all__ = [
    "PASSWORD_ITERATIONS",
    "hash_password",
    "new_api_token",
    "new_console_token",
    "sha256_hex",
    "verify_password",
]

#: 200k is the OWASP figure for PBKDF2-HMAC-SHA256 in 2023+ and costs ~60 ms on
#: the deployment's CPU, which is invisible on a login and expensive in bulk.
PASSWORD_ITERATIONS = 200_000

#: Prefix on every minted API token. It makes a leaked credential recognisable in
#: a log or a git history, and it gives the guard a cheap way to tell "this is an
#: API token" from "this is a session JWT" before it touches the database.
API_TOKEN_PREFIX = "ic_"


def sha256_hex(value: str) -> str:
    """Hex SHA-256 of ``value``.

    Used for API tokens rather than PBKDF2 on purpose: a token is 48 random
    characters, so there is nothing to brute force, and the guard hashes on every
    request - a 200k-iteration KDF per request would cost more than the request.
    """
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def hash_password(password: str, *, iterations: int = PASSWORD_ITERATIONS) -> str:
    """Return ``pbkdf2_sha256$<iterations>$<salt>$<digest>`` for storage."""
    if not password:
        raise ValueError("password must not be empty")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    """Check ``password`` against a value produced by :func:`hash_password`.

    A malformed or unknown-format hash returns ``False`` instead of raising: a
    corrupted row must fail closed, and an exception here would surface as a 500
    that tells an attacker the row exists.
    """
    try:
        algorithm, iterations, salt_hex, digest_hex = encoded.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def new_api_token() -> str:
    """48 random characters after the prefix - enough that guessing is hopeless."""
    return API_TOKEN_PREFIX + secrets.token_hex(24)


def new_console_token() -> str:
    """The value `install.ps1` generates for ``AUTH_TOKEN``.

    Sixty-four hex characters, i.e. the output of a SHA-256-sized random draw, as
    asked for: unique per installation, letters and numbers only, unguessable, and
    short enough to paste from a terminal.
    """
    return secrets.token_hex(32)
