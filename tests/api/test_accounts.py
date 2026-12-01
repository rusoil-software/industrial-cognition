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
"""The account rules that can be pinned without a database.

Everything here runs on the real modules with a fake session where a query would
be needed: the value being asserted is the *rule* (who may do what, what counts
as public, how a password is verified), and those rules live above SQL.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("pydantic")

from fastapi import HTTPException  # noqa: E402

from src.api import auth  # noqa: E402
from src.api.accounts import admin, identity, secrets  # noqa: E402


class _Request:
    """The bits of a Starlette request the identity layer reads."""

    def __init__(self, host: str = "10.0.0.5", headers=None, cookies=None, query=None):
        self.headers = headers or {}
        self.cookies = cookies or {}
        self.query_params = query or {}
        self.client = type("Client", (), {"host": host})()
        self.state = type("State", (), {})()


# --------------------------------------------------------------------------- #
# Passwords and tokens
# --------------------------------------------------------------------------- #
def test_a_password_verifies_only_against_itself() -> None:
    encoded = secrets.hash_password("correct horse battery")
    assert secrets.verify_password("correct horse battery", encoded) is True
    assert secrets.verify_password("correct horse batterY", encoded) is False


def test_two_hashes_of_one_password_differ() -> None:
    """A per-hash salt, or a leaked table is a rainbow table."""
    first = secrets.hash_password("same password")
    second = secrets.hash_password("same password")
    assert first != second
    assert secrets.sha256_hex("x") not in first


def test_a_malformed_hash_verifies_nothing() -> None:
    for encoded in ("", "plain", "pbkdf2_sha256$notanint$aa$bb", "md5$1$a$b"):
        assert secrets.verify_password("anything", encoded) is False


def test_an_api_token_is_random_prefixed_and_hashable() -> None:
    token = secrets.new_api_token()
    assert token.startswith("ic_")
    assert len(token) == 3 + 48
    assert token != secrets.new_api_token()
    digest = secrets.sha256_hex(token)
    assert len(digest) == 64 and token not in digest


def test_the_console_token_is_a_sha256_sized_hex_string() -> None:
    token = secrets.new_console_token()
    assert len(token) == 64
    assert all(character in "0123456789abcdef" for character in token)


# --------------------------------------------------------------------------- #
# Who may do what
# --------------------------------------------------------------------------- #
def test_the_station_may_watch_but_may_not_administer_or_mint() -> None:
    station = identity.Identity(kind="station", ip="127.0.0.1", role="station")
    assert station.may_operate() is True
    assert station.may_administer() is False
    assert station.may_issue_tokens() is False


def test_an_operator_may_operate_and_mint_its_own_tokens_only() -> None:
    operator = identity.Identity(kind="session", ip="10.0.0.9", username="anna", role="operator")
    assert operator.may_operate() is True
    assert operator.may_administer() is False
    assert operator.may_issue_tokens() is True


def test_an_administrator_may_do_everything() -> None:
    administrator = identity.Identity(kind="session", ip="10.0.0.9", username="root", role="admin")
    assert (administrator.may_operate(), administrator.may_administer()) == (True, True)


def test_an_anonymous_caller_may_do_nothing() -> None:
    assert identity.ANONYMOUS.authenticated is False
    assert identity.ANONYMOUS.may_operate() is False


def test_require_admin_refuses_the_station() -> None:
    station = identity.Identity(kind="station", ip="127.0.0.1", role="station")
    request = _Request(host="127.0.0.1")
    request.state.identity = station
    with pytest.raises(HTTPException) as caught:
        identity.require_admin(request, db=None)
    assert caught.value.status_code == 403


def test_the_forwarded_address_beats_the_socket_address() -> None:
    """The console proxy overwrites X-Real-IP, so a LAN browser is not loopback."""
    proxied = _Request(host="127.0.0.1", headers={"x-real-ip": "192.168.1.44"})
    assert identity.client_ip(proxied) == "192.168.1.44"
    assert identity.is_station_request(proxied) is False


def test_a_loopback_caller_is_the_station() -> None:
    assert identity.is_station_request(_Request(host="127.0.0.1")) is True
    assert identity.is_station_request(_Request(host="::1")) is True
    assert identity.is_station_request(_Request(host="10.1.2.3")) is False


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "path",
    ["/auth/login", "/auth/status", "/auth/operators", "/index.html", "/app.js", "/vendor/vue.js"],
)
def test_the_login_surface_is_public(path: str) -> None:
    assert auth.is_protected(path) is False


@pytest.mark.parametrize("path", ["/admin/overview", "/account/tokens", "/cameras", "/settings/camera"])
def test_administration_and_accounts_need_a_caller(path: str) -> None:
    assert auth.is_protected(path) is True


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #
class _Recorder:
    def __init__(self, existing: int = 0):
        self.existing = existing

    def count_operators(self, _db, *, only_active=True):  # noqa: ANN001 - fake
        return self.existing

    def create_operator(self, _db, **kwargs):  # noqa: ANN001 - fake
        return type("Operator", (), {"id": "op-1", "username": kwargs["username"], "role": kwargs["role"]})()


def test_bootstrap_is_refused_from_anywhere_but_the_station(monkeypatch) -> None:
    request = _Request(host="192.168.1.50")
    request.state.identity = identity.Identity(kind="anonymous", ip="192.168.1.50")
    monkeypatch.setattr(admin, "service", _Recorder())

    with pytest.raises(HTTPException) as caught:
        admin.bootstrap(request, admin.BootstrapRequest(username="boss", password="longenough"), None)
    assert caught.value.status_code == 403


def test_bootstrap_is_refused_once_an_administrator_exists(monkeypatch) -> None:
    request = _Request(host="127.0.0.1")
    request.state.identity = identity.Identity(kind="station", ip="127.0.0.1", role="station")
    monkeypatch.setattr(admin, "service", _Recorder(existing=1))

    with pytest.raises(HTTPException) as caught:
        admin.bootstrap(request, admin.BootstrapRequest(username="boss", password="longenough"), None)
    assert caught.value.status_code == 409


def test_the_first_administrator_is_created_from_the_station(monkeypatch) -> None:
    request = _Request(host="127.0.0.1")
    request.state.identity = identity.Identity(kind="station", ip="127.0.0.1", role="station")
    monkeypatch.setattr(admin, "service", _Recorder(existing=0))

    created = admin.bootstrap(
        request, admin.BootstrapRequest(username="boss", password="longenough"), None
    )
    assert created["role"] == "admin"


def test_the_administrator_page_names_the_monitoring_services() -> None:
    names = admin.links()
    assert {"Prometheus", "Grafana", "Loki"} <= set(names)
