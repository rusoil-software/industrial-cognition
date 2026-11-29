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
# ==============================================================================
"""The /robot routes, called directly with the runtime stubbed out.

Two things matter here and neither is HTTP plumbing: a controller that does not
answer must be a 503 with a reason an operator can read, and discovery must
distinguish "nothing answered" from "the simulator answered" in its hint. A route
that returned 200 with `{"devices": []}` would make both invisible in the console.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("pydantic")

from fastapi import HTTPException  # noqa: E402  (after importorskip)

from src.api import robot as robot_routes  # noqa: E402
from src.api import runtime  # noqa: E402


def device(host="modbus-sim", port=502, kind="simulator", reachable=True) -> dict:
    return {
        "host": host,
        "port": port,
        "unit_id": 1,
        "reachable": reachable,
        "kind": kind,
        "latency_ms": 1.2,
        "error": None,
        "identity": 0x534D if reachable else None,
    }


def test_status_is_the_runtime_snapshot(monkeypatch) -> None:
    snapshot = {"enabled": True, "armed": False, "link": {"connected": True}}
    monkeypatch.setattr(runtime, "robot_status", lambda: snapshot)
    assert robot_routes.robot_status() == snapshot


def test_discovery_keeps_only_the_endpoints_that_answered(monkeypatch) -> None:
    seen: dict = {}

    def fake_discover(hosts=None, port=None, timeout=0.5):
        seen.update({"hosts": hosts, "port": port, "timeout": timeout})
        return [device(), device(host="10.0.0.9", reachable=False, kind="none")]

    monkeypatch.setattr(runtime, "robot_discover", fake_discover)
    body = robot_routes.DiscoverRequest(hosts=["10.0.0.9"], port=1502, timeout=0.25)
    payload = robot_routes.robot_discover(body)

    assert [item["host"] for item in payload["reachable"]] == ["modbus-sim"]
    assert seen == {"hosts": ["10.0.0.9"], "port": 1502, "timeout": 0.25}
    assert "simulator" in payload["hint"]


def test_discovery_with_nothing_answering_says_so(monkeypatch) -> None:
    monkeypatch.setattr(
        runtime,
        "robot_discover",
        lambda hosts=None, port=None, timeout=0.5: [device(reachable=False, kind="none")],
    )
    payload = robot_routes.robot_discover(None)
    assert payload["reachable"] == []
    assert payload["hint"].startswith("Nothing answered")


def test_a_controller_that_does_not_answer_is_a_503(monkeypatch) -> None:
    monkeypatch.setattr(runtime, "robot_set_target", lambda host, port, unit_id: False)
    monkeypatch.setattr(
        runtime,
        "robot_status",
        lambda: {"target": {"host": "10.0.0.9"}, "link": {"connected": False}},
    )
    with pytest.raises(HTTPException) as caught:
        robot_routes.robot_target(robot_routes.TargetRequest(host="10.0.0.9"))
    assert caught.value.status_code == 503
    assert caught.value.detail["target"]["host"] == "10.0.0.9"


def test_a_controller_that_answers_returns_the_status(monkeypatch) -> None:
    monkeypatch.setattr(runtime, "robot_set_target", lambda host, port, unit_id: True)
    monkeypatch.setattr(
        runtime,
        "robot_status",
        lambda: {"target": {"host": "modbus-sim"}, "link": {"connected": True}},
    )
    payload = robot_routes.robot_target(robot_routes.TargetRequest(host="modbus-sim"))
    assert payload["link"]["connected"] is True


def test_arming_returns_the_new_state(monkeypatch) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(runtime, "robot_set_armed", lambda armed: calls.append(armed) or armed)
    monkeypatch.setattr(runtime, "robot_status", lambda: {"enabled": True})
    payload = robot_routes.robot_arm(robot_routes.ArmRequest(armed=True))
    assert payload["armed"] is True
    assert calls == [True]


def test_the_stream_switch_returns_the_new_state(monkeypatch) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(
        runtime, "robot_set_streaming", lambda enabled: calls.append(enabled) or enabled
    )
    monkeypatch.setattr(runtime, "robot_status", lambda: {"enabled": True})
    payload = robot_routes.robot_stream(robot_routes.StreamRequest(enabled=True))
    assert payload["streaming"] is True
    assert calls == [True]


def test_the_stream_switch_can_pause(monkeypatch) -> None:
    monkeypatch.setattr(runtime, "robot_set_streaming", lambda enabled: enabled)
    monkeypatch.setattr(runtime, "robot_status", lambda: {"enabled": True})
    payload = robot_routes.robot_stream(robot_routes.StreamRequest(enabled=False))
    assert payload["streaming"] is False


def test_a_test_move_without_a_link_is_a_503(monkeypatch) -> None:
    monkeypatch.setattr(
        runtime,
        "robot_test_move",
        lambda **kwargs: {"executed": False, "reason": "NOT_CONNECTED"},
    )
    monkeypatch.setattr(runtime, "robot_status", lambda: {"link": {"connected": False}})
    with pytest.raises(HTTPException) as caught:
        robot_routes.robot_test(robot_routes.TestMoveRequest())
    assert caught.value.status_code == 503


def test_a_test_move_reports_the_read_back(monkeypatch) -> None:
    monkeypatch.setattr(
        runtime,
        "robot_test_move",
        lambda **kwargs: {
            "executed": True,
            "reason": "OK",
            "verified": True,
            "readback": {"xy": [16500, 16500], "trigger": 1},
        },
    )
    payload = robot_routes.robot_test(robot_routes.TestMoveRequest(x_norm=0.5, y_norm=0.5))
    assert payload["verified"] is True
    assert payload["readback"]["trigger"] == 1
