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
"""The frame-to-controller bridge: gates, duplicate suppression, failure policy.

Every test here drives a real ``SimulatorServer`` over TCP, so the assertions are
about bytes that actually reached a socket. The gates are the interesting part: an
unarmed or failing link must be *quiet*, because a bridge that retries hard is worse
than a bridge that reports why it is not moving anything.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.robot.bridge import RobotBridge, RobotTarget, discover_device
from src.robot.integration_manager import RobotMapping
from src.robot.service import ModbusService
from src.robot.simulator import SimulatorServer
from src.robot.transports import TcpTransport


class FakeClock:
    """A clock the test moves by hand, so throttle and backoff are deterministic."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def payload(
    detections: list[SimpleNamespace] | None = None,
    *,
    age_seconds: float = 0.0,
) -> SimpleNamespace:
    """A vision payload with one metal sheet, a 0.10 box centred on the point."""
    if detections is None:
        detections = [detection(0.50, 0.50)]
    return SimpleNamespace(
        processed_timestamp=None,
        age_seconds=age_seconds,
        detections=detections,
    )


def detection(x: float, y: float, *, confidence: float = 0.90) -> SimpleNamespace:
    return SimpleNamespace(
        object_type="metal_sheet",
        confidence=confidence,
        x_norm=x - 0.05,
        y_norm=y - 0.05,
        width_norm=0.10,
        height_norm=0.10,
    )


@pytest.fixture()
def server() -> SimulatorServer:
    with SimulatorServer(host="127.0.0.1", port=0) as running:
        yield running


def bridge_for(
    server: SimulatorServer,
    *,
    enabled: bool = True,
    dry_run: bool = False,
    clock: FakeClock | None = None,
    **kwargs,
) -> RobotBridge:
    service = ModbusService(
        TcpTransport(host=server.host, port=server.port, timeout=2.0),
        retries=0,
        retry_delay=0.0,
    )
    assert service.connect() is True
    return RobotBridge(
        enabled=enabled,
        dry_run=dry_run,
        service=service,
        target=RobotTarget(host=server.host, port=server.port),
        clock=clock or FakeClock(),
        **kwargs,
    )


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def test_discovery_recognises_the_simulator(server: SimulatorServer) -> None:
    found = discover_device(server.host, server.port, 1, timeout=1.0)
    assert found["reachable"] is True
    assert found["kind"] == "simulator"
    assert found["latency_ms"] >= 0.0


def test_discovery_reports_a_closed_port_as_unreachable() -> None:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]
    found = discover_device("127.0.0.1", free_port, 1, timeout=0.2)
    assert found["reachable"] is False
    assert found["kind"] == "none"


def test_the_bridge_discovers_its_configured_target(server: SimulatorServer) -> None:
    bridge = bridge_for(server)
    devices = bridge.discover(hosts=[server.host], port=server.port, timeout=0.2)
    reachable = [device for device in devices if device["reachable"]]
    assert reachable and reachable[0]["kind"] == "simulator"


# --------------------------------------------------------------------------- #
# Gates
# --------------------------------------------------------------------------- #
def test_a_disabled_bridge_says_so_and_writes_nothing(server: SimulatorServer) -> None:
    bridge = bridge_for(server, enabled=False)
    outcome = bridge.on_result(payload())
    assert outcome["executed"] is False
    assert outcome["reason"] == "DISABLED"
    assert server.controller.writes == []


def test_an_unarmed_bridge_says_so_and_writes_nothing(server: SimulatorServer) -> None:
    bridge = bridge_for(server)
    outcome = bridge.on_result(payload())
    assert outcome["executed"] is False
    assert outcome["reason"] == "NOT_ARMED"
    assert server.controller.writes == []


def test_arming_lets_the_frame_through(server: SimulatorServer) -> None:
    bridge = bridge_for(server, mapping=RobotMapping(min_confidence=0.75))
    assert bridge.set_armed(True) is True
    outcome = bridge.on_result(payload())
    assert outcome["executed"] is True
    # The bytes that matter: the xy pair and the trigger, at the mapped addresses.
    snapshot = server.controller.snapshot()
    command = outcome["command"]
    assert snapshot[RobotMapping().xy_register] == command["x_units"]
    assert snapshot[RobotMapping().xy_register + 1] == command["y_units"]
    assert snapshot[RobotMapping().trigger_register] == RobotMapping().trigger_value


def test_a_low_confidence_detection_is_filtered_out(server: SimulatorServer) -> None:
    """Filtering, not refusal: the manager only acts on detections above the floor."""
    bridge = bridge_for(server, mapping=RobotMapping(min_confidence=0.95))
    bridge.set_armed(True)
    outcome = bridge.on_result(payload([detection(0.5, 0.5, confidence=0.60)]))
    assert outcome["executed"] is False
    assert outcome["reason"] == "NO_TARGET"
    assert server.controller.writes == []


def test_an_unexpected_object_type_is_filtered_out(server: SimulatorServer) -> None:
    bridge = bridge_for(server, mapping=RobotMapping(allowed_types=("pallet",)))
    bridge.set_armed(True)
    assert bridge.on_result(payload())["reason"] == "NO_TARGET"
    assert server.controller.writes == []


def test_a_frame_with_no_detections_is_refused(server: SimulatorServer) -> None:
    bridge = bridge_for(server)
    bridge.set_armed(True)
    outcome = bridge.on_result(payload([]))
    assert outcome["executed"] is False
    assert outcome["reason"] == "NO_TARGET"


def test_the_same_target_is_not_rewritten_within_the_heartbeat(
    server: SimulatorServer,
) -> None:
    """A stationary sheet must not flood the controller: five frames, one write pair."""
    clock = FakeClock()
    bridge = bridge_for(server, clock=clock, heartbeat_seconds=10.0)
    bridge.set_armed(True)

    assert bridge.on_result(payload())["executed"] is True
    for _ in range(4):
        clock.advance(0.2)
        assert bridge.on_result(payload())["reason"] == "DUPLICATE"

    writes = [write for write in server.controller.writes]
    assert len(writes) == 2  # xy pair + trigger
    assert bridge.status()["counters"]["skipped_duplicate"] >= 4


def test_the_heartbeat_rewrites_an_unchanged_target(server: SimulatorServer) -> None:
    clock = FakeClock()
    bridge = bridge_for(server, clock=clock, heartbeat_seconds=10.0)
    bridge.set_armed(True)
    assert bridge.on_result(payload())["executed"] is True
    clock.advance(11.0)
    assert bridge.on_result(payload())["executed"] is True


def test_a_moved_target_is_written_immediately(server: SimulatorServer) -> None:
    bridge = bridge_for(server)
    bridge.set_armed(True)
    assert bridge.on_result(payload([detection(0.20, 0.20)]))["executed"] is True
    assert bridge.on_result(payload([detection(0.80, 0.80)]))["executed"] is True


def test_the_minimum_interval_throttles_a_busy_loop(server: SimulatorServer) -> None:
    clock = FakeClock()
    bridge = bridge_for(server, clock=clock, min_interval_seconds=1.0, heartbeat_seconds=0.0)
    bridge.set_armed(True)
    assert bridge.on_result(payload([detection(0.2, 0.2)]))["executed"] is True
    assert bridge.on_result(payload([detection(0.8, 0.8)]))["reason"] == "THROTTLED"


# --------------------------------------------------------------------------- #
# Dry run, test move, reporting
# --------------------------------------------------------------------------- #
def test_a_dry_run_plans_without_writing(server: SimulatorServer) -> None:
    bridge = bridge_for(server, dry_run=True)
    bridge.set_armed(True)
    outcome = bridge.on_result(payload())
    assert outcome["reason"] == "DRY_RUN"
    assert outcome["command"]["x_units"] > 0
    assert server.controller.writes == []


def test_a_test_move_is_written_and_read_back(server: SimulatorServer) -> None:
    # The synthetic payload is built from the real pydantic schemas, so this one needs
    # pydantic - present in the images and in CI, absent from a bare source checkout.
    pytest.importorskip("pydantic")
    bridge = bridge_for(server)
    result = bridge.send_test_move(0.50, 0.50)
    assert result["executed"] is True
    assert result["verified"] is True
    assert result["readback"]["xy"] == [
        result["command"]["x_units"],
        result["command"]["y_units"],
    ]
    assert result["readback"]["trigger"] == 1


def test_a_test_move_on_a_closed_link_is_refused() -> None:
    bridge = RobotBridge(enabled=True, target=RobotTarget(host="", port=502))
    assert bridge.send_test_move(0.5, 0.5)["reason"] == "NOT_CONNECTED"


def test_status_describes_the_link_and_the_mapping(server: SimulatorServer) -> None:
    bridge = bridge_for(server)
    status = bridge.status()
    assert status["enabled"] is True
    assert status["armed"] is False
    assert status["link"]["connected"] is True
    assert status["link"]["simulated"] is False
    assert status["target"]["host"] == server.host
    assert status["mapping"]["xy_register"] == RobotMapping().xy_register
    assert set(status["counters"]) >= {"sent", "refused", "failed", "skipped_unarmed"}


def test_disarming_forgets_the_last_target(server: SimulatorServer) -> None:
    bridge = bridge_for(server)
    bridge.set_armed(True)
    assert bridge.on_result(payload())["executed"] is True
    bridge.set_armed(False)
    bridge.set_armed(True)
    # Re-arming must re-send the target even though nothing moved.
    assert bridge.on_result(payload())["executed"] is True


# --------------------------------------------------------------------------- #
# Failure policy
# --------------------------------------------------------------------------- #
def test_a_dead_link_is_reported_once_and_then_backed_off(server: SimulatorServer) -> None:
    clock = FakeClock()
    service = ModbusService(
        TcpTransport(host=server.host, port=server.port, timeout=2.0),
        retries=0,
        retry_delay=0.0,
    )
    assert service.connect() is True
    bridge = RobotBridge(
        enabled=True,
        service=service,
        target=RobotTarget(host=server.host, port=server.port),
        clock=clock,
        max_consecutive_failures=2,
        backoff_seconds=30.0,
    )
    bridge.set_armed(True)
    service.close()  # the controller goes away mid-shift

    first = bridge.on_result(payload([detection(0.2, 0.2)]))
    assert first["executed"] is False
    clock.advance(0.1)
    second = bridge.on_result(payload([detection(0.8, 0.8)]))
    assert second["executed"] is False

    status = bridge.status()
    assert status["counters"]["failed"] >= 1
    assert status["link"]["in_backoff"] is True
    third = bridge.on_result(payload([detection(0.6, 0.6)]))
    assert third["reason"] == "BACKOFF"


def test_select_target_reconnects_and_reports_failure() -> None:
    bridge = RobotBridge(enabled=True, target=RobotTarget(host="127.0.0.1", port=1))
    assert bridge.select_target("127.0.0.1", 1, 1) is False
    assert bridge.status()["link"]["connected"] is False

def test_the_mapping_can_be_tuned_from_the_environment(monkeypatch) -> None:
    """A deployment whose prompt is `conveyor belt` must be able to say so.

    Without this, the only way to change what the bridge moves for is an image rebuild.
    """
    monkeypatch.setenv("ROBOT_ALLOWED_TYPES", "conveyor belt, metal sheet")
    monkeypatch.setenv("ROBOT_MIN_CONFIDENCE", "0.42")

    bridge = RobotBridge(enabled=False)

    assert bridge.status()["mapping"]["allowed_types"] == ["conveyor belt", "metal sheet"]
    assert bridge.status()["mapping"]["min_confidence"] == 0.42


def test_a_broken_confidence_override_falls_back_to_the_default(monkeypatch) -> None:
    monkeypatch.setenv("ROBOT_MIN_CONFIDENCE", "confident")

    bridge = RobotBridge(enabled=False)

    assert bridge.status()["mapping"]["min_confidence"] == 0.75


def test_a_test_move_is_not_blocked_by_the_type_filter(server: SimulatorServer) -> None:
    """The test button must work in a deployment whose prompts name something else.

    `allowed_types` decides which *automatic* detections are worth moving for; an operator
    pressing "test move" has already decided. Confidence and workspace still apply.
    """
    pytest.importorskip("pydantic")
    bridge = bridge_for(server, mapping=RobotMapping(allowed_types=("conveyor belt",)))

    result = bridge.send_test_move(0.50, 0.50)

    assert result["executed"] is True, result
    assert result["verified"] is True
