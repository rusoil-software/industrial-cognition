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

import socket
from types import SimpleNamespace

from datetime import datetime, timedelta, timezone

import pytest

from src.robot.block import (
    BLOCK_MAGIC,
    BLOCK_VERSION,
    HEADER_FLAG_ANY,
    HEADER_FLAG_STALE,
    HEADER_REGISTERS,
    RECORD_REGISTERS,
    decode_block,
)
from src.robot.bridge import RobotBridge, RobotTarget, discover_device
from src.robot.geometry import CameraGeometry, DEFAULT_GEOMETRY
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
    publish_block: bool = False,
    streaming: bool = True,
    **kwargs,
) -> RobotBridge:
    """A bridge against the live simulator, with the publication stream on.

    `streaming` defaults to True here, unlike the service, because most of these
    tests are about what happens to a frame once an operator has switched the stream
    on; `test_the_stream_is_paused_until_an_operator_starts_it` covers the default.

    `publish_block` defaults to False even though the service default is on: the arm
    tests are about the *move* registers, and having three block writes in the trace
    of every one of them hides what they are asserting. The block has its own tests
    below, which switch it on.
    """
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
        publish_block=publish_block,
        streaming=streaming,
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
def test_a_controller_that_comes_back_is_reconnected_without_a_restart(
    server: SimulatorServer,
) -> None:
    """A power-cycled controller must not need the service restarted.

    The socket under the bridge dies when the controller reboots; the next frame
    has to notice that and re-open, or the PLC stops receiving answers until
    somebody restarts the API — the failure mode this test exists to prevent.
    """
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
    )
    bridge.set_armed(True)
    assert bridge.on_result(payload([detection(0.2, 0.2)]))["executed"] is True

    service.close()  # the socket dies, the simulator does not
    clock.advance(0.1)

    again = bridge.on_result(payload([detection(0.4, 0.4)]))
    assert again["executed"] is True
    assert bridge.status()["link"]["connected"] is True


def test_a_controller_that_never_answers_backs_off(monkeypatch) -> None:
    """Nothing listening: every frame fails, then the bridge stops hammering."""
    clock = FakeClock()
    # A port that was closed a moment ago: connecting cannot succeed.
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    dead_port = probe.getsockname()[1]
    probe.close()

    monkeypatch.setenv("MODBUS_TIMEOUT_SECONDS", "0.2")
    bridge = RobotBridge(
        enabled=True,
        target=RobotTarget(host="127.0.0.1", port=dead_port),
        clock=clock,
        max_consecutive_failures=2,
        backoff_seconds=30.0,
    )
    bridge.set_armed(True)

    first = bridge.on_result(payload([detection(0.2, 0.2)]))
    assert first["executed"] is False
    clock.advance(0.1)
    second = bridge.on_result(payload([detection(0.8, 0.8)]))
    assert second["executed"] is False

    status = bridge.status()
    assert status["counters"]["failed"] >= 2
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

# --------------------------------------------------------------------------- #
# The publication block
# --------------------------------------------------------------------------- #
def read_block(server: SimulatorServer, bridge: RobotBridge) -> dict:
    """Read the block back through the same decoder the e2e script uses."""
    layout = bridge._layout
    values = server.controller.snapshot()
    header = [
        values.get(address, 0)
        for address in range(
            layout.block_register, layout.block_register + HEADER_REGISTERS
        )
    ]
    records = [
        values.get(address, 0)
        for address in range(
            layout.record_register,
            layout.record_register + layout.slots * RECORD_REGISTERS,
        )
    ]
    return decode_block(header, records)


def test_an_unarmed_bridge_still_publishes_the_block(server: SimulatorServer) -> None:
    """Arming governs motion; the block is the answer stream and always goes out."""
    bridge = bridge_for(server, publish_block=True)
    outcome = bridge.on_result(payload())
    assert outcome["executed"] is False
    assert outcome["reason"] == "NOT_ARMED"

    decoded = read_block(server, bridge)
    assert decoded["magic"] == BLOCK_MAGIC
    assert decoded["version"] == BLOCK_VERSION
    assert decoded["count"] == 1
    assert decoded["records"][0]["object_type"] == "metal_sheet"


def test_the_block_reaches_the_trigger_register(server: SimulatorServer) -> None:
    bridge = bridge_for(server, publish_block=True)
    bridge.on_result(payload())
    values = server.controller.snapshot()
    assert values[bridge._layout.trigger_register] == bridge._layout.trigger_value


def test_the_move_registers_stay_untouched_while_unarmed(server: SimulatorServer) -> None:
    """The block must not be mistaken for a move request."""
    mapping = RobotMapping()
    bridge = bridge_for(server, publish_block=True, mapping=mapping)
    bridge.on_result(payload())
    values = server.controller.snapshot()
    assert values.get(mapping.xy_register, 0) == 0
    assert values.get(mapping.trigger_register, 0) == 0


def test_the_block_carries_floor_millimetres(server: SimulatorServer) -> None:
    bridge = bridge_for(server, publish_block=True, geometry=DEFAULT_GEOMETRY)
    bridge.on_result(payload([detection(0.50, 0.50)]))

    record = read_block(server, bridge)["records"][0]
    floor = DEFAULT_GEOMETRY.floor_width_mm()
    assert record["x_mm"] == round(0.5 * floor)
    assert record["width_mm"] == round(0.10 * floor)
    assert record["confidence"] == pytest.approx(0.90, abs=1e-4)


def test_a_taller_camera_moves_the_numbers(server: SimulatorServer) -> None:
    """The whole point of the setting: same pixels, different millimetres."""
    short = bridge_for(server, publish_block=True)
    short.on_result(payload([detection(0.5, 0.5)]))
    short_x = read_block(server, short)["records"][0]["x_mm"]

    tall = bridge_for(
        server, publish_block=True, geometry=CameraGeometry(height_mm=5000.0)
    )
    tall.on_result(payload([detection(0.5, 0.5)]))
    tall_x = read_block(server, tall)["records"][0]["x_mm"]

    assert tall_x == pytest.approx(2 * short_x, rel=0.01)


def test_a_stale_frame_is_flagged_rather_than_withheld(server: SimulatorServer) -> None:
    bridge = bridge_for(server, publish_block=True)
    old = datetime.now(timezone.utc) - timedelta(seconds=10)
    bridge.on_result(
        SimpleNamespace(
            processed_timestamp=old,
            age_seconds=0.0,
            detections=[detection(0.5, 0.5)],
        )
    )
    decoded = read_block(server, bridge)
    assert decoded["stale"] is True
    assert decoded["flags"] & HEADER_FLAG_STALE


def test_an_empty_frame_publishes_an_empty_block(server: SimulatorServer) -> None:
    """A PLC must be able to tell "nothing there" from "nothing sent"."""
    bridge = bridge_for(server, publish_block=True)
    bridge.on_result(payload([]))
    decoded = read_block(server, bridge)
    assert decoded["count"] == 0
    assert not decoded["flags"] & HEADER_FLAG_ANY


def test_publication_can_be_switched_off(server: SimulatorServer) -> None:
    bridge = bridge_for(server, publish_block=False)
    bridge.on_result(payload())
    assert server.controller.writes == []


def test_every_published_frame_advances_the_sequence(server: SimulatorServer) -> None:
    bridge = bridge_for(server, publish_block=True)
    sequences = []
    for _ in range(3):
        bridge.on_result(payload())
        sequences.append(read_block(server, bridge)["sequence"])
    assert sequences == sorted(sequences)
    assert sequences[0] != sequences[-1]


def test_status_reports_the_block_configuration(server: SimulatorServer) -> None:
    bridge = bridge_for(server, publish_block=True)
    bridge.on_result(payload())
    status = bridge.status()
    block = status["block"]
    assert block["block_register"] == bridge._layout.block_register
    assert status["counters"]["published"] >= 1
    assert block["geometry"]["height_mm"] == DEFAULT_GEOMETRY.height_mm


def test_a_disabled_bridge_publishes_nothing(server: SimulatorServer) -> None:
    """Disabled means no socket at all, block included."""
    bridge = bridge_for(server, enabled=False, publish_block=True)
    assert bridge.on_result(payload())["reason"] == "DISABLED"
    assert server.controller.writes == []


# --------------------------------------------------------------------------- #
# The live stream switch
# --------------------------------------------------------------------------- #
def test_the_stream_is_paused_until_an_operator_starts_it(server: SimulatorServer) -> None:
    """A restart must not start writing to a bus nobody asked it to write to."""
    bridge = bridge_for(server, publish_block=True, streaming=False)
    outcome = bridge.on_result(payload())

    assert bridge.streaming is False
    assert outcome["published"] == {"written": False, "reason": "NOT_STREAMING"}
    assert bridge.status()["counters"]["skipped_not_streaming"] == 1
    assert server.controller.writes == []


def test_the_stream_defaults_to_paused_without_a_deployment_override(monkeypatch) -> None:
    monkeypatch.delenv("ROBOT_STREAM", raising=False)
    bridge = RobotBridge(enabled=False)
    assert bridge.streaming is False


def test_the_environment_can_start_the_stream_on(monkeypatch) -> None:
    """An unattended line whose controller is there from boot does not want a click."""
    monkeypatch.setenv("ROBOT_STREAM", "1")
    bridge = RobotBridge(enabled=False)
    assert bridge.streaming is True


def test_switching_the_stream_on_publishes_the_next_frame(server: SimulatorServer) -> None:
    bridge = bridge_for(server, publish_block=True, streaming=False)
    bridge.on_result(payload())
    assert server.controller.writes == []

    assert bridge.set_streaming(True) is True
    outcome = bridge.on_result(payload())

    assert outcome["published"]["written"] is True
    assert read_block(server, bridge)["magic"] == BLOCK_MAGIC


def test_pausing_the_stream_stops_the_writes_and_keeps_the_link(
    server: SimulatorServer,
) -> None:
    bridge = bridge_for(server, publish_block=True)
    bridge.on_result(payload())
    assert bridge.status()["counters"]["published"] == 1

    assert bridge.set_streaming(False) is False
    outcome = bridge.on_result(payload())

    assert outcome["published"]["reason"] == "NOT_STREAMING"
    assert bridge.status()["counters"]["published"] == 1
    # The link stays open: a paused stream is a normal operating state, not a fault.
    assert bridge.status()["link"]["connected"] is True


def test_streaming_does_not_arm_the_link(server: SimulatorServer) -> None:
    """The two switches answer different questions and must not move together."""
    bridge = bridge_for(server, publish_block=True, streaming=True)
    outcome = bridge.on_result(payload())

    assert bridge.streaming is True
    assert bridge.armed is False
    assert outcome["executed"] is False
    assert outcome["reason"] == "NOT_ARMED"
    assert server.controller.snapshot().get(RobotMapping().xy_register, 0) == 0


def test_arming_does_not_start_the_stream(server: SimulatorServer) -> None:
    bridge = bridge_for(server, publish_block=True, streaming=False)
    bridge.set_armed(True)
    outcome = bridge.on_result(payload())

    assert outcome["published"]["reason"] == "NOT_STREAMING"
    assert outcome["executed"] is True



