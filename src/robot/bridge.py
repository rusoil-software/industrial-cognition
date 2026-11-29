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
# date   : 2026-Nov-28
# ==============================================================================

"""The hop from a finished frame to a Modbus write.

`src/robot` could already turn a detection into registers, but nothing in the running
service called it, so the last leg of the pipeline existed only in tests. This module is
that call site, and it is deliberately paranoid:

* **disabled by default** - a deployment that starts moving a robot because it was
  deployed is a bug (``ROBOT_ENABLED``);
* **armed at runtime, not at deploy time** - ``POST /robot/arm`` is a human act in front of
  the machine, and a pod restart disarms (see ``doc/robot-integration.md`` §3);
* **one write per distinct target** - the pipeline sees the same sheet on every frame;
  writing the same coordinates ten times a second is meaningless for a controller and
  corrosive on an RS-485 bus;
* **never raises into the capture loop** - the frame callback runs on the capture thread,
  so every failure is counted, reported through ``status()``, and the loop continues. A
  dead PLC must not stop the camera.

The design is recorded in ``doc/robot-integration.md``.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Sequence

from src.robot.block import (
    HEADER_REGISTERS,
    RECORD_REGISTERS,
    BlockLayout,
    build_block,
    decode_block,
    record_from_detection,
)
from src.robot.classes import known_classes
from src.robot.exceptions import (
    ModbusDeviceException,
    RobotError,
    RobotNotConnectedError,
)
from src.robot.geometry import CameraGeometry, DEFAULT_GEOMETRY, geometry_from_mapping
from src.robot.integration_manager import RobotCommandManager, RobotMapping
from src.robot.service import ModbusService
from src.robot.simulator import SIMULATOR_MAGIC
from src.robot.transports import SimulatedTransport, TcpTransport

__all__ = ["RobotBridge", "RobotTarget", "discover_device"]

logger = logging.getLogger(__name__)

#: Default probe list. The simulator's service name comes first so a developer cluster
#: finds it without configuration; the loopback entries cover a host-run container.
DEFAULT_DISCOVERY_HOSTS = "modbus-sim,localhost,127.0.0.1,host.docker.internal"


def _truthy(value: Optional[str]) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def _int_env(name: str, default: int) -> int:
    """Read an integer setting, falling back rather than refusing to start.

    A typo in a ConfigMap must not take the publication stream down: the default
    is valid by construction, and the warning names the variable so the typo is
    findable from the log.
    """
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        logger.warning("%s=%r is not an integer; using %s", name, raw, default)
        return default


@dataclass(frozen=True)
class RobotTarget:
    """Where the controller is. Frozen so a status read cannot be torn by a reselect."""

    host: str = ""
    port: int = 502
    unit_id: int = 1

    def describe(self) -> str:
        if not self.host:
            return "not configured"
        return f"{self.host}:{self.port} unit {self.unit_id}"

    def to_dict(self) -> dict[str, Any]:
        return {"host": self.host, "port": self.port, "unit_id": self.unit_id}


@dataclass
class _Counters:
    sent: int = 0
    refused: int = 0
    failed: int = 0
    skipped_disabled: int = 0
    skipped_unarmed: int = 0
    skipped_duplicate: int = 0
    skipped_backoff: int = 0
    #: Frames dropped because the operator has the publication stream switched off.
    skipped_not_streaming: int = 0
    #: Frames whose publication block was written, armed or not.
    published: int = 0
    #: Objects that did not fit `ROBOT_BLOCK_SLOTS` in the frame just published.
    skipped_capacity: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "sent": self.sent,
            "refused": self.refused,
            "failed": self.failed,
            "skipped_disabled": self.skipped_disabled,
            "skipped_unarmed": self.skipped_unarmed,
            "skipped_duplicate": self.skipped_duplicate,
            "skipped_backoff": self.skipped_backoff,
            "skipped_not_streaming": self.skipped_not_streaming,
            "published": self.published,
            "skipped_capacity": self.skipped_capacity,
        }


def discover_device(
    host: str, port: int = 502, unit_id: int = 1, timeout: float = 0.5
) -> dict[str, Any]:
    """Probe one endpoint and describe what answered.

    Two stages, because they answer different questions: a TCP connect says *something*
    is listening, and an FC03 read says *a Modbus server* is. A port opened by, say, an
    SSH daemon survives the first test and fails the second.

    Returns a dict with ``host``/``port``/``unit_id``/``reachable``/``kind`` and a
    ``detail`` string; ``kind`` is ``"simulator"``, ``"modbus"`` or ``"none"``.
    """
    started = time.perf_counter()
    result: dict[str, Any] = {
        "host": host,
        "port": port,
        "unit_id": unit_id,
        "reachable": False,
        "kind": "none",
        "detail": "",
        "latency_ms": None,
    }
    transport = TcpTransport(host=host, port=port, unit_id=unit_id, timeout=timeout)
    service = ModbusService(transport, retries=0)
    try:
        if not service.connect():
            result["detail"] = service.last_error or "connection refused"
            return result
        result["reachable"] = True
        try:
            identity = service.read_register(0)
            result["kind"] = "simulator" if identity == SIMULATOR_MAGIC else "modbus"
            result["detail"] = (
                "simulator: register 0 reports the simulator signature"
                if identity == SIMULATOR_MAGIC
                else "modbus server answered a register read"
            )
            result["identity"] = identity
        except ModbusDeviceException as exc:
            # A valid exception response still proves a Modbus server: an unmapped
            # register is normal on a controller that does not implement 0.
            result["kind"] = "modbus"
            result["detail"] = f"modbus server answered with an exception: {exc.detail}"
        except RobotError as exc:
            result["kind"] = "none"
            result["detail"] = f"port open but not Modbus: {exc.detail}"
        result["latency_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
        return result
    finally:
        service.close()


class RobotBridge:
    """Applies detections to a Modbus controller, with the gates from §3 of the design.

    One instance per process. The API owns it (`runtime.get_robot_bridge`), the pipeline
    calls `on_result`, and `/robot` reports `status()`.
    """

    def __init__(
        self,
        *,
        enabled: Optional[bool] = None,
        dry_run: Optional[bool] = None,
        target: Optional[RobotTarget] = None,
        mapping: Optional[RobotMapping] = None,
        service: Optional[ModbusService] = None,
        min_interval_seconds: Optional[float] = None,
        move_epsilon_units: Optional[int] = None,
        heartbeat_seconds: Optional[float] = None,
        max_consecutive_failures: int = 3,
        backoff_seconds: Optional[float] = None,
        geometry: Optional[CameraGeometry] = None,
        layout: Optional[BlockLayout] = None,
        publish_block: Optional[bool] = None,
        streaming: Optional[bool] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._enabled = _truthy(os.getenv("ROBOT_ENABLED")) if enabled is None else bool(enabled)
        self._dry_run = (
            _truthy(os.getenv("ROBOT_DRY_RUN")) if dry_run is None else bool(dry_run)
        )
        self._min_interval = (
            float(os.getenv("ROBOT_MIN_INTERVAL_SECONDS", "0.0") or 0.0)
            if min_interval_seconds is None
            else float(min_interval_seconds)
        )
        self._epsilon = (
            int(os.getenv("ROBOT_MOVE_EPSILON_UNITS", "50"))
            if move_epsilon_units is None
            else int(move_epsilon_units)
        )
        self._heartbeat = (
            float(os.getenv("ROBOT_HEARTBEAT_SECONDS", "10") or 10.0)
            if heartbeat_seconds is None
            else float(heartbeat_seconds)
        )
        self._max_failures = max(1, int(max_consecutive_failures))
        self._backoff = (
            float(os.getenv("ROBOT_RETRY_BACKOFF_SECONDS", "5") or 5.0)
            if backoff_seconds is None
            else float(backoff_seconds)
        )
        self._clock = clock
        self._mapping = mapping or self._mapping_from_environment()
        self._target = target or self._target_from_environment()
        self._service = service
        self._manager: Optional[RobotCommandManager] = None
        self._armed = False
        self._lock = threading.Lock()
        self._counters = _Counters()
        self._consecutive_failures = 0
        self._backoff_until = 0.0
        self._last: Optional[dict[str, Any]] = None
        self._last_written: Optional[tuple[float, int, int]] = None
        self._last_sent_at = 0.0
        self._link_error: Optional[str] = None

        # Publication block (`doc/modbus-block.md`). Independent of the arming state:
        # arming decides whether the arm may move, the block is the answer stream.
        self._publish_block = (
            _truthy(os.getenv("ROBOT_BLOCK_PUBLISH", "1"))
            if publish_block is None
            else bool(publish_block)
        )
        self._layout = layout or BlockLayout(
            block_register=_int_env("ROBOT_BLOCK_REGISTER", 40100),
            record_register=_int_env("ROBOT_BLOCK_RECORD_REGISTER", 40110),
            trigger_register=_int_env("ROBOT_BLOCK_TRIGGER_REGISTER", 40199),
            trigger_value=_int_env("ROBOT_BLOCK_TRIGGER_VALUE", 1),
            slots=_int_env("ROBOT_BLOCK_SLOTS", 8),
        )
        self._geometry = geometry or DEFAULT_GEOMETRY
        self._sequence = 0
        self._last_published_at = 0.0

        # Whether frames are offered to the controller at all. Runtime state, like
        # `armed`: an operator switches the stream on once a controller is selected
        # and off when it is not, and a restart never resumes writing on its own.
        # `ROBOT_STREAM=1` starts it on, for an unattended line whose controller is
        # expected to be there from boot.
        self._streaming = (
            _truthy(os.getenv("ROBOT_STREAM", "0")) if streaming is None else bool(streaming)
        )

        if service is not None:
            self._manager = RobotCommandManager(service, self._mapping, dry_run=self._dry_run)
        elif self._enabled:
            self._connect()

    # -- configuration -----------------------------------------------------
    @staticmethod
    def _mapping_from_environment() -> RobotMapping:
        """Build the mapping from the defaults plus the variables a deployment may set.

        Only the knobs an operator can legitimately know before the controller exists are
        exposed: which object types to move for, and how sure the model must be. The
        register addresses stay in `RobotMapping`, because they are a robot-side decision
        (see `doc/robot-interface.md`) and guessing them from a ConfigMap would be worse
        than reading them from one place.
        """
        overrides: dict[str, object] = {}
        allowed = os.getenv("ROBOT_ALLOWED_TYPES", "").strip()
        if allowed:
            overrides["allowed_types"] = tuple(
                part.strip() for part in allowed.split(",") if part.strip()
            )
        confidence = os.getenv("ROBOT_MIN_CONFIDENCE", "").strip()
        if confidence:
            try:
                overrides["min_confidence"] = float(confidence)
            except ValueError:
                logger.warning("ROBOT_MIN_CONFIDENCE=%r is not a number; ignoring it", confidence)
        return RobotMapping(**overrides)

    @staticmethod
    def _target_from_environment() -> RobotTarget:
        return RobotTarget(
            host=os.getenv("MODBUS_HOST", "").strip(),
            port=int(os.getenv("MODBUS_PORT", "502")),
            unit_id=int(os.getenv("MODBUS_SLAVE_ID", "1")),
        )

    def _build_service(self, target: RobotTarget) -> ModbusService:
        transport = TcpTransport(
            host=target.host,
            port=target.port,
            unit_id=target.unit_id,
            timeout=float(os.getenv("MODBUS_TIMEOUT_SECONDS", "1.0")),
        )
        return ModbusService(transport, retries=1)

    def _connect(self) -> bool:
        """(Re)connect to the current target. Never raises."""
        if self._service is not None:
            try:
                self._service.close()
            except Exception:  # noqa: BLE001 - closing a broken link must not raise
                logger.debug("closing the previous robot link failed", exc_info=True)
        if not self._target.host:
            self._service = None
            self._manager = None
            self._link_error = "no MODBUS_HOST configured"
            return False
        try:
            service = self._build_service(self._target)
        except Exception as exc:  # noqa: BLE001 - a bad configuration is a status, not a crash
            self._link_error = f"{type(exc).__name__}: {exc}"
            self._service = None
            self._manager = None
            logger.warning("robot link not configured: %s", self._link_error)
            return False

        self._service = service
        connected = service.connect()
        self._link_error = None if connected else service.last_error
        self._manager = RobotCommandManager(service, self._mapping, dry_run=self._dry_run)
        return connected

    # -- state -------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def armed(self) -> bool:
        with self._lock:
            return self._armed

    def set_armed(self, armed: bool) -> bool:
        """Arm or disarm. Returns the state afterwards.

        Disarming also forgets the last written target, so re-arming re-sends rather than
        being swallowed as a duplicate of something written before the operator intervened.
        """
        with self._lock:
            self._armed = bool(armed)
            if not self._armed:
                self._last_written = None
        logger.info("robot link %s", "armed" if armed else "disarmed")
        return self.armed

    def select_target(self, host: str, port: int = 502, unit_id: int = 1) -> bool:
        """Point the bridge at another controller and reconnect."""
        with self._lock:
            self._target = RobotTarget(host=host, port=port, unit_id=unit_id)
            self._last_written = None
            self._consecutive_failures = 0
            self._backoff_until = 0.0
        return self._connect()

    @property
    def streaming(self) -> bool:
        """True while frames are being written to the controller."""
        with self._lock:
            return self._streaming

    def set_streaming(self, streaming: bool) -> bool:
        """Switch the publication stream on or off. Returns the state afterwards.

        Separate from `set_armed` on purpose. Arming decides whether the *arm* may
        move on a detection; streaming decides whether the controller hears about
        detections at all. A cell can be watched without being armed (an operator
        commissioning the PLC), and arming without streaming would move the arm on
        data the controller never saw.
        """
        with self._lock:
            self._streaming = bool(streaming)
        logger.info("robot publication stream %s", "on" if streaming else "off")
        return self.streaming

    # -- the publication block ---------------------------------------------
    @property
    def geometry(self) -> CameraGeometry:
        """The projection currently used to turn pixels into millimetres."""
        with self._lock:
            return self._geometry

    def set_geometry(self, geometry: CameraGeometry) -> CameraGeometry:
        """Replace the camera geometry. Returns what is in force afterwards.

        Takes effect on the next published frame, so an operator correcting the
        measured height does not have to wait for a restart - and a bad value is
        rejected by `CameraGeometry` before it can reach a register.
        """
        with self._lock:
            self._geometry = geometry
        logger.info(
            "camera geometry set: height %.0f mm, %.1f deg, floor %.0f x %.0f mm "
            "(frame %dx%d)",
            geometry.height_mm,
            geometry.fov_degrees,
            geometry.floor_width_mm(),
            geometry.floor_height_mm(),
            geometry.frame_width_px,
            geometry.frame_height_px,
        )
        return geometry

    def _payload_is_stale(self, payload: Any) -> bool:
        timestamp = getattr(payload, "processed_timestamp", None)
        if not isinstance(timestamp, datetime):
            return False
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - timestamp).total_seconds()
        return age > self._mapping.stale_after_seconds

    def _publish(self, payload: Any, now: float) -> dict[str, Any]:
        """Encode every detection in the frame and write the block.

        Not filtered by `allowed_types`: that list decides what the *arm* may move
        for, while the block is the answer the PLC reasons about - a person the arm
        must ignore is still something the controller should see.
        """
        assert self._service is not None
        detections = list(getattr(payload, "detections", None) or [])
        stale = self._payload_is_stale(payload)
        workspace = (self._mapping.workspace_x_mm, self._mapping.workspace_y_mm)
        geometry = self.geometry
        records = [
            record_from_detection(
                detection, geometry, workspace=workspace, stale=stale
            )
            for detection in detections
        ]
        # Most confident first: when a frame holds more objects than slots, the ones
        # that survive are the ones the model is surest about.
        records.sort(key=lambda record: record.confidence, reverse=True)

        block = build_block(
            records,
            sequence=self._sequence,
            geometry=geometry,
            layout=self._layout,
            stale=stale,
            dry_run=self._dry_run,
        )

        if self._dry_run:
            with self._lock:
                self._sequence = (self._sequence + 1) & 0xFFFF
            return {
                "written": False,
                "reason": "DRY_RUN",
                "count": len(records),
                "sequence": block.header[2],
            }

        try:
            for address, values in block.writes():
                self._service.write_registers(address, values)
        except RobotError as exc:
            self._register_failure(exc)
            return {"written": False, "reason": exc.code, "detail": exc.detail}

        with self._lock:
            self._counters.published += 1
            self._counters.skipped_capacity += block.overflow
            self._sequence = (self._sequence + 1) & 0xFFFF
            self._last_published_at = now
            self._last = {
                "at": _utc_now(),
                "reason": "OK",
                "detail": "published",
                "command": None,
                "block": {
                    "sequence": block.header[2],
                    "count": block.header[3],
                    "records": [record.to_dict() for record in records[: self._layout.slots]],
                    "overflow": block.overflow,
                },
            }
        return {
            "written": True,
            "reason": "OK",
            "sequence": block.header[2],
            "count": block.header[3],
            "overflow": block.overflow,
        }

    # -- the frame callback ------------------------------------------------
    def on_result(self, payload: Any) -> dict[str, Any]:
        """Offer one finished frame to the controller. Never raises.

        Returns the outcome, mainly so tests and the smoke scripts can assert on it
        without re-reading ``status()``.
        """
        if not self._enabled:
            with self._lock:
                self._counters.skipped_disabled += 1
            return {"executed": False, "reason": "DISABLED"}
        if self._manager is None or self._service is None:
            with self._lock:
                self._counters.skipped_disabled += 1
            return {"executed": False, "reason": "NOT_CONNECTED"}

        now = self._clock()
        if now < self._backoff_until:
            with self._lock:
                self._counters.skipped_backoff += 1
            return {"executed": False, "reason": "BACKOFF"}

        # A controller that restarted leaves the socket closed behind us (see
        # `_register_failure`). Re-open it here rather than publishing into a dead
        # pipe: one attempt per frame, and a failure is counted like any other.
        service = self._service
        if service is not None and not service.is_connected:
            if not self._connect():
                self._register_failure(
                    RobotError(
                        self._link_error or "the controller did not answer", code="COMM_ERROR"
                    )
                )
                return {"executed": False, "reason": "NOT_CONNECTED"}

        # The answer stream goes out whether or not the arm is armed: arming governs
        # motion, the block is what the PLC reads to know what is in the cell.
        published: Optional[dict[str, Any]] = None
        if not self._publish_block:
            published = None
        elif not self.streaming:
            # The operator owns the switch: a controller that is selected but not
            # streaming is one the PLC can poll for status without the cell's
            # contents arriving under it.
            with self._lock:
                self._counters.skipped_not_streaming += 1
            published = {"written": False, "reason": "NOT_STREAMING"}
        elif self._min_interval > 0 and (now - self._last_published_at) < self._min_interval:
            with self._lock:
                self._counters.skipped_duplicate += 1
            published = {"written": False, "reason": "THROTTLED"}
        else:
            published = self._publish(payload, now)

        if not self.armed:
            with self._lock:
                self._counters.skipped_unarmed += 1
            return {"executed": False, "reason": "NOT_ARMED", "published": published}

        if self._min_interval > 0 and (now - self._last_sent_at) < self._min_interval:
            with self._lock:
                self._counters.skipped_duplicate += 1
            return {"executed": False, "reason": "THROTTLED"}

        # Plan first: the command is what decides whether this is a new target, and
        # planning is pure. Refusals fall out here and are counted as refusals.
        try:
            command = self._manager.plan(payload)
        except RobotError as exc:
            with self._lock:
                self._counters.refused += 1
                self._last = {
                    "at": _utc_now(),
                    "reason": exc.code,
                    "detail": exc.detail,
                    "command": None,
                }
            return {"executed": False, "reason": exc.code, "detail": exc.detail}

        if command is None:
            with self._lock:
                self._counters.refused += 1
                self._last = {
                    "at": _utc_now(),
                    "reason": "NO_TARGET",
                    "detail": "no actionable target in this frame",
                    "command": None,
                }
            return {"executed": False, "reason": "NO_TARGET", "published": published}

        if self._is_duplicate(command, now):
            with self._lock:
                self._counters.skipped_duplicate += 1
            return {"executed": False, "reason": "DUPLICATE", "published": published}

        if self._dry_run:
            with self._lock:
                self._last = {
                    "at": _utc_now(),
                    "reason": "DRY_RUN",
                    "detail": "would have been written",
                    "command": command.to_dict(),
                }
                self._last_sent_at = now
            return {
                "executed": False,
                "reason": "DRY_RUN",
                "command": command.to_dict(),
                "published": published,
            }

        try:
            for address, values in command.register_writes():
                self._service.write_registers(address, values)
        except RobotError as exc:
            self._register_failure(exc)
            return {"executed": False, "reason": exc.code, "detail": exc.detail}
        except Exception as exc:  # noqa: BLE001 - an unexpected transport bug is still not fatal
            self._register_failure(
                RobotNotConnectedError(f"{type(exc).__name__}: {exc}")
            )
            return {"executed": False, "reason": "COMM_ERROR", "detail": str(exc)}

        with self._lock:
            self._counters.sent += 1
            self._consecutive_failures = 0
            self._last_sent_at = now
            self._last_written = (now, command.x_units, command.y_units)
            self._last = {
                "at": _utc_now(),
                "reason": "OK",
                "detail": "written",
                "command": command.to_dict(),
            }
        return {
            "executed": True,
            "reason": "OK",
            "command": command.to_dict(),
            "published": published,
        }

    def _is_duplicate(self, command: Any, now: float) -> bool:
        with self._lock:
            previous = self._last_written
        if previous is None:
            return False
        _, x_units, y_units = previous
        if abs(command.x_units - x_units) > self._epsilon:
            return False
        if abs(command.y_units - y_units) > self._epsilon:
            return False
        return (now - self._last_sent_at) < self._heartbeat

    def _register_failure(self, exc: RobotError) -> None:
        with self._lock:
            self._counters.failed += 1
            self._consecutive_failures += 1
            failures = self._consecutive_failures
            if failures >= self._max_failures:
                self._backoff_until = self._clock() + self._backoff
                logger.warning(
                    "robot link failing (%s consecutive): backing off for %.1fs - %s",
                    failures,
                    self._backoff,
                    exc.detail,
                )
            self._last = {
                "at": _utc_now(),
                "reason": exc.code,
                "detail": exc.detail,
                "command": None,
            }
            service = self._service

        # A COMM_ERROR is, in practice, a dead socket: the controller was power
        # cycled, its container restarted, or the cable moved. Closing it here makes
        # `is_connected` false, so the next frame re-opens the link instead of
        # writing into a broken pipe until someone restarts the service.
        if service is not None and exc.code == "COMM_ERROR":
            try:
                service.close()
            except Exception:  # noqa: BLE001 - closing a broken link must not raise
                logger.debug("closing the failed robot link raised", exc_info=True)

    # -- operations the operator can ask for -------------------------------
    def send_test_move(
        self,
        x_norm: float = 0.5,
        y_norm: float = 0.5,
        *,
        object_type: str = "metal_sheet",
        confidence: float = 0.99,
    ) -> dict[str, Any]:
        """Write one synthetic target and read the registers back.

        The read-back is the point: a write that is acknowledged but lands on the wrong
        address looks identical to success from the client side alone. Returns the
        outcome, the register contents after the write, and any mismatch.
        """
        if self._service is None or self._manager is None:
            return {"executed": False, "reason": "NOT_CONNECTED"}
        payload = _test_payload(x_norm, y_norm, object_type, confidence)
        result = self._write_direct(payload, allow_type=object_type)
        if not result.get("executed"):
            return result

        readback: dict[str, Any] = {}
        try:
            readback["xy"] = self._service.read_registers(
                self._mapping.xy_register, 2
            )
            readback["trigger"] = self._service.read_register(self._mapping.trigger_register)
        except RobotError as exc:
            return {**result, "readback": {"error": exc.detail, "code": exc.code}}

        # The block read is supplementary: a controller that only implements the move
        # registers must still verify. Kept in its own try so an exception PDU on
        # 40100 does not discard a read-back that already succeeded.
        block_ok = False
        try:
            readback["block_header"] = self._service.read_registers(
                self._layout.block_register, HEADER_REGISTERS
            )
            readback["block_records"] = self._service.read_registers(
                self._layout.record_register,
                self._layout.slots * RECORD_REGISTERS,
            )
            block = decode_block(readback["block_header"], readback["block_records"])
            readback["block"] = block
            block_ok = bool(block.get("version") == 2)
        except (RobotError, ValueError) as exc:
            readback["block_error"] = str(exc)

        expected_xy = [result["command"]["x_units"], result["command"]["y_units"]]
        matches = readback.get("xy") == expected_xy
        return {
            **result,
            "readback": readback,
            "verified": matches and readback.get("trigger") == self._mapping.trigger_value,
            "verified_block": block_ok,
        }

    def _write_direct(self, payload: Any, allow_type: Optional[str] = None) -> dict[str, Any]:
        """Plan and write, bypassing the gates that ``on_result`` applies.

        The operator asked for exactly this, in front of the machine, through an
        authenticated session - so arming and de-duplication do not apply. The safety
        checks inside ``RobotCommandManager`` still do, and a direction with fewer
        interlocks would be a second implementation to keep in sync.

        ``allow_type`` is the one exception a *test move* needs: the type filter exists to
        decide which **automatic** detections are worth moving for, and a deployment whose
        prompts say `conveyor belt` would otherwise answer `NO_TARGET` to its own test
        button. Confidence, staleness and the workspace still apply.
        """
        assert self._manager is not None
        manager = self._manager
        if allow_type:
            manager = RobotCommandManager(
                self._service,  # type: ignore[arg-type]
                replace(self._mapping, allowed_types=(allow_type,)),
                dry_run=self._dry_run,
            )
        try:
            command = manager.plan(payload)
        except RobotError as exc:
            with self._lock:
                self._counters.refused += 1
                self._last = {
                    "at": _utc_now(),
                    "reason": exc.code,
                    "detail": exc.detail,
                    "command": None,
                }
            return {"executed": False, "reason": exc.code, "detail": exc.detail}
        if command is None:
            return {"executed": False, "reason": "NO_TARGET"}

        try:
            for address, values in command.register_writes():
                assert self._service is not None
                self._service.write_registers(address, values)
        except RobotError as exc:
            self._register_failure(exc)
            return {"executed": False, "reason": exc.code, "detail": exc.detail}

        with self._lock:
            self._counters.sent += 1
            self._consecutive_failures = 0
            self._last = {
                "at": _utc_now(),
                "reason": "OK",
                "detail": "test move written",
                "command": command.to_dict(),
            }
        return {"executed": True, "reason": "OK", "command": command.to_dict()}

    # -- discovery ---------------------------------------------------------
    def discover(
        self,
        hosts: Optional[Sequence[str]] = None,
        port: Optional[int] = None,
        timeout: float = 0.5,
    ) -> list[dict[str, Any]]:
        """Probe candidate endpoints and return what answered.

        Default candidates come from ``ROBOT_DISCOVERY_HOSTS`` and include the configured
        target. No subnet sweep: see ``doc/robot-integration.md`` §5.
        """
        candidates: list[str] = []
        for host in hosts or ():
            if host and host.strip():
                candidates.append(host.strip())
        configured = os.getenv("ROBOT_DISCOVERY_HOSTS", DEFAULT_DISCOVERY_HOSTS)
        for host in configured.split(","):
            if host.strip() and host.strip() not in candidates:
                candidates.append(host.strip())
        if self._target.host and self._target.host not in candidates:
            candidates.append(self._target.host)

        probe_port = int(port or self._target.port or 502)
        results = [
            discover_device(host, probe_port, self._target.unit_id, timeout=timeout)
            for host in candidates
        ]
        results.sort(key=lambda item: (not item["reachable"], item["host"]))
        return results

    # -- reporting ---------------------------------------------------------
    def status(self) -> dict[str, Any]:
        """Everything an operator needs, and nothing that requires a second call."""
        service = self._service
        with self._lock:
            counters = self._counters.to_dict()
            last = dict(self._last) if self._last else None
            armed = self._armed
            streaming = self._streaming
            in_backoff = self._clock() < self._backoff_until
            target = self._target
            geometry = self._geometry
            sequence = self._sequence
            publish = self._publish_block
        link: dict[str, Any] = {
            "transport": service.transport.describe() if service is not None else "not configured",
            "connected": bool(service is not None and service.is_connected),
            "simulated": bool(
                service is not None and isinstance(service.transport, SimulatedTransport)
            ),
            "last_error": self._link_error or (service.last_error if service is not None else None),
            "in_backoff": in_backoff,
            "consecutive_failures": self._consecutive_failures,
        }
        return {
            "enabled": self._enabled,
            "armed": armed,
            "streaming": streaming,
            "dry_run": self._dry_run,
            "target": target.to_dict(),
            "link": link,
            "counters": counters,
            "last": last,
            "block": {
                "publish": publish,
                "sequence": sequence,
                "block_register": self._layout.block_register,
                "record_register": self._layout.record_register,
                "trigger_register": self._layout.trigger_register,
                "trigger_value": self._layout.trigger_value,
                "slots": self._layout.slots,
                "geometry": geometry.to_dict(),
                "floor_width_mm": round(geometry.floor_width_mm(), 1),
                "floor_height_mm": round(geometry.floor_height_mm(), 1),
                "classes": known_classes(),
            },
            "mapping": {
                "xy_register": self._mapping.xy_register,
                "trigger_register": self._mapping.trigger_register,
                "trigger_value": self._mapping.trigger_value,
                "units_per_mm": self._mapping.units_per_mm,
                "min_confidence": self._mapping.min_confidence,
                "allowed_types": list(self._mapping.allowed_types),
                "stale_after_seconds": self._mapping.stale_after_seconds,
            },
        }

    def close(self) -> None:
        if self._service is not None:
            try:
                self._service.close()
            except Exception:  # noqa: BLE001 - shutdown must not raise
                logger.debug("closing the robot link failed", exc_info=True)


def _utc_now() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _test_payload(x_norm: float, y_norm: float, object_type: str, confidence: float) -> Any:
    """A payload shaped like the vision output the pipeline produces.

    Built from the real schemas rather than a stub, so the test move exercises the same
    validation and the same mapping code as a live detection.
    """
    from src.camera.schemas import DetectionResult
    from src.vision.schemas import VisionOutputPayload

    half = 0.05
    detection = DetectionResult(
        object_type=object_type,
        x_norm=max(0.0, min(1.0, x_norm - half)),
        y_norm=max(0.0, min(1.0, y_norm - half)),
        width_norm=half * 2,
        height_norm=half * 2,
        confidence=confidence,
    )
    return VisionOutputPayload(
        source_frame_id=0,
        detections=[detection],
        processing_latency_ms=0.0,
    )
