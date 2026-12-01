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
"""End-to-end assertions against a running deployment.

This is the executable form of `doc/e2e.md`. It replaces the print-only smoke
scripts on the integration path: every check either passes or **fails the
process**, so it can gate a release instead of being read by a human.

Two ways to run it, and they are deliberately the same file:

* in-cluster (what CI does, no repository imports needed beyond the Modbus
  library):

      kubectl -n cogni-ns exec -i deploy/api -- python - < scripts/e2e_pipeline.py

* from a workstation, through the console's port-forward:

      python scripts/e2e_pipeline.py --base-url http://127.0.0.1:8080 \\
          --token "$AUTH_TOKEN"

`token` defaults to `$AUTH_TOKEN` (present in the api pod) then `$IC_E2E_TOKEN`.

What it covers, in pipeline order: the public probes, the auth gate, the camera
registry and its frame sources, the prompt round-trip, the live pipeline's own
counters, the vision hop (a completed frame must appear), the WebSocket
envelope, and the Modbus leg through `RobotCommandManager` over the simulated
serial transport. The last one runs at library level on purpose: the running
services do not call the robot yet (see `doc/e2e.md` §5), so asserting it over
HTTP would assert something that does not exist.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"

#: Prompt used for the round-trip. Chosen to be obviously temporary so a failed
#: run that leaves it behind is recognisable in the database.
PROBE_QUERY = "e2e probe object"
PROBE_THRESHOLD = 0.37

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_CAMERA = "main"

#: Normalised point used for the robot test move. Half the frame, so the millimetre
#: value is the middle of the default 3000 mm workspace and cannot trip a bounds check.
TEST_POINT = 0.5


@dataclass
class Check:
    """One assertion and its outcome."""

    name: str
    status: str
    detail: str = ""


@dataclass
class Run:
    """Collects checks so a caller can assert on them instead of parsing text."""

    checks: list[Check] = field(default_factory=list)

    def record(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append(Check(name, PASS if ok else FAIL, detail))

    def skip(self, name: str, detail: str = "") -> None:
        self.checks.append(Check(name, SKIP, detail))

    @property
    def failed(self) -> list[Check]:
        return [check for check in self.checks if check.status == FAIL]

    @property
    def passed(self) -> list[Check]:
        return [check for check in self.checks if check.status == PASS]


# ---------------------------------------------------------------------------
# HTTP surface
# ---------------------------------------------------------------------------


def check_public_probes(run: Run, client: httpx.Client) -> None:
    """Liveness and readiness answer without a session, and mean it."""
    health = client.get("/health", timeout=10)
    run.record("GET /health -> 200", health.status_code == 200, str(health.status_code))

    ready = client.get("/readyz", timeout=30)
    run.record(
        "GET /readyz -> 200",
        ready.status_code == 200,
        f"{ready.status_code} {ready.text[:120]}",
    )

    auth_status = client.get("/auth/status", timeout=10)
    payload = _json_or_none(auth_status)
    run.record(
        "GET /auth/status reports a required door",
        auth_status.status_code == 200 and bool(payload and payload.get("required")),
        json.dumps(payload)[:120] if payload is not None else str(auth_status.status_code),
    )


def check_auth_gate(run: Run, client: httpx.Client, token: str, *, station: bool = False) -> Optional[httpx.Client]:
    """Anonymous requests are refused, a wrong token is refused, the right one is not.

    ``station`` is true when this script runs *inside* the api pod: uvicorn then
    sees the caller as 127.0.0.1, which the API deliberately treats as the
    operator station and lets read without a cookie (`doc/access-control.md` §2).
    The anonymous-read assertions are skipped rather than faked - run the suite
    from another machine to exercise them.
    """
    if station:
        run.skip(
            "anonymous GET /cameras -> 401",
            "running on the station: loopback reads are allowed by design",
        )
        run.skip(
            "anonymous PUT prompt -> 401",
            "running on the station: loopback writes are allowed by design",
        )
    else:
        anonymous = client.get("/cameras", timeout=10)
        run.record(
            "GET /cameras without a session -> 401",
            anonymous.status_code == 401,
            str(anonymous.status_code),
        )

        anonymous_write = client.put(
            f"/cameras/{DEFAULT_CAMERA}/prompt",
            json={"prompts": [{"label": "robot", "threshold": 0.3}]},
            timeout=10,
        )
        run.record(
            "PUT prompt without a session -> 401",
            anonymous_write.status_code == 401,
            str(anonymous_write.status_code),
        )

    wrong = client.post(
        "/auth/login", json={"username": "nobody", "password": "not-the-password"}, timeout=10
    )
    run.record(
        "POST /auth/login with a wrong password -> 401",
        wrong.status_code == 401,
        str(wrong.status_code),
    )

    if station:
        run.skip(
            "installation-token login -> 200",
            "the station needs no cookie; run off the box to exercise the token door",
        )
        run.skip("session cookie is a JWT", "no cookie was issued to the station")
        cameras = client.get("/cameras", timeout=10)
        run.record(
            "GET /cameras as the station -> 200",
            cameras.status_code == 200,
            cameras.text[:120],
        )
        identifiers = _camera_ids(_json_or_none(cameras))
        run.record(
            f"camera {DEFAULT_CAMERA!r} is registered",
            DEFAULT_CAMERA in identifiers,
            f"ids={identifiers}"[:160],
        )
        return client

    if not token:
        run.skip("session login", "no token supplied (AUTH_TOKEN / --token / IC_E2E_TOKEN)")
        return None

    session = httpx.Client(base_url=str(client.base_url), timeout=30)
    #: The installation token still opens a short-lived station cookie, which is
    #: what `console.ps1` prints as the Jupyter-style link.
    login = session.get("/auth/login", params={"token": token}, timeout=10)
    run.record("installation-token login -> 303", login.status_code in (200, 303), str(login.status_code))

    cookie = session.cookies.get("ic_session", "")
    run.record(
        "session cookie is a JWT",
        cookie.count(".") == 2,
        "3 segments" if cookie.count(".") == 2 else repr(cookie[:24]),
    )

    cameras = session.get("/cameras", timeout=10)
    run.record(
        "GET /cameras with a session -> 200",
        cameras.status_code == 200,
        cameras.text[:120],
    )

    listed = _json_or_none(cameras)
    identifiers = _camera_ids(listed)
    run.record(
        f"camera {DEFAULT_CAMERA!r} is registered",
        DEFAULT_CAMERA in identifiers,
        f"ids={identifiers}"[:160],
    )
    return session


def check_camera_frames(run: Run, session: httpx.Client, snapshot_timeout: float) -> None:
    """The camera produces JPEG frames, both as a still and as a stream."""
    deadline = time.time() + snapshot_timeout
    snapshot = None
    while time.time() < deadline:
        response = session.get(f"/cameras/{DEFAULT_CAMERA}/snapshot", timeout=30)
        if response.status_code == 200:
            snapshot = response
            break
        time.sleep(0.5)

    run.record(
        "GET snapshot -> JPEG",
        snapshot is not None and snapshot.content[:2] == b"\xff\xd8",
        f"{snapshot.status_code} {len(snapshot.content)} bytes" if snapshot else "no frame",
    )

    try:
        with session.stream("GET", f"/cameras/{DEFAULT_CAMERA}/stream", timeout=30) as stream:
            content_type = stream.headers.get("content-type", "")
            chunk = next(stream.iter_bytes(), b"")
        run.record(
            "GET stream -> multipart MJPEG",
            stream.status_code == 200
            and "multipart/x-mixed-replace" in content_type
            and len(chunk) > 0,
            f"{stream.status_code} {content_type} {len(chunk)} bytes",
        )
    except Exception as exc:  # noqa: BLE001 - a dead stream is the check failing
        run.record("GET stream -> multipart MJPEG", False, repr(exc)[:160])


def check_prompt_roundtrip(run: Run, session: httpx.Client) -> None:
    """Queries survive a write/read cycle, and the previous configuration is restored."""
    original = session.get(f"/cameras/{DEFAULT_CAMERA}/prompt", timeout=10)
    original_payload = _json_or_none(original) or {}
    original_prompts = original_payload.get("prompts") or []

    probe = {"prompts": [{"label": PROBE_QUERY, "threshold": PROBE_THRESHOLD}]}
    try:
        stored = session.put(f"/cameras/{DEFAULT_CAMERA}/prompt", json=probe, timeout=60)
        run.record(
            "PUT prompt with a session -> 200",
            stored.status_code == 200,
            stored.text[:120],
        )

        # The write is committed in the request dependency's teardown, i.e. after the
        # response body is produced, so the read that follows the PUT can legitimately
        # arrive before the commit lands. Poll briefly instead of racing it.
        deadline = time.monotonic() + 5.0
        fetched: dict = {}
        queries: list = []
        while True:
            fetched = _json_or_none(session.get(f"/cameras/{DEFAULT_CAMERA}/prompt", timeout=10)) or {}
            queries = fetched.get("prompts") or []
            labels = [query.get("label") for query in queries]
            thresholds = [query.get("threshold") for query in queries]
            if labels == [PROBE_QUERY] or time.monotonic() >= deadline:
                break
            time.sleep(0.2)
        run.record(
            "prompt round-trip preserves label and threshold",
            labels == [PROBE_QUERY] and thresholds and abs(thresholds[0] - PROBE_THRESHOLD) < 1e-6,
            f"labels={labels} thresholds={thresholds}",
        )
        run.record(
            "stored query carries encoded text",
            bool(queries) and int(queries[0].get("active_tokens") or 0) > 0,
            f"active_tokens={queries[0].get('active_tokens') if queries else None}",
        )
    finally:
        if original_prompts:
            restore = [
                {"label": query["label"], "threshold": query["threshold"]}
                for query in original_prompts
            ]
            session.put(
                f"/cameras/{DEFAULT_CAMERA}/prompt",
                json={"prompts": restore},
                timeout=60,
            )


def check_pipeline_status(run: Run, session: httpx.Client) -> Optional[dict[str, Any]]:
    """The runner is up, frames are arriving, and nothing is erroring."""
    response = session.get("/status", timeout=15)
    status = _json_or_none(response) or {}
    run.record("GET /status -> 200", response.status_code == 200, str(response.status_code))
    run.record("pipeline reports itself running", bool(status.get("running")), str(status.get("running")))

    latest = status.get("latest_frame") or {}
    age = latest.get("age_seconds")
    stale_after = latest.get("stale_after_seconds") or 0
    run.record(
        "latest frame is fresh",
        isinstance(age, (int, float)) and float(age) <= float(stale_after or 5.0),
        f"age={age}s stale_after={stale_after}s",
    )

    counters = (status.get("pipeline") or {}).get("counters") or {}
    run.record(
        "capture counter advances",
        int(counters.get("captured") or 0) > 0,
        json.dumps(counters)[:160],
    )

    for key in ("loop_errors", "track_errors"):
        run.record(f"{key} is zero", int(status.get(key) or 0) == 0, str(status.get(key)))
    persistence = status.get("persistence") or {}
    if persistence:
        run.record(
            "persistence reports no write errors",
            int(persistence.get("errors") or 0) == 0,
            json.dumps(persistence)[:160],
        )
    return status


def check_vision_hop(run: Run, session: httpx.Client, status: Optional[dict[str, Any]], vision_timeout: float) -> None:
    """A frame must come back out of the worker for the vision leg to be proven.

    The assertion is on the pipeline's own `completed` counter rather than on a
    single task: what matters end to end is that the loop closes, not how a
    particular frame was routed.
    """
    name = f"worker completes a frame within {vision_timeout:.0f}s"
    counters = ((status or {}).get("pipeline") or {}).get("counters") or {}
    baseline = int(counters.get("completed") or 0)

    deadline = time.time() + vision_timeout
    while time.time() < deadline:
        current = _json_or_none(session.get("/status", timeout=15)) or {}
        done = int(((current.get("pipeline") or {}).get("counters") or {}).get("completed") or 0)
        if done > baseline:
            run.record(name, True, f"completed {baseline} -> {done}")
            return
        time.sleep(2.0)

    latest = _json_or_none(session.get("/status", timeout=15)) or {}
    done = int(((latest.get("pipeline") or {}).get("counters") or {}).get("completed") or 0)
    run.record(name, False, f"completed stayed at {baseline} (now {done})")


# ---------------------------------------------------------------------------
# WebSocket
# ---------------------------------------------------------------------------


def check_websocket(run: Run, base_url: str, cookie: str, detection_timeout: float, *, station: bool = False) -> None:
    """The socket refuses an anonymous client and greets an authenticated one."""
    try:
        from websockets.sync.client import connect
    except ImportError:
        run.skip("WebSocket checks", "the websockets package is not installed here")
        return

    socket_url = _ws_url(base_url)

    if station:
        #: The station socket is allowed by design; the refusal is only observable
        #: from another machine.
        run.skip("anonymous WebSocket is refused", "the station is allowed to stream")
    else:
        try:
            with connect(socket_url, open_timeout=10) as socket:
                socket.recv(timeout=5)
            run.record("anonymous WebSocket is refused", False, "connected without a session")
        except Exception as exc:  # noqa: BLE001 - the close is the expected outcome
            run.record("anonymous WebSocket is refused", True, repr(exc)[:120])

    if not cookie:
        run.skip("authenticated WebSocket", "no session cookie")
        return

    try:
        with connect(
            socket_url,
            additional_headers={"Cookie": f"ic_session={cookie}"},
            open_timeout=10,
        ) as socket:
            greeting = json.loads(socket.recv(timeout=20))
            kind = greeting.get("type")
            run.record(
                "authenticated WebSocket is greeted",
                kind in ("hello", "unavailable"),
                str(kind),
            )
            if kind != "hello":
                run.skip("detection envelope arrives", f"pipeline replied {kind}")
                return

            deadline = time.time() + detection_timeout
            while time.time() < deadline:
                message = json.loads(socket.recv(timeout=min(30, detection_timeout)))
                if message.get("type") == "unavailable":
                    run.skip("detection envelope arrives", "pipeline became unavailable")
                    return
                if "metadata" in message and "detections" in message:
                    detections = message["detections"]
                    run.record(
                        "detection envelope arrives",
                        isinstance(detections, list),
                        f"frame={message['metadata'].get('frame_number')} "
                        f"detections={len(detections)} worker={message.get('worker_id')}",
                    )
                    return
            run.record("detection envelope arrives", False, f"nothing within {detection_timeout:.0f}s")
    except Exception as exc:  # noqa: BLE001 - a broken socket is the check failing
        run.record("authenticated WebSocket is greeted", False, repr(exc)[:160])


# ---------------------------------------------------------------------------
# Modbus leg
# ---------------------------------------------------------------------------


def check_modbus_leg(run: Run) -> None:
    """Detection -> command -> encoded PDU, over the simulated serial transport.

    Skipped when the repository is not importable, which is the case when the
    script is run from a workstation without `PYTHONPATH` at the repo root.
    """
    try:
        from src.camera.schemas import DetectionResult
        from src.robot.integration_manager import RobotCommandManager
        from src.robot.service import ModbusService
        from src.robot.transports import SimulatedTransport
        from src.vision.schemas import VisionOutputPayload
    except ImportError as exc:
        run.skip("Modbus leg", f"repository not importable here ({exc})")
        return

    def payload(age_seconds: float = 0.0) -> Any:
        from datetime import datetime, timedelta, timezone

        detection = DetectionResult(
            object_type="metal_sheet",
            x_norm=0.50,
            y_norm=0.50,
            width_norm=0.10,
            height_norm=0.10,
            confidence=0.90,
        )
        return VisionOutputPayload(
            processed_timestamp=(
                datetime.now(timezone.utc) - timedelta(seconds=age_seconds)
            ).replace(tzinfo=None),
            source_frame_id=1,
            detections=[detection],
            processing_latency_ms=1.0,
        )

    transport = SimulatedTransport()
    service = ModbusService(transport)
    run.record("Modbus transport opens", service.connect(), transport.describe())

    manager = RobotCommandManager(service)
    result = manager.execute(payload())
    command = result.get("command") or {}
    run.record(
        "detection becomes a move command",
        bool(result.get("executed")),
        json.dumps(result)[:200],
    )
    run.record(
        "command carries millimetres and register units",
        abs(float(command.get("x_mm", -1)) - 1650.0) < 1e-6
        and int(command.get("x_units", -1)) == 16500,
        f"x_mm={command.get('x_mm')} x_units={command.get('x_units')}",
    )
    run.record(
        "two register writes reach the wire",
        len(transport.trace) == 2,
        f"{len(transport.trace)} frame(s): {[frame.hex() for frame in transport.trace]}",
    )

    stale = manager.execute(payload(age_seconds=10.0))
    run.record(
        "a stale detection is refused",
        not stale.get("executed") and stale.get("reason") == "STALE_DETECTION",
        json.dumps(stale)[:160],
    )

    service.close()


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def check_visuals_robot_api(run: Run, session: httpx.Client) -> None:
    """Assert the HTTP face of the Modbus leg, against a real controller or the simulator.

    The check arms the link, writes one synthetic target through the same bridge the
    pipeline uses, reads the registers back, and disarms again in `finally` - a run must
    never leave a deployment armed.
    """
    status = _json_or_none(session.get("/robot"))
    if not isinstance(status, dict):
        run.record("GET /robot -> 200", False, "no JSON body")
        return
    run.record(
        "GET /robot -> 200",
        status.get("executable", True) is not False,
        f"enabled={status.get('enabled')} target={status.get('target')}",
    )
    if not status.get("enabled"):
        run.skip("robot link is armed in this deployment", "ROBOT_ENABLED is off")
        return

    discovery = _json_or_none(session.post("/robot/discover", json={"hosts": [], "port": None}))
    devices = (discovery or {}).get("reachable") or []
    run.record(
        "discovery finds a controller",
        bool(devices),
        f"{len(devices)} device(s): {[d.get('host') for d in devices if isinstance(d, dict)]}",
    )
    if not devices:
        run.skip("robot target selection", "nothing answered")
        return

    device = devices[0]
    target = _json_or_none(
        session.post(
            "/robot/target",
            json={"host": device.get("host"), "port": device.get("port"), "unit_id": device.get("unit_id", 1)},
        )
    )
    run.record(
        "POST /robot/target -> 200",
        isinstance(target, dict) and bool(target.get("link", {}).get("connected")),
        json.dumps(target)[:160],
    )

    try:
        streamed = _json_or_none(session.post("/robot/stream", json={"enabled": True}))
        run.record(
            "POST /robot/stream -> on",
            bool((streamed or {}).get("streaming")),
            json.dumps(streamed)[:120],
        )

        armed = _json_or_none(session.post("/robot/arm", json={"armed": True}))
        run.record(
            "POST /robot/arm -> armed",
            bool((armed or {}).get("armed")),
            json.dumps(armed)[:120],
        )

        expected = int(round(TEST_POINT * 3000.0 * 10.0))
        moved = _json_or_none(session.post("/robot/test", json={"x_norm": TEST_POINT, "y_norm": TEST_POINT}))
        moved = moved if isinstance(moved, dict) else {}
        readback = moved.get("readback") or {}
        run.record(
            "POST /robot/test -> written",
            bool(moved.get("executed")),
            json.dumps({"reason": moved.get("reason"), "detail": moved.get("detail")})[:200],
        )
        run.record(
            "the registers read back what was written",
            moved.get("verified") is True
            and list(readback.get("xy") or []) == [expected, expected],
            f"xy={readback.get('xy')} expected={[expected, expected]} trigger={readback.get('trigger')}",
        )

        # The v2 publication block: a controller reads 40100-40199, so the layout the
        # service reports is part of the contract (doc/modbus-block.md §2).
        status = _json_or_none(session.get("/robot"))
        status = status if isinstance(status, dict) else {}
        block = status.get("block") or {}
        layout_ok = (
            block.get("publish") is True
            and block.get("block_register") == 40100
            and block.get("record_register") == 40110
            and block.get("trigger_register") == 40199
            and int(block.get("slots") or 0) >= 1
        )
        run.record(
            "the publication block is advertised at 40100",
            layout_ok,
            json.dumps(
                {
                    "publish": block.get("publish"),
                    "registers": [
                        block.get("block_register"),
                        block.get("record_register"),
                        block.get("trigger_register"),
                    ],
                    "slots": block.get("slots"),
                }
            )[:200],
        )
        geometry = block.get("geometry") or {}
        floor = float(block.get("floor_width_mm") or 0.0)
        run.record(
            "the camera geometry is in force",
            float(geometry.get("height_mm") or 0.0) > 0.0 and floor > 0.0,
            json.dumps(
                {
                    "height_mm": geometry.get("height_mm"),
                    "fov_degrees": geometry.get("fov_degrees"),
                    "floor_width_mm": block.get("floor_width_mm"),
                    "source": geometry.get("source"),
                }
            )[:200],
        )
        run.record(
            "the class map names the object types it can publish",
            isinstance(block.get("classes"), (dict, list)) and len(block.get("classes") or []) > 0,
            json.dumps(block.get("classes"))[:160],
        )
    finally:
        disarmed = _json_or_none(session.post("/robot/arm", json={"armed": False}))
        run.record(
            "POST /robot/arm -> disarmed",
            isinstance(disarmed, dict) and disarmed.get("armed") is False,
            json.dumps(disarmed)[:120],
        )
        # Leave the deployment as it was found: a run must not stream into a controller
        # the next person did not ask it to talk to.
        paused = _json_or_none(session.post("/robot/stream", json={"enabled": False}))
        run.record(
            "POST /robot/stream -> paused",
            isinstance(paused, dict) and paused.get("streaming") is False,
            json.dumps(paused)[:120],
        )


def _json_or_none(response: httpx.Response) -> Optional[Any]:
    try:
        return response.json()
    except Exception:  # noqa: BLE001 - a non-JSON body is the check's problem
        return None


def _camera_ids(payload: Any) -> list[str]:
    """Accept both shapes the registry can return: a list or an envelope."""
    items = payload.get("cameras") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        return []
    identifiers = []
    for item in items:
        if isinstance(item, dict):
            value = item.get("camera_id") or item.get("id")
            if value:
                identifiers.append(str(value))
        elif isinstance(item, str):
            identifiers.append(item)
    return identifiers


def _ws_url(base_url: str) -> str:
    if base_url.startswith("https://"):
        return "wss://" + base_url[len("https://"):].rstrip("/") + "/ws/detections"
    return "ws://" + base_url[len("http://"):].rstrip("/") + "/ws/detections"


def run_all(
    run: Run,
    base_url: str,
    token: str = "",
    *,
    snapshot_timeout: float = 15.0,
    vision_timeout: float = 180.0,
    detection_timeout: float = 90.0,
    skip_vision: bool = False,
    skip_detection: bool = False,
    skip_modbus: bool = False,
    skip_robot: bool = False,
) -> Run:
    """Run every check once, in pipeline order.

    Both clients are opened and closed explicitly rather than with `with`: an
    `httpx.Client` is opened at construction, so re-entering it as a context
    manager raises "Cannot open a client instance more than once".
    """
    client = httpx.Client(base_url=base_url)
    cookie = ""
    try:
        check_public_probes(run, client)
        #: The API calls a loopback caller the operator station; the anonymous-read
        #: checks only mean something off the box (doc/access-control.md section 2).
        station_caller = bool(
            (_json_or_none(client.get("/auth/status", timeout=10)) or {}).get("station")
        )
        session = check_auth_gate(run, client, token, station=station_caller)
        if session is None:
            run.skip("camera, prompt and pipeline checks", "no session")
            return run
        try:
            check_camera_frames(run, session, snapshot_timeout)
            check_prompt_roundtrip(run, session)
            status = check_pipeline_status(run, session)
            if skip_vision:
                run.skip("worker completes a frame", "disabled with --skip-vision")
            else:
                check_vision_hop(run, session, status, vision_timeout)
            cookie = session.cookies.get("ic_session", "")
            if skip_robot:
                run.skip("robot HTTP leg", "disabled with --skip-robot")
            else:
                check_visuals_robot_api(run, session)
        finally:
            session.close()
    finally:
        client.close()

    if skip_detection:
        run.skip("WebSocket checks", "disabled with --skip-detection")
    else:
        check_websocket(run, base_url, cookie, detection_timeout, station=station_caller)

    if skip_modbus:
        run.skip("Modbus leg", "disabled with --skip-modbus")
    else:
        check_modbus_leg(run)
    return run


def _render(run: Run) -> None:
    width = max(len(check.name) for check in run.checks) if run.checks else 10
    for check in run.checks:
        line = f"[{check.status}] {check.name.ljust(width)}"
        if check.detail:
            line += f" - {check.detail}"
        print(line)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end assertions against a running deployment.")
    parser.add_argument(
        "--base-url",
        default=os.getenv("IC_E2E_URL", DEFAULT_BASE_URL),
        help=f"API root (default: $IC_E2E_URL or {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--token",
        default=os.getenv("AUTH_TOKEN") or os.getenv("IC_E2E_TOKEN", ""),
        help="Deployment token (default: $AUTH_TOKEN, then $IC_E2E_TOKEN).",
    )
    parser.add_argument("--snapshot-timeout", type=float, default=15.0)
    parser.add_argument("--vision-timeout", type=float, default=180.0)
    parser.add_argument("--detection-timeout", type=float, default=90.0)
    parser.add_argument("--skip-vision", action="store_true", help="No inference runtime here.")
    parser.add_argument("--skip-detection", action="store_true", help="Skip the WebSocket.")
    parser.add_argument("--skip-modbus", action="store_true", help="Skip the robot leg.")
    parser.add_argument("--skip-robot", action="store_true", help="Skip the robot HTTP API leg.")
    args = parser.parse_args(argv)

    run = run_all(
        Run(),
        args.base_url,
        args.token,
        snapshot_timeout=args.snapshot_timeout,
        vision_timeout=args.vision_timeout,
        detection_timeout=args.detection_timeout,
        skip_vision=args.skip_vision,
        skip_detection=args.skip_detection,
        skip_modbus=args.skip_modbus,
        skip_robot=args.skip_robot,
    )

    print(f"e2e against {args.base_url}")
    _render(run)
    skipped = len(run.checks) - len(run.passed) - len(run.failed)
    print(
        f"\n{len(run.passed)} passed, {len(run.failed)} failed, {skipped} skipped"
    )
    if run.failed:
        print("E2E FAILED: " + ", ".join(check.name for check in run.failed))
        return 1
    print("E2E OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())




