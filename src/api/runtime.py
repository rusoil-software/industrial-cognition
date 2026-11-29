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
# date   : 2026-Oct-17
# ==============================================================================
"""Process-level holder for the vision pipeline runner.

Kept separate from `main.py` so the WebSocket route and the lifespan handler can
share one runner without importing each other, and so the API can be started with
the pipeline disabled (``CAMERA_ENABLED=0``) - useful when capture runs in its own
deployment, which is what the K8s `camera` component does.

Startup must never be fatal on a missing camera. The previous bootstrap raised from
the startup handler when Modbus, the model or the camera was absent, which is why
the API pod crash-looped in the cluster: a service that owns an HTTP surface and a
detection pipeline should serve the former and report the latter as degraded.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

__all__ = [
    "capture_config",
    "get_robot_bridge",
    "get_runner",
    "pipeline_status",
    "registry_status",
    "restart_pipeline",
    "robot_discover",
    "robot_set_armed",
    "robot_set_target",
    "robot_status",
    "robot_test_move",
    "set_runner",
    "shutdown_pipeline",
    "start_error",
    "start_pipeline",
]

logger = logging.getLogger(__name__)

_RUNNER: Optional[Any] = None
_START_ERROR: Optional[str] = None
_SUPERVISOR: Optional[Any] = None
_ROBOT: Optional[Any] = None


def _registry_watch_enabled() -> bool:
    return os.getenv("CAMERA_REGISTRY_WATCH", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "",
    )


def _registry_activate(source: str, camera_id: str) -> bool:
    """Restart capture on the registry's camera. Called from the supervisor thread."""
    return restart_pipeline(source=source, camera_id=camera_id)


def _start_registry_watch() -> None:
    """Follow the camera registry, when this process is the capture process.

    Opt-in (`CAMERA_REGISTRY_WATCH=1`): the API pod in production is not the capture pod,
    and a second process restarting capture would fight the real one over the device.
    """
    global _SUPERVISOR
    if _SUPERVISOR is not None:
        return
    from src.camera.credentials import CredentialVault
    from src.camera.supervisor import RegistrySupervisor, registry_scan

    vault = CredentialVault.from_environment()
    poll_seconds = float(os.getenv("CAMERA_REGISTRY_POLL_SECONDS", "5") or 5)
    supervisor = RegistrySupervisor(
        scan=lambda: registry_scan(vault),
        on_activate=_registry_activate,
        poll_seconds=poll_seconds,
        current=lambda: (pipeline_status().get("pipeline") or {}).get("camera_id"),
    )
    supervisor.start()
    _SUPERVISOR = supervisor
    logger.info("camera registry watch enabled (poll every %.1fs)", poll_seconds)


def registry_status() -> dict:
    """Snapshot of the registry watcher for /status."""
    supervisor = _SUPERVISOR
    if supervisor is None:
        return {"running": False, "enabled": _registry_watch_enabled()}
    return {**supervisor.snapshot(), "enabled": True}


def get_runner():
    """The running pipeline, or ``None`` when capture is not active."""
    return _RUNNER


def set_runner(runner) -> None:  # noqa: ANN001 - PipelineRunner
    global _RUNNER
    _RUNNER = runner


# -- the Modbus leg -------------------------------------------------------
def get_robot_bridge():
    """The process-wide robot bridge, built on first use.

    Built lazily and never raised out of: a deployment with no controller configured gets a
    bridge that reports ``enabled: false``, and one whose controller is unreachable gets a
    bridge that reports the link error. Either way the API keeps serving and capture keeps
    running - see ``doc/robot-integration.md`` §4.
    """
    global _ROBOT
    if _ROBOT is None:
        from src.robot.bridge import RobotBridge

        bridge = RobotBridge()
        status = bridge.status()
        logger.info(
            "robot link: enabled=%s dry_run=%s target=%s connected=%s",
            status["enabled"],
            status["dry_run"],
            status["target"],
            status["link"]["connected"],
        )
        if status["link"]["last_error"]:
            logger.warning("robot link error: %s", status["link"]["last_error"])
        _ROBOT = bridge
    return _ROBOT


def _robot_sink(payload: Any) -> None:
    """Frame callback for the runner. Must never raise into the capture loop."""
    try:
        get_robot_bridge().on_result(payload)
    except Exception:  # noqa: BLE001 - the camera outranks the robot
        logger.exception("robot bridge failed while handling a frame")


def robot_status() -> dict:
    return get_robot_bridge().status()


def robot_discover(
    hosts: Optional[list[str]] = None,
    port: Optional[int] = None,
    timeout: float = 0.5,
) -> list[dict]:
    return get_robot_bridge().discover(hosts=hosts, port=port, timeout=timeout)


def robot_set_target(host: str, port: int = 502, unit_id: int = 1) -> bool:
    return get_robot_bridge().select_target(host, port, unit_id)


def robot_set_armed(armed: bool) -> bool:
    return get_robot_bridge().set_armed(armed)


def robot_set_streaming(enabled: bool) -> bool:
    """Turn the live publication stream on or off.

    Separate from arming: this decides whether the controller hears about frames at
    all, which is what an operator commissioning a PLC needs without also handing the
    arm permission to move.
    """
    return get_robot_bridge().set_streaming(enabled)


def robot_set_geometry(geometry: Any) -> Any:
    """Apply a measured camera geometry to the live bridge.

    Called by `PUT /settings/camera` after the value is persisted, so the running
    publication stream starts using it on the next frame without a restart.
    """
    return get_robot_bridge().set_geometry(geometry)


def robot_geometry() -> Any:
    """The geometry the running bridge is using right now.

    Distinct from `GET /settings/camera`: that reads the *stored* value, this reads
    the *effective* one, which is what a test after a failed save needs to see.
    """
    return get_robot_bridge().geometry


def load_stored_geometry() -> None:
    """Apply the persisted camera geometry to the bridge at startup.

    Never raises: a database that is not ready yet leaves the defaults in force,
    and the publication stream keeps running - the same policy `get_robot_bridge`
    applies to the link itself.
    """
    try:
        from src.api.settings import service
        from src.api.storage.database import make_session_factory

        session = make_session_factory()()
        try:
            geometry, source = service.read_geometry(session)
        finally:
            session.close()
        robot_set_geometry(geometry)
        logger.info(
            "camera geometry from %s storage: height %.0f mm, %.1f deg, floor %.0f mm",
            source,
            geometry.height_mm,
            geometry.fov_degrees,
            geometry.floor_width_mm(),
        )
    except Exception:  # noqa: BLE001 - a missing row is not a reason not to serve
        logger.warning(
            "could not load the stored camera geometry; publishing with the defaults",
            exc_info=True,
        )


def robot_test_move(
    x_norm: float = 0.5,
    y_norm: float = 0.5,
    object_type: str = "metal_sheet",
    confidence: float = 0.99,
) -> dict:
    return get_robot_bridge().send_test_move(
        x_norm, y_norm, object_type=object_type, confidence=confidence
    )


def _capture_config(
    source: Optional[str] = None, camera_id: Optional[str] = None
):  # noqa: ANN202
    from src.camera.capture import CaptureConfig

    resolved_source = source if source is not None else os.getenv("CAMERA_SOURCE", "0")
    return CaptureConfig(
        camera_id=camera_id or os.getenv("CAMERA_ID", "cam0"),
        source=(
            int(resolved_source) if resolved_source.isdigit() else resolved_source
        ),
        width=int(os.getenv("CAMERA_WIDTH", "1920")),
        height=int(os.getenv("CAMERA_HEIGHT", "1080")),
        # Device negotiation wants whole frames per second; the pipeline target
        # below accepts fractions (0.2 = one frame every five seconds).
        fps=max(1, int(round(float(os.getenv("CAMERA_FPS", "60"))))),
        jpeg_quality=int(os.getenv("CAMERA_JPEG_QUALITY", "80")),
        encode_max_side=int(os.getenv("CAMERA_ENCODE_MAX_SIDE", "960")),
    )


def capture_config():  # noqa: ANN202
    """The capture configuration the pipeline would use now.

    Public so the camera probe (`src/camera/probe.py`) opens a device with the same resolution and
    FPS hints as capture - a probe that negotiates differently can claim a camera works while the
    pipeline then fails to open it.
    """
    return _capture_config()


def _write_detections(result) -> int:
    """Persist one frame's detections using a short-lived session.

    A session per write, like the prompt provider: the capture thread has no request scope
    and holding a connection open between frames (seconds apart) would idle in the pool for
    no reason.
    """
    from src.api.prompts.dependencies import get_session_factory
    from src.api.storage import detection_repository

    session = get_session_factory()()
    try:
        rows = detection_repository.save_detections(
            session,
            camera_id=result.camera_id,
            frame_id=result.frame_number,
            detections=result.detections,
            context={
                "worker_id": result.worker_id,
                "queue_ms": round(result.queue_ms, 3),
                "e2e_latency_ms": round(result.e2e_latency_ms, 3),
                "inference_ms": round(result.timings.inference_ms, 3),
            },
        )
        session.commit()
        return rows
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _build_sink():
    """The persistence policy, or ``None`` when disabled.

    Downsampled on purpose: 60 FPS per camera is not a write rate a database should absorb,
    and most frames say the same thing. PERSIST_MIN_INTERVAL_SECONDS bounds the rate
    independently of capture rate; see `src/api/detection_sink.py`.
    """
    if os.getenv("PERSIST_DETECTIONS", "1").strip().lower() in ("0", "false", "no"):
        logger.info("detection persistence disabled by PERSIST_DETECTIONS=0")
        return None

    from src.api.detection_sink import DetectionSink

    return DetectionSink(
        writer=_write_detections,
        min_interval_seconds=float(os.getenv("PERSIST_MIN_INTERVAL_SECONDS", "1.0")),
        only_with_detections=os.getenv("PERSIST_ONLY_DETECTIONS", "1").strip().lower()
        not in ("0", "false", "no"),
    )


def _prompt_provider(camera_id: str):
    """Read one camera's stored prompt using a short-lived session.

    Called by the runner every few seconds, not per frame. Errors propagate to the
    runner, which keeps the last known prompt and logs once.
    """
    from src.api.prompts.dependencies import get_session_factory
    from src.api.prompts import service

    session = get_session_factory()()
    try:
        return service.get_camera_prompt(session, camera_id)
    finally:
        session.close()


def _build_tracker():
    """The box tracker, or ``None`` when disabled or unavailable.

    Tracking is a console aid: it keeps boxes on moving objects between inferences.
    It is deliberately non-fatal - a bad ``TRACKER_TYPE`` or an unexpected failure
    yields ``None`` and the overlay falls back to inference boxes.

    The remaining knobs are read here rather than inside the tracker so that the whole
    behaviour is configurable without a rebuild, and so ``/status`` can report what was
    asked for:

    * ``TRACK_IOU_THRESHOLD`` (0.3) - stage-1 overlap needed to refresh a track;
    * ``TRACK_LOW_IOU_THRESHOLD`` (0.5) - stage-2 overlap for a weak detection;
    * ``TRACK_HIGH_THRESHOLD`` / ``TRACK_LOW_THRESHOLD`` - the two score bands
      ByteTrack associates in. Both default to the *detector's* scale rather than to
      the paper's 0.5/0.1: zero-shot OWLv2 scores on a dim industrial frame live around
      0.2-0.5 (doc/vision-pipeline.md §5), so an absolute 0.5 birth threshold means no
      track is ever born and the overlay silently shows nothing. They follow
      ``VISION_SCORE_THRESHOLD`` (0.25) and 40 % of it unless overridden.
    * ``TRACK_MAX_MISSING_FRAMES`` (5) and ``TRACK_MAX_MISSING_SECONDS`` (3.0) - the
      two expiry budgets; whichever expires first wins;
    * ``TRACK_MAX_TRACKS`` (16) - the cap on simultaneous boxes.
    """
    if os.getenv("TRACKING_ENABLED", "1").strip().lower() in ("0", "false", "no"):
        logger.info("box tracking disabled by TRACKING_ENABLED=0")
        return None

    def number(name: str, fallback: float) -> float:
        raw = os.getenv(name, "").strip()
        if not raw:
            return fallback
        try:
            return float(raw)
        except ValueError:
            logger.warning("%s=%r is not a number; using %s", name, raw, fallback)
            return fallback

    # A detection only reaches the tracker if it already passed the detector threshold,
    # so that threshold is the natural "confident detection" line for stage 1.
    birth_threshold = number("VISION_SCORE_THRESHOLD", 0.25)

    try:
        from src.vision.tracking import TrackPool

        pool = TrackPool(
            os.getenv("TRACKER_TYPE") or None,
            iou_threshold=number("TRACK_IOU_THRESHOLD", 0.3),
            low_iou_threshold=number("TRACK_LOW_IOU_THRESHOLD", 0.5),
            high_threshold=number("TRACK_HIGH_THRESHOLD", birth_threshold),
            low_threshold=number("TRACK_LOW_THRESHOLD", birth_threshold * 0.4),
            max_missing_frames=int(number("TRACK_MAX_MISSING_FRAMES", 5)),
            max_missing_seconds=number("TRACK_MAX_MISSING_SECONDS", 3.0),
            max_tracks=int(number("TRACK_MAX_TRACKS", 16)),
        )
    except Exception:  # noqa: BLE001 - the overlay must never block capture
        logger.exception("box tracking is unavailable; continuing without it")
        return None
    if pool.enabled:
        logger.info("tracking boxes with %s", pool.tracker_name)
    elif pool.reason:
        logger.warning("box tracking is disabled: %s", pool.reason)
    return pool


def _build_presence_gate():
    """The station presence gate, or ``None`` when the deployment did not ask for one.

    Presence is off unless ``PRESENCE_ENABLED`` is truthy, so every deployment that does
    not describe a station behaves exactly as before. A malformed description switches
    the check off with a loud log line rather than falling back to "anywhere in the
    frame", which would report the floor as a part.
    """
    try:
        from src.vision.presence import from_environment

        gate = from_environment()
    except Exception as exc:  # noqa: BLE001 - configuration must never block capture
        logger.warning("station presence is disabled: %s", exc)
        return None
    if gate is not None:
        logger.info(
            "station presence gate: roi=%s area=%s..%s aspect=%s..%s confidence>=%s",
            gate.roi,
            gate.min_area,
            gate.max_area,
            gate.min_aspect,
            gate.max_aspect,
            gate.min_confidence,
        )
    return gate


def start_pipeline(
    source: Optional[str] = None, camera_id: Optional[str] = None
) -> bool:
    """Build and start the runner. Returns whether capture is running.

    Never raises: a missing camera, model or tokenizer degrades the service rather
    than preventing it from starting.

    ``source`` and ``camera_id`` override the environment defaults so the console can
    switch the service to a registered camera (`POST /cameras/{id}/activate`) without a
    redeploy. Leaving them ``None`` keeps the overlay's ``CAMERA_SOURCE`` in force.
    """
    global _START_ERROR

    if os.getenv("CAMERA_ENABLED", "1").strip().lower() in ("0", "false", "no"):
        _START_ERROR = "disabled by CAMERA_ENABLED"
        logger.info("vision pipeline disabled by configuration")
        return False

    try:
        from src.camera.sources import build_frame_source
        from src.pipeline.runner import PipelineRunner, RunnerConfig
        from src.pipeline.celery_transport import CeleryTransport

        capture = _capture_config(source=source, camera_id=camera_id)
        config = RunnerConfig(
            capture=capture,
            target_fps=float(os.getenv("CAMERA_FPS", "60")),
            max_in_flight=int(os.getenv("PIPELINE_MAX_IN_FLIGHT", "64")),
            # Match the dispatch rate to the workers instead of to the preview: with
            # 11 s CPU inference, offering every captured frame only fills the window.
            dispatch_interval_seconds=float(
                os.getenv("PIPELINE_DISPATCH_INTERVAL_SECONDS", "0") or 0
            ),
        )
        presence = _build_presence_gate()
        # Built (and its link opened) before the runner starts, so the first frame already
        # has somewhere to go - but guarded, because an unreachable controller must not stop
        # the camera. A disabled bridge is the normal case and costs nothing.
        try:
            get_robot_bridge()
        except Exception:  # noqa: BLE001 - the camera outranks the robot
            logger.exception("robot bridge could not be built; capture continues without it")
        runner = PipelineRunner(
            build_frame_source(config.capture.source, config.capture),
            CeleryTransport(),
            config,
            prompt_provider=_prompt_provider,
            sink=_build_sink(),
            tracker=_build_tracker(),
            track_fps=float(os.getenv("TRACK_FPS", "10")),
            presence_gate=presence,
            # Wired regardless of ROBOT_ENABLED: the flag is a runtime gate inside the
            # bridge, so an operator who enables/arms after startup is not met with a
            # runner that was built without a sink.
            robot_sink=_robot_sink,
        )
        if not runner.start():
            _START_ERROR = "capture source could not be opened"
            logger.warning(
                "vision pipeline not started: %s (the API will still serve)",
                _START_ERROR,
            )
            return False

        set_runner(runner)
        _START_ERROR = None
        if _registry_watch_enabled():
            try:
                _start_registry_watch()
            except Exception:  # noqa: BLE001 - the registry is optional, capture is not
                logger.exception("camera registry watch could not be started")
        return True
    except Exception as exc:  # noqa: BLE001 - startup must not be fatal
        _START_ERROR = f"{type(exc).__name__}: {exc}"
        logger.exception("vision pipeline failed to start; continuing without it")
        return False


def _stop_registry_watch() -> None:
    global _SUPERVISOR
    supervisor, _SUPERVISOR = _SUPERVISOR, None
    if supervisor is not None:
        supervisor.stop()


def shutdown_pipeline(timeout: float = 10.0) -> None:
    """Stop the runner if it is running."""
    global _RUNNER
    _stop_registry_watch()
    runner = _RUNNER
    if runner is not None:
        try:
            runner.stop(timeout=timeout)
        except Exception:  # noqa: BLE001 - shutdown must not raise
            logger.exception("error while stopping the vision pipeline")
        finally:
            _RUNNER = None


def restart_pipeline(
    source: Optional[str] = None,
    camera_id: Optional[str] = None,
    timeout: float = 10.0,
) -> bool:
    """Stop whatever is capturing and start again - on *source* when one is given.

    Stopping first is not optional: one process owns one capture device, and a device that allows
    a single open (most USB cameras) would otherwise refuse the new one with "device busy". The
    stop is bounded by ``timeout``, so a wedged capture thread cannot block the HTTP request
    forever.

    Returns whether capture is running afterwards; ``start_error()`` says why when it is not.
    """
    global _START_ERROR

    shutdown_pipeline(timeout=timeout)
    _START_ERROR = None
    started = start_pipeline(source=source, camera_id=camera_id)
    if started:
        logger.info(
            "capture restarted on camera %s (source %s)",
            camera_id or os.getenv("CAMERA_ID", "cam0"),
            "registered source" if source is not None else os.getenv("CAMERA_SOURCE", "0"),
        )
    return started


def start_error() -> Optional[str]:
    """Why the pipeline is not running, or ``None`` when it is (or was never asked to)."""
    return _START_ERROR


def pipeline_status() -> dict:
    """Snapshot for /health and /status."""
    runner = _RUNNER
    if runner is None:
        return {
            "running": False,
            "reason": _START_ERROR or "not started",
            "broadcast": {"subscribers": 0, "published": 0},
        }
    return runner.snapshot()
