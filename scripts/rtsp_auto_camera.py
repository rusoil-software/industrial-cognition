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
# date   : 2026-Nov-20
# ==============================================================================
"""Publish all cameras devices and publishes them as separate RTSP streams, then print where to find them.

Usage:

# List everything
python scripts/rtsp_camera.py --list

# Publish one Daheng GigE camera (index 1)
python scripts/rtsp_camera.py --gige 1

# Publish one USB camera (index 0)
python scripts/rtsp_camera.py 0

# Publish ALL cameras, each on its own port
python scripts/rtsp_camera.py --all

# Resize + lower quality for lower bandwidth
python scripts/rtsp_camera.py --all --width 1280 --height 1024 --quality 60

A laptop camera is not visible inside Docker Desktop or WSL, so the cluster cannot open
it as a device. This script publishes it as `rtsp://<address>:8554/cam`, which the service
opens exactly like a shop-floor IP camera:

    python scripts/rtsp_camera.py 0
    # then, in the console: Sources -> register rtsp://192.168.1.20:8554/cam

Without a usable camera, publish a still image instead - the stream is then a real RTSP
source carrying content the detector can recognise:

    python scripts/rtsp_camera.py --image assets/images/roboflow_test_detect_human_robot.webp

It is a test aid, not a production relay: MJPEG only, no authentication, no recording.
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from dataclasses import dataclass, field
import cv2
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.camera.discovery import _backend_candidates, list_local_devices  # noqa: E402
from src.camera.rtsp_server import MjpegRtspServer, candidate_addresses  # noqa: E402

LOGGER = logging.getLogger("rtsp-camera")

DEFAULT_PORT = 8554
DEFAULT_PATH = "cam"
DEFAULT_FPS = 15.0
DEFAULT_QUALITY = 80

_BACKEND_NAMES = {
    "CAP_DSHOW": "DirectShow",
    "CAP_MSMF": "Media Foundation",
    "CAP_V4L2": "V4L2",
    "CAP_AVFOUNDATION": "AVFoundation",
    "CAP_ANY": "any backend",

}
sys.path.insert(0, r"C:\\Program Files\\Daheng Imaging\\GalaxySDK\\Development\\Samples\\Python")
import gxipy as gx
import cv2

dm = gx.DeviceManager()
dm.update_device_list()

# ---------------------------------------------------------------------------
# Unified camera abstraction
# ---------------------------------------------------------------------------

@dataclass
class CameraSource:
    """A single camera that can produce BGR numpy frames."""
    kind: str              # "usb" | "gige" | "image"
    label: str
    read_jpeg: Callable[[], Optional[bytes]]
    size: Tuple[int, int]  # (width, height)
    release: Callable[[], None]


def _encode_jpeg(frame, quality: int) -> Optional[bytes]:
    """Encode a BGR numpy array as JPEG bytes."""
    import cv2
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return buffer.tobytes()


# ---------------------------------------------------------------------------
# USB camera (OpenCV)
# ---------------------------------------------------------------------------

def open_usb_camera(
    device: int,
    backend: str,
    width: int,
    height: int,
    quality: int,
) -> CameraSource:
    """Open an OpenCV USB camera and return a CameraSource."""
    import cv2

    if backend:
        code = getattr(cv2, backend, None)
        if code is None:
            raise SystemExit(f"unknown backend {backend!r}; try CAP_DSHOW, CAP_MSMF, CAP_V4L2")
        capture = cv2.VideoCapture(device, code)
        if not capture.isOpened():
            capture.release()
            raise SystemExit(f"device {device} did not open with {backend}")
    else:
        capture = None
        for name, code in _backend_candidates():
            cap = cv2.VideoCapture(device, code)
            if cap.isOpened():
                LOGGER.info("opened USB device %s with %s", device, _BACKEND_NAMES.get(name, name))
                capture = cap
                break
            cap.release()
        if capture is None:
            raise SystemExit(
                f"USB device {device} did not open with any backend. Run --list to see what is available."
            )

    lock = threading.Lock()
    state = {"size": (width, height) if width and height else None}

    def read_jpeg() -> Optional[bytes]:
        with lock:
            ok, frame = capture.read()
            if not ok or frame is None:
                return None
            if state["size"] is None:
                h, w = frame.shape[:2]
                state["size"] = (w, h)
                LOGGER.info("USB camera delivers %sx%s", w, h)
            elif width and height:
                frame = cv2.resize(frame, state["size"], interpolation=cv2.INTER_AREA)
            return _encode_jpeg(frame, quality)

    return CameraSource(
        kind="usb",
        label=f"USB device {device}",
        read_jpeg=read_jpeg,
        size=state["size"] or (640, 480),
        release=capture.release,
    )


# ---------------------------------------------------------------------------
# GigE Vision camera (Daheng gxipy)
# ---------------------------------------------------------------------------

_BAYER_CONVERSIONS = {
    "BAYER_GR8": cv2.COLOR_BAYER_GR2BGR,
    "BAYER_RG8": cv2.COLOR_BAYER_RG2BGR,
    "BAYER_GB8": cv2.COLOR_BAYER_GB2BGR,
    "BAYER_BG8": cv2.COLOR_BAYER_BG2BGR,
    "BAYER_GR12": cv2.COLOR_BAYER_GR2BGR,
    "BAYER_RG12": cv2.COLOR_BAYER_RG2BGR,
    "BAYER_GB12": cv2.COLOR_BAYER_GB2BGR,
    "BAYER_BG12": cv2.COLOR_BAYER_BG2BGR,
}


def _gxipy_bayer_to_bgr(raw_image) -> Optional["object"]:
    import cv2
    import numpy as np

    pixel_format = raw_image.get_pixel_format()
    LOGGER.debug("pixel format: %s", pixel_format)

    # Try the built-in convert first (handles RGB/BGR)
    try:
        rgb_image = raw_image.convert("RGB")
        if rgb_image is not None:
            arr = rgb_image.get_numpy_array()
            if arr is not None:
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except Exception:
        pass

    # Fallback: raw numpy
    arr = raw_image.get_numpy_array()
    if arr is None:
        LOGGER.warning("get_numpy_array returned None")
        return None

    if arr.dtype == "uint16":
        arr = (arr >> 8).astype("uint8")

    if arr.ndim == 2:
        if pixel_format in _BAYER_CONVERSIONS:
            return cv2.cvtColor(arr, _BAYER_CONVERSIONS[pixel_format])
        # Try all Bayer patterns (some cameras report a generic "Bayer" format)
        for code in (cv2.COLOR_BAYER_GR2BGR, cv2.COLOR_BAYER_RG2BGR,
                     cv2.COLOR_BAYER_GB2BGR, cv2.COLOR_BAYER_BG2BGR):
            try:
                return cv2.cvtColor(arr, code)
            except cv2.error:
                continue
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

    return arr   


def discover_gige_cameras() -> List[dict]:
    """Enumerate Daheng/GigE Vision cameras via gxipy. Returns list of info dicts."""
    try:
        import gxipy as gx
    except ImportError:
        LOGGER.debug("gxipy not available; skipping GigE discovery")
        return []

    try:
        dm = gx.DeviceManager()
        dev_num, dev_list = dm.update_device_list()
    except Exception as e:
        LOGGER.warning("gxipy device enumeration failed: %s", e)
        return []

    cameras = []
    for i in range(dev_num):
        info = dev_list[i]
        cameras.append({
            "index": i + 1,          # gxipy is 1-based
            "sn": info.get("sn", f"cam-{i+1}"),
            "model": info.get("model", "unknown"),
            "ip": info.get("ip", ""),
            "kind": "gige",
        })
    return cameras


def open_gige_camera(
    dev_index: int,
    width: int,
    height: int,
    quality: int,
) -> CameraSource:
    """Open a Daheng GigE camera by gxipy index (1-based) and return a CameraSource."""
    import cv2
    import gxipy as gx

    dm = gx.DeviceManager()
    dev_num, dev_list = dm.update_device_list()
    if dev_index < 1 or dev_index > dev_num:
        raise SystemExit(
            f"GigE camera index {dev_index} out of range (1..{dev_num}). "
            "Run --list to see available cameras."
        )

    cam = dm.open_device_by_index(dev_index)
    info = dev_list[dev_index - 1]
    label = f"GigE {info.get('model', 'camera')} ({info.get('sn', '?')})"

    # Configure for continuous free-running acquisition
    cam.TriggerMode.set(gx.GxSwitchEntry.OFF)
    cam.AcquisitionMode.set(gx.GxAcquisitionModeEntry.CONTINUOUS)
    if cam.AcquisitionMode.is_implemented():
        cam.AcquisitionMode.set(gx.GxAcquisitionModeEntry.CONTINUOUS)

    # Optional: set resolution if requested
    if width and height:
        try:
            cam.Width.set(width)
            cam.Height.set(height)
        except Exception:
            LOGGER.warning("Could not set %sx%s on %s; using sensor default", width, height, label)

    cam.stream_on()

    # Flush initial frames
    for _ in range(3):
        try:
            cam.data_stream[0].get_image(timeout=100)
        except Exception:
            break

    lock = threading.Lock()
    state = {"size": (width, height) if width and height else None}

    def read_jpeg() -> Optional[bytes]:
        with lock:
            try:
                raw_image = cam.data_stream[0].get_image(timeout=5000)  # was 2000
            except Exception as e:
                LOGGER.debug("get_image failed: %s", e)
                return None
            if raw_image is None:
                return None
            frame = _gxipy_bayer_to_bgr(raw_image)
            if frame is None:
                LOGGER.warning("Bayer conversion returned None (pixel_format=%s)",
                            raw_image.get_pixel_format())
                return None
            if state["size"] is None:
                h, w = frame.shape[:2]
                state["size"] = (w, h)
                LOGGER.info("%s delivers %sx%s", label, w, h)
            elif width and height:
                frame = cv2.resize(frame, state["size"], interpolation=cv2.INTER_AREA)
            return _encode_jpeg(frame, quality)   

    def release():
        try:
            cam.stream_off()
        except Exception:
            pass
        try:
            cam.close_device()
        except Exception:
            pass

    return CameraSource(
        kind="gige",
        label=label,
        read_jpeg=read_jpeg,
        size=state["size"] or (width or 2448, height or 2048),
        release=release,
    )


# ---------------------------------------------------------------------------
# Still-image source
# ---------------------------------------------------------------------------

def build_image_source(path: str, width: int, height: int, quality: int) -> CameraSource:
    """Return a CameraSource that yields the same encoded image every frame."""
    import cv2

    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit(f"cannot read image {path!r}; pass a PNG, JPEG or WebP file")
    h, w = frame.shape[:2]
    if width and height:
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        w, h = width, height
    payload = _encode_jpeg(frame, quality)
    if payload is None:
        raise SystemExit(f"could not encode {path!r} as JPEG")
    LOGGER.info("publishing image %s (%sx%s)", path, w, h)

    def read_jpeg() -> Optional[bytes]:
        return payload

    return CameraSource(
        kind="image",
        label=f"image {path}",
        read_jpeg=read_jpeg,
        size=(w, h),
        release=lambda: None,
    )


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def discover_all_cameras(max_usb_index: int) -> List[dict]:
    """Discover all available cameras (USB + GigE) and return a unified list."""
    results = []

    # USB cameras
    try:
        usb_devices = list_local_devices(max_index=max_usb_index)
        for d in usb_devices:
            results.append({
                "kind": "usb",
                "index": d.index,
                "label": f"USB {d.label}",
                "detail": f"{d.width}x{d.height} @ {d.fps:.1f} fps ({d.backend})",
            })
    except Exception as e:
        LOGGER.debug("USB discovery failed: %s", e)

    # GigE cameras
    try:
        gige_devices = discover_gige_cameras()
        for d in gige_devices:
            results.append({
                "kind": "gige",
                "index": d["index"],
                "label": f"GigE {d['model']} ({d['sn']})",
                "detail": f"IP {d['ip']}" if d['ip'] else "GigE Vision",
            })
    except Exception as e:
        LOGGER.debug("GigE discovery failed: %s", e)

    return results


# ---------------------------------------------------------------------------
# RTSP publishing
# ---------------------------------------------------------------------------

def format_urls(port: int, path: str, addresses: Optional[Sequence[str]] = None) -> List[str]:
    normalized = path.strip().strip("/") or DEFAULT_PATH
    rendered = []
    for address in addresses if addresses is not None else candidate_addresses():
        rendered.append(f"rtsp://{address}:{port}/{normalized}")
    return rendered


def print_urls(port: int, path: str) -> None:
    print("\nRTSP addresses for this stream:\n")
    for url in format_urls(port, path):
        local_only = "  (this machine only)" if "127.0.0.1" in url else ""
        print(f"  {url}{local_only}")


def list_devices(max_index: int) -> int:
    """Print all discovered cameras (USB + GigE). Returns exit code."""
    devices = discover_all_cameras(max_index)
    if not devices:
        print(
            "No cameras found.\n"
            "USB: try another index, close apps holding the camera, check OS privacy settings.\n"
            "GigE: ensure the Daheng Galaxy SDK is installed and the camera is on the same subnet.\n"
            "  pip install iai-gxipy  (or copy gxipy from the SDK install folder)\n"
        )
        return 1

    print(f"{len(devices)} camera(s) available:\n")
    for d in devices:
        print(f"  [{d['kind']:4s}] {d['label']}  ({d['detail']})")

    print("\nPublish all:  python scripts/rtsp_camera.py --all")
    print("Publish one:   python scripts/rtsp_camera.py <usb_index>")
    print("Publish GigE:  python scripts/rtsp_camera.py --gige <index>")
    return 0


def publish_single(source: CameraSource, port: int, path: str, fps: float) -> MjpegRtspServer:
    """Start an RTSP server for one camera source. Returns the running server."""
    first = source.read_jpeg()
    if first is None:
        raise SystemExit(
            f"{source.label} opened but produced no frame; "
            "it may be in use by another application or misconfigured"
        )
    width, height = source.size
    server = MjpegRtspServer(
        source.read_jpeg,
        fps=fps,
        width=width,
        height=height,
        port=port,
        path=path,
    )
    server.start()
    return server


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rtsp_camera.py",
        description=(
            "Publish local cameras (USB and/or GigE Vision) as RTSP MJPEG streams. "
            "Useful for testing the camera registry without IP camera hardware."
        ),
    )
    parser.add_argument(
        "device",
        nargs="?",
        type=int,
        default=None,
        help="OpenCV USB device index (e.g. 0, 1, 2)",
    )
    parser.add_argument(
        "--gige",
        type=int,
        default=None,
        metavar="INDEX",
        help="GigE camera index (1-based, from --list output)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="auto-discover and publish ALL cameras (USB + GigE), each on its own port",
    )
    parser.add_argument(
        "--image",
        metavar="PATH",
        default="",
        help="publish a still image instead of a camera (no hardware needed)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="list all discoverable cameras (USB + GigE), then exit",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help="base RTSP port (each camera gets port, port+1, port+2, ...)")
    parser.add_argument("--path", default=DEFAULT_PATH,
                        help="stream path prefix (camera N gets path=N)")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS, help="frames per second")
    parser.add_argument("--width", type=int, default=0, help="resize width (0 = native)")
    parser.add_argument("--height", type=int, default=0, help="resize height (0 = native)")
    parser.add_argument("--quality", type=int, default=DEFAULT_QUALITY, help="JPEG quality 1-100")
    parser.add_argument("--backend", default="",
                        help="OpenCV capture backend to force (USB only)")
    parser.add_argument("--max-index", type=int, default=4,
                        help="how many USB device indices --list probes")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    if args.list:
        return list_devices(args.max_index)
    if not 1 <= args.quality <= 100:
        raise SystemExit("--quality must be between 1 and 100")
    if args.fps <= 0:
        raise SystemExit("--fps must be positive")

    # Build list of camera sources to publish
    sources: List[CameraSource] = []

    if args.all:
        # Auto-discover everything
        discovered = discover_all_cameras(args.max_index)
        if not discovered:
            raise SystemExit("No cameras found. Use --list for details.")
        for d in discovered:
            try:
                if d["kind"] == "usb":
                    sources.append(open_usb_camera(d["index"], args.backend,
                                                    args.width, args.height, args.quality))
                elif d["kind"] == "gige":
                    sources.append(open_gige_camera(d["index"],
                                                     args.width, args.height, args.quality))
            except SystemExit:
                LOGGER.warning("skipping %s (failed to open)", d["label"])
            except Exception as e:
                LOGGER.warning("skipping %s: %s", d["label"], e)
        if not sources:
            raise SystemExit("No cameras could be opened.")
        LOGGER.info("discovered %d camera(s) to publish", len(sources))

    elif args.gige is not None:
        sources.append(open_gige_camera(args.gige, args.width, args.height, args.quality))

    elif args.device is not None:
        sources.append(open_usb_camera(args.device, args.backend,
                                        args.width, args.height, args.quality))

    elif args.image:
        sources.append(build_image_source(args.image, args.width, args.height, args.quality))

    else:
        # Default: try USB 0
        sources.append(open_usb_camera(0, args.backend, args.width, args.height, args.quality))

    # Start RTSP servers
    servers: List[Tuple[CameraSource, MjpegRtspServer, int]] = []
    for i, src in enumerate(sources):
        port = args.port + i
        path = f"{args.path}{i}" if len(sources) > 1 else args.path
        try:
            server = publish_single(src, port, path, args.fps)
            servers.append((src, server, port))
        except SystemExit:
            LOGGER.error("failed to start stream for %s", src.label)
        except Exception as e:
            LOGGER.error("failed to start stream for %s: %s", src.label, e)

    if not servers:
        raise SystemExit("No streams could be started.")

    # Print URLs
    print(f"\nPublishing {len(servers)} stream(s):\n")
    for src, server, port in servers:
        w, h = src.size
        print(f"  {src.label}  ({w}x{h} @ {args.fps:g} fps)")
        for url in format_urls(port, f"{args.path}{servers.index((src, server, port))}" if len(servers) > 1 else args.path):
            local_only = "  (local only)" if "127.0.0.1" in url else ""
            print(f"    {url}{local_only}")
        print()

    print("Press Ctrl+C to stop.\n")

    # Monitor loop
    stop = threading.Event()
    try:
        while not stop.wait(10.0):
            for src, server, port in servers:
                stats = server.snapshot()
                age = stats.get("frame_age_seconds")
                age_text = "no frame" if age is None else f"last frame {age:.1f}s ago"
                LOGGER.info(
                    "%s - %s client(s), %s frame(s), %s",
                    src.label,
                    stats["clients"],
                    stats["frames_sent"],
                    age_text,
                )
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        for src, server, _ in servers:
            server.stop()
        for src in sources:
            src.release()

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())