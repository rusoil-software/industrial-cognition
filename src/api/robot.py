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

"""The Modbus leg as an operator can see it.

Three questions, three answers, all of them honest about failure:

* **Is anything out there?** ``POST /robot/discover`` probes a bounded candidate list and says
  what answered - and *what kind* of thing answered, because an open port is not a controller.
* **Where should the data go?** ``POST /robot/target`` re-points the bridge and reconnects;
  ``GET /robot`` always reports the live target, so a panel cannot show a stale selection.
* **Is it actually arriving?** ``POST /robot/test`` writes one synthetic target and reads the
  registers back, which is the only answer to "is the bus receiving" that does not require
  looking at the controller's own display.

Everything here is synchronous: the transport is blocking and a probe has a timeout, so these
handlers belong in the threadpool rather than on the event loop with the MJPEG streams.

None of this is public. ``/robot`` is in ``PROTECTED_PREFIXES`` - arming a link that moves
machinery is exactly the kind of endpoint that must not be reachable without a session.
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.api import runtime

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Robot"], prefix="/robot")


class DiscoverRequest(BaseModel):
    """Extra hosts to probe, on top of the configured candidates."""

    hosts: list[str] = Field(
        default_factory=list,
        description="Explicit hosts to probe in addition to ROBOT_DISCOVERY_HOSTS.",
        max_length=32,
    )
    port: Optional[int] = Field(default=None, ge=1, le=65535)
    timeout: float = Field(default=0.5, gt=0.0, le=5.0)


class TargetRequest(BaseModel):
    """The controller to talk to."""

    host: str = Field(min_length=1, max_length=255)
    port: int = Field(default=502, ge=1, le=65535)
    unit_id: int = Field(default=1, ge=0, le=255)


class ArmRequest(BaseModel):
    """Arm or disarm the link. Arming is a human act; see doc/robot-integration.md §3."""

    armed: bool


class StreamRequest(BaseModel):
    """Switch the publication stream on or off.

    Independent of arming: this decides whether the controller hears about frames at
    all, while ``/robot/arm`` decides whether the arm may act on them.
    """

    enabled: bool


class TestMoveRequest(BaseModel):
    """A synthetic target, in normalised frame coordinates."""

    x_norm: float = Field(default=0.5, ge=0.0, le=1.0)
    y_norm: float = Field(default=0.5, ge=0.0, le=1.0)
    object_type: str = Field(default="metal_sheet", min_length=1, max_length=64)
    confidence: float = Field(default=0.99, ge=0.0, le=1.0)


@router.get("")
def robot_status() -> dict:
    """Link state, counters, the last command and the mapping in force."""
    return runtime.robot_status()


@router.post("/discover")
def robot_discover(body: Optional[DiscoverRequest] = None) -> dict:
    """Probe the candidate endpoints and report what answered."""
    request = body or DiscoverRequest()
    devices = runtime.robot_discover(
        hosts=request.hosts, port=request.port, timeout=request.timeout
    )
    return {
        "devices": devices,
        "reachable": [device for device in devices if device["reachable"]],
        "hint": _discovery_hint(devices),
    }


@router.post("/target")
def robot_target(body: TargetRequest) -> dict:
    """Point the bridge at another controller and reconnect."""
    connected = runtime.robot_set_target(body.host, body.port, body.unit_id)
    status = runtime.robot_status()
    if not connected:
        # A controller that does not answer is a normal plant condition, not a server
        # fault: 200 with the reason would hide it, 500 would claim the API is broken.
        # 503 says "the dependency is down", which is exactly true.
        raise HTTPException(
            status_code=503,
            detail={
                "message": "the target did not answer",
                "target": status.get("target"),
                "link": status.get("link"),
            },
        )
    return status


@router.post("/arm")
def robot_arm(body: ArmRequest) -> dict:
    """Arm or disarm the link. A service restart disarms it."""
    armed = runtime.robot_set_armed(body.armed)
    return {**runtime.robot_status(), "armed": armed}


@router.post("/stream")
def robot_stream(body: StreamRequest) -> dict:
    """Switch the live publication stream on or off. A restart leaves it off."""
    streaming = runtime.robot_set_streaming(body.enabled)
    return {**runtime.robot_status(), "streaming": streaming}


@router.post("/test")
def robot_test(body: Optional[TestMoveRequest] = None) -> dict:
    """Write one synthetic target and read the registers back."""
    request = body or TestMoveRequest()
    result = runtime.robot_test_move(
        x_norm=request.x_norm,
        y_norm=request.y_norm,
        object_type=request.object_type,
        confidence=request.confidence,
    )
    if result.get("reason") == "NOT_CONNECTED":
        raise HTTPException(
            status_code=503,
            detail={
                "message": "no robot link is open; select a target first",
                "link": runtime.robot_status().get("link"),
            },
        )
    return result


def _discovery_hint(devices: list[dict]) -> str:
    """One sentence an operator can act on, instead of a table they must interpret."""
    reachable = [device for device in devices if device["reachable"]]
    if not reachable:
        return (
            "Nothing answered. Check that the controller (or the modbus-sim deployment) "
            "is running, and that port 502 is reachable from this pod."
        )
    simulators = [device for device in reachable if device["kind"] == "simulator"]
    if simulators:
        return (
            f"{simulators[0]['host']}:{simulators[0]['port']} is the simulator - select it to "
            "test the path, but no robot will move."
        )
    first = reachable[0]
    return f"{first['host']}:{first['port']} answered as a Modbus server."
