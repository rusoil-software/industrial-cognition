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
# date   : 2026-Nov-29
# ==============================================================================
"""Camera geometry endpoints.

    GET /settings/camera   what the projection currently uses
    PUT /settings/camera   measure it, then save it

Both are session-protected (``/settings`` is in `PROTECTED_PREFIXES`): the value
decides where the controller thinks a part is, which is machinery-adjacent.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from src.api import runtime
from src.api.settings import service
from src.api.settings.dependencies import get_db
from src.api.settings.schemas import CameraGeometryRequest, CameraGeometryResponse
from src.robot.geometry import GeometryError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/settings", tags=["Settings"])

__all__ = ["router"]


@router.get(
    "/camera",
    response_model=CameraGeometryResponse,
    summary="Read the camera geometry used for millimetre coordinates",
)
def get_camera_geometry(session: Session = Depends(get_db)) -> CameraGeometryResponse:
    geometry, source = service.read_geometry(session)
    return CameraGeometryResponse.from_geometry(geometry, source=source)


@router.put(
    "/camera",
    response_model=CameraGeometryResponse,
    summary="Set the camera height and field of view",
)
def set_camera_geometry(
    request: CameraGeometryRequest,
    session: Session = Depends(get_db),
) -> CameraGeometryResponse:
    """Validate, persist, and apply to the running bridge.

    Order matters: the value is validated by the model, then written to the
    database, and only then pushed into the live bridge. A rejected value
    therefore cannot leave the process projecting with something that is not
    saved, and a saved value cannot fail to take effect.
    """
    try:
        geometry = request.to_geometry()
    except GeometryError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc

    service.write_geometry(session, geometry)
    runtime.robot_set_geometry(geometry)
    logger.info(
        "camera geometry updated: %.0f mm at %.1f deg (floor %.0f mm wide)",
        geometry.height_mm,
        geometry.fov_degrees,
        geometry.floor_width_mm(),
    )
    return CameraGeometryResponse.from_geometry(geometry, source="stored")
