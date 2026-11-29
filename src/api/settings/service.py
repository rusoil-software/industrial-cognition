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
"""Read and write the camera geometry in `system_metadata`.

One row, keyed :data:`GEOMETRY_KEY`, with the geometry in ``value_json``. The
table is a key/value store by design (`src/api/storage/models.py::SystemMetadata`
says why), so adding a setting is not a migration.

Nothing here opens its own transaction: the API's session dependency commits on a
successful response, which is what makes a read-after-write within the same
request consistent.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Union

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.api.storage.models import SystemMetadata
from src.robot.geometry import (
    CameraGeometry,
    DEFAULT_GEOMETRY,
    GeometryError,
    geometry_from_mapping,
)

__all__ = ["GEOMETRY_KEY", "read_geometry", "write_geometry"]

logger = logging.getLogger(__name__)

#: Stable key. Never rename: an existing deployment's saved row would be orphaned
#: and the operator would silently see the defaults again.
GEOMETRY_KEY = "camera.geometry"


def _row(session: Session) -> Optional[SystemMetadata]:
    return session.execute(
        select(SystemMetadata).where(SystemMetadata.key == GEOMETRY_KEY)
    ).scalar_one_or_none()


def _installed_default() -> CameraGeometry:
    """The geometry a fresh deployment starts with.

    `ROBOT_CAMERA_HEIGHT_MM` and `ROBOT_CAMERA_FOV_DEGREES` let a deployment
    describe the cell it was installed for, so the first run projects from a
    measured height instead of the 2.5 m placeholder. A bad value is ignored and
    logged once - refusing to serve is worse than the placeholder - and anything
    the operator saves in the console replaces this value permanently.
    """
    height = (os.getenv("ROBOT_CAMERA_HEIGHT_MM") or "").strip()
    fov = (os.getenv("ROBOT_CAMERA_FOV_DEGREES") or "").strip()
    if not height and not fov:
        return DEFAULT_GEOMETRY
    base = DEFAULT_GEOMETRY
    try:
        return CameraGeometry(
            height_mm=float(height) if height else base.height_mm,
            fov_degrees=float(fov) if fov else base.fov_degrees,
            frame_width_px=base.frame_width_px,
            frame_height_px=base.frame_height_px,
        )
    except (GeometryError, ValueError):
        logger.warning(
            "ignoring ROBOT_CAMERA_HEIGHT_MM=%r ROBOT_CAMERA_FOV_DEGREES=%r: not a "
            "camera geometry; using the %.0f mm / %.0f deg placeholder",
            height,
            fov,
            base.height_mm,
            base.fov_degrees,
        )
        return base


def read_geometry(session: Session) -> tuple[CameraGeometry, str]:
    """The geometry in force and where it came from.

    Returns ``("default")`` rather than raising when there is no row: a fresh
    install has to work before anyone has measured the cell, and the response says
    so through ``source`` instead of pretending the defaults were configured.
    """
    row = _row(session)
    if row is None or not row.value_json:
        return _installed_default(), "default"
    return geometry_from_mapping(row.value_json, DEFAULT_GEOMETRY), "stored"


def write_geometry(session: Session, geometry: CameraGeometry) -> CameraGeometry:
    """Store the geometry, replacing any previous value.

    Assigns a fresh dict rather than mutating ``row.value_json`` in place: a JSONB
    column is compared by identity on flush, so an in-place edit would be reported
    as unchanged and silently not saved.
    """
    payload = geometry.to_dict()
    row = _row(session)
    if row is None:
        session.add(
            SystemMetadata(
                key=GEOMETRY_KEY,
                value=None,
                value_json=payload,
            )
        )
    else:
        row.value_json = payload
    session.flush()
    return geometry
