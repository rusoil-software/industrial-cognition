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
"""Request/response models for `GET`/`PUT /settings/camera`."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.robot.geometry import (
    MAX_FOV_DEGREES,
    MAX_FRAME_PX,
    MAX_HEIGHT_MM,
    MIN_FOV_DEGREES,
    MIN_FRAME_PX,
    MIN_HEIGHT_MM,
    CameraGeometry,
)

__all__ = ["CameraGeometryRequest", "CameraGeometryResponse"]


class CameraGeometryRequest(BaseModel):
    """Everything needed to project a pixel onto the floor.

    The bounds are the same ones `CameraGeometry` enforces, restated here so a
    bad value fails as a 422 with a readable message rather than as a 500 from a
    constructor deep in the bridge.
    """

    height_mm: float = Field(
        default=2500.0,
        ge=MIN_HEIGHT_MM,
        le=MAX_HEIGHT_MM,
        description="Camera height above the floor, in millimetres.",
    )
    fov_degrees: float = Field(
        default=60.0,
        ge=MIN_FOV_DEGREES,
        le=MAX_FOV_DEGREES,
        description="Horizontal field of view of the lens, in degrees.",
    )
    frame_width_px: int = Field(
        default=1280,
        ge=MIN_FRAME_PX,
        le=MAX_FRAME_PX,
        description="Width of the frames the pipeline processes.",
    )
    frame_height_px: int = Field(
        default=1024,
        ge=MIN_FRAME_PX,
        le=MAX_FRAME_PX,
        description="Height of the frames the pipeline processes.",
    )

    def to_geometry(self) -> CameraGeometry:
        return CameraGeometry(
            height_mm=self.height_mm,
            fov_degrees=self.fov_degrees,
            frame_width_px=self.frame_width_px,
            frame_height_px=self.frame_height_px,
        )


class CameraGeometryResponse(CameraGeometryRequest):
    """The geometry in force, plus the millimetres it implies.

    The derived extents are in the response on purpose: an operator sets a height
    and a field of view, but what they can actually check with a tape measure is
    how wide the floor is across the frame.
    """

    floor_width_mm: float = Field(description="Floor width the projection implies.")
    floor_height_mm: float = Field(description="Floor depth the projection implies.")
    source: str = Field(description="`stored` when read from a saved row, else `default`.")

    @classmethod
    def from_geometry(cls, geometry: CameraGeometry, *, source: str) -> "CameraGeometryResponse":
        return cls(
            height_mm=geometry.height_mm,
            fov_degrees=geometry.fov_degrees,
            frame_width_px=geometry.frame_width_px,
            frame_height_px=geometry.frame_height_px,
            floor_width_mm=round(geometry.floor_width_mm(), 1),
            floor_height_mm=round(geometry.floor_height_mm(), 1),
            source=source,
        )
