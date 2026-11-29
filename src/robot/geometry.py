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
"""Pixels to millimetres, for a camera looking straight down.

The camera is mounted top-down over the zone, so the image plane is parallel to
the floor and the projection is a linear scale fixed by the lens::

    floor_width_mm  = 2 * height_mm * tan(fov_degrees / 2)
    floor_height_mm = floor_width_mm * (frame_height_px / frame_width_px)

One lens, one sensor: the vertical extent follows from the aspect ratio, which is
why there is no second field-of-view setting. Letting an operator set both would
let them describe a camera that cannot exist.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping, Optional

__all__ = [
    "DEFAULT_GEOMETRY",
    "CameraGeometry",
    "GeometryError",
    "geometry_from_mapping",
]

#: Height range a top-down cell camera plausibly sits in, in millimetres.
MIN_HEIGHT_MM = 200.0
MAX_HEIGHT_MM = 20000.0

#: Horizontal field of view a rectilinear lens can plausibly have, in degrees.
MIN_FOV_DEGREES = 10.0
MAX_FOV_DEGREES = 170.0

#: Frames outside this are a configuration mistake, not a camera.
MIN_FRAME_PX = 16
MAX_FRAME_PX = 16384


class GeometryError(ValueError):
    """The geometry cannot describe a camera.

    A plain ``ValueError`` subclass so a caller that already catches validation
    errors does not need a special case, while `PUT /settings/camera` can still
    answer 422 rather than 500.
    """


@dataclass(frozen=True, slots=True)
class CameraGeometry:
    """Where the camera is and what it can see, in millimetres.

    The defaults are the commissioning defaults from `doc/modbus-block.md` §4.1:
    2.5 m over the floor and a 60° horizontal field of view. At those values the
    visible floor is ~2887 mm wide, within 4 % of the 3000 mm the pre-v2 code
    assumed as a constant - close enough that an existing calibration is not
    invalidated by the upgrade, while making the assumption visible and settable.
    """

    height_mm: float = 2500.0
    fov_degrees: float = 60.0
    frame_width_px: int = 1280
    frame_height_px: int = 1024

    def __post_init__(self) -> None:
        if not MIN_HEIGHT_MM <= float(self.height_mm) <= MAX_HEIGHT_MM:
            raise GeometryError(
                f"camera height {self.height_mm} mm is outside "
                f"[{MIN_HEIGHT_MM:.0f}, {MAX_HEIGHT_MM:.0f}] mm"
            )
        if not MIN_FOV_DEGREES <= float(self.fov_degrees) <= MAX_FOV_DEGREES:
            raise GeometryError(
                f"field of view {self.fov_degrees}° is outside "
                f"[{MIN_FOV_DEGREES:.0f}, {MAX_FOV_DEGREES:.0f}]°"
            )
        for name in ("frame_width_px", "frame_height_px"):
            value = int(getattr(self, name))
            if not MIN_FRAME_PX <= value <= MAX_FRAME_PX:
                raise GeometryError(
                    f"{name} {value} is outside [{MIN_FRAME_PX}, {MAX_FRAME_PX}]"
                )

    # -- derived extents ---------------------------------------------------
    def floor_width_mm(self) -> float:
        """How wide the floor is across the frame, in millimetres."""
        return 2.0 * float(self.height_mm) * math.tan(
            math.radians(float(self.fov_degrees)) / 2.0
        )

    def floor_height_mm(self) -> float:
        """Floor extent along the image's vertical axis.

        Derived from the frame's aspect ratio rather than from a second field of
        view: a single lens maps both axes, and 1280x1024 is 5:4, not 4:3, so
        assuming a square sensor would be wrong by 25 %.
        """
        return self.floor_width_mm() * (
            float(self.frame_height_px) / float(self.frame_width_px)
        )

    # -- conversion --------------------------------------------------------
    def to_millimetres(
        self,
        x_norm: float,
        y_norm: float,
        width_norm: float = 0.0,
        height_norm: float = 0.0,
    ) -> tuple[float, float, float, float]:
        """Centre and extent of a normalised box, in millimetres on the floor.

        The *centre*, not the corner: a corner is a function of the object's size,
        so two runs on the same part would disagree about where it is.
        """
        centre_x = (float(x_norm) + float(width_norm) / 2.0) * self.floor_width_mm()
        centre_y = (float(y_norm) + float(height_norm) / 2.0) * self.floor_height_mm()
        return (
            centre_x,
            centre_y,
            float(width_norm) * self.floor_width_mm(),
            float(height_norm) * self.floor_height_mm(),
        )

    # -- serialisation -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def with_override(self, **changes: Any) -> "CameraGeometry":
        """A copy with some fields changed, re-validated."""
        return replace(self, **{k: v for k, v in changes.items() if v is not None})

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "CameraGeometry":
        """Build from stored JSON, ignoring keys this version does not know."""
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        values = {key: payload[key] for key in payload if key in known}
        return cls(**values)


#: The geometry a deployment starts with before anyone measures the cell.
DEFAULT_GEOMETRY = CameraGeometry()


def geometry_from_mapping(
    payload: Optional[Mapping[str, Any]],
    fallback: Optional[CameraGeometry] = None,
) -> CameraGeometry:
    """Parse stored settings, falling back rather than raising.

    A bad row in `system_metadata` must not stop the service from publishing:
    a stale-but-valid geometry beats no answers at all, and the caller logs the
    fallback once. Explicit API input goes through the constructor instead, where
    :class:`GeometryError` becomes a 422.
    """
    base = fallback or DEFAULT_GEOMETRY
    if not payload:
        return base
    try:
        return CameraGeometry.from_mapping(payload)
    except (GeometryError, TypeError, ValueError):
        return base
