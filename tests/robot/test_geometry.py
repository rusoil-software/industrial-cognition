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
"""The pixels-to-millimetres projection.

Two things are being pinned here. The arithmetic, because a controller will move a
gizmo to wherever these numbers say; and the refusals, because a camera height of
100 mm or a field of view of 200° has to fail loudly rather than produce a
plausible-looking wrong coordinate.
"""

from __future__ import annotations

import math

import pytest

from src.robot.geometry import (
    DEFAULT_GEOMETRY,
    GeometryError,
    CameraGeometry,
    geometry_from_mapping,
)


def test_the_defaults_are_the_commissioning_values() -> None:
    assert DEFAULT_GEOMETRY.height_mm == 2500.0
    assert DEFAULT_GEOMETRY.fov_degrees == 60.0
    assert DEFAULT_GEOMETRY.frame_width_px == 1280
    assert DEFAULT_GEOMETRY.frame_height_px == 1024


def test_the_floor_width_follows_from_the_height_and_the_fov() -> None:
    # 2 * 2500 * tan(30 deg) = 2886.75 mm
    assert DEFAULT_GEOMETRY.floor_width_mm() == pytest.approx(2886.751, abs=0.01)


def test_the_floor_height_uses_the_frame_aspect_not_a_second_fov() -> None:
    # 1280x1024 is 5:4
    assert DEFAULT_GEOMETRY.floor_height_mm() == pytest.approx(
        2886.751 * 1024 / 1280, abs=0.01
    )


def test_a_double_height_doubles_every_extent() -> None:
    taller = CameraGeometry(height_mm=5000.0)
    assert taller.floor_width_mm() == pytest.approx(
        2 * DEFAULT_GEOMETRY.floor_width_mm(), rel=1e-9
    )


def test_the_centre_of_a_full_frame_box_is_the_middle_of_the_floor() -> None:
    x, y, w, h = DEFAULT_GEOMETRY.to_millimetres(0.0, 0.0, 1.0, 1.0)
    assert x == pytest.approx(DEFAULT_GEOMETRY.floor_width_mm() / 2)
    assert y == pytest.approx(DEFAULT_GEOMETRY.floor_height_mm() / 2)
    assert w == pytest.approx(DEFAULT_GEOMETRY.floor_width_mm())
    assert h == pytest.approx(DEFAULT_GEOMETRY.floor_height_mm())


def test_a_point_box_reports_its_corner_as_its_centre() -> None:
    x, y, w, h = DEFAULT_GEOMETRY.to_millimetres(0.25, 0.75)
    assert (w, h) == (0.0, 0.0)
    assert x == pytest.approx(0.25 * DEFAULT_GEOMETRY.floor_width_mm())
    assert y == pytest.approx(0.75 * DEFAULT_GEOMETRY.floor_height_mm())


def test_the_centre_is_the_box_centre_not_the_corner() -> None:
    half = DEFAULT_GEOMETRY.to_millimetres(0.5, 0.5, 0.0, 0.0)[0]
    shifted = DEFAULT_GEOMETRY.to_millimetres(0.4, 0.4, 0.2, 0.2)[0]
    assert shifted == pytest.approx(half, abs=1e-6)


@pytest.mark.parametrize("height", [0.0, -100.0, 10.0, 100_000.0])
def test_an_impossible_height_is_refused(height: float) -> None:
    with pytest.raises(GeometryError):
        CameraGeometry(height_mm=height)


@pytest.mark.parametrize("fov", [0.0, 1.0, 400.0, -30.0])
def test_an_impossible_field_of_view_is_refused(fov: float) -> None:
    with pytest.raises(GeometryError):
        CameraGeometry(fov_degrees=fov)


def test_the_refusal_is_a_value_error() -> None:
    """`PUT /settings/camera` maps it to 422 by catching ValueError."""
    assert issubclass(GeometryError, ValueError)


def test_a_geometry_serialises_and_reloads() -> None:
    geometry = CameraGeometry(height_mm=3000.0, fov_degrees=72.5)
    again = CameraGeometry.from_mapping(geometry.to_dict())
    assert again == geometry


def test_unknown_keys_in_stored_settings_are_ignored() -> None:
    geometry = CameraGeometry.from_mapping(
        {"height_mm": 2800.0, "fov_degrees": 55.0, "future_field": "ignored"}
    )
    assert geometry.height_mm == 2800.0
    assert geometry.fov_degrees == 55.0


def test_a_bad_stored_value_falls_back_instead_of_killing_the_stream() -> None:
    broken = {"height_mm": 10.0, "fov_degrees": 60.0}
    assert geometry_from_mapping(broken) == DEFAULT_GEOMETRY


def test_an_empty_setting_falls_back_to_defaults() -> None:
    assert geometry_from_mapping(None) == DEFAULT_GEOMETRY
    assert geometry_from_mapping({}) == DEFAULT_GEOMETRY


def test_an_override_is_revalidated() -> None:
    raised = DEFAULT_GEOMETRY.with_override(height_mm=4000.0)
    assert raised.height_mm == 4000.0
    with pytest.raises(GeometryError):
        DEFAULT_GEOMETRY.with_override(height_mm=1.0)


def test_the_geometry_is_immutable() -> None:
    with pytest.raises(Exception):
        DEFAULT_GEOMETRY.height_mm = 3000.0  # type: ignore[misc]


def test_a_fisheye_wide_fov_still_produces_finite_numbers() -> None:
    wide = CameraGeometry(fov_degrees=170.0)
    assert math.isfinite(wide.floor_width_mm())
    assert wide.floor_width_mm() > 50_000
