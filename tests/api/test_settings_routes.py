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
"""`GET`/`PUT /settings/camera`.

The session is faked at the SQLAlchemy boundary (``execute``/``add``/``flush``) so
these run without a database, and `runtime.robot_set_geometry` is replaced by a
recorder so a PUT is asserted on what it *applies*, not just on what it stores.
"""

from __future__ import annotations

from typing import Any, Optional

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("pydantic")
pytest.importorskip("sqlalchemy")

from fastapi import HTTPException  # noqa: E402

from src.api.settings import router as settings_router  # noqa: E402
from src.api.settings import service  # noqa: E402
from src.api.settings.schemas import (  # noqa: E402
    CameraGeometryRequest,
    CameraGeometryResponse,
)
from src.robot.geometry import (  # noqa: E402
    DEFAULT_GEOMETRY,
    CameraGeometry,
    GeometryError,
)


class FakeResult:
    def __init__(self, row: Any) -> None:
        self._row = row

    def scalar_one_or_none(self) -> Any:
        return self._row


class FakeRow:
    def __init__(self, value_json: Optional[dict]) -> None:
        self.key = service.GEOMETRY_KEY
        self.value = None
        self.value_json = value_json


class FakeSession:
    """Just enough Session for the geometry service."""

    def __init__(self, row: Optional[FakeRow] = None) -> None:
        self.row = row
        self.added: list[Any] = []
        self.flushes = 0

    def execute(self, _statement: Any) -> FakeResult:
        return FakeResult(self.row)

    def add(self, obj: Any) -> None:
        self.added.append(obj)
        self.row = obj

    def flush(self) -> None:
        self.flushes += 1

    def close(self) -> None:
        pass


@pytest.fixture()
def applied(monkeypatch: pytest.MonkeyPatch) -> list[CameraGeometry]:
    """Record what a PUT pushes into the running bridge."""
    seen: list[CameraGeometry] = []
    monkeypatch.setattr(
        settings_router.runtime,
        "robot_set_geometry",
        lambda geometry: seen.append(geometry) or geometry,
    )
    return seen


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def test_an_unmeasured_cell_reports_the_defaults_and_says_so() -> None:
    response = settings_router.get_camera_geometry(session=FakeSession())
    assert isinstance(response, CameraGeometryResponse)
    assert response.source == "default"
    assert response.height_mm == DEFAULT_GEOMETRY.height_mm
    assert response.floor_width_mm == pytest.approx(
        round(DEFAULT_GEOMETRY.floor_width_mm(), 1)
    )


def test_a_stored_geometry_is_reported_as_stored() -> None:
    row = FakeRow({"height_mm": 3200.0, "fov_degrees": 55.0})
    response = settings_router.get_camera_geometry(session=FakeSession(row))
    assert response.source == "stored"
    assert response.height_mm == 3200.0
    assert response.fov_degrees == 55.0


def test_the_response_carries_the_floor_extent_for_a_tape_measure() -> None:
    response = settings_router.get_camera_geometry(session=FakeSession())
    assert response.floor_width_mm == pytest.approx(2886.8, abs=0.2)
    assert response.floor_height_mm == pytest.approx(2309.4, abs=0.2)


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #
def test_a_put_stores_the_value_and_applies_it(applied: list[CameraGeometry]) -> None:
    session = FakeSession()
    response = settings_router.set_camera_geometry(
        CameraGeometryRequest(height_mm=3000.0, fov_degrees=70.0), session=session
    )

    assert response.source == "stored"
    assert response.height_mm == 3000.0
    assert session.flushes == 1
    assert len(session.added) == 1
    assert session.added[0].value_json["height_mm"] == 3000.0
    assert applied and applied[-1].height_mm == 3000.0


def test_a_put_replaces_an_existing_row(applied: list[CameraGeometry]) -> None:
    row = FakeRow({"height_mm": 3200.0, "fov_degrees": 55.0})
    session = FakeSession(row)
    settings_router.set_camera_geometry(
        CameraGeometryRequest(height_mm=2400.0, fov_degrees=50.0), session=session
    )
    # Mutating the stored dict in place would not be flushed, so the service assigns.
    assert row.value_json == {
        "height_mm": 2400.0,
        "fov_degrees": 50.0,
        "frame_width_px": 1280,
        "frame_height_px": 1024,
    }
    assert session.added == []
    assert applied[-1].height_mm == 2400.0


def test_a_value_the_geometry_rejects_answers_422_not_500(
    applied: list[CameraGeometry],
) -> None:
    """Bypass pydantic, as a future caller with different bounds might."""
    request = CameraGeometryRequest.model_construct(
        height_mm=10.0, fov_degrees=60.0, frame_width_px=1280, frame_height_px=1024
    )
    with pytest.raises(HTTPException) as caught:
        settings_router.set_camera_geometry(request, session=FakeSession())
    assert caught.value.status_code == 422
    assert applied == []


def test_a_rejected_value_never_reaches_the_bridge(
    applied: list[CameraGeometry],
) -> None:
    request = CameraGeometryRequest.model_construct(
        height_mm=2500.0, fov_degrees=999.0, frame_width_px=1280, frame_height_px=1024
    )
    with pytest.raises(HTTPException):
        settings_router.set_camera_geometry(request, session=FakeSession())
    assert applied == []


def test_the_service_rejects_nothing_and_the_router_does() -> None:
    """Documenting the split: validation belongs to the geometry, not the router."""
    with pytest.raises(GeometryError):
        CameraGeometry(height_mm=1.0)
    # `read_geometry` never raises on a corrupt row; it falls back.
    geometry, source = service.read_geometry(FakeSession(FakeRow({"height_mm": 1.0})))
    assert (geometry, source) == (DEFAULT_GEOMETRY, "stored")
