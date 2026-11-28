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
"""The ByteTrack pool: identity from detections only, and expiry that actually fires.

The regression this file exists for is the operator report that produced it: a box
that stayed on a static dev image forever. The old pool was an OpenCV tracker whose
successful ``update()`` reset the miss counter, so on a still frame nothing could ever
expire. ``test_a_track_expires_without_fresh_detections`` pins the opposite behaviour:
frames alone are never evidence, so a seeded box has to die.

Everything else here covers the contract the runner and the console depend on:
identity survives a re-seed, payload geometry is normalised against the frame that is
actually being tracked, a weak detection may keep a track alive but may not create
one, and two boxes on one object collapse to the older id.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.vision.detections import Detection
from src.vision.tracking import (
    DEFAULT_TRACKER_TYPE,
    TRACKER_TYPE_ENV,
    ByteTrackPool,
    TrackPool,
    resolve_tracker,
)

FRAME_HEIGHT, FRAME_WIDTH = 480, 640


def frame(height: int = FRAME_HEIGHT, width: int = FRAME_WIDTH) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def detection(
    *,
    label: str = "metal_sheet",
    confidence: float = 0.9,
    x_norm: float = 0.40,
    y_norm: float = 0.40,
    width_norm: float = 0.10,
    height_norm: float = 0.10,
) -> Detection:
    return Detection(
        object_type=label,
        x_norm=x_norm,
        y_norm=y_norm,
        width_norm=width_norm,
        height_norm=height_norm,
        confidence=confidence,
    )


class Clock:
    """A monotonic clock the test advances by hand; nothing here sleeps."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


def pool(clock: Clock | None = None, **kwargs) -> ByteTrackPool:
    return ByteTrackPool(clock=clock or Clock(), **kwargs)


# -- configuration --------------------------------------------------------- #


def test_the_environment_variable_is_the_documented_one():
    assert TRACKER_TYPE_ENV == "TRACKER_TYPE"


def test_bytetrack_is_the_default_and_the_only_tracker():
    assert DEFAULT_TRACKER_TYPE == "bytetrack"
    name, tracker_type, reason = resolve_tracker(None)
    assert (name, tracker_type, reason) == ("bytetrack", "bytetrack", "")
    assert resolve_tracker("ByteTrack")[0] == "bytetrack"


def test_asking_for_an_opencv_tracker_explains_that_it_was_removed():
    name, tracker_type, reason = resolve_tracker("kcf")
    assert name == "bytetrack"
    assert tracker_type == "bytetrack"
    assert "removed" in reason
    assert "unbounded" in reason


def test_an_unknown_tracker_name_falls_back_and_says_so():
    name, _tracker_type, reason = resolve_tracker("dlib")
    assert name == "bytetrack"
    assert "unknown tracker" in reason
    assert "bytetrack" in reason


def test_the_pool_records_what_it_was_asked_for():
    instance = TrackPool("csrt", clock=Clock())
    snapshot = instance.snapshot()
    assert snapshot["requested"] == "csrt"
    assert snapshot["tracker"] == "bytetrack"
    assert snapshot["reason"]
    assert snapshot["enabled"] is True


# -- birth and payload ----------------------------------------------------- #


def test_a_detection_births_a_track_with_normalised_geometry():
    instance = pool()
    instance.seed(frame(), [detection(x_norm=0.25, y_norm=0.50, width_norm=0.10, height_norm=0.20)])

    tracks = instance.update(frame())
    assert len(tracks) == 1
    track = tracks[0]
    assert track["track_id"] == 1
    assert track["object_type"] == "metal_sheet"
    assert track["confidence"] == pytest.approx(0.9, abs=1e-3)
    assert track["x_norm"] == pytest.approx(0.25, abs=0.01)
    assert track["y_norm"] == pytest.approx(0.50, abs=0.01)
    assert track["width_norm"] == pytest.approx(0.10, abs=0.01)
    assert track["height_norm"] == pytest.approx(0.20, abs=0.01)
    assert track["stale"] is False
    assert track["since_detection"] == pytest.approx(0.0, abs=0.05)


def test_payload_geometry_uses_the_frame_being_tracked_not_the_first_update():
    """A seed before any update must clamp against its own frame.

    The dev capture is 1280x1024 while the pool's historical default was 1920x1080;
    a box in the bottom-right quarter would be clamped away and drawn in the wrong
    place on every frame afterwards.
    """
    instance = pool()
    small = frame(height=1024, width=1280)
    instance.seed(small, [detection(x_norm=0.75, y_norm=0.75)])
    tracks = instance.update(small)
    assert tracks[0]["x_norm"] == pytest.approx(0.75, abs=0.01)
    assert tracks[0]["y_norm"] == pytest.approx(0.75, abs=0.01)


def test_a_detection_below_the_low_threshold_is_ignored():
    instance = pool(low_threshold=0.1)
    instance.seed(frame(), [detection(confidence=0.05)])
    assert instance.snapshot()["tracks"] == 0
    assert instance.update(frame()) == []


def test_a_tiny_detection_is_ignored():
    instance = pool(min_box_pixels=8)
    instance.seed(frame(), [detection(width_norm=0.001, height_norm=0.001)])
    assert instance.snapshot()["tracks"] == 0


def test_a_missing_label_or_geometry_does_not_raise():
    instance = pool()
    instance.seed(frame(), [object(), None])
    assert instance.snapshot()["tracks"] == 0


def test_the_track_count_is_capped():
    instance = pool(max_tracks=2)
    boxes = [
        detection(x_norm=0.05, y_norm=0.05),
        detection(x_norm=0.45, y_norm=0.45),
        detection(x_norm=0.85, y_norm=0.85),
    ]
    instance.seed(frame(), boxes)
    assert instance.snapshot()["tracks"] == 2


# -- the reported bug ------------------------------------------------------ #


def test_a_track_expires_without_fresh_detections():
    """Frames are not evidence: a seeded box must die once detections stop.

    This is the operator-reported defect. With the OpenCV pool, ``update()`` reset
    the miss counter on a still frame, so the box never expired.
    """
    clock = Clock()
    instance = pool(clock=clock, max_missing_frames=3)
    instance.seed(frame(), [detection()])
    assert len(instance.update(frame())) == 1

    # A miss is a *detection round* that found nothing, not a captured frame: frames
    # arrive many times per inference, so counting them would expire a box before the
    # model had a chance to see the object again. "max_missing_frames=3" therefore
    # means three empty rounds are tolerated and the fourth is fatal.
    for _ in range(4):
        clock.advance(0.1)
        instance.seed(frame(), [])
        tracks = instance.update(frame())

    assert tracks == []
    snapshot = instance.snapshot()
    assert snapshot["lost"] == 1
    assert snapshot["tracks"] == 0


def test_a_track_also_expires_by_wall_clock():
    """Five frames at 12 s each is a minute; the seconds budget closes that gap."""
    clock = Clock()
    instance = pool(clock=clock, max_missing_frames=100, max_missing_seconds=3.0)
    instance.seed(frame(), [detection()])
    clock.advance(4.0)
    assert instance.update(frame()) == []


def test_the_miss_budget_is_reported_in_the_snapshot():
    snapshot = pool(max_missing_frames=4, max_missing_seconds=2.5).snapshot()
    assert snapshot["max_missing_frames"] == 4
    assert snapshot["max_missing_seconds"] == pytest.approx(2.5)


# -- identity -------------------------------------------------------------- #


def test_a_new_detection_on_the_same_object_keeps_the_track_id():
    instance = pool()
    instance.seed(frame(), [detection()])
    first = instance.update(frame())[0]["track_id"]

    instance.seed(frame(), [detection(x_norm=0.41, y_norm=0.41, confidence=0.8)])
    second = instance.update(frame())

    assert len(second) == 1
    assert second[0]["track_id"] == first
    assert second[0]["stale"] is False
    assert instance.snapshot()["tracks"] == 1


def test_a_weak_detection_keeps_a_track_alive_without_creating_a_new_one():
    """Stage 2 of ByteTrack: a low score is evidence of continuation, not of identity."""
    clock = Clock()
    instance = pool(clock=clock, high_threshold=0.5, low_threshold=0.1, max_missing_frames=2)
    instance.seed(frame(), [detection(confidence=0.9)])
    track_id = instance.update(frame())[0]["track_id"]

    for _ in range(4):
        clock.advance(0.1)
        instance.seed(frame(), [detection(confidence=0.2)])
        tracks = instance.update(frame())

    assert [track["track_id"] for track in tracks] == [track_id]
    assert instance.snapshot()["born"] == 1


def test_a_weak_detection_alone_never_births_a_track():
    instance = pool(high_threshold=0.5, low_threshold=0.1)
    instance.seed(frame(), [detection(confidence=0.3)])
    assert instance.snapshot()["tracks"] == 0


def test_a_different_label_does_not_refresh_a_track():
    clock = Clock()
    instance = pool(clock=clock, max_missing_frames=5)
    instance.seed(frame(), [detection(label="metal_sheet")])
    sheet_id = instance.update(frame())[0]["track_id"]

    instance.seed(frame(), [detection(label="person")])
    clock.advance(0.1)
    tracks = {track["track_id"]: track for track in instance.update(frame())}

    # A person standing on the sheet is not the sheet: the original track keeps its
    # identity and label and is not refreshed, so it starts ageing out again.
    assert tracks[sheet_id]["object_type"] == "metal_sheet"
    assert tracks[sheet_id]["stale"] is True
    assert any(track["object_type"] == "person" for track in tracks.values())


def test_a_detection_far_away_births_a_second_track():
    instance = pool()
    instance.seed(frame(), [detection(x_norm=0.05, y_norm=0.05)])
    instance.seed(frame(), [detection(x_norm=0.80, y_norm=0.80)])
    assert instance.snapshot()["tracks"] == 2


def test_two_boxes_on_one_object_collapse_to_the_older_id():
    """The safety net for a track whose prediction drifted off its object.

    Association normally prevents this: a detection that overlaps a track refreshes
    it instead of birthing a new one. When a prediction drifts far enough to miss
    stage 1, a second track is born on the same object, and two boxes on one sheet are
    worse than a missing box - the operator cannot tell which to trust.
    """
    instance = pool()
    older = instance._birth(("metal_sheet", 0.9, (100, 100, 60, 60)), 1000.0)
    newer = instance._birth(("metal_sheet", 0.8, (104, 102, 58, 58)), 1000.0)
    other = instance._birth(("person", 0.7, (104, 102, 58, 58)), 1000.0)

    kept = instance._collapse_duplicates([older, newer, other])

    assert [track.track_id for track in kept] == [older.track_id, other.track_id]
    assert instance.snapshot()["merged"] == 1


# -- frames ---------------------------------------------------------------- #


def test_a_jpeg_frame_is_decoded_and_advanced():
    cv2 = pytest.importorskip("cv2")
    ok, encoded = cv2.imencode(".jpg", frame())
    assert ok

    instance = pool()
    instance.seed(frame(), [detection()])
    tracks = instance.update(encoded.tobytes())

    assert len(tracks) == 1
    assert tracks[0]["x_norm"] == pytest.approx(0.40, abs=0.01)


def test_a_frame_object_with_a_jpeg_attribute_is_accepted():
    from types import SimpleNamespace

    cv2 = pytest.importorskip("cv2")
    ok, encoded = cv2.imencode(".jpg", frame())
    assert ok

    instance = pool()
    instance.seed(SimpleNamespace(jpeg=encoded.tobytes()), [detection()])
    assert instance.snapshot()["tracks"] == 1


def test_an_unreadable_frame_is_not_fatal():
    instance = pool()
    instance.seed(frame(), [detection()])
    assert instance.update(b"not a jpeg") == []
    assert instance.snapshot()["tracks"] == 1


# -- lifecycle ------------------------------------------------------------- #


def test_update_without_seeding_reports_nothing():
    instance = pool()
    assert instance.update(frame()) == []


def test_reset_forgets_every_track():
    instance = pool()
    instance.seed(frame(), [detection()])
    instance.reset()
    assert instance.snapshot()["tracks"] == 0
    assert instance.update(frame()) == []


def test_the_snapshot_counts_both_calls():
    instance = pool()
    instance.seed(frame(), [detection()])
    instance.update(frame())
    snapshot = instance.snapshot()
    assert snapshot["seeded"] == 1
    assert snapshot["updated"] == 1
    assert snapshot["born"] == 1
    assert snapshot["high_threshold"] == pytest.approx(0.5)
    assert snapshot["low_threshold"] == pytest.approx(0.1)


def test_track_pool_is_the_bytetrack_pool():
    assert TrackPool is ByteTrackPool
