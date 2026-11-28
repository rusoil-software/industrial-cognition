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
"""Follow detected objects between inferences with ByteTrack.

The model is the slow stage: on CPU one OWLv2 pass costs seconds, so a detection
result is a snapshot of where objects were, not where they are. A tracker closes
that gap cheaply: it is seeded once from a detection result, then advanced on every
frame the capture loop already has, so the console can draw boxes that move at
camera rate while their identity is refreshed by the next inference.

## Why this is not an OpenCV tracker any more

The previous implementation wrapped ``cv2.TrackerKCF``. KCF answers one question -
"is my patch still here?" - and it answers *yes* on almost any frame, including a
static one. Its confidence was therefore used as the track's lifetime: a successful
``update()`` reset the miss counter, so a box seeded once could never expire. On the
dev replay (one JPEG, looped) that produced exactly what an operator reported: a
rectangle that stays put forever, over an object the model had long stopped seeing.

ByteTrack inverts the dependency. Nothing about a track is decided by image content;
it is decided by **detections**:

* a track is born from a detection above ``track_thresh``;
* it is refreshed by a detection that overlaps it (stage 1: high score);
* it is kept alive by a *low-score* detection that overlaps it (stage 2 - the "byte"
  in ByteTrack: a weak box is poor evidence of existence but good evidence of
  continuation);
* it dies when neither happens within ``max_missing_frames`` **or**
  ``max_missing_seconds``.

Between detections the Kalman filter only *predicts*; prediction is never evidence, so
a coasting box can never become immortal. See `doc/tracking-and-backends.md` §2.

## Why time as well as frames

The pipeline re-detects on the order of seconds, not video frame rate: 12 s per frame
on the CPU dev replay. A five-frame miss budget would then be a minute of screen time
for a box nobody is refreshing. Both bounds are applied and whichever expires first
wins.

## Matching

Association is greedy by descending IoU, not a Hungarian solve. With ``max_tracks``
at 16 and one part on the station the assignment is unambiguous; when two tracks do
compete for one detection the loser ages out, and the duplicate collapse removes
the case that actually matters (two boxes on one object). The trade is documented
rather than hidden - see `doc/tracking-and-backends.md` §2.2.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "DEFAULT_TRACKER_TYPE",
    "TRACKER_TYPE_ENV",
    "ByteTrackPool",
    "Track",
    "TrackPool",
    "resolve_tracker",
]

logger = logging.getLogger(__name__)

#: Environment variable that names the tracker. Read by the API runtime.
TRACKER_TYPE_ENV = "TRACKER_TYPE"
#: The only tracker this module implements; kept as a name so configuration can be
#: explicit rather than implicit.
DEFAULT_TRACKER_TYPE = "bytetrack"
#: Names accepted by :func:`resolve_tracker`. The OpenCV trackers were removed rather
#: than kept as an option: their lifetime semantics are the defect this module fixes.
TRACKER_TYPES: Tuple[str, ...] = ("bytetrack",)

Box = Tuple[int, int, int, int]  # x, y, width, height in pixels


def resolve_tracker(requested: Optional[str] = None) -> Tuple[Optional[str], Optional[str], str]:
    """Return ``(name, tracker_type, reason)`` for the requested tracker.

    ``reason`` is an operator-facing explanation when the request could not be honoured
    exactly; it is empty when it was. A ``None`` name means tracking is off, which is a
    supported state - the video feed is still useful without overlay boxes.
    """
    wanted = (requested or DEFAULT_TRACKER_TYPE).strip().lower()
    if wanted in TRACKER_TYPES:
        return wanted, wanted, ""
    if wanted.startswith("opencv") or wanted in ("kcf", "csrt", "mil"):
        return (
            DEFAULT_TRACKER_TYPE,
            DEFAULT_TRACKER_TYPE,
            f"tracker {wanted!r} was removed (its lifetime was unbounded); using "
            f"{DEFAULT_TRACKER_TYPE}",
        )
    if not wanted:
        return DEFAULT_TRACKER_TYPE, DEFAULT_TRACKER_TYPE, ""
    return (
        DEFAULT_TRACKER_TYPE,
        DEFAULT_TRACKER_TYPE,
        f"unknown tracker {wanted!r}; expected one of {', '.join(TRACKER_TYPES)}",
    )


def _intersection_over_union(left: Sequence[float], right: Sequence[float]) -> float:
    """IoU of two ``(x, y, w, h)`` boxes; 0.0 when they do not overlap."""
    lx, ly, lw, lh = left
    rx, ry, rw, rh = right
    x1, y1 = max(lx, rx), max(ly, ry)
    x2, y2 = min(lx + lw, rx + rw), min(ly + lh, ry + rh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    intersection = (x2 - x1) * (y2 - y1)
    union = lw * lh + rw * rh - intersection
    return intersection / union if union > 0 else 0.0


def _centre_distance(left: Sequence[float], right: Sequence[float]) -> float:
    """Distance between box centres, in pixels."""
    lx = left[0] + left[2] / 2.0
    ly = left[1] + left[3] / 2.0
    rx = right[0] + right[2] / 2.0
    ry = right[1] + right[3] / 2.0
    return float(np.hypot(lx - rx, ly - ry))


class _KalmanFilter:
    """Constant-velocity Kalman filter on ``(cx, cy, s, r, vx, vy, vs)``.

    ``s`` is the box area and ``r`` its aspect ratio, which is the parameterisation
    SORT and ByteTrack both use: it keeps the motion model linear while the box
    changes size under perspective, and it makes the velocity states meaningful in
    units an operator can reason about (pixels per frame, area per frame).

    The matrices are the textbook ones; what matters for this pipeline is that
    ``predict()`` is cheap (a 7x7 multiply) because it runs on every capture frame.
    """

    def __init__(self, box: Sequence[float], *, std_weight_position: float = 1.0 / 20, std_weight_velocity: float = 1.0 / 160) -> None:
        self.std_weight_position = std_weight_position
        self.std_weight_velocity = std_weight_velocity
        x, y, width, height = (float(value) for value in box)
        cx, cy = x + width / 2.0, y + height / 2.0
        area, ratio = max(width * height, 1.0), max(width / max(height, 1e-6), 1e-6)
        self.mean = np.array([cx, cy, area, ratio, 0.0, 0.0, 0.0], dtype=np.float64)
        self.covariance = np.diag(
            np.array(
                [
                    (2.0 * std_weight_position * max(width, 1.0)) ** 2,
                    (2.0 * std_weight_position * max(height, 1.0)) ** 2,
                    (2.0 * std_weight_position * max(area, 1.0)) ** 2,
                    (2.0 * std_weight_position * max(ratio, 1.0)) ** 2,
                    (10.0 * std_weight_velocity * max(width, 1.0)) ** 2,
                    (10.0 * std_weight_velocity * max(height, 1.0)) ** 2,
                    (10.0 * std_weight_velocity * max(area, 1.0)) ** 2,
                ]
            )
        )

    def predict(self) -> None:
        """Advance one step with no measurement."""
        width, height = self._size()
        area = self.mean[2]
        motion = np.eye(7)
        for index in range(4):
            motion[index, index + 4 - (1 if index == 3 else 0)] = 1.0
        # Area grows with width*height, so its velocity couples differently.
        motion[2, 6] = 1.0
        motion[0, 4] = 1.0
        motion[1, 5] = 1.0
        motion[3, 6] = 0.0
        self.mean = motion @ self.mean
        self.mean[2] = max(self.mean[2], 1.0)
        noise = np.diag(
            np.array(
                [
                    (self.std_weight_position * max(width, 1.0)) ** 2,
                    (self.std_weight_position * max(height, 1.0)) ** 2,
                    (self.std_weight_position * max(area, 1.0)) ** 2,
                    (self.std_weight_position * max(self.mean[3], 1.0)) ** 2,
                    (self.std_weight_velocity * max(width, 1.0)) ** 2,
                    (self.std_weight_velocity * max(height, 1.0)) ** 2,
                    (self.std_weight_velocity * max(area, 1.0)) ** 2,
                ]
            )
        )
        self.covariance = motion @ self.covariance @ motion.T + noise

    def update(self, box: Sequence[float]) -> None:
        """Fold one measured box into the estimate."""
        x, y, width, height = (float(value) for value in box)
        cx, cy = x + width / 2.0, y + height / 2.0
        area, ratio = max(width * height, 1.0), max(width / max(height, 1e-6), 1e-6)
        measurement = np.array([cx, cy, area, ratio], dtype=np.float64)
        projection = np.zeros((4, 7), dtype=np.float64)
        for index in range(4):
            projection[index, index] = 1.0
        noise = np.diag(
            np.array(
                [
                    (self.std_weight_position * max(width, 1.0)) ** 2,
                    (self.std_weight_position * max(height, 1.0)) ** 2,
                    (self.std_weight_position * max(area, 1.0)) ** 2,
                    (self.std_weight_position * max(ratio, 1.0)) ** 2,
                ]
            )
        )
        residual = measurement - projection @ self.mean
        innovation = projection @ self.covariance @ projection.T + noise
        gain = self.covariance @ projection.T @ np.linalg.inv(innovation)
        self.mean = self.mean + gain @ residual
        self.covariance = (np.eye(7) - gain @ projection) @ self.covariance

    def _size(self) -> Tuple[float, float]:
        width = float(np.sqrt(max(self.mean[2] * self.mean[3], 1.0)))
        height = float(np.sqrt(max(self.mean[2] / max(self.mean[3], 1e-6), 1.0)))
        return width, height

    def box(self) -> Box:
        """Current estimate as ``(x, y, width, height)`` in pixels."""
        width, height = self._size()
        cx, cy = float(self.mean[0]), float(self.mean[1])
        return (
            int(round(cx - width / 2.0)),
            int(round(cy - height / 2.0)),
            max(1, int(round(width))),
            max(1, int(round(height))),
        )


@dataclass
class Track:
    """One followed object: identity, label, and the filter that predicts it."""

    track_id: int
    label: str
    confidence: float
    box: Box
    filter: _KalmanFilter = field(repr=False)
    age: int = 0
    missed: int = 0
    hits: int = 1
    last_seen: float = field(default_factory=time.monotonic)
    activated: bool = True

    def to_payload(self, width: int, height: int, now: Optional[float] = None) -> Dict[str, Any]:
        """Shape the console already understands, plus the track identity.

        The geometry keys match `src/vision/detections.py::Detection.to_payload`
        so the overlay draws a track and an inference result with the same code.

        ``now`` must be the pool's clock reading: ``last_seen`` is stamped from that
        clock, so measuring the age against ``time.monotonic()`` directly would mix
        two timelines (and would break any caller that injects a clock).
        """
        x, y, w, h = self.box
        return {
            "track_id": self.track_id,
            "object_type": self.label,
            "confidence": round(float(self.confidence), 4),
            "x_norm": max(0.0, min(1.0, x / float(width))),
            "y_norm": max(0.0, min(1.0, y / float(height))),
            "width_norm": max(0.0, min(1.0, w / float(width))),
            "height_norm": max(0.0, min(1.0, h / float(height))),
            "age": self.age,
            "since_detection": round((now if now is not None else time.monotonic()) - self.last_seen, 2),
            "stale": self.missed > 0,
        }


class ByteTrackPool:
    """A ByteTrack instance seeded by detections and advanced by frames.

    Thread-safe: seeding happens where results are collected and updates happen in
    the capture loop, and ``predict`` mutates shared state.

    Args:
        tracker_type: kept for configuration compatibility; only ``bytetrack`` exists.
        iou_threshold: stage-1 overlap a detection needs to be the same object.
        low_iou_threshold: stage-2 overlap for a low-score detection to keep a track
            alive. Lower than stage 1 on purpose: a weak box that overlaps strongly is
            evidence of continuation, but it must not create identity.
        high_threshold: stage-1 detection score (ByteTrack's ``track_thresh``).
        low_threshold: minimum score that can participate in stage 2.
        max_missing_frames: frames without a matching detection before removal.
        max_missing_seconds: wall-clock equivalent. Whichever expires first wins.
        max_tracks: hard cap on simultaneous tracks, by confidence.
        clock: injectable monotonic clock, so tests do not sleep.
    """

    name = DEFAULT_TRACKER_TYPE

    def __init__(
        self,
        tracker_type: Optional[str] = None,
        *,
        iou_threshold: float = 0.3,
        low_iou_threshold: float = 0.5,
        high_threshold: float = 0.5,
        low_threshold: float = 0.1,
        max_missing_frames: int = 5,
        max_missing_seconds: float = 3.0,
        max_tracks: int = 16,
        min_box_pixels: int = 8,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.requested = (tracker_type or DEFAULT_TRACKER_TYPE).strip().lower()
        self.tracker_name, _, self.reason = resolve_tracker(self.requested)
        self.iou_threshold = float(iou_threshold)
        self.low_iou_threshold = float(low_iou_threshold)
        self.high_threshold = float(high_threshold)
        self.low_threshold = float(low_threshold)
        self.max_missing_frames = int(max_missing_frames)
        self.max_missing_seconds = float(max_missing_seconds)
        self.max_tracks = int(max_tracks)
        self.min_box_pixels = int(min_box_pixels)
        self._clock = clock or time.monotonic
        self._tracks: List[Track] = []
        self._next_id = 1
        self._seeded = 0
        self._updated = 0
        self._born = 0
        self._lost = 0
        self._merged = 0
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return True

    # -- lifecycle --------------------------------------------------------- #

    def seed(self, image: Any, detections: Iterable[Any]) -> None:
        """Fold one inference result in: birth, refresh, or expire tracks.

        ``image`` may be a BGR array, a JPEG byte string, or an object with a
        ``.jpeg`` attribute (`CapturedFrame`). Only its size is used; the pixels are
        not associated, which is the point of ByteTrack.
        """
        frame = self._decode(image)
        if frame is None:
            return
        height, width = frame.shape[:2]
        # Clamp against *this* frame. A seed can arrive before the capture loop has
        # advanced anything, so relying on the size cached by update() would clamp a
        # 1280x1024 capture against the 1920x1080 default.
        self._frame_size = (width, height)
        candidates: List[Tuple[str, float, Box]] = []
        for detection in detections or ():
            label = getattr(detection, "object_type", None)
            confidence = getattr(detection, "confidence", None)
            if isinstance(detection, dict):
                label = label if label is not None else detection.get("object_type")
                confidence = confidence if confidence is not None else detection.get("confidence", 0.0)
            box = self._box_from_detection(detection, width, height)
            if box is None or label is None:
                continue
            candidates.append((str(label), float(confidence or 0.0), box))

        with self._lock:
            self._seeded += 1
            now = self._clock()
            high = [item for item in candidates if item[1] >= self.high_threshold]
            low = [item for item in candidates if self.low_threshold <= item[1] < self.high_threshold]
            for track in self._tracks:
                track.filter.predict()
                track.age += 1

            matched = self._associate(high, self.iou_threshold, now)
            survivors = [track for track in self._tracks if track not in matched]
            low_matched = self._associate(
                low, self.low_iou_threshold, now, pool=survivors
            )
            matched.extend(low_matched)

            matched_ids = {id(track) for track in matched}
            for track in self._tracks:
                if id(track) not in matched_ids:
                    track.missed += 1

            # Unmatched high-score detections are new objects.
            claimed = {id(item) for item in matched}
            for candidate in high:
                if id(candidate) in claimed:
                    continue
                if len(self._tracks) >= self.max_tracks:
                    break
                track = self._birth(candidate, now)
                if track is not None:
                    self._tracks.append(track)

            self._expire(now)
            self._tracks = self._collapse_duplicates(self._tracks)

    def _associate(
        self,
        candidates: Sequence[Tuple[str, float, Box]],
        iou_threshold: float,
        now: float,
        *,
        pool: Optional[Sequence[Track]] = None,
    ) -> List[Track]:
        """Greedy IoU assignment of detections to tracks; returns the matched tracks."""
        available = [track for track in (pool if pool is not None else self._tracks)]
        pairs: List[Tuple[float, int, int]] = []
        for candidate_index, (label, _score, box) in enumerate(candidates):
            for track_index, track in enumerate(available):
                if track.label != label:
                    continue
                overlap = _intersection_over_union(track.box, box)
                if overlap >= iou_threshold:
                    pairs.append((overlap, candidate_index, track_index))
        pairs.sort(key=lambda item: item[0], reverse=True)

        used_candidates: set = set()
        used_tracks: set = set()
        matched: List[Track] = []
        for overlap, candidate_index, track_index in pairs:
            if candidate_index in used_candidates or track_index in used_tracks:
                continue
            used_candidates.add(candidate_index)
            used_tracks.add(track_index)
            _label, score, box = candidates[candidate_index]
            track = available[track_index]
            track.filter.update(box)
            track.box = self._clamp(track.filter.box(), *self._frame_size)
            track.confidence = score
            track.missed = 0
            track.hits += 1
            track.last_seen = now
            matched.append(track)
        return matched

    def _birth(self, candidate: Tuple[str, float, Box], now: float) -> Optional[Track]:
        label, score, box = candidate
        try:
            kalman = _KalmanFilter(box)
        except Exception:  # noqa: BLE001 - a bad box must not stop capture
            logger.debug("cannot start a track for %s at %s", label, box, exc_info=True)
            return None
        track = Track(
            track_id=self._next_id,
            label=label,
            confidence=score,
            box=self._clamp(box, *self._frame_size),
            filter=kalman,
            last_seen=now,
        )
        self._next_id += 1
        self._born += 1
        logger.debug("track %s follows a %s at %s", track.track_id, label, box)
        return track

    def _expire(self, now: float) -> None:
        kept: List[Track] = []
        for track in self._tracks:
            too_old = now - track.last_seen >= self.max_missing_seconds
            too_many = track.missed > self.max_missing_frames
            if too_old or too_many:
                self._lost += 1
                logger.debug(
                    "track %s expired after %d miss(es) and %.1fs",
                    track.track_id,
                    track.missed,
                    now - track.last_seen,
                )
                continue
            kept.append(track)
        self._tracks = kept

    # -- following --------------------------------------------------------- #

    def update(self, image: Any) -> List[Dict[str, Any]]:
        """Advance every filter one frame **without** inventing evidence.

        This is the call the capture loop makes between inferences. It predicts only;
        a track survives because its last detection is still inside the miss budget,
        never because the picture "looks trackable".
        """
        frame = self._decode(image)
        if frame is None:
            return []
        height, width = frame.shape[:2]
        self._frame_size = (width, height)
        with self._lock:
            now = self._clock()
            for track in self._tracks:
                track.filter.predict()
                track.age += 1
                track.box = self._clamp(track.filter.box(), width, height)
            self._expire(now)
            self._updated += 1
            return [track.to_payload(width, height, now) for track in self._tracks]

    @property
    def _frame_size(self) -> Tuple[int, int]:
        return getattr(self, "_size_cache", (1920, 1080))

    @_frame_size.setter
    def _frame_size(self, value: Tuple[int, int]) -> None:
        self._size_cache = value

    def _collapse_duplicates(self, tracks: List[Track]) -> List[Track]:
        """Drop a track that follows the same object as an older track.

        Two boxes on one object are worse than a missing box: the operator cannot tell
        which to trust. The older id survives, because that is the label an operator has
        been reading for the last few seconds.
        """
        kept: List[Track] = []
        for track in sorted(tracks, key=lambda item: item.track_id):
            duplicate = next(
                (
                    other
                    for other in kept
                    if other.label == track.label
                    and _intersection_over_union(other.box, track.box) >= 0.6
                ),
                None,
            )
            if duplicate is None:
                kept.append(track)
            else:
                self._merged += 1
                logger.debug(
                    "track %s collapsed into %s: same %s",
                    track.track_id,
                    duplicate.track_id,
                    track.label,
                )
        return kept

    def snapshot(self) -> Dict[str, Any]:
        """Status for ``/status``: what is following what, and whether it works."""
        with self._lock:
            return {
                "enabled": True,
                "tracker": self.tracker_name,
                "requested": self.requested,
                "reason": self.reason or None,
                "tracks": len(self._tracks),
                "seeded": self._seeded,
                "updated": self._updated,
                "born": self._born,
                "lost": self._lost,
                "merged": self._merged,
                "high_threshold": self.high_threshold,
                "low_threshold": self.low_threshold,
                "max_missing_frames": self.max_missing_frames,
                "max_missing_seconds": self.max_missing_seconds,
            }

    def reset(self) -> None:
        """Forget every track, e.g. when capture moves to another camera."""
        with self._lock:
            self._tracks = []
            self._next_id = 1

    # -- geometry ---------------------------------------------------------- #

    @staticmethod
    def _decode(image: Any) -> Optional[np.ndarray]:
        if isinstance(image, np.ndarray):
            return image if image.size else None
        payload = image
        if hasattr(payload, "jpeg"):
            payload = payload.jpeg
        if isinstance(payload, (bytes, bytearray, memoryview)):
            import cv2

            buffer = np.frombuffer(bytes(payload), dtype=np.uint8)
            frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            return frame if frame is not None and frame.size else None
        return None

    def _box_from_detection(self, detection: Any, width: int, height: int) -> Optional[Box]:
        values = {}
        for key in ("x_norm", "y_norm", "width_norm", "height_norm"):
            value = getattr(detection, key, None)
            if value is None and isinstance(detection, dict):
                value = detection.get(key)
            if value is None:
                return None
            values[key] = float(value)
        x1 = int(round(values["x_norm"] * width))
        y1 = int(round(values["y_norm"] * height))
        box_width = int(round(values["width_norm"] * width))
        box_height = int(round(values["height_norm"] * height))
        if box_width < self.min_box_pixels or box_height < self.min_box_pixels:
            return None
        box = self._clamp((x1, y1, box_width, box_height), width, height)
        if box[2] < self.min_box_pixels or box[3] < self.min_box_pixels:
            return None
        return box

    @staticmethod
    def _clamp(box: Sequence[float], width: int, height: int) -> Box:
        x, y, box_width, box_height = (int(round(float(value))) for value in box)
        x = max(0, min(x, width - 1))
        y = max(0, min(y, height - 1))
        box_width = max(1, min(box_width, width - x))
        box_height = max(1, min(box_height, height - y))
        return (x, y, box_width, box_height)


#: The runtime constructs ``TrackPool``; the name is kept so `src/api/runtime.py` and
#: its tests did not have to change shape when the implementation did.
TrackPool = ByteTrackPool
