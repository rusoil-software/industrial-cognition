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
"""The register block that publishes what the camera saw.

Layout, addresses and the class table are specified in `doc/modbus-block.md`;
this module is the encoder and the matching decoder, and the pair is what keeps
the document honest: `scripts/e2e_pipeline.py` reads a live block back through
:func:`decode_block` and compares it with what it wrote.

Pure functions over lists of ``int``. No I/O, no client, no service object - the
same separation `src/robot/protocol.py` uses for framing, for the same reason:
the part that is easy to get subtly wrong is testable without a controller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

from src.robot.classes import CLASS_UNMAPPED, class_id, class_name
from src.robot.geometry import CameraGeometry

__all__ = [
    "BLOCK_MAGIC",
    "BLOCK_VERSION",
    "BlockLayout",
    "BlockWrites",
    "Record",
    "build_block",
    "decode_block",
    "record_from_detection",
    "RECORD_FLAG_IN_WORKSPACE",
    "RECORD_FLAG_STALE",
    "RECORD_FLAG_VALID",
    "HEADER_FLAG_ANY",
    "HEADER_FLAG_DRY_RUN",
    "HEADER_FLAG_STALE",
    "HEADER_REGISTERS",
    "RECORD_REGISTERS",
    "U16_MAX",
]

#: ``0x4943``, ASCII ``IC``. A reader that does not see this is at the wrong address.
BLOCK_MAGIC: int = 0x4943

#: Bumped when the layout changes in a way a v2 reader would misread.
BLOCK_VERSION: int = 2

#: Registers per header and per record. Both are fixed by the contract.
HEADER_REGISTERS: int = 8
RECORD_REGISTERS: int = 8

#: Modbus register ceiling.
U16_MAX: int = 0xFFFF

# Header flag bits.
HEADER_FLAG_ANY: int = 0b0000_0001
HEADER_FLAG_STALE: int = 0b0000_0010
HEADER_FLAG_DRY_RUN: int = 0b0000_0100

# Record flag bits.
RECORD_FLAG_VALID: int = 0b0000_0001
RECORD_FLAG_IN_WORKSPACE: int = 0b0000_0010
RECORD_FLAG_STALE: int = 0b0000_0100


def _u16(value: object, *, name: str = "value") -> int:
    """Clamp and round to an unsigned 16-bit register value.

    Clamping rather than raising: a detection whose centre falls a few
    millimetres outside the frame is a normal edge case, and refusing the whole
    block because one object is at the border would lose the other seven. The
    caller marks such a record with :data:`RECORD_FLAG_IN_WORKSPACE` cleared, so
    the controller can tell "at the edge" from "inside the safe area".
    """
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"{name} is not numeric: {value!r}") from None
    if number != number:  # NaN
        return 0
    return max(0, min(U16_MAX, int(round(number))))


@dataclass(frozen=True, slots=True)
class Record:
    """One published object, already in millimetres."""

    class_id: int
    confidence: float
    x_mm: float
    y_mm: float
    width_mm: float
    height_mm: float
    track_id: int = 0
    flags: int = RECORD_FLAG_VALID

    def to_registers(self) -> list[int]:
        """The record as eight register values, in the documented order."""
        return [
            _u16(self.class_id, name="class_id"),
            _u16(float(self.confidence) * 10000.0, name="confidence"),
            _u16(self.x_mm, name="x_mm"),
            _u16(self.y_mm, name="y_mm"),
            _u16(self.width_mm, name="width_mm"),
            _u16(self.height_mm, name="height_mm"),
            _u16(self.track_id, name="track_id"),
            _u16(self.flags, name="flags"),
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": int(self.class_id),
            "object_type": class_name(self.class_id),
            "confidence": round(float(self.confidence), 4),
            "x_mm": round(float(self.x_mm), 2),
            "y_mm": round(float(self.y_mm), 2),
            "width_mm": round(float(self.width_mm), 2),
            "height_mm": round(float(self.height_mm), 2),
            "track_id": int(self.track_id),
            "flags": int(self.flags),
        }


@dataclass(frozen=True, slots=True)
class BlockLayout:
    """Where the three pieces of the block live, and how many slots exist."""

    block_register: int = 40100
    record_register: int = 40110
    trigger_register: int = 40199
    trigger_value: int = 1
    slots: int = 8

    def __post_init__(self) -> None:
        if self.slots < 1 or self.slots > 32:
            raise ValueError(f"slots must be 1..32, not {self.slots}")
        span = self.block_register + HEADER_REGISTERS
        if self.record_register < span:
            raise ValueError(
                f"record_register {self.record_register} overlaps the header that "
                f"ends at {span - 1}"
            )
        last_record = self.record_register + self.slots * RECORD_REGISTERS - 1
        if self.trigger_register <= last_record:
            raise ValueError(
                f"trigger_register {self.trigger_register} overlaps the records "
                f"that end at {last_record}"
            )


@dataclass(frozen=True, slots=True)
class BlockWrites:
    """A complete frame, ready to be written in the documented order."""

    layout: BlockLayout
    header_address: int
    header: list[int] = field(default_factory=list)
    records_address: int = 0
    records: list[int] = field(default_factory=list)
    trigger_address: int = 0
    trigger: int = 1
    #: Records that did not fit in the slots; reported as `skipped_capacity`.
    overflow: int = 0

    def writes(self) -> list[tuple[int, Sequence[int]]]:
        """Records, then header, then trigger - the order §2.4 explains."""
        return [
            (self.records_address, tuple(self.records)),
            (self.header_address, tuple(self.header)),
            (self.trigger_address, (self.trigger,)),
        ]


def build_block(
    records: Iterable[Record],
    *,
    sequence: int,
    geometry: CameraGeometry,
    layout: Optional[BlockLayout] = None,
    stale: bool = False,
    dry_run: bool = False,
) -> BlockWrites:
    """Encode one frame.

    Slots past the record count are written as zeros, not left holding the
    previous frame: a reader that ignores ``count`` must still not see a ghost.
    """
    chosen = layout or BlockLayout()
    materialised = list(records)
    items = materialised[: chosen.slots]
    overflow = max(0, len(materialised) - chosen.slots)

    flags = 0
    if items:
        flags |= HEADER_FLAG_ANY
    if stale:
        flags |= HEADER_FLAG_STALE
    if dry_run:
        flags |= HEADER_FLAG_DRY_RUN

    header = [
        BLOCK_MAGIC,
        BLOCK_VERSION,
        _u16(sequence, name="sequence"),
        _u16(len(items), name="count"),
        flags,
        _u16(geometry.height_mm, name="camera_height_mm"),
        _u16(geometry.floor_width_mm(), name="floor_width_mm"),
        0,
    ]

    payload: list[int] = []
    for record in items:
        payload.extend(record.to_registers())
    payload.extend([0] * (chosen.slots * RECORD_REGISTERS - len(payload)))

    block = BlockWrites(
        layout=chosen,
        header_address=chosen.block_register,
        header=header,
        records_address=chosen.record_register,
        records=payload,
        trigger_address=chosen.trigger_register,
        trigger=int(chosen.trigger_value),
        overflow=overflow,
    )
    return block


def record_from_detection(
    detection: Any,
    geometry: CameraGeometry,
    *,
    workspace: Optional[tuple[tuple[float, float], tuple[float, float]]] = None,
    track_id: int = 0,
    stale: bool = False,
) -> Record:
    """Convert one pipeline detection into a published record.

    Reads the same attribute names `src/camera/schemas.py::DetectionResult`
    defines, and accepts a mapping with the same keys so a caller holding JSON
    does not have to construct the dataclass.
    """
    def field_of(name: str, default: float = 0.0) -> float:
        if isinstance(detection, dict):
            value = detection.get(name, default)
        else:
            value = getattr(detection, name, default)
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    centre_x, centre_y, width_mm, height_mm = geometry.to_millimetres(
        field_of("x_norm"),
        field_of("y_norm"),
        field_of("width_norm"),
        field_of("height_norm"),
    )

    flags = RECORD_FLAG_VALID
    if stale:
        flags |= RECORD_FLAG_STALE
    if workspace is not None:
        (x_min, x_max), (y_min, y_max) = workspace
        if x_min <= centre_x <= x_max and y_min <= centre_y <= y_max:
            flags |= RECORD_FLAG_IN_WORKSPACE

    label = detection.get("object_type") if isinstance(detection, dict) else getattr(
        detection, "object_type", ""
    )
    return Record(
        class_id=class_id(label),
        confidence=field_of("confidence"),
        x_mm=centre_x,
        y_mm=centre_y,
        width_mm=width_mm,
        height_mm=height_mm,
        track_id=track_id,
        flags=flags,
    )


def decode_block(
    header: Sequence[int],
    records: Optional[Sequence[int]] = None,
) -> dict[str, Any]:
    """Read a block back, for tests, the e2e script and a PLC-side reference.

    Raises:
        ValueError: the header is the wrong size, the magic is absent or the
            version is not this one. Those are the three ways a reader can be
            confidently wrong, so they are errors rather than warnings.
    """
    values = list(header)
    if len(values) < HEADER_REGISTERS:
        raise ValueError(
            f"header is {len(values)} registers, expected {HEADER_REGISTERS}"
        )
    if values[0] != BLOCK_MAGIC:
        raise ValueError(f"bad magic 0x{values[0]:04X}, expected 0x{BLOCK_MAGIC:04X}")
    if values[1] != BLOCK_VERSION:
        raise ValueError(
            f"block version {values[1]} is not {BLOCK_VERSION}; refusing to guess"
        )

    count = int(values[3])
    payload = list(records or [])
    available = len(payload) // RECORD_REGISTERS
    if count > available:
        raise ValueError(
            f"header claims {count} records but only {available} were read"
        )

    decoded: list[dict[str, Any]] = []
    for index in range(count):
        chunk = payload[index * RECORD_REGISTERS : (index + 1) * RECORD_REGISTERS]
        identifier = int(chunk[0])
        decoded.append(
            {
                "class_id": identifier,
                "object_type": class_name(identifier),
                "mapped": identifier != CLASS_UNMAPPED and class_name(identifier) is not None,
                "confidence": chunk[1] / 10000.0,
                "x_mm": chunk[2],
                "y_mm": chunk[3],
                "width_mm": chunk[4],
                "height_mm": chunk[5],
                "track_id": chunk[6],
                "flags": chunk[7],
                "valid": bool(chunk[7] & RECORD_FLAG_VALID),
                "in_workspace": bool(chunk[7] & RECORD_FLAG_IN_WORKSPACE),
                "stale": bool(chunk[7] & RECORD_FLAG_STALE),
            }
        )

    return {
        "magic": values[0],
        "version": values[1],
        "sequence": values[2],
        "count": count,
        "flags": values[4],
        "any": bool(values[4] & HEADER_FLAG_ANY),
        "stale": bool(values[4] & HEADER_FLAG_STALE),
        "dry_run": bool(values[4] & HEADER_FLAG_DRY_RUN),
        "camera_height_mm": values[5],
        "floor_width_mm": values[6],
        "records": decoded,
    }
