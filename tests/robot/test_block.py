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
"""The publication block: layout, padding, write order, and the decoder.

The decoder is not decoration. It is what `scripts/e2e_pipeline.py` uses to read a
live block back out of the simulator, so an encoder bug that the header hides (a
record written in the wrong order, a slot left holding the previous frame) fails a
test here before it reaches a controller.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.robot.block import (
    BLOCK_MAGIC,
    BLOCK_VERSION,
    HEADER_FLAG_ANY,
    HEADER_FLAG_DRY_RUN,
    HEADER_FLAG_STALE,
    HEADER_REGISTERS,
    RECORD_FLAG_IN_WORKSPACE,
    RECORD_FLAG_STALE,
    RECORD_FLAG_VALID,
    RECORD_REGISTERS,
    BlockLayout,
    Record,
    build_block,
    decode_block,
    record_from_detection,
)
from src.robot.classes import CLASS_UNMAPPED
from src.robot.geometry import DEFAULT_GEOMETRY

LAYOUT = BlockLayout()


def a_record(**changes: object) -> Record:
    values = dict(
        class_id=0,
        confidence=0.8734,
        x_mm=1200.0,
        y_mm=800.0,
        width_mm=300.0,
        height_mm=200.0,
        track_id=7,
    )
    values.update(changes)
    return Record(**values)  # type: ignore[arg-type]


def test_the_layout_is_the_documented_one() -> None:
    assert LAYOUT.block_register == 40100
    assert LAYOUT.record_register == 40110
    assert LAYOUT.trigger_register == 40199
    assert LAYOUT.slots == 8
    assert HEADER_REGISTERS == 8
    assert RECORD_REGISTERS == 8


def test_the_header_carries_the_contract_fields() -> None:
    block = build_block([a_record()], sequence=42, geometry=DEFAULT_GEOMETRY)
    assert block.header[0] == BLOCK_MAGIC
    assert block.header[1] == BLOCK_VERSION
    assert block.header[2] == 42
    assert block.header[3] == 1
    assert block.header[4] & HEADER_FLAG_ANY
    assert block.header[5] == 2500
    assert block.header[6] == round(DEFAULT_GEOMETRY.floor_width_mm())
    assert block.header[7] == 0


def test_an_empty_frame_says_so() -> None:
    block = build_block([], sequence=1, geometry=DEFAULT_GEOMETRY)
    assert block.header[3] == 0
    assert not block.header[4] & HEADER_FLAG_ANY


@pytest.mark.parametrize(
    ("stale", "dry_run", "bit"),
    [(True, False, HEADER_FLAG_STALE), (False, True, HEADER_FLAG_DRY_RUN)],
)
def test_the_header_reports_staleness_and_dry_runs(
    stale: bool, dry_run: bool, bit: int
) -> None:
    block = build_block(
        [a_record()], sequence=1, geometry=DEFAULT_GEOMETRY, stale=stale, dry_run=dry_run
    )
    assert block.header[4] & bit


def test_a_record_is_eight_registers_in_the_documented_order() -> None:
    assert a_record().to_registers() == [0, 8734, 1200, 800, 300, 200, 7, 1]


def test_slots_are_zero_padded_not_left_dirty() -> None:
    block = build_block([a_record()], sequence=1, geometry=DEFAULT_GEOMETRY)
    assert len(block.records) == LAYOUT.slots * RECORD_REGISTERS
    assert block.records[RECORD_REGISTERS:] == [0] * (7 * RECORD_REGISTERS)


def test_more_records_than_slots_is_counted_not_dropped_silently() -> None:
    records = [a_record(track_id=n) for n in range(LAYOUT.slots + 3)]
    block = build_block(records, sequence=1, geometry=DEFAULT_GEOMETRY)
    assert block.header[3] == LAYOUT.slots
    assert block.overflow == 3


def test_the_write_order_is_records_header_trigger() -> None:
    block = build_block([a_record()], sequence=5, geometry=DEFAULT_GEOMETRY)
    order = [address for address, _values in block.writes()]
    assert order == [40110, 40100, 40199]


def test_the_trigger_is_its_own_write() -> None:
    block = build_block([a_record()], sequence=5, geometry=DEFAULT_GEOMETRY)
    address, values = block.writes()[-1]
    assert address == LAYOUT.trigger_register
    assert values == (LAYOUT.trigger_value,)


def test_a_custom_layout_moves_every_address() -> None:
    layout = BlockLayout(
        block_register=41000,
        record_register=41010,
        trigger_register=41099,
        slots=4,
    )
    block = build_block([a_record()], sequence=1, geometry=DEFAULT_GEOMETRY, layout=layout)
    assert block.header_address == 41000
    assert block.records_address == 41010
    assert block.trigger_address == 41099
    assert len(block.records) == 4 * RECORD_REGISTERS


def test_a_layout_that_overlaps_is_refused() -> None:
    with pytest.raises(ValueError):
        BlockLayout(block_register=40100, record_register=40104)
    with pytest.raises(ValueError):
        BlockLayout(record_register=40110, trigger_register=40120, slots=8)
    with pytest.raises(ValueError):
        BlockLayout(slots=0)


def test_a_reference_byte_is_clamped_rather_than_wrapped() -> None:
    """A value over 65535 must saturate, not alias to a small number."""
    assert a_record(x_mm=-500.0).to_registers()[2] == 0
    assert a_record(x_mm=99_999.0).to_registers()[2] == 0xFFFF


def test_a_nan_measurement_becomes_zero_rather_than_a_random_register() -> None:
    assert a_record(confidence=float("nan")).to_registers()[1] == 0


def test_confidence_is_scaled_to_basis_points() -> None:
    assert a_record(confidence=1.0).to_registers()[1] == 10000
    assert a_record(confidence=0.0).to_registers()[1] == 0


def test_a_detection_is_projected_and_classified() -> None:
    detection = SimpleNamespace(
        object_type="metal sheet",
        confidence=0.91,
        x_norm=0.40,
        y_norm=0.40,
        width_norm=0.20,
        height_norm=0.20,
    )
    record = record_from_detection(detection, DEFAULT_GEOMETRY, track_id=12)
    floor_w = DEFAULT_GEOMETRY.floor_width_mm()
    assert record.class_id == 0
    assert record.confidence == pytest.approx(0.91)
    assert record.x_mm == pytest.approx(0.50 * floor_w)
    assert record.width_mm == pytest.approx(0.20 * floor_w)
    assert record.track_id == 12
    assert record.flags & RECORD_FLAG_VALID


def test_a_detection_can_be_a_mapping() -> None:
    record = record_from_detection(
        {
            "object_type": "person",
            "confidence": 0.5,
            "x_norm": 0.1,
            "y_norm": 0.1,
            "width_norm": 0.05,
            "height_norm": 0.2,
        },
        DEFAULT_GEOMETRY,
    )
    assert record.class_id == 4


def test_an_unknown_label_is_published_as_unmapped() -> None:
    detection = SimpleNamespace(
        object_type="forklift",
        confidence=0.5,
        x_norm=0.1,
        y_norm=0.1,
        width_norm=0.1,
        height_norm=0.1,
    )
    assert record_from_detection(detection, DEFAULT_GEOMETRY).class_id == CLASS_UNMAPPED


def test_the_workspace_flag_separates_inside_from_outside() -> None:
    detection = SimpleNamespace(
        object_type="metal_sheet",
        confidence=0.9,
        x_norm=0.10,
        y_norm=0.10,
        width_norm=0.10,
        height_norm=0.10,
    )
    inside = record_from_detection(detection, DEFAULT_GEOMETRY, workspace=((0, 3000), (0, 3000)))
    outside = record_from_detection(
        detection, DEFAULT_GEOMETRY, workspace=((2000, 3000), (2000, 3000))
    )
    assert inside.flags & RECORD_FLAG_IN_WORKSPACE
    assert not outside.flags & RECORD_FLAG_IN_WORKSPACE


def test_a_stale_detection_is_marked_on_the_record() -> None:
    detection = SimpleNamespace(
        object_type="metal_sheet",
        confidence=0.9,
        x_norm=0.1,
        y_norm=0.1,
        width_norm=0.1,
        height_norm=0.1,
    )
    record = record_from_detection(detection, DEFAULT_GEOMETRY, stale=True)
    assert record.flags & RECORD_FLAG_STALE


def test_a_block_round_trips_through_the_decoder() -> None:
    block = build_block(
        [a_record(track_id=3), a_record(class_id=4, x_mm=900.0)],
        sequence=7,
        geometry=DEFAULT_GEOMETRY,
        dry_run=True,
    )
    decoded = decode_block(block.header, block.records)
    assert decoded["sequence"] == 7
    assert decoded["count"] == 2
    assert decoded["dry_run"] is True
    assert decoded["camera_height_mm"] == 2500
    assert decoded["records"][0]["object_type"] == "metal_sheet"
    assert decoded["records"][0]["confidence"] == pytest.approx(0.8734)
    assert decoded["records"][1]["object_type"] == "person"
    assert decoded["records"][1]["x_mm"] == 900
    assert decoded["records"][0]["valid"] is True


def test_the_decoder_refuses_another_block() -> None:
    header = [BLOCK_MAGIC, BLOCK_VERSION, 1, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        decode_block([0x0000] + header[1:])
    with pytest.raises(ValueError):
        decode_block(header[:1] + [99] + header[2:])
    with pytest.raises(ValueError):
        decode_block(header[:4])


def test_the_decoder_refuses_a_count_it_cannot_cover() -> None:
    header = [BLOCK_MAGIC, BLOCK_VERSION, 1, 3, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        decode_block(header, [0] * RECORD_REGISTERS)


def test_an_unmapped_class_decodes_as_such() -> None:
    block = build_block([a_record(class_id=CLASS_UNMAPPED)], sequence=1, geometry=DEFAULT_GEOMETRY)
    decoded = decode_block(block.header, block.records)
    assert decoded["records"][0]["class_id"] == CLASS_UNMAPPED
    assert decoded["records"][0]["mapped"] is False
    assert decoded["records"][0]["object_type"] is None
