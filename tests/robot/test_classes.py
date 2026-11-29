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
"""The published class table must equal the documented one.

`doc/modbus-block.md` §3 is the contract a controller programmer reads. If this
test and that table ever disagree, one of them is a lie, and the numbers on the
wire are what a PLC will act on.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.robot.classes import (
    CLASS_IDS,
    CLASS_NAMES,
    CLASS_UNMAPPED,
    class_id,
    class_name,
    known_classes,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC = REPO_ROOT / "doc" / "modbus-block.md"


def test_ids_are_unique_and_start_at_zero() -> None:
    values = list(CLASS_IDS.values())
    assert len(values) == len(set(values))
    assert min(values) == 0


def test_unmapped_is_not_a_table_id() -> None:
    assert CLASS_UNMAPPED not in CLASS_IDS.values()


@pytest.mark.parametrize(
    "spelling",
    ["metal_sheet", "metal sheet", "Metal-Sheet", "  METAL SHEET  "],
)
def test_spelling_does_not_change_the_id(spelling: str) -> None:
    assert class_id(spelling) == CLASS_IDS["metal_sheet"]


def test_an_unknown_label_gets_the_unmapped_id() -> None:
    assert class_id("forklift") == CLASS_UNMAPPED
    assert class_id(None) == CLASS_UNMAPPED


def test_lookups_round_trip() -> None:
    for name, identifier in CLASS_IDS.items():
        assert class_id(name) == identifier
        assert class_name(identifier) == name
    assert class_name(CLASS_UNMAPPED) is None


def test_known_classes_is_ordered_by_id() -> None:
    rows = known_classes()
    assert [row["class_id"] for row in rows] == sorted(CLASS_IDS.values())
    assert {"class_id": 0, "object_type": "metal_sheet"} in rows


def test_the_documented_table_matches_the_code() -> None:
    """Every ``| id | `name` |`` row in §3 must be in CLASS_IDS.

    The unmapped row is written as ``` `0x00FF` | *(unmapped)* ``` and is not part
    of the table, so the name pattern cannot match it.
    """
    text = DOC.read_text(encoding="utf-8")
    # Scope to §3: the record layout in §2 also has "| 0 | `class_id` |" rows, and a
    # document-wide regex happily matches those instead of the class table.
    start = text.index("## 3. The class table")
    end = text.index("## 4.", start)
    section = text[start:end]
    rows = re.findall(r"^\|\s*(\d+)\s*\|\s*`([a-z_]+)`\s*\|", section, re.MULTILINE)
    assert rows, "no class table found in doc/modbus-block.md"
    documented = {name: int(identifier) for identifier, name in rows}
    for name, identifier in documented.items():
        assert CLASS_IDS.get(name) == identifier, (
            f"{name} is {identifier} in the document and {CLASS_IDS.get(name)} in code"
        )
    assert set(documented) == set(CLASS_IDS)


def test_the_reverse_table_covers_every_id() -> None:
    assert set(CLASS_NAMES) == set(CLASS_IDS.values())
