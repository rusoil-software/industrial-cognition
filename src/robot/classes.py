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
"""The class table the controller sees.

A PLC compares integers, so every object class the service can publish needs a
stable number. Two rules make that safe over time:

* an id is **never** renumbered or reused, because a controller program already
  compares against it and would silently start acting on a different class;
* a label the table does not know is published as :data:`CLASS_UNMAPPED` rather
  than dropped or guessed, so "there is something here, class unknown" reaches
  the controller instead of nothing.

The table is duplicated in `doc/modbus-block.md` §3 on purpose: the document is
the contract, the code is the implementation, and
`tests/robot/test_classes.py` asserts they agree.
"""

from __future__ import annotations

from typing import Optional

from src.robot.integration_manager import normalise_object_type

__all__ = [
    "CLASS_IDS",
    "CLASS_NAMES",
    "CLASS_UNMAPPED",
    "class_id",
    "class_name",
    "known_classes",
]

#: The number a controller sees when the label is not in the table.
CLASS_UNMAPPED: int = 0x00FF

#: Stable class id per normalised object type. Append only.
CLASS_IDS: dict[str, int] = {
    "metal_sheet": 0,
    "detail": 1,
    "debris": 2,
    "clutter": 3,
    "person": 4,
    "robot": 5,
    "pallet": 6,
    "vehicle": 7,
    "paper_sheet": 8,
}

#: Reverse lookup, for decoding a block in a test or in `decode_block()`.
CLASS_NAMES: dict[int, str] = {value: key for key, value in CLASS_IDS.items()}


def class_id(object_type: object) -> int:
    """The published id for an object type, or :data:`CLASS_UNMAPPED`.

    Comparison goes through :func:`normalise_object_type`, so `metal sheet`,
    `Metal-Sheet` and `metal_sheet` are the same class - the same folding the
    actionability gate uses, which matters because the two must never disagree
    about what an object is.
    """
    return CLASS_IDS.get(normalise_object_type(object_type), CLASS_UNMAPPED)


def class_name(identifier: int) -> Optional[str]:
    """The name for a published id, or ``None`` for an unmapped/unknown one."""
    return CLASS_NAMES.get(int(identifier))


def known_classes() -> list[dict[str, object]]:
    """The table as data, for `GET /robot` and the operator console."""
    return [
        {"class_id": value, "object_type": key}
        for key, value in sorted(CLASS_IDS.items(), key=lambda item: item[1])
    ]
