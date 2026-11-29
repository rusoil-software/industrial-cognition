# Publishing detections to the controller

This document defines the register block the service writes on every processed
frame, the class table it uses, and the geometry that turns image coordinates
into millimetres. It is the contract a PLC program is written against, so it is
versioned and additive: the layout below is **version 2**, and a reader must
check `registers[1]` before trusting the rest.

Related: `doc/robot-interface.md` (the transport, the gates, the arming rule),
`doc/operator-console.md` (where the operator sets the height).

---

## 1. Why a block rather than one coordinate pair

The pre-v2 interface wrote a single `(x, y)` pair for the most confident target.
That is enough to move an arm to one part, and not enough to publish an *answer*:
the controller could not tell a steel sheet from a person, could not see the
second object in the frame, and had no idea of the object's extent or identity
across frames.

So the publication is a block: a fixed header, a fixed number of record slots, and
a trigger register written last. A fixed size means a polling PLC reads the same
number of registers every cycle and never has to follow a length field to find the
end of the data.

The single-target `(x, y)` pair is **kept**: it is the arming-gated *move* request
(`doc/robot-interface.md` §3), which is a different thing from the publication
stream. Both are written; they are not alternatives.

| What | Registers | When |
| --- | --- | --- |
| Publication block | 40100–40199 | every processed frame (throttled) |
| Move request (`x`, `y`) | 40001–40002 | only while armed, only when the target moved |
| Move trigger | 40003 | only while armed, written after `x`/`y` |

---

## 2. The block

Base register `40100` (`ROBOT_BLOCK_REGISTER`). All values are **unsigned 16-bit**,
big-endian words on the wire, written with FC16 (FC06 for the trigger).

### 2.1 Header — 8 registers

| Offset | Register | Field | Meaning |
| --- | --- | --- | --- |
| +0 | 40100 | `magic` | `0x4943`, ASCII `IC`. A reader that does not see this is looking at the wrong address. |
| +1 | 40101 | `version` | `2`. Check it; a v1 reader must refuse v2 data rather than misinterpret it. |
| +2 | 40102 | `sequence` | Increments by one per published frame, wraps at `0xFFFF`. A reader that sees the same value twice has read a stale block. |
| +3 | 40103 | `count` | Number of valid records in this block, `0`…`8`. |
| +4 | 40104 | `flags` | Bit 0: at least one record. Bit 1: the frame was stale. Bit 2: dry run (nothing was really written). |
| +5 | 40105 | `camera_height_mm` | The height the millimetres were computed with. `0` when unknown. |
| +6 | 40106 | `floor_width_mm` | The floor width the projection assumed, so the reader can check the geometry rather than trust it. |
| +7 | 40107 | `reserved` | `0`. |

### 2.2 Records — 8 slots × 8 registers, from `40110`

Record `i` occupies `40110 + 8*i` … `40117 + 8*i`, so the last slot ends at
`40173`. Slots past `count` are zeroed on every write rather than left holding the
previous frame, so a reader that ignores `count` still cannot read a ghost.

| Offset | Field | Meaning |
| --- | --- | --- |
| 0 | `class_id` | The object class, from the table in §3. `0x00FF` when the label is not in the table. |
| 1 | `confidence` | `round(confidence * 10000)`, so `0.8734` → `8734`. `10000` = 1.0. |
| 2 | `x_mm` | Centre of the box along the image `x` axis, in millimetres on the floor plane, measured **from the left edge of the frame**. |
| 3 | `y_mm` | Centre along `y`, in millimetres from the **top** edge. |
| 4 | `width_mm` | Box width in millimetres on the floor plane. |
| 5 | `height_mm` | Box height in millimetres. |
| 6 | `track_id` | The tracker's id (`0` when the frame produced no track). Lets the controller tell "the same sheet moved" from "another sheet appeared". |
| 7 | `flags` | Bit 0: record valid. Bit 1: the centre is inside the configured workspace. Bit 2: the source detection was older than the staleness limit. |

### 2.3 Trigger — `40199`

Written **last**, with `1` (`ROBOT_BLOCK_TRIGGER_VALUE`). The order matters: a
controller that acts on the trigger sees a complete block, never a header from
this frame beside records from the last one. `trigger_register` for the block is
separate from the move trigger at `40003` on purpose — the publication is not a
motion command.

### 2.4 Write sequence, and why it is three writes

1. FC16 `40110` — the record array (64 registers, one PDU).
2. FC16 `40100` — the header (8 registers).
3. FC06 `40199` — the trigger.

Records before header so the header's `count` never describes records that have
not landed yet. Three writes rather than one because the whole block is 74
registers, still inside the 123-register FC16 limit, but the base layout leaves
room for a larger record count later without moving the trigger.

---

## 3. The class table

Ids are **stable**: they are what a PLC program compares against, so a class is
never renumbered. New classes take new ids; `0x00FF` means "in the picture but not
in this table", which is the safe answer for an operator-typed prompt the table
does not know.

| Id | Class | Typical prompt |
| --- | --- | --- |
| 0 | `metal_sheet` | `steel sheet` |
| 1 | `detail` | `machined detail` |
| 2 | `debris` | `metal debris` |
| 3 | `clutter` | `cardboard box` |
| 4 | `person` | `person` |
| 5 | `robot` | `robot arm` |
| 6 | `pallet` | `wooden pallet` |
| 7 | `vehicle` | `forklift` |
| 8 | `paper_sheet` | `paper sheet` |
| `0x00FF` | *(unmapped)* | anything else |

The mapping lives in `src/robot/classes.py` and is asserted by
`tests/robot/test_classes.py`, because an id table that drifts from the document
is a contract bug that only appears on a live line.

---

## 4. Geometry: pixels to millimetres

The camera is mounted **top-down** over the zone, so the projection is a
perspective one with the image plane parallel to the floor. For a camera at height
`H` with horizontal field of view `θ`:

```
floor_width_mm  = 2 · H · tan(θ / 2)
floor_height_mm = floor_width_mm · (frame_height_px / frame_width_px)

x_mm = (x_norm + width_norm  / 2) · floor_width_mm
y_mm = (y_norm + height_norm / 2) · floor_height_mm
```

The centre of the box, not its corner: the corner is a function of the object's
size, so two runs on the same part would disagree.

`frame_height_px / frame_width_px` rather than a second field of view: a camera
has one lens and one sensor, so the vertical extent follows from the aspect ratio,
and letting an operator set both would let them describe an impossible camera.

### 4.1 Defaults and what they reproduce

| Setting | Default | Notes |
| --- | --- | --- |
| height | `2500` mm | The requested default: 2.5 m over the floor. |
| field of view | `60`° | Typical for a 4:3 board camera; measure yours, it is the one number that is worth calibrating. |
| frame | `1280 × 1024` px | The dev replay's size; a live camera reports its own. |

At 2.5 m and 60° the floor width is `2 · 2500 · tan(30°) ≈ 2887` mm, which is
within 4 % of the 3000 mm the pre-v2 code assumed as a constant
(`SCALE_FACTOR_MM_PER_UNIT`). That is deliberate: the default has to reproduce the
old behaviour closely enough that an existing calibration is not invalidated by
the upgrade, while making the assumption an explicit setting.

### 4.2 What the projection is not

It assumes a flat floor, a camera looking straight down, and no lens distortion.
A tilted camera, a lens with visible barrel distortion, or a zone at a different
height from the floor will be wrong by more than the 4 % above — the setting is a
measurement, not a guess, and `GET /settings/camera` reports the millimetres it
derives so the number can be checked against a tape measure.

---

## 5. Reading the block

A polling reader in any Modbus client, in order:

1. FC03 `40100` length `8`. Refuse unless `magic == 0x4943` and `version == 2`.
2. Remember `sequence`; if it equals the previous read, nothing new arrived — stop.
3. FC03 `40110` length `64`, then use the first `count` records.
4. Ignore a record whose `flags` bit 0 is not set.
5. Compare `class_id` against §3; `0x00FF` means "something, class unknown".
6. Optionally check `camera_height_mm` and `floor_width_mm` against what the
   commissioning sheet says; a mismatch means the console setting changed.

The Python equivalent is `src/robot/block.py::decode_block()`, and
`scripts/e2e_pipeline.py` reads the block back through it on every run, so the
document cannot drift from the encoder without a failing test.

---

## 6. Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `ROBOT_BLOCK_REGISTER` | `40100` | Header base. |
| `ROBOT_BLOCK_RECORD_REGISTER` | `40110` | First record slot. |
| `ROBOT_BLOCK_TRIGGER_REGISTER` | `40199` | Publication trigger. |
| `ROBOT_BLOCK_TRIGGER_VALUE` | `1` | Value that latches a frame. |
| `ROBOT_BLOCK_SLOTS` | `8` | Record slots; the block is fixed-size, so this is a deployment decision. |
| `ROBOT_BLOCK_PUBLISH` | `1` | Set `0` to keep the move request but stop publishing the block. |
| `ROBOT_STREAM` | `0` | Start with the live stream already on, for an unattended line. |

The block is published whenever the **stream switch** is on (`POST /robot/stream`,
the *start stream* button in the console), and the switch starts **off** after every
restart. It is deliberately separate from arming: arming governs whether the arm may
**move**, the stream governs whether the controller hears about frames at all, so a
commissioning engineer can fill the PLC's view without handing the arm permission to
act. `ROBOT_MIN_INTERVAL_SECONDS` throttles both, and `GET /robot` counts the frames
dropped while paused as `skipped_not_streaming`.

---

## 7. Not covered here

* Multicast or event-driven delivery: the block is polled.
* More than 8 objects per frame: `count` is capped at `ROBOT_BLOCK_SLOTS`, and the
  overflow is counted as `skipped_capacity` in `GET /robot` rather than silently
  truncated.
* Signed coordinates: register values are unsigned, so a detection outside the
  frame is clamped to the edge and flagged.
