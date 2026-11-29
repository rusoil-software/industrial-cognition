# Robot Integration (Modbus) — the last hop of the pipeline

Status: **wired into the running service and verified against a containerised simulator,
not yet against hardware.** The protocol library (`src/robot/`) has existed and been
tested since the MVP, but nothing called it: every command was issued by a test, never by
the pipeline. This document records the design of that missing hop, what it refuses to
do, and how it is proven.

Related: [`robot-interface.md`](robot-interface.md) for the protocol/transport/refusal
layer itself, [`vision-pipeline.md`](vision-pipeline.md) for where the detection comes
from, [`operator-console.md`](operator-console.md) for the panel that drives it.

## 1. What was missing

| Layer | Before | Now |
| --- | --- | --- |
| Protocol (CRC, RTU, MBAP, exceptions) | implemented, tested | unchanged |
| Transports (RS-485, TCP, simulated) | implemented, TCP untested | TCP exercised against a real socket |
| `RobotCommandManager` (detection → registers) | implemented, tested | unchanged |
| **Something that calls it** | **nothing** | `RobotBridge`, subscribed to finished frames |
| Device selection | `MODBUS_HOST` at deploy time only | discovery + a chosen target at runtime |
| Operator visibility | none | `GET /robot`, console panel |

The requirement is "publish answers to the Modbus": a detection leaves the pipeline on the
frame it was produced for, is converted to controller units, and is written as registers.
Nothing in the running service did that, so the requirement was unmet even though every
piece of it was tested.

## 2. Where the hop sits

```
capture -> dispatch -> vision worker -> PipelineRunner._publish(result)
                                            |
                                            +-> ResultBroadcaster  (WebSocket, console)
                                            +-> presence gate      (station question)
                                            +-> RobotBridge        (Modbus write)   <-- new
                                            +-> persistence sink   (Postgres, sampled)
```

`_publish` is the single fan-out point, so the robot sees exactly what the console sees -
no second subscription, no divergence between "what the operator was shown" and "what the
robot was told".

The bridge is injected as a callable, like the sink and the tracker, so `src/pipeline`
keeps no dependency on `src/robot` and a deployment without a robot does no work.

## 3. Four gates before anything is written

Autonomous motion is a safety question, not a feature flag. A command is written only when
all four hold:

1. **Enabled** — `ROBOT_ENABLED` (default **off**). A service that starts moving a robot
   because it was deployed is a bug.
2. **Armed** — `POST /robot/arm`. Runtime state, not configuration: the operator arms the
   link in front of the machine, and a pod restart disarms it. This is what stops a service
   that restarts at 03:00 from driving a robot nobody is watching.
3. **A distinct target** — the target must differ from the last command by at least
   `ROBOT_MOVE_EPSILON_UNITS` (default 50 units = 5 mm). The pipeline produces ~0.1 frames
   per second in the dev replay and 60 in production; writing the same position 60 times a
   second is meaningless on a PLC and corrosive on an RS-485 bus. One command per distinct
   target, plus a heartbeat (`ROBOT_HEARTBEAT_SECONDS`, default 10) so a controller that
   loses state is re-asserted.
4. **A fresh, safe detection** — `RobotCommandManager` refuses stale frames, workspace
   violations, interlock states and low confidence. Those refusals are reported, not
   swallowed: `GET /robot` shows the reason of the last refusal.

`ROBOT_DRY_RUN=1` keeps all four gates and everything up to the write, then reports what
*would* have been written. It exists so a site can validate the mapping before arming.

### The answer stream has its own switch

The four gates above govern **motion**. The publication block (`doc/modbus-block.md`) is the
*answer stream* — what the controller needs in order to decide anything at all — so it has a
separate switch: `POST /robot/stream` (`{"enabled": true|false}`), reported as `streaming` in
`GET /robot` and in the console's robot panel.

- **Default off**, and a restart leaves it off, for the same reason arming is not persisted: a
  pod that comes back at 03:00 must not start writing to a bus nobody is watching. A site that
  wants the stream from boot sets `ROBOT_STREAM=1`.
- **Independent of arming** in both directions. Streaming with the link disarmed is the normal
  commissioning state (the PLC sees the cell, the arm does nothing); arming with the stream
  paused means the arm reacts to detections the controller never saw, which is how a robot and
  a PLC end up disagreeing about what is in front of them.
- **Failures do not switch it off.** A controller that stops answering leaves `streaming` true,
  so the panel shows a stream that is on and a link that is down, instead of quietly turning
  the operator's decision into a different one.
- `skipped_not_streaming` counts the frames dropped because the switch was off, so "nothing is
  arriving" can be told apart from "nothing is being sent".

**What counts as the part** is `RobotMapping.allowed_types` (default `("metal_sheet",)`), and
the comparison folds spelling: `metal_sheet`, `metal sheet` and `Metal-Sheet` are the same
type (`normalise_object_type()`). The label comes from a prompt an operator typed, so an exact
string match would refuse every frame over one space and look exactly like a dead link. A
genuinely foreign type (`cardboard box`) is still refused as `NO_TARGET`. The two knobs a
deployment may set without a rebuild are `ROBOT_ALLOWED_TYPES` (comma-separated) and
`ROBOT_MIN_CONFIDENCE`; the dev overlay loosens both so the replayed prompt can be seen
reaching the wire (`conveyor belt,person` at 0.20), and a production overlay inherits the
strict defaults.

## 4. Failure policy

The write happens on the capture thread, so it must be cheap and must never raise.

- **Timeouts are the expensive case.** A controller that has stopped answering would stall
  capture for `MODBUS_TIMEOUT_SECONDS` per frame. After
  `ROBOT_MAX_CONSECUTIVE_FAILURES` (default 3) the bridge opens a circuit and stops calling
  the transport for `ROBOT_RETRY_BACKOFF_SECONDS` (default 5), reporting `link: "backoff"`
  meanwhile. Capture is never held hostage by a dead PLC.
- **Refusals are not failures.** `STALE_DETECTION`, `OUT_OF_REACH`, `HUMAN_ON_SITE`,
  `DEVICE_EXCEPTION` and `NO_TARGET` are counted separately from `COMM_ERROR`; a refusal is
  the system working.
- **`DEVICE_EXCEPTION` is never retried** (a controller that rejected an address will reject
  it again, and a retried motion command risks a second move). `COMM_ERROR` is retried a
  bounded number of times by `ModbusService`.

## 5. Discovery and target selection

A target machine may not know where its controller is, and a developer definitely does not
want to guess. `POST /robot/discover` probes a bounded candidate list and reports what
answered:

1. TCP connect to `host:port` (`502` by default) with a short timeout;
2. an **FC03 read** of the command registers - a listener that is not a Modbus server fails
   here, which is what separates "port open" from "controller present";
3. classification: a device that answers on the loopback/dev host and reports the simulator's
   identity register is labelled `simulator`, anything else `modbus`.

The candidate list is `ROBOT_DISCOVERY_HOSTS` (comma-separated, default
`modbus-sim,localhost,127.0.0.1,host.docker.internal`) plus the currently configured host.
There is deliberately **no subnet sweep**: an appliance that scans the plant network on a
button press is a security finding, and a UIs that does it by accident is worse. A caller
that really wants a range passes `hosts` explicitly.

Selecting a target (`POST /robot/target`) rebuilds the transport and reconnects; `GET /robot`
always reports the live target, so the panel cannot show a stale selection.

## 6. Simulator

`src/robot/simulator.py` is a real Modbus TCP server - MBAP framing, FC03/FC04 reads,
FC06/FC16 writes, exception responses for illegal addresses and functions, per-request log -
backed by an in-memory register file. It is *not* a stub of the client: it speaks bytes on a
socket, so framing, transaction ids, unit ids and exception decoding are all exercised.

Run it three ways:

```bash
python -m src.robot.simulator --port 5020 --verbose          # local, from the repo
docker run -p 5020:502 industrial-cognition/api:dev \
    python -m src.robot.simulator --port 502              # in the shipped image
kubectl -n cogni-ns get deploy modbus-sim                     # in the dev cluster
```

The dev overlay runs it as `modbus-sim` and points the API at it with
`MODBUS_TRANSPORT=tcp`, `MODBUS_HOST=modbus-sim`. Production keeps the same code path and
changes the host to the real controller; there is no "simulator mode" branch in the client.

Register window defaults to `0..9999` plus `40001..40003` (the `RobotMapping` defaults);
anything else answers exception `0x02`, which is what a real controller does for an
unmapped address and what makes the address-mapping decision visible on the first test.

**Kubernetes will break your environment variables if the Service name matches the prefix.**
The first deploy of `modbus-sim` crash-looped with
`ValueError: invalid literal for int() with base 10: 'tcp://10.100.149.59:502'`: the
namespace injects docker-link variables for every Service, so the Service `modbus-sim`
overwrote `MODBUS_SIM_PORT` with its own cluster address before the container's `env:` entry
was honoured. The Deployment sets `enableServiceLinks: false` (nothing here uses service
links; DNS works) and the simulator additionally ignores any value that is not a plain
integer, so a stale injection cannot take it down again.

## 7. Operator surface

`GET /robot` returns the whole state an operator needs, in one call:

```json
{
  "enabled": true, "armed": true, "streaming": true, "dry_run": false,
  "link": {"transport": "tcp modbus-sim:502", "connected": true, "simulated": false,
           "last_error": null, "in_backoff": false},
  "counters": {"sent": 12, "refused": 3, "failed": 1, "skipped_duplicate": 480,
               "published": 214, "skipped_not_streaming": 0},
  "last": {"at": "...", "reason": "OK", "command": {"x_mm": 1650.0, "y_mm": 990.0,
           "x_units": 16500, "y_units": 9900, "objective": "metal_sheet"}},
  "mapping": {...}, "target": {"host": "modbus-sim", "port": 502, "unit_id": 1}
}
```

The console panel shows the link, the stream switch, the counters, the last command and the
last refusal, and offers the acts an operator actually performs: discover, select (or type an
address and port when the controller is not on a host this deployment sweeps), start/pause the
stream, arm/disarm. A "send test move" button writes one synthetic target and reads the
registers back, which is the shortest honest answer to "is anything arriving on the bus?".

## 8. Verification

| Claim | How it is proven |
| --- | --- |
| Bytes reach a socket and come back | `tests/robot/test_simulator.py` (in-process server, FC03/06/16, exceptions, MBAP transaction ids) |
| The pipeline calls the bridge | `tests/robot/test_bridge.py` (gates, dedupe, refusal typing, circuit breaker) |
| The API exposes and controls it | `tests/api/test_robot_routes.py` (discover/arm/stream/target/test over HTTP) |
| The live deployment writes to the simulator | `scripts/e2e_pipeline.py` check `robot modbus write`, which arms the link, sends a test move and reads the registers back through the API |
| Not proven | timing and termination on a real RS-485 bus; the real controller's register map and units; whether 40001 means reference 0 or address 40001 on that controller (see `robot-interface.md`) |

## 9. Deliberately absent

- **No motion planning, no queues, no retry of a refused move.** The service publishes one
  target per distinct detection; sequencing is the controller's job and its own safety
  interlocks remain authoritative.
- **No authentication bypass.** All `/robot/*` routes are session-protected like every other
  data path; only `/metrics` is public, for the scraper.
- **No subnet scanning by default** (§5).
