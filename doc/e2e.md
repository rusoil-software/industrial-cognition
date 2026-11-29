# End-to-end assertions

`doc/tasklist.md` carried E2E testing as "a smoke script that prints, not a test that
fails". The scripts under `scripts/smoke_*.py` were written to be *read*: they print a
table, and `smoke_auth.py` even exited `0` after reporting `AUTH FAILED`, so the CI step
that called it passed whether or not the deployment worked. This document describes the
suite that replaces that arrangement.

Related: `doc/observability.md` (the metrics this suite's counters come from),
`doc/k8s.md` (deployment), `doc/operator-console.md` (getting a reachable URL).

## 1. Shape

Two files, one set of assertions:

| File | Role |
| --- | --- |
| `scripts/e2e_pipeline.py` | The checks. Standalone: standard library plus `httpx` and `websockets`, both already in the API image. Exits non-zero if anything failed. |
| `tests/e2e/test_live_deployment.py` | The pytest face. Skips unless `IC_E2E_URL` is set, then runs the same `run_all()` and asserts that no check failed. |

The split is not decorative. Pytest is deliberately absent from the runtime image (it is
a test dependency), so the only way to assert against a real deployment *from inside the
cluster* is a plain script - which is also the only way CI can run it, because the CI job
pipes it into the api pod over stdin. Keeping the assertions in one importable module
means the runbook and the test cannot drift into testing different things.

## 2. Running it

**Against a local kube context, in the pod** (no port-forward, no token):

```bash
kubectl -n cogni-ns exec -i deploy/api -- python - < scripts/e2e_pipeline.py
```

**Against any reachable URL, from a workstation**:

```bash
kubectl -n cogni-ns port-forward svc/api 8080:80 &
IC_E2E_URL=http://127.0.0.1:8080 \
IC_E2E_TOKEN=$(kubectl -n cogni-ns get secret industrial-cognition-secrets \
    -o jsonpath='{.data.AUTH_TOKEN}' | base64 -d) \
pytest -m e2e -v
```

Without `IC_E2E_URL` the test skips, so a bare `pytest` on a workstation stays green -
the same contract `tests/db` uses for `DATABASE_URL`.

**In CI** `.github/workflows/ci.yml` runs it in the `cluster` job after the readiness and
auth steps, with `--skip-vision`, because that job scales `deploy/vision` to zero (the
ONNX artifact is not in the repository). The vision hop and the detection envelope are
therefore SKIPped there rather than silently passing.

## 3. What is asserted

41 checks in nine groups. Every check is a boolean with a human-readable detail string;
the run prints one line per check and a summary, and exits non-zero if any FAILed.

| Group | Asserts |
| --- | --- |
| Public probes | `/health` is 200; `/readyz` is 200 and reports `ready: true`; `/auth/status` reports a required door |
| Auth gate | anonymous `GET /cameras` → 401; anonymous `PUT /cameras/{id}/prompt` → 401; a wrong token → 401; a correct token → 200 plus a three-segment JWT cookie; `main` is registered |
| Camera frames | a snapshot is 200 with JPEG magic bytes (polled, because the first frame after a restart is not instant); the stream is 200, `multipart/x-mixed-replace`, and yields at least one chunk |
| Prompt round-trip | `PUT` a probe prompt, read it back, confirm label and threshold; confirm the runtime encoded it (`active_tokens > 0`); restore the previous prompts in `finally` even on failure. The read-back polls for up to 5 s because the write is committed in the request dependency's teardown, after the response body is produced |
| Pipeline health | `running`; `latest_frame.age_seconds` is under `stale_after_seconds`; `captured > 0`; `loop_errors` and `track_errors` are zero; `persistence.errors` is zero |
| Vision hop | `pipeline.counters.completed` advances past a baseline within `--vision-timeout` |
| WebSocket | anonymous handshake is refused; authenticated handshake is greeted with `hello`; a detection envelope containing `metadata` and `detections` arrives within `--detection-timeout` |
| Robot API | `GET /robot` reports the link; discovery returns at least one device; a target is selected; arming then a test move writes and reads back `[15000, 15000]` with the trigger set; the publication block is advertised at `40100`/`40110`/`40199` with the camera geometry in force and a non-empty class map; the bridge is disarmed again in `finally` so a run can never leave the cell armed |
| Robot leg (library) | a `metal_sheet` detection at the frame centre becomes a move command with the expected millimetres and register units, exactly two Modbus writes reach the wire, and a ten-second-old detection is refused as `STALE_DETECTION` |

## 4. The two robot checks, and why both exist

The Modbus leg now has a running consumer: `RobotBridge` is injected into
`PipelineRunner`'s publish fan-out, so a detection that clears the gates reaches the
controller over TCP. The suite therefore asserts it twice, at different levels.

* **Over HTTP, against the live bridge** (`/robot`, `/robot/discover`, `/robot/target`,
  `/robot/arm`, `/robot/test`). This proves the hop an operator actually uses: the api
  process opens the socket, the test move lands on `modbus-sim`, and the registers read
  back the same units that were written.
* **At library level**, with a `SimulatedTransport`, so the suite can inspect the exact
  bytes (`109c4100020440744074` for the XY registers, `109c430001020001` for the trigger)
  and drive the safety refusals without touching the cluster's link state.

The library check is kept because it is the only place the framing is asserted byte for
byte and because it still runs when the deployment has no controller - it is the fallback
`--skip-robot` leaves in place. Byte-for-byte proof that a *pipeline* detection reaches
the controller needs the bridge to be armed and a frame to be actionable, which is a
manual step (`doc/robot-integration.md` §8 records the observed run: `conveyor belt`
0.551 → `x_units=8438, y_units=16377`, read back from the simulator's holding registers).

When a real controller replaces the simulator, the same HTTP checks keep working: only
`ROBOT_ALLOWED_TYPES` / `MODBUS_HOST` change, and the library check's `SimulatedTransport`
stays as the offline fallback.

## 5. Skips and limits

- `--skip-vision` / `--skip-detection` / `--skip-modbus` / `--skip-robot` trade coverage
  for runnability. A SKIP is reported, never counted as a pass.
- The suite says nothing about *inference quality*. It asserts that a frame completes and
  that a detection envelope arrives, not that the right object was found - that is
  `doc/detector-benchmark.md` and `notebooks/REPORT.md`.
- It does not drive the UI beyond the stream endpoint.
- It needs a deployment. It is not a unit test and should not be run in the `unit` job.

## 6. Observed result

First full run against the dev overlay on 2026-11-28 (`minikube`, 9 pods, CPU-only
OWLv2): **31 passed, 0 failed, 0 skipped** for the eight pre-robot groups. Notable numbers
from that run: snapshot 121 049 bytes, stream 65 529 bytes, prompt round-trip
`active_tokens=8`, latest frame age 0.52 s against a 5.0 s stale limit, `completed` moved
50 → 51 within one poll, the detection envelope carried `frame=6352 detections=3` from
`vision-54b844b798-mgbx5:9`, and the robot leg produced `x_mm=1650.0`, `x_units=16500`
with both register writes on the wire.

After the Modbus leg was wired into the pipeline, the same run is **38 passed, 0 failed,
0 skipped**, adding the discovery / target / arm / test-move / read-back group over HTTP:
`POST /robot/test -> written` with `{"reason": "OK"}`, `the registers read back what was
written` (`xy=[15000, 15000]`, `trigger=1`), and discovery finding `['modbus-sim']`. The
run leaves the bridge disarmed and the prompt set as it found it.

The probe prompt was restored afterwards (`conveyor belt` 0.25, `person` 0.25), which is
the point of the `finally` - a test that leaves instrumentation behind turns the next
investigation into a false lead. The same rule is why the robot checks disarm in
`finally`: a suite that forgets would leave a live cell able to move.

## 7. Why the old scripts stay

`scripts/smoke_cluster.py`, `smoke_inference.py`, `smoke_prompt_e2e.py` and the rest are
still useful by hand: they are shorter than the suite, they print more, and
`smoke_inference.py` exercises a real model through Celery, which this suite deliberately
does not. `smoke_auth.py` now returns its verdict as an exit status (`raise
SystemExit(main())`), so if it is ever called from automation again it cannot lie.

## References

1. RFC 9110 - HTTP Semantics, for the status codes the auth gate depends on.
2. RFC 6455 - The WebSocket Protocol, for the handshake refusal this suite asserts.
3. Modbus Application Protocol Specification V1.1b3, Modbus Organization, 2012 - FC16
   framing and the register map used by the robot leg.
4. `doc/conventions.md` - documentation-first, TDD, and the "no untested behaviour"
   rule this suite exists to satisfy.
5. `pytest` documentation, "Skip and xfail" - the `pytest.skip()` contract used when
   `IC_E2E_URL` is unset.
