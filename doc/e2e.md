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

31 checks in eight groups. Every check is a boolean with a human-readable detail string;
the run prints one line per check and a summary, and exits non-zero if any FAILed.

| Group | Asserts |
| --- | --- |
| Public probes | `/health` is 200; `/readyz` is 200 and reports `ready: true`; `/auth/status` reports a required door |
| Auth gate | anonymous `GET /cameras` → 401; anonymous `PUT /cameras/{id}/prompt` → 401; a wrong token → 401; a correct token → 200 plus a three-segment JWT cookie; `main` is registered |
| Camera frames | a snapshot is 200 with JPEG magic bytes (polled, because the first frame after a restart is not instant); the stream is 200, `multipart/x-mixed-replace`, and yields at least one chunk |
| Prompt round-trip | `PUT` a probe prompt, read it back, confirm label and threshold; confirm the runtime encoded it (`active_tokens > 0`); restore the previous prompts in `finally` even on failure |
| Pipeline health | `running`; `latest_frame.age_seconds` is under `stale_after_seconds`; `captured > 0`; `loop_errors` and `track_errors` are zero; `persistence.errors` is zero |
| Vision hop | `pipeline.counters.completed` advances past a baseline within `--vision-timeout` |
| WebSocket | anonymous handshake is refused; authenticated handshake is greeted with `hello`; a detection envelope containing `metadata` and `detections` arrives within `--detection-timeout` |
| Robot leg | a `metal_sheet` detection at the frame centre becomes a move command with the expected millimetres and register units, exactly two Modbus writes reach the wire, and a ten-second-old detection is refused as `STALE_DETECTION` |

## 4. The robot leg, honestly

`src/robot/` is a complete, unit-tested library - Modbus framing, RTU/TCP/simulated
transports, a service with retries, and `RobotCommandManager.plan/execute` - but no
running service calls it: `src/api/main.py` records that the old bootstrap wired Modbus
and was deliberately removed. So "camera → vision → Modbus" cannot be asserted over HTTP
today, and the suite does not pretend otherwise. It asserts the last hop where the hop
actually exists: it builds a `VisionOutputPayload` from the documented schema, drives
`RobotCommandManager` against a `SimulatedTransport`, and inspects the bytes that reach
the wire (`109c4100020440744074` for the XY registers, `109c430001020001` for the
trigger). That covers the arithmetic (normalised → millimetres → register units), the
safety refusals, and the framing - everything except "a service calls this".

When Modbus is wired into a deployment, the same check should move to a real `40501`
trigger and the simulated transport should become the fallback.

## 5. Skips and limits

- `--skip-vision` / `--skip-detection` / `--skip-modbus` trade coverage for runnability.
  A SKIP is reported, never counted as a pass.
- The suite says nothing about *inference quality*. It asserts that a frame completes and
  that a detection envelope arrives, not that the right object was found - that is
  `doc/detector-benchmark.md` and `notebooks/REPORT.md`.
- It does not drive the UI beyond the stream endpoint.
- It needs a deployment. It is not a unit test and should not be run in the `unit` job.

## 6. Observed result

First full run against the dev overlay on 2026-11-28 (`minikube`, 9 pods, CPU-only
OWLv2): **31 passed, 0 failed, 0 skipped**. Notable numbers from that run: snapshot
121 049 bytes, stream 65 529 bytes, prompt round-trip `active_tokens=8`, latest frame
age 0.52 s against a 5.0 s stale limit, `completed` moved 50 → 51 within one poll, the
detection envelope carried `frame=6352 detections=3` from
`vision-54b844b798-mgbx5:9`, and the robot leg produced `x_mm=1650.0`, `x_units=16500`
with both register writes on the wire.

The probe prompt was restored afterwards (`conveyor belt` 0.25, `person` 0.25), which is
the point of the `finally` - a test that leaves instrumentation behind turns the next
investigation into a false lead.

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
