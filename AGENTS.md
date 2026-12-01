# Agent memory for `industrial-cognition`

Project-specific notes that a new session should read before touching the detector work.
Written 2026-10-25 from the session that built `notebooks/Florence_DINO_OWL_bench.ipynb`
and `notebooks/REPORT.md`.

## Pinned environment (do not "upgrade to fix it")

| Fact | Value |
| --- | --- |
| Python | 3.11.9, interpreter at `.venv/` |
| `transformers` | **4.49.0** — the version everything here is written against |
| torch | 2.14.x+cu132, RTX 4060 Laptop, 8 GB |
| Pins live in | `requirements/benchmark.txt` |

Newer `transformers` breaks this work in both directions: 5.x rejects the Florence-2 remote
code and the `OmdetTurbo`/`OwlV2` call shapes used here, and the Grounding-DINO fp16 bug below
is version-specific. Install nothing; adapt the code to the pinned stack instead.

## Where the detector evidence lives

- `doc/detector-benchmark.md` — the **production** benchmark: 13 deployment frames through the
  shipped gate, OWLv2 vs YOLO-World, plus the licence table. Conclusion: stay on OWLv2.
  Grounding DINO base and Florence-2-base are listed there as *not measured* (HF CDN stall).
- `notebooks/Florence_DINO_OWL_bench.ipynb` — the **follow-up** that measures those two plus
  OWLv2 on a 20-image calibration set (`assets/images/calibration/{positive,negative}`), with
  13 scored arms, an AUC/Youden report and a prompt sweep.
- `notebooks/REPORT.md` — the write-up: models, defects found, results, verdicts, and the
  licence survey. `notebooks/scores_report.csv`, `prompt_sweep.csv`, `benchmark_results.csv`
  and the `detection_grid_*.png` files are its evidence.

Headline numbers (20 images, balanced, best operating point per arm): OWLv2 @1280 75 % acc /
MCC 0.577 / LOO 70 %; OWLv2 @960 70 % / 0.500 (best ranking, AUC 0.740); Grounding DINO
60 % / 0.250; Florence-2 caption-presence 50 % / 0.000.

## The findings that change decisions

1. **The ceiling is the dataset, not the model.** Positives are a bright sheet on a scuffed
   plate; `negative/09.png` and `negative/10.png` contain *paper* sheets of the same shape.
   The class difference is **material**, which no text prompt expresses. No model swap and no
   threshold fixes that.
2. **These models answer "where", not "whether".** All three are localisers. Presence has to be
   manufactured from a score plus a threshold, and the threshold must be re-derived per model,
   per camera. Report MCC/TNR and a leave-one-out number, never accuracy alone: on a balanced
   set 50 % is what "always yes" scores.
3. **`steel blank` is untested here and probably better than `steel sheet`.** The station
   benchmark measured `metal sheet` → recall 0.25 / IoU 0.43 versus `steel blank` → 1.00 / 0.86.
   Cheapest remaining experiment.
4. **Verdict:** case A (data as-is) → OWLv2-base at native 1280x1024, prompt `steel sheet`,
   τ ≈ 0.09. Case B (recaptured so the sheet has a signature nothing else shares) → Grounding
   DINO tiny. Florence-2 only through `<MORE_DETAILED_CAPTION>` presence, and only if captions
   are accurate on your frames — on this data they say "a rectangular piece of paper".
5. **Fine-tuning is not the shortcut.** It needs boxes that do not exist (20 image-level labels
   only), so annotation dominates the cost. Fix the capture first. See `REPORT.md` §11.

## `transformers` 4.49 quirks that cost hours

- **Grounding DINO is not fp16-safe.** `modeling_grounding_dino.py` `get_text_position_embeddings`
  casts the text position embedding to `.float()`; adding it to half features raises
  `mat1 and mat2 must have the same dtype, but got Float and Half`. Load it with
  `torch_dtype=torch.float32`.
- **OWLv2 cannot change input resolution without a flag.** The position-embedding table is frozen
  at 3601 rows (60x60 patches for 960/16). A 1280x1024 frame yields 5121 tokens and crashes
  `size of tensor a (5121) must match … b (3601)`. Pass `interpolate_pos_encoding=True` to the
  model call; it is a no-op at 960.
- **Florence-2 `<OPEN_VOCABULARY_DETECTION>` returns `bboxes_labels`, not `labels`.** The
  `labels` key only exists for `<OD>`-style tasks. Reading the wrong key silently yields empty
  labels and a presence filter that can never fire.
- **`<OPEN_VOCABULARY_DETECTION>` cannot answer "absent".** Its prompt template is "Locate
  {input} in the image." — an instruction that presupposes the object. It returned a box on
  20/20 negatives and its score is the LM probability of the written tokens.
- **Florence-2 has no VQA head.** The released checkpoints exclude it even though the paper
  reports it. A question-style prompt cannot produce "no".
- **`generate()` returns a bare tensor** unless `return_dict_in_generate=True`; code that reads
  `out.sequences` must pass it.
- Florence-2 `generate` consumes `inputs_embeds`, so `out.sequences` starts at BOS — the prompt
  is not echoed. Do not compute a decoder prefix length from `input_ids`.

## Working on the notebook

- It is a **tracked artifact with saved outputs**; those outputs are evidence quoted by
  `REPORT.md`. Do not clear them casually.
- **A running JupyterLab kernel will overwrite your edits.** It holds the notebook in memory and
  saves it wholesale. Before editing, ask the user to close the tab or do File → Reload Notebook
  from Disk; after editing, re-read or `grep` to confirm the change survived.
- Edits are JSON string edits: each source line is `        "code\n",` with 8-space indent, the
  last line of a source array has no trailing comma, and blank code lines are `"\n",`.
  Anchor replacements on a unique neighbouring line — `out = m(**inputs)` alone occurs 3 times.
- Do not run the notebook from an agent session; the GPU is shared with the user's kernel.

## Deployment, recovery and observability (2026-11-28)

- **`install` builds, `console` restores.** `install.ps1` builds images, loads them, applies the
  overlay, migrates and `rollout restart`s the four workloads; `scripts/console.ps1` brings the
  cluster back (Docker engine → `minikube start` → `cluster-doctor.ps1 -Fix` → re-apply if the
  deployment is gone) and only then port-forwards. Both share `scripts/cluster-up.ps1`.
- **`-Offline` means "read the cache, never the network".** It pins `--base-image` to the cached
  kicbase and `--kubernetes-version` to the profile's version, and sets the minikube update
  prompts off. A target machine may have no outside access; do not add a pull to this path.
- **A rebuilt image with the same tag does not replace running pods.** `imagePullPolicy:
  IfNotPresent` plus an unchanged pod spec means no rollout, which is why "it downloads but does
  not rebuild" looked true. The installer's `rollout restart` is the fix; `-NoCache` forces a
  genuinely new build.
- **`-Recreate` destroys the node's volumes, and it is guarded.** `minikube delete` takes
  the database, the object store, the message bus and the 2 GiB model cache with it.
  `cluster-up.ps1` refuses while any claim in `-Namespace` is Bound and prints the
  `pg_dump` / `kubectl cp` backup; `-AllowDataLoss` is the confirmation. Do not "simplify"
  that check away — losing a day of data to a flag that reads like "restart" is exactly
  what it prevents. `install.cmd --allow-data-loss` needs the `[Alias]`: PowerShell does
  not bind a double-dash to a hyphenated parameter name.
- **`Get-Command <tool> -CommandType Application` can return two candidates** (here `docker.exe`
  and an extension-less `docker` shim). Taking `$candidates[0]` builds a bogus command string.
  `Resolve-NativeExe()` prefers `*.exe`; do not rename its local variable to `$exe` — PowerShell
  variables are case-insensitive and it collides with the `[string]$Exe` parameter.
- **Prometheus:** API `/metrics` (unauthenticated by design, see `doc/observability.md` §2.2),
  vision worker `:9100` fed from prefork children through a queue sink, `redis-exporter:9121`,
  MinIO `/minio/v2/metrics/cluster`. Monitoring stays **off** in the `dev` overlay; add
  `components: [../../components/monitoring]` when a dashboard is actually needed.
- **The assertion path is `scripts/e2e_pipeline.py`**, not the `scripts/smoke_*.py` files — those
  print, it returns a verdict. 31 checks; run it inside the pod over stdin. The robot leg is
  asserted through `RobotCommandManager` + `SimulatedTransport` because no running service calls
  Modbus yet.
- **No Helm.** Not deferred, not planned: no chart, no `helm` call anywhere, no native consumer.
  Kustomize ships in `kubectl`, so target machines need no extra toolchain. See `doc/k8s.md` §1.

## Testing and CI (2026-11-29)

- **`pytest` is now installed in `.venv` (9.2.0), but the venv is not the CI environment.**
  It now carries the app stack (`fastapi`, `pydantic`, `sqlalchemy`, `PyJWT`,
  `pytest-asyncio`), which gets collection down to five modules; those five still need
  `pydantic-settings`, `greenlet`, `cryptography` and `uvicorn`. The selection that runs
  green locally is:
  `.\.venv\Scripts\python.exe -m pytest tests\vision tests\robot tests\pipeline tests\observability tests\k8s tests\scripts -q`
  (508 passed, about three minutes). `tests/api` also runs here as of 2026-12-01
  (30 passed in `test_accounts.py`), so the account and auth contracts are verified
  locally rather than only in CI. `tests/camera` needs `cryptography` and `tests/owl`
  needs `pydantic-settings`, which exist in the images but not in the pinned venv.
- **A locally-runnable test is worth more than a CI-only one, and it will drift.** The
  preprocessing cross-check against `Owlv2ImageProcessor` had asserted array equality since it
  was written, and only surfaced as a failure once `transformers` and pytest coexisted locally:
  the reference keeps the aspect ratio and pads the square with mid-grey on the bottom-right,
  while `PreprocessConfig` defaults to `resize_mode="stretch"`. The test now pins the constants
  exactly and the geometry explicitly (`tests/vision/test_preprocess.py`), because "they should
  agree" was never true and hid the deviation.
- **Before changing a contract, grep the tests that pin it.** Two red commits came from skipping
  this: `src/api/auth.py`'s `PROTECTED_PREFIXES` was changed (to expose `/metrics`) while
  `tests/api/test_auth.py` still asserted `/metrics` was protected, and `refresh_pipeline_metrics`
  changed what a missing key means while `tests/observability/test_metrics.py` pinned the old
  behaviour. `grep -rn "<path-or-metric-name>" tests/` costs seconds; a red `master` costs a push.
- **`/metrics` is public by design and the decision is pinned twice** — it is absent from
  `tests/api/test_auth.py`'s protected parametrisation (present in the public list) and
  `tests/observability/test_metrics.py` asserts the neighbouring paths stay closed. Change both
  or neither.
- **Metrics semantics: counters keep, gauges expire.** A key missing from the pipeline snapshot
  leaves its counter at the last sample (a counter that dropped to 0 would fake a restart and
  make `rate()` spike) but rewrites fps/latency/in-flight gauges to `0.0` (a dead pipeline still
  publishing 59.8 fps hides the fault). Gate "there is no pipeline" on `ic_pipeline_running`.
  Both halves are pinned by named tests; do not relax one without the other.
- **Metric objects are module-level singletons,** so a test that renders a fresh `Registry()`
  still sees values left by earlier tests. Any "nothing was set yet" assertion is order-dependent
  — seed the snapshot explicitly and assert the transition instead.
- Local verification that does work here: syntax/import checks (`python -m compileall`,
  `python -c "import src...; assert is_protected('/metrics') is False"`), and a throwaway
  pytest-protocol shim for pure logic (create it under a dotfile name, delete it after — it is
  not allowed to become a second test runner).

## The Modbus leg (2026-11-28)

- **`src/robot/` was a library nobody called.** The bridge (`src/robot/bridge.py`) is now wired into
  `PipelineRunner._publish`, and `src/api/runtime.py` owns the single `RobotBridge` instance. If you
  touch `_publish`, keep the robot sink after presence and before persistence, and keep it wrapped in
  `try/except` — a consumer must never kill the capture loop.
- **Arming is runtime state, never configuration.** `ROBOT_ENABLED` only builds the link; a restart
  comes back disarmed on purpose. Do not make arming persistent without a physical interlock discussion.
- **`/robot*` is session-protected** (`PROTECTED_PREFIXES`), because arming moves machinery. It is
  pinned in `tests/api/test_auth.py` — the same rule as `/metrics` above.
- **The simulator is a real server** (`src/robot/simulator.py`, `python -m src.robot.simulator`), which
  is why the transport is genuinely exercised. If a test needs a controller, use it rather than mocking
  `TcpTransport`; `SimulatedTransport` (PDU level) is for the pure-logic robot tests only.
- **Discovery does not sweep subnets**; candidates come from `ROBOT_DISCOVERY_HOSTS`. A silent network
  scan in an industrial VLAN is not a feature.
- **The published block is the contract, not the `(x, y)` pair** (2026-11-29). `src/robot/block.py` builds a
  74-register block at `40100` (`doc/modbus-block.md`): header, 8 records of 8 registers, trigger written last.
  Class ids live in `src/robot/classes.py` and are **never renumbered** — a PLC compares against them; new
  classes take new ids and `0x00FF` means "unmapped". `tests/robot/test_classes.py` asserts the table agrees
  with the document, so editing one without the other fails the suite.
- **Millimetres come from the camera geometry, not a constant.** `src/robot/geometry.py` (top-down projection,
  `2·H·tan(θ/2)`); the operator sets height and field of view in the console and it is stored in
  `system_metadata`, so a chart value never overrides a measured cell. The pre-v2 `3000 mm` constant is now the
  default's near-neighbour (2887 mm at 2.5 m / 60°), which is why old calibrations still work.
- **Publication and motion have separate switches** (2026-11-29). `POST /robot/stream` turns the frame
  publication on and off; `POST /robot/arm` decides whether the arm may act. Both are runtime state that a
  restart clears, both default off, and neither implies the other — streaming with the link disarmed is the
  commissioning state, arming with the stream paused means the arm acts on data the controller never saw.
  `ROBOT_STREAM=1` starts the stream on for an unattended line; `skipped_not_streaming` in `GET /robot` counts
  the frames dropped while paused, so "nothing arriving" can be told apart from "nothing sent".

## Object storage is RustFS, one pod, one drive (2026-11-29)

`minio/minio` and `minio/mc` no longer resolve on Docker Hub or Quay, so
`k8s/base/statefulset-minio.yaml` runs **RustFS** (Apache-2.0, same S3 API, same 9000/9001 ports,
same Service name and `MINIO_*` secret keys — no application code changed).

- **One drive, no parity, on purpose.** RustFS refuses an erasure-code volume set whose endpoints
  resolve to the same physical disk, which is every PVC on a single-node cluster. It offers
  `RUSTFS_UNSAFE_BYPASS_DISK_CHECK=true`; shipping that would make the redundancy cosmetic. Startup
  logs `storage class has no parity` and that is the truth about this deployment. Do not "fix" it by
  adding drives to one pod.
- **`minio-bucket-init` uses the RustFS image's `rc`**, not `mc`, and must set `RC_CONFIG_DIR` to a
  writable path or it loop-restarts on `Unable to save new rc config`.
- **The server needs a writable `/logs` even with stdout logging on**, otherwise it exits with
  `[FATAL] Observability initialization failed: I/O error: Read-only file system`.
- **No Prometheus scrape job for object storage**: `/metrics` answers 403 without a credential, and an
  always-DOWN target is worse than none. OTLP is the supported path.
- **Swapping a store in place: wipe the volume.** `local-path` names the directory after the *claim*
  (`/tmp/hostpath-provisioner/<ns>/data-minio-0`), so a recreated PVC re-binds the same directory and
  inherits the previous server's UID — the first `PUT` then fails with `File access denied`. Delete the
  claim **and** the `Released` PersistentVolume before re-applying. Details in
  `doc/object-storage.md` §6.1.

## The model ships inside the worker image (2026-11-29)

`VISION_MODEL=1` is the default in `install.ps1` and `k8s/scripts/build-images.sh`, so the
worker image carries `/app/models/owl2_model.onnx` and `/app/models/text_queries.json`
(`doc/model-image.md`).

- **`deployment-vision.yaml` mounts no claim, on purpose.** A Bound-but-empty
  `industrial-cognition-model-cache` claim left the pod `Running` while every Celery task died
  with `FileNotFoundError: no tokenised text query at /app/models/text_queries.json`. Re-adding
  the mount is the obvious "fix" for a missing model and it silently shadows the baked artifact —
  `tests/k8s/test_manifests.py` pins the absence.
- **The artifact gets into the build context only for the worker.** The repository-wide
  `.dockerignore` excludes `src/owl/models/` and `*.onnx` so the API image stays small;
  `src/vision/Dockerfile.worker.dockerignore` is BuildKit's per-Dockerfile override and repeats
  every other exclusion. Keep the two files in sync when either changes.
- **The Dockerfile default is `VISION_MODEL=0`** so CI, which has no artifact, still builds. If
  the artifact is missing under `VISION_MODEL=1` the build fails with a named message rather than
  producing a worker that cannot infer.
- **TensorRT engines are never baked.** An engine is keyed to one (GPU, driver, TensorRT) triple;
  a baked engine is an image that works on the machine that built it and fails obscurely
  elsewhere. The runtime builds it per session instead.
- **The GPU rung is wheels, not a vendor base image.** `VISION_GPU=1` installs NVIDIA's
  `nvidia-*-cu12` / `nvidia-cudnn-cu12==9.*` wheels into the pinned `python:3.11-slim`, and
  `LD_LIBRARY_PATH` must name every one of them. The vendor containers were rejected on measured
  evidence: the Azure ML ONNX Runtime image is CUDA 10.2 (cannot run on the RTX 4060's sm_89),
  `nvcr.io/nvidia/onnxruntime` needs an NGC credential an offline machine cannot present, and
  `nvidia/cuda` bases ship Python 3.10. `doc/runtime-image.md`; pinned by
  `tests/vision/test_gpu_requirements.py`.

## Repo conventions

- `doc/conventions.md` mandates documentation-first: doc in `doc/`, then code.
- Reports belong with their evidence (`notebooks/REPORT.md` next to the CSVs and grids).
- Do not commit: `.venv/**`, `weights/`, `reports/*.json`, `sample_data/` (see `.gitignore`).

## The console is its own container (2026-11-29)

- `ui/Dockerfile` (nginx) + `k8s/base/deployment-console.yaml`; Service `console`
  maps 80 -> 8080 because nginx runs unprivileged. `console.ps1` forwards it.
- `ui/nginx.conf` proxies the API path list on the same origin. Keep it in step with
  the routers: an unlisted path silently returns index.html (a JSON parse error in
  the browser rather than a 404).
- Two proxy details are load-bearing: `proxy_buffering off` (MJPEG) and the literal
  upstream `api:80` -- the Service port, not the container's 8000. A variable
  upstream resolves without the pod's search domains and 502s every proxied path.
- The dashboard is a `100dvh` grid; only the rail may scroll. Breakpoints live at the
  end of `ui/styles.css`; verify layout changes with headless Edge screenshots at
  2560x1080 / 1920x1080 / 1280x1024 / 1024x768 / 390x844 rather than by eye.
## Access control (2026-12-01)

- Three identities: **station** (loopback), **operator**, **admin**. The station
  is the weakest - watch and drive only. `src/api/accounts/identity.py` decides;
  `doc/access-control.md` is the contract.
- A credential always beats the station shortcut, and a *presented but invalid*
  credential is anonymous, never a silent fallback to the station.
- No data path answers anonymously: the middleware 401s unless
  `identity_from_request(request).authenticated`. `/metrics` and the console
  shell stay public on purpose.
- Write the session/token row and `db.commit()` **before returning**, or the next
  request races the dependency's teardown (this bit twice: login, and the e2e
  prompt round-trip).
- `scripts/e2e_pipeline.py` runs inside the api pod, so it is the station: the
  anonymous-401 and socket-refusal checks skip there. Run it from another machine
  to exercise them.
## LAN exposure is one origin and one certificate (2026-12-01)

- The ingress routes **everything to the console**, which proxies the API on the
  same origin. Do not add an `api` path to it: two backends mean two cookies and
  CORS on a single-box deployment.
- `install.cmd --lan[:host]` / `--no-lan` / `--rotate-tls` is the switch. The
  certificate (`scripts/tls-selfsigned.ps1`) covers the machine name **and every
  IPv4 address**, because operators reach the box by address.
- An Ingress with no controller is silently inert - `install.ps1` checks
  `kubectl get ingressclass` and warns.
- `kubectl patch -p` with inline JSON is re-quoted by PowerShell and rejected as
  "invalid JSON patch"; write the body to --patch-file.
## Login page (2026-12-01)

- The header's status strip and `sign out` are `v-if="authenticated"`; the login
  page shows only the brand, the card and the footer. Nothing on it should reveal
  pipeline state to someone who has not signed in.
- The card is sized from the viewport (`min(420px, calc(100vw - 32px))`) and `#app`
  declares `grid-template-columns: minmax(0, 1fr)`. Without that column the shell's
  implicit `auto` column is max-content and a phone clips the card - the shell must
  never be sized by its widest child.
- Headless Edge on this workstation reports a ~492 px CSS viewport for
  `--window-size=390,844` (Windows display scaling), so a mobile screenshot always
  shows a 420 px card cropped by a 390 px image. Trust the arithmetic, and check a
  phone for real before calling a mobile layout broken.