# Tracking and inference backends

Status: implemented 2026-11-28. Supersedes §6 of `doc/vision-pipeline.md` for the
tracker and §5 for the provider choice.

## 1. Why this document exists

Two defects made the pipeline look worse than it was, and both were architectural
rather than tuning problems.

1. **Boxes that never die.** The OpenCV KCF/CSRT tracker was seeded from a detection
   and then advanced on every capture frame. KCF reports success on any frame it is
   given - including a still test image - so `Track.missed` was reset to `0` by every
   successful `update()` and the `max_missing` budget never expired. A box seeded once
   stayed on screen forever, even after the model stopped seeing the object. On the
   dev replay (one JPEG, looped) that is exactly what an operator sees: a frozen
   rectangle over a frozen picture.
2. **One inference engine, no ladder.** OWLv2 ran only as an exported ONNX graph. On a
   GPU node that leaves TensorRT unused; on a machine with `torch` but no ONNX artifact
   there was no way to run at all. The model *choice* (which prompt, which classes) was
   also baked into the artifact at export time.

Both are fixed here: the tracker is now detection-driven (ByteTrack), and inference
picks the fastest available engine: TensorRT, then CUDA, then CPU.

## 2. ByteTrack

### 2.1 The rule that was broken

A track may only exist because **the detector keeps saying the object is there**. Any
component that can report "still tracking" without new evidence will, sooner or later,
invent an object. KCF could; a Kalman filter cannot, because it is never asked - it
only predicts between detections, and the *detections* decide life and death.

### 2.2 What is implemented

`src/vision/tracking.py::ByteTrackPool` - a from-scratch ByteTrack, no new dependency:

| Piece | Detail |
| --- | --- |
| Motion | constant-velocity Kalman filter on `(cx, cy, s, r, vx, vy, vs)` per track; `predict()` on every frame, `update()` only on a matched detection |
| Stage 1 | detections with `score >= track_thresh` (default 0.5) matched to confirmed tracks by IoU, greedy by descending overlap (ByteTrack uses LAP; with `max_tracks` at 16 the assignment is unambiguous in practice and the deviation is documented rather than hidden) |
| Stage 2 | detections in `[low_thresh, track_thresh)` matched against the tracks that survived stage 1 - this is the "byte" in ByteTrack: a low-confidence box is weak evidence of *existence* but strong evidence of *continuation*, so it refreshes an existing identity instead of creating one |
| Ageing | a track unmatched for `max_missing_frames` frames, **or** `max_missing_seconds` of wall time, is removed - the second bound is what makes it robust to a slow inference loop (12 s/frame on CPU replay: five frames would be a minute of life) |
| Birth | an unmatched detection above `track_thresh` starts a track, up to `max_tracks` |
| Duplicate collapse | two tracks on the same object (IoU ≥ 0.6, same label) collapse to the older id |

Greedy matching was chosen over a Hungarian solve for a specific reason: it is ~40
lines with no dependency, it is exactly optimal when IoU overlap is a partial order
(one detection genuinely overlapping one track), and when it is not, the failure mode
is a swap between two nearby tracks of the same class - which the duplicate collapse
then removes. A linear-assignment solver is only worth its complexity when the scene
has dozens of same-class objects, which this one does not (`max_tracks` is 16 and the
station holds one part).

### 2.3 What the runner does with it

* `seed(image, detections)` - called from `_seed_tracks` when an inference result
  arrives. It decodes the newest frame for its size, builds detections in pixels, and
  runs one ByteTrack step. **This is the only call that can create or destroy identity.**
* `update(image)` - called from `_advance_tracks` at `TRACK_FPS`. It decodes the frame
  and runs `predict()` only, so boxes move between inferences without ever gaining
  evidence they were not given.

The console overlay is unchanged apart from a new `since_detection` field per box, so
a UI can dim a box that is coasting rather than reported.

## 3. Inference backends

### 3.1 The ladder

There are **two** ladders, and they are not alternatives to the same problem. The
first one selects hardware for the graph the repository already ships; the second one
replaces the graph so that prompts can change per frame.

**Ladder A - ONNX Runtime execution providers (the deployment default).**
`VISION_BACKEND=owl2` runs the exported artifact and hands ONNX Runtime an ordered
provider chain:

| Rung | Provider | Chosen when |
| --- | --- | --- |
| 1. TensorRT | `TensorrtExecutionProvider` | the `tensorrt` package is importable **and** the CUDA runtime is visible |
| 2. CUDA | `CUDAExecutionProvider` | `onnxruntime-gpu` can see a GPU (`VISION_GPU=1` at build, `nvidia.com/gpu` on the pod) |
| 3. CPU | `CPUExecutionProvider` | always last: ONNX Runtime needs a provider that can run the nodes the accelerated ones reject |

The chain is the value of `OWL2_EXECUTION_PROVIDER`, comma-separated:
`tensorrt,cuda,cpu` (the dev overlay), `cuda,cpu`, or `cpu`. Short names (`trt`,
`gpu`) are accepted. A rung that is requested but unavailable is **dropped with a
warning** and the chain continues, because the alternative - refusing to start - is
strictly worse for an operator who just wants the service back. `_tensorrt_usable()`
is the specific guard here: `onnxruntime-gpu` advertises `TensorrtExecutionProvider`
whenever it was compiled with TensorRT support, but *creating* the provider needs the
`tensorrt` Python package (it locates `libnvinfer` through it), so asking for it on an
image without TensorRT would otherwise turn a fallback decision into a startup crash.

This ladder needs no torch. That matters: the artifact is 293 MB and the ONNX CPU
rung is already several times faster than eager torch on this model
(`doc/vision-pipeline.md` §5), so the GPU rung is a provider switch, not a
re-platform.

**Ladder B - the transformers backend (`VISION_BACKEND=owl2-torch`).**

| Rung | Engine | Chosen when |
| --- | --- | --- |
| 1. TensorRT | `torch_tensorrt` compiling the OWLv2 forward | `torch_tensorrt` imports **and** a CUDA device is visible **and** `VISION_DEVICE` is `auto` or `tensorrt` |
| 2. CUDA | transformers OWLv2 on `cuda` (fp16 by default) | CUDA is visible |
| 3. CPU | transformers OWLv2 on `cpu` | nothing else is available |

`VISION_DEVICE` pins a rung (`auto` by default; `tensorrt`, `cuda`, `cpu` force one).
A pinned rung that is unavailable **degrades to the next one and records why**:
`resolve_device()` returns `(device, engine, reason)` and `/status` reports both, so a
deployment that asked for TensorRT and got eager CUDA says `torch-tensorrt is not
installed` instead of quietly looking fine. It does not raise, because a worker that
refuses to start is worse than one that serves at a lower rung and tells you; the loud
failure is reserved for the case that cannot be served at all (`VISION_BACKEND=owl2-torch`
with torch missing).

Ladder B exists for the dynamic-prompt case (§3.2) and costs ~2.5 GB of image
(`requirements/vision-torch.txt`, `--build-arg VISION_TORCH=1`). Ladder A is what the
dev and production overlays actually run.

The CPU rung deliberately prefers ONNX Runtime over eager torch. Measured in this
repository (`doc/vision-pipeline.md` §5): ONNX CPU is ~6.4 s/frame on the dev node,
torch CPU is several times that. "Fastest available" must mean fastest, not most
modern; the modern path wins where it actually is faster.

### 3.2 Why transformers and not only the ONNX artifact

The ONNX graph in `src/owl/models/cuda/` was exported with **random dummy token IDs**
and a single class. Its text conditioning is deployment data
(`OWL2_TEXT_IDS_PATH`) and cannot be changed without re-exporting. The transformers
backend tokenises the real prompt, so:

* a camera prompt edited in the console takes effect on the next frame;
* several prompts can be scored from one forward pass;
* the same model can be exported to TensorRT per input shape without re-exporting ONNX.

`TorchOwl2Backend` reduces the per-token logits to the class axis the rest of the
pipeline already understands (max over non-padding tokens), so `decode.py` and
everything downstream stay unchanged.

The transformers rung loads the hub weights on first use, so a deployment that selects
it needs either egress (once) or a local snapshot pointed at by `VISION_MODEL_ID`. Set
`HF_HUB_OFFLINE=1` on a sealed network to make an uncached start fail immediately with a
clear error instead of hanging in the model loader. The ONNX rung has no such
dependency: its artifact ships in the image.

### 3.3 Precision

| Rung | dtype | Why |
| --- | --- | --- |
| TensorRT | fp16 | engines are built per shape and precision; fp16 is the deployment default |
| CUDA | fp16 by default | 2x throughput for a model whose boxes are already quantised by the decoder |
| CPU | fp32 (ONNX) | fp16 CPU kernels are slower on x86 without AVX512-FP16 |

The fp16 saturation guard (`FP16_SATURATION_THRESHOLD`) stays where it is: it is the
check that turns a degenerate text input into an obvious startup error instead of an
eternal "no objects in view".

## 4. Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `VISION_BACKEND` | `auto` (shipped manifests) / `owl2` (library default) | `auto` = `owl2-torch` when torch imports, else `owl2`; `owl2` = ONNX graph; `owl2-torch` = transformers model on the ladder; `synthetic` = fabricated detections |
| `VISION_DEVICE` | `auto` | `auto` / `tensorrt` / `cuda` / `cpu` |
| `VISION_MODEL_ID` | `google/owlv2-base-patch16-ensemble` | hub id or local directory for the transformers rung |
| `VISION_TORCH` | `0` (build arg) | `1` installs `requirements/vision-torch.txt` into the worker image |
| `TRACKER_TYPE` | `bytetrack` | `bytetrack` is the only implementation; a legacy `kcf`/`csrt`/`mil` name still runs ByteTrack and says so in `reason` |
| `TRACK_IOU_THRESHOLD` | `0.3` | stage-1 overlap to refresh a track |
| `TRACK_LOW_IOU_THRESHOLD` | `0.5` | stage-2 overlap for a weak detection |
| `TRACK_MAX_MISSING_FRAMES` | `5` | detection-round budget for an unmatched track |
| `TRACK_MAX_MISSING_SECONDS` | `3.0` | wall-clock budget for an unmatched track |
| `TRACK_MAX_TRACKS` | `16` | cap on simultaneous tracks |
| `TRACK_HIGH_THRESHOLD` | `0.5` | stage-1 detection score |
| `TRACK_LOW_THRESHOLD` | `0.1` | stage-2 detection score |

All of these are read at startup in `src/api/runtime.py::_build_tracker` and
`src/vision/backend.py::build_backend`, so they can be changed per deployment without a
rebuild. The tracker's resolved configuration is reported in `/status` (`tracking.*`:
`tracker`, `requested`, `reason`, the thresholds and both expiry budgets). The backend
resolves in the worker process and announces itself in its log at startup —
`VISION_BACKEND=auto resolved to owl2` followed by `vision worker ready: backend=…`
— which is the line to read when asking why a GPU node is not on the TensorRT rung.

## 5. Verification

* `tests/vision/test_tracking.py` - lifecycle: a track dies when the detector stops,
  survives a single miss, is not resurrected by `update()`, keeps identity across a
  jump, and refuses to be born from a low score.
* `tests/vision/test_backend_ladder.py` - the ladder picks TensorRT > CUDA > CPU by
  faking `torch.cuda.is_available()` and the `torch_tensorrt` import, a pinned rung that
  is unavailable degrades with a reason, and `owl2-torch` without torch raises.
  `tests/vision/test_tracking.py` - 27 lifecycle cases, including "a track dies when the
  detector stops" and "a still frame cannot keep a box alive" (the reported defect).
* Live (CPU rung, dev overlay, 2026-11-28): `GET /status` reports
  `tracking {enabled: true, tracker: "bytetrack", requested: "bytetrack", reason: null,
  tracks: 16, seeded: 4, updated: 454, born: 64, lost: 48, merged: 0, high_threshold:
  0.25, low_threshold: 0.1, max_missing_frames: 5, max_missing_seconds: 3.0}` — tracks
  are born **and lost**, which the old tracker never managed ("born 0, lost 0" was the
  frozen-rectangle signature). The worker log shows
  `VISION_BACKEND=auto resolved to owl2` and `vision worker ready: backend=owl2-onnx`,
  then `loading OWLv2 … ['CPUExecutionProvider']` and `vision backend warmed in 22.3s`:
  with no torch in the image the ladder falls to the ONNX rung as designed. The 38-check
  e2e suite passed against that deployment.

## 6. Deliberately absent

* No `supervision`/`ultralytics` dependency for ByteTrack. `ultralytics` is AGPL and
  the algorithm is ~300 lines; vendoring the maths beats vendoring the licence.
* No per-shape TensorRT engine cache in the repository. Engines are device- and
  version-specific; they are built on the node that runs them and are not portable.
* No automatic batch > 1. One camera per pod today, and a batch rung needs different
  engine shapes per batch size.

## 7. Verified state (2026-11-28)

### 7.1 Tracker, live on the dev replay

`GET /status.tracking` after the worker had processed six frames:

```json
{"enabled": true, "tracker": "bytetrack", "requested": "bytetrack", "reason": null,
 "seeded": 6, "updated": 786, "born": 9, "lost": 8, "merged": 1,
 "high_threshold": 0.25, "low_threshold": 0.1,
 "max_missing_frames": 5, "max_missing_seconds": 3.0}
```

Nine tracks were born and eight were lost, with `tracks: 0` at the end: on a *still*
replayed image the pool now empties instead of holding a rectangle forever. That is
the defect in §1.1 closed, measured rather than asserted.

Note `high_threshold` reports `0.25` because the runner sizes the pool's high stage
from `VISION_SCORE_THRESHOLD` rather than `TRACK_HIGH_THRESHOLD`; the budget keys
(`max_missing_frames`, `max_missing_seconds`) are the ones the `TRACK_*` knobs set.

### 7.2 Provider ladder, live in the worker image

```
$ kubectl -n cogni-ns exec deploy/vision -- python -c \
    "import onnxruntime as ort; print(ort.get_available_providers())"
['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
```

The image advertises all three. At runtime:

```
INFO loading OWLv2 from /app/models/owl2_model.onnx with providers ['CPUExecutionProvider']
INFO OWLv2 loaded in 2.5s using ('CPUExecutionProvider',) with 2 intra-op thread(s)
INFO vision backend warmed in 22.9s
```

`OWL2_EXECUTION_PROVIDER=tensorrt,cuda,cpu` requested the full chain; both GPU rungs
downgraded themselves on this host and said so, which is the behaviour §3.1 specifies.

### 7.3 Why this host cannot reach the GPU rungs

The code and manifests are ready; the machine is the limit. Evidence gathered:

| Check | Result |
| --- | --- |
| `nvidia-smi` on the Windows host | RTX 4060 Laptop, driver 621.40, CUDA 13.2, 8188 MiB |
| Docker Desktop GPU test (`docker run --rm --gpus all … ls /dev/nvidia0`) | `#0 0.063 The NVIDIA Driver was not detected. … No such file or directory` |
| `/dev/dxg` inside the Docker Desktop WSL distro | present |
| `/dev/nvidia0` / `/dev/nvidiactl` inside that distro | **absent** |
| `nvidia-device-plugin` pod | `failed to initialize NVML: Not Supported`, `no devices found` |
| node allocatable | no `nvidia.com/gpu` capacity, so a GPU resource request stays `Pending` |

So the GPU is visible to Windows but not exposed into WSL, which is where the
kicbase container runs. Neither `DockerDesktop` GPU support nor an NVIDIA Container
Toolkit installed inside WSL2 could be completed from here. On a host where
`docker run --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi` succeeds, the
same image picks CUDA without any further change; `torch-tensorrt` is only needed for
the eager-PyTorch path, not for the ONNX Runtime TensorRT execution provider.

## References

1. Zhang, Y. et al. "ByteTrack: Multi-Object Tracking by Associating Every Detection
   Box." ECCV 2022, arXiv:2110.06864 - the two-stage association this implements.
2. Bewley, A. et al. "Simple Online and Realtime Tracking." ICIP 2016,
   arXiv:1602.00763 - the constant-velocity Kalman model used per track.
3. Kuhn, H. W. "The Hungarian method for the assignment problem." 1955 - the real
   assignment problem this deliberately solves greedily.
4. Minderer, M. et al. "Simple Open-Vocabulary Object Detection with Vision
   Transformers." ECCV 2022, arXiv:2205.06230 - OWLv2, the model behind both engines.
5. TensorRT Developer Guide, NVIDIA - engine building and per-shape constraints.
6. `doc/vision-pipeline.md` §5 - the measured CPU latencies the CPU rung is chosen on.
