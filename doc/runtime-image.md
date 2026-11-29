# The inference runtime image: why it is wheels, not a vendor base image

Status: decided 2026-11-29. Applies to `src/vision/Dockerfile.worker` and
`requirements/vision-{gpu,trt,torch}.txt`. Read this before changing the worker's base image.

## 1. The question

The worker is `python:3.11-slim` with `onnxruntime-gpu` and NVIDIA's CUDA/cuDNN wheels
installed on top. The Stage 4 tasklist asked for the opposite: base the worker on a
**vendor-verified runtime image** (an ONNX Runtime GPU or TensorRT container) instead of
pip-installing a runtime "and hoping it matches the hardware".

That is the right instinct — the failure mode it names is real: `onnxruntime-gpu` without a
matching CUDA/cuDNN does not error, it silently publishes `CPUExecutionProvider` and serves at
9.5 s/frame while looking healthy. What follows is the measured evaluation rather than the
instinct, because every vendor container that could fix it turned out to be unusable here.

## 2. Candidate evaluation

| Candidate | Pullable | Verdict |
| --- | --- | --- |
| `mcr.microsoft.com/azureml/onnxruntime:latest-cuda` | yes | **Unusable** — CUDA 10.2, frozen in 2021 |
| `nvcr.io/nvidia/onnxruntime:24.08-py3` | no | **Unavailable** — NGC requires a credential |
| `nvidia/cuda:12.x-cudnn*-runtime-ubuntu22.04` | yes | **Rejected** — ships Python 3.10, not 3.11 |
| `python:3.11-slim` + NVIDIA wheels | yes | **Chosen** |

### 2.1 `mcr.microsoft.com/azureml/onnxruntime:latest-cuda` — right shape, 2020 contents

The manifest resolves (10 layers, 1,327 MB compressed), so it looks like exactly the thing to
use. Its config blob, fetched from the registry on 2026-11-29, says otherwise:

```
CUDA_VERSION=10.2.89
CUDA_PKG_VERSION=10-2=10.2.89-1
CUDNN_VERSION=8.2.0.53
NVIDIA_REQUIRE_CUDA=cuda>=10.2 brand=tesla,driver>=396,driver<397 ...
```
```
"com.nvidia.cudnn.version": "8.2.0.53"
"maintainer": "NVIDIA CORPORATION <cudatools@nvidia.com>"
```

The tag list for the repository confirms it is frozen:

```
... v1.5.4-cuda10.2-cudnn8, v1.6.0, v1.6.0-cuda10.2-cudnn8,
v1.7.0, v1.7.0-cuda10.2-cudnn8, v1.7.0-openvino-2021.2.200
```

CUDA 10.2 cannot run on the target GPU: the RTX 4060 is Ada (sm_89) and needs CUDA 11.8 or
newer — 10.2 predates the architecture by three generations. A worker built on this image
would either refuse to load the CUDA provider or fail at kernel launch, and it would carry a
2021 ONNX Runtime. The Azure ML ONNX Runtime images were last published around ORT 1.7 and were
never ported to new CUDA.

### 2.2 `nvcr.io/nvidia/onnxruntime:24.08-py3` — the right thing, behind a login

```
$ docker manifest inspect nvcr.io/nvidia/onnxruntime:24.08-py3
denied: requested access to the resource is denied
unauthorized: authentication required
```

NVIDIA NGC containers require an NGC API key. A target machine — a single industrial server,
possibly with no outbound access at all (`doc/operator-console.md`, `-Offline`) — cannot
authenticate, so an image built on an NGC base cannot be rebuilt there. Adding a credential to
the build is a supply-chain and operations cost that buys nothing until a build machine with
egress exists. **This is the one candidate that would change the decision if it were reachable**
(see §7).

### 2.3 `nvidia/cuda:*-runtime-ubuntu22.04` — vendor-verified, wrong interpreter

`docker manifest inspect` resolves it, and it is the vendor's own CUDA/cuDNN userspace. But the
project pins **Python 3.11.9** (`.venv`, `AGENTS.md`), and Ubuntu 22.04 ships 3.10 (24.04 ships
3.12). Using it means either a deadsnakes PPA inside the image (network at build time, a second
interpreter to keep aligned) or a multi-stage copy of `/usr/local/lib/python3.11` out of
`python:3.11-slim` into an Ubuntu base — a fragile layering trick for libraries we can install
as wheels.

### 2.4 Chosen: NVIDIA wheels on the pinned interpreter

`requirements/vision-gpu.txt` installs NVIDIA's own CUDA 12 / cuDNN 9 wheels:

```
nvidia-cuda-runtime-cu12==12.4.*
nvidia-cuda-nvrtc-cu12==12.4.*
nvidia-cublas-cu12==12.4.*
nvidia-cudnn-cu12==9.*
```

These are built and published by NVIDIA, version-locked to the CUDA minor that
`onnxruntime-gpu==1.24.4` was compiled against, and — unlike a base image — they install into
the same `site-packages` as the interpreter we already pin. `VISION_TRT=1` adds
`requirements/vision-trt.txt` (NVIDIA's TensorRT wheels, same arrangement).

The honest summary: the runtime binaries still come from the vendor; only the *delivery
mechanism* is pip instead of a container. What a container would add on top — a known-good
combination tested by the vendor — this project pins explicitly instead, in one file, with the
versions in `requirements/`.

## 3. The version matrix

| Component | Source | Pinned | Requirement |
| --- | --- | --- | --- |
| Python | `python:3.11-slim` | 3.11 | project pin, `AGENTS.md` |
| ONNX Runtime | `onnxruntime-gpu` wheel | 1.24.4 | — |
| CUDA runtime | `nvidia-cuda-runtime-cu12` | 12.4.* | must match the ORT build's CUDA major |
| cuBLAS | `nvidia-cublas-cu12` | 12.4.* | CUDA EP matrix ops |
| cuDNN | `nvidia-cudnn-cu12` | 9.* | ORT 1.24 is built against cuDNN 9 |
| TensorRT (opt-in) | `requirements/vision-trt.txt` | as pinned | `TensorrtExecutionProvider` |
| Model | image (`VISION_MODEL=1`) | 307,659,194 B | `doc/model-image.md` |

The CUDA **driver** is never in the image: it comes from the host through the container
runtime's NVIDIA integration, and that is the one thing an image cannot supply. This is why the
GPU could not be exercised on the development laptop even with a correct image —
Docker Desktop's WSL distro exposes no `/dev/nvidia*`, the NVIDIA device plugin reports
`failed to initialize NVML: Not Supported`, and the node advertises no `nvidia.com/gpu`
(`doc/tracking-and-backends.md` §7.3).

## 4. What the image carries per variant

| Build | Extra contents | Measured size |
| --- | --- | --- |
| default (`VISION_MODEL=1`) | model + `text_queries.json` | 3.52 GB |
| `VISION_GPU=1` | + CUDA 12 / cuDNN 9 wheels | +≈1.2 GB |
| `VISION_TRT=1` | + TensorRT runtime wheels | +≈1.0 GB |
| `VISION_TORCH=1` | + torch/torchvision | +≈2.5 GB |

Layers are ordered so toggling any one of them does not invalidate the expensive
`pip install -r requirements/vision.txt` layer above (`src/vision/Dockerfile.worker`).

## 5. What is verified, and what is not

Verified:

- `onnxruntime.get_available_providers()` inside a `VISION_GPU=1` build returns
  `['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']` — the wheels
  are sufficient for the EP to *load*, which is the precise failure the tasklist worried about.
- The worker then selects `CPUExecutionProvider` on a host with no visible GPU, and logs why,
  rather than crashing (`doc/tracking-and-backends.md` §7).
- The CPU rung serves the pipeline: 38/38 e2e checks, ~12 s/frame on this laptop.

Not verified, because no GPU is reachable from this machine:

- Actual CUDA latency on the target card. The expectation is 5-10× over `9.5 s/frame`, but it is
  an expectation, not a measurement.
- A TensorRT engine build (it also pins to one GPU/driver/TensorRT triple).

## 6. Verifying on the target machine

```bash
# 1. The runtime sees the GPU at all (this is the host's job, not the image's).
docker run --rm --gpus all --entrypoint python industrial-cognition/vision:dev \
  -c "import onnxruntime as o; print(o.get_available_providers())"

# 2. The service agrees, and says which rung it took.
kubectl -n cogni-ns exec deploy/vision -- python -c \
  "import json,urllib.request; print(json.load(urllib.request.urlopen('http://127.0.0.1:9100/health')))"
kubectl -n cogni-ns logs deploy/vision | Select-String "loading OWLv2|provider|engine"
```

`/status` reports `vision.backend`/`device`/`engine` from the worker's own status block, so the
answer to "did it actually use the GPU" is a field, not an inference.

## 7. What would change the decision

1. **An NGC credential and a build host with egress.** Then `nvcr.io/nvidia/onnxruntime` becomes
   the better base: vendor-tested CUDA + cuDNN + TensorRT + ORT in one tag.
2. **A vendor image with Python 3.11 and CUDA 12.** None exists today among the images this
   project can pull anonymously.
3. **A registry mirror inside the plant.** It makes the current approach unnecessary rather than
   better: the same image, built once, delivered by pull (item 13a in `doc/tasklist.md`).

## 8. References

- Azure ML ONNX Runtime container tags: <https://mcr.microsoft.com/v2/azureml/onnxruntime/tags/list>
- NGC ONNX Runtime container: <https://catalog.ngc.nvidia.com/orgs/nvidia/containers/onnxruntime>
- ONNX Runtime CUDA EP requirements: <https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html>
- NVIDIA CUDA wheels on PyPI: <https://pypi.org/project/nvidia-cudnn-cu12/>
- `doc/tracking-and-backends.md` §3 — the device ladder this image feeds.
- `doc/model-image.md` — why the model is in the image.
