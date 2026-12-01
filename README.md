[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![MIT License][license-shield]][license-url]
[![LinkedIn][linkedin-shield]][linkedin-url]

<!-- PROJECT LOGO -->
<br />
<p align="center">
  <a href="https://github.com/rusoil-software/industrial-cognition">
    <img src="images/logo.png" alt="Logo" width="80" height="80">
  </a>

  <h3 align="center">Industrial Cognition AI System</h3>

  <p align="center">
    A Project Blueprint for Autonomous Vision and Robotics
    <br />
    <a href="https://github.com/rusoil-software/industrial-cognition/wiki"><strong>Explore the docs »</strong></a>
    <br />
    <br />
    <a href="https://github.com/rusoil-software/industrial-cognition/issues">Report Bug</a>
    ·
    <a href="https://github.com/rusoil-software/industrial-cognition/issues">Request Feature</a>
  </p>
</p>

<!-- TABLE OF CONTENTS -->
<details open="open">
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgements">Acknowledgements</a></li>
  </ol>
</details>

# Industrial Cognition AI System

<!-- ABOUT THE PROJECT -->
## About The Project

![MVM Dashboard view](https://github.com/rusoil-software/industrial-cognition/tree/master/images/screenshot.png "MVM Dashboard")

### Project Overview

This project implements a high-throughput, industrial-grade computer vision system utilizing a modern, decoupled *
*Microservices Architecture** to perform **Open-World Localization Vision Transformer (OWLv2)** recognition from
multiple real-time industrial cameras.
It's goal is to create an autonomous, real-time system that uses computer vision to detect and locate specific components (metal sheets, parts) in a physical workspace, and then reliably issues corrective/directive commands to a physical robot controller.

## Architectural Overview (Layered Design)

The system adheres to a strict **Layered Architecture** to maximize resilience and maintainability.

![This picture contains the Machine Vision Module internal structure which is a Kubernetes‑based video analytics pipeline with eight layers: Cameras – Six IP cameras stream 1080p H.264 video over RTSP. FFMPEG Pods – One pod per camera decodes the stream into raw frames. FastAPI Service – A load‑balanced API validates incoming frames and publishes work messages. MinIO Storage – Three‑node S3‑compatible cluster storing frames and inference results. RabbitMQ – Three‑node message broker with priority queues, results queue, and dead‑letter queue. Inference Workers – Four GPU pods running ONNX Runtime, consuming messages and writing results. Results Workers – Two CPU pods performing tracking, post‑processing, and alerting. Observability – Prometheus, Loki, and Grafana for metrics, logs, and dashboards. Supporting components include Kubernetes control‑plane services, CPU and GPU node pools, persistent volumes, autoscaling rules based on CPU/GPU load and queue depth, and network policies restricting traffic to RTSP, AMQP, and HTTPS.](https://github.com/rusoil-software/industrial-cognition/tree/master/images/architecture.png "MVM Architecture")

**Flow:** Data flows from the physical world $\rightarrow$ Camera Service $\rightarrow$ Vision Service $\rightarrow$ Robot Interface $\rightarrow$ Physical Robot.

**Layers:**

Here are main layers of the MVM (Machine Vision Module):

1. **Presentation (FastAPI API):** Provides a modern, websocket-driven control panel for monitoring and control.
2. **Service Layer (Orchestrator):** The main API handles state management, error recovery, and coordinating calls between specialized domain services.
3. **Domain Services:**
    * **Camera Service:** Manages all physical I/O, abstracting the complexity of video streaming via **FFmpeg/GStreamer**.
    * **Vision Service:** Executes the heavy computational lifting using **OpenCV** and **ONNX Runtime** models (e.g., OWLv2).
    * **Robot Interface:** Handles the low-level physical communication, strictly adhering to **Modbus/RS-485** protocols.
4. **Data Layer:** Uses **SQLAlchemy/PostgreSQL** for durable storage of metadata and historical results.

## Key Protocols & Constraints

* **Communication Protocol:** Physical robot control can use **binary Modbus over RS-485** or direct TCP/IP connection to MVM stream of JSON data (API key configuration required).
* **Streaming:** All real-time video streams are managed via **FFmpeg/GStreamer** pipelines to ensure performance consistency.
* **Deployment:** containerized and orchestrated using **Kubernetes (K8s)** for high availability and horizontal scaling.

## Core Functionality & Goals

* **Goal:** To autonomously detect, locate, and classify specific parts in an industrial setting with extreme
  reliability.
* **Performance Target:** A primary operational goal is achieving **60 FPS** total throughput, requiring sub-200ms
  end-to-end inference latency.
* **Scope Lock:** The current focus is narrowed to a **single robot arm** interacting with a defined work area,
  demanding precise kinematic control and coordinate mapping.

**Architecture & Technology Stack (The "How"):**
The system is designed for **maximum operational resilience** using a robust, asynchronous pipeline pattern:

1. **Ingestion:** Raw streams are captured via **RTSP cameras** and pre-processed using **FFmpeg** into a standardized
   format.
2. **Orchestration:** A **FastAPI** gateway accepts streams, which are queued into a **RabbitMQ** message broker.
3. **Processing:** Dedicated **Inference Workers** (running on **GPU-accelerated Kubernetes pods**) consume messages,
   run the OWLv2 model via **ONNX Runtime**, and determine object locations.
4. **Persistence:** All raw frames, processed results, and metadata are stored in **MinIO** (S3-compatible object
   storage).
5. **Monitoring:** A comprehensive **Observability Stack** (Prometheus, Loki, Grafana) tracks system health, worker
   load, and data throughput for proactive failure detection.

**Key Technical Constraints & Focus Areas:**

* **Hardware Dependence:** Requires **NVIDIA GPUs** (e.g., RTX 5060 Ti) to meet latency targets.
* **Physical Grounding:** All generated coordinates must be relative to a physically defined coordinate system anchored
  by the camera's **3000mm height** and **45-degree viewing angle**.
* **Failure Handling:** The system must explicitly report and handle diagnostic states like `NO_TARGET`, `OUT_OF_REACH`,
  and `HUMAN_ON_SITE`.

**In essence, the project is building a scalable, highly reliable, real-time, closed-loop vision system designed for
industrial automation, with a clear mandate to favor resilient, decoupled architecture over initial simplicity.**

### Built With

* [Kubernetes](https://kubernetes.io)
* [Docker](https://docker.com)
* [FFMPEG](https://ffmpeg.org/)
* [RTSP](https://en.wikipedia.org/wiki/Real-Time_Streaming_Protocol)
* [Modbus](https://modbus.org)
* [FastAPI](https://fastapi.tiangolo.com/)
* [PostgreSQL](https://www.postgresql.org/)
* [RabbitMQ](https://rabbitmq.com)
* [Celery](https://docs.celeryq.dev/en/v5.4.0/getting-started/backends-and-brokers/rabbitmq.html)
* [Redis](https://redis.io)
* [MinIO](https://min.io)
* [NVIDIA RTX](https://www.nvidia.com/en-us/geforce/rtx/)
* [Loki](https://github.com/grafana/loki)
* [Alloy](https://github.com/grafana/alloy)
* [Prometheus](https://prometheus.io)
* [Grafana](https://grafana.com)

<!-- GETTING STARTED -->
## Getting Started

Follow the steps in [Onboarding](https://github.com/rusoil-software/industrial-cognition/tree/master/) docs for new team members to get the entire stack running locally for development.

### Prerequisites

#### Hardware Requirements

##### Minimum Requirements

* **CPU**: Intel Core i7 or equivalent (8 cores, 16 threads)
* **GPU**: NVIDIA GTX 1660 or equivalent (6GB VRAM) * optional but recommended
* **RAM**: 16GB DDR4
* **Storage**: 512GB SSD (for OS, application, and database)
* **Camera Interface**: Compatible with industrial camera (GigE Vision, USB3 Vision, or Camera Link)
* **Network**: Gigabit Ethernet
* 60 FPS 2K *Industrial Camera* with Gigabit Ethernet connectior

##### Recommended Requirements

* **CPU**: Intel Xeon or AMD Ryzen 9 (16+ cores)
* **GPU**: NVIDIA RTX 3070 or equivalent (8GB+ VRAM)
* **RAM**: 32GB DDR4
* **Storage**: 1TB NVMe SSD
* **Camera Interface**: Dedicated frame grabber card if required by camera
* **Network**: 10GbE capable
* 60 FPS 4K *Industrial Camera* with Gigabit Ethernet connectior

### Software Requirements

* *Kubernetes*
* *Docker*
* *Ubuntu Server* or another apt-compatible distributive.

### Installation

1. Clone the repo

   ```sh
   git clone https://github.com/rusoil-software/industrial-cognition.git
   ```

2. Go into the directory of the project

   ```sh
   cd industrial-cognition
   ```

3. Run deployment script

   ```sh
   sh install.sh
   ```

   The installer also **generates `k8s/base/secrets.env` with random credentials** if it does not
   exist yet (the real file is git-ignored; `k8s/base/secrets.env.example` is the template). If you
   deploy with `kubectl apply -k` instead, create that file yourself first — see
   [Kubernetes Deployment](#kubernetes-deployment).

4. Wait until installation and deployment is finished

5. Go to `your-server-public-ip/dashboard` (with deployment via reverse proxy) or `localhost:8080/dashboard` (for development on local machine) to see the MVM Web App

6. Follow initial setup instructions within the MVM App

### Kubernetes Deployment

> [!IMPORTANT]
> **Generate your own credentials before the first deploy.**
> `k8s/base/secrets.env` is **git-ignored** — the tracked file is `k8s/base/secrets.env.example`.
> Copy it and replace every value:
>
> ```sh
> cp k8s/base/secrets.env.example k8s/base/secrets.env
> # then edit every password and token:
> #   POSTGRES_PASSWORD, RABBITMQ_DEFAULT_PASS, RABBITMQ_ERLANG_COOKIE, REDIS_PASSWORD,
> #   MINIO_ACCESS_KEY, MINIO_SECRET_KEY, GRAFANA_ADMIN_PASSWORD, AUTH_TOKEN, JWT_SECRET
> ```
>
> `install.sh` / `install.ps1` do this automatically with random values on a fresh checkout; the
> manual step is only needed when applying the manifests by hand. Without the file, `kubectl apply
> -k` fails while rendering:
>
> ```
> loading KV pairs: env source files: [secrets.env]: evalsymlink failure on '.../k8s/base/secrets.env'
> ```
>
> * `AUTH_TOKEN` is the token the operator types to open the console (it is exchanged for a short
>   lived session cookie). Treat it as a password, and set `JWT_SECRET` to something different and
>   random — both are in the same Secret.
> * **Do not rotate `POSTGRES_PASSWORD` in this file alone on an existing cluster.** The password
>   inside the database does not change with it, so the pods simply stop connecting. Rotation is an
>   operator action that moves both sides at once; see [`doc/k8s.md`](doc/k8s.md) §5.
> * For an on-premise deployment with no internet access, the TLS certificate comes from a local
>   internal CA: `scripts/tls-selfsigned.sh` (POSIX) or `scripts/tls-selfsigned.ps1` (Windows). No
>   public certificate authority is involved.

`install.sh` (Linux/macOS) and `install.ps1` (Windows) deploy the whole stack to a local
Kubernetes cluster — minikube — including image builds, the model volume, the database migration
and the operator console. On Windows, `./console.cmd` is the day-to-day command: it restores
Docker and minikube when they have been switched off and re-deploys from the images already on
the machine, without downloading anything; only `./install.cmd` builds. Production and staging
use the same manifests through the Kustomize overlays in [`k8s/`](k8s):

> [!WARNING]
> **`-Recreate` deletes the cluster *and its data*.** `minikube delete` takes the node's
> volumes with it — the database, the object store, the message bus, and the ~300 MB model
> cache. Both scripts now refuse to run it while any volume is in use and print the backup
> commands instead; pass `-AllowDataLoss` (or `--allow-data-loss`) only once you have run
> them. Most reasons to reach for it — a bigger node, a stuck API server, a laptop that
> was asleep — are repaired by `./console.cmd` or `minikube start -n <N>` without deleting
> anything. See [`doc/k8s.md`](doc/k8s.md) §"`-Recreate` refuses to delete data".

```sh
# Preview exactly what will be created (no cluster changes)
kubectl kustomize k8s/overlays/prod | less

# Single-node / local cluster (single-server MinIO, no autoscaling, monitoring off)
./k8s/scripts/deploy.sh --overlay dev

# Full topology: 4-server MinIO, monitoring (Prometheus/Grafana/Loki/Alloy),
# GPU inference, edge device mounts, network segmentation
./k8s/scripts/deploy.sh --overlay prod --image-tag "$(git rev-parse --short HEAD)"

# Check the manifests without a cluster
./k8s/scripts/validate.sh
```

The full operating guide — resource map, configuration and secret contract, storage model, ingress/WebSocket
requirements, scaling, GPU scheduling, observability and a troubleshooting table — is
[`doc/k8s.md`](doc/k8s.md).

### Building the images: CPU, CUDA, TensorRT

There are two images: `industrial-cognition/api` (API + operator console + the dev
camera replay) and `industrial-cognition/vision` (the Celery worker that runs OWLv2).
Only the worker has optional accelerators; the default build is CPU-only and needs
nothing beyond Docker.

| Build | Worker image size | What the host needs |
| --- | --- | --- |
| default | ~1.3 GB | nothing — ONNX Runtime on `CPUExecutionProvider`, OWLv2 baked in |
| `VISION_MODEL=0` | ~1 GB | nothing — but the model must arrive from the `model-cache` claim |
| `VISION_GPU=1` | ~2.5 GB | NVIDIA driver + container runtime exposing `/dev/nvidia*` |
| `VISION_TRT=1` | +~1 GB | the above, plus a GPU whose driver matches the bundled TensorRT |
| `VISION_TORCH=1` | +~2.5 GB | Python-level PyTorch; only for `VISION_BACKEND=owl2-torch` |

`VISION_MODEL=1` (the default in both installers) copies
`src/owl/models/cuda/owl2_model.onnx` into the image at `/app/models`, so the worker
cannot start without the graph it needs. The artifact is git-ignored: build it with
`scripts/export_model.py` first, or set `VISION_MODEL=0` and mount the claim. Why the
default changed, and what it costs: [`doc/model-image.md`](doc/model-image.md).

`install.ps1` / `install.cmd` read these from the **environment**:

```powershell
# CPU only (the default): small image, serves on CPUExecutionProvider
.\install.cmd

# CUDA: installs the CUDA 12 / cuDNN 9 runtime wheels the onnxruntime-gpu build needs
$env:VISION_GPU = "1"; .\install.cmd

# TensorRT on top of CUDA: the fastest rung, and the most fragile
$env:VISION_GPU = "1"; $env:VISION_TRT = "1"; .\install.cmd

# PyTorch/transformers backend instead of the exported ONNX graph
$env:VISION_TORCH = "1"; .\install.cmd
```

On Linux/macOS the same switches are build-time variables of
[`k8s/scripts/build-images.sh`](k8s/scripts/build-images.sh):

```sh
VISION_GPU=1 VISION_TRT=1 ./k8s/scripts/build-images.sh --tag dev --load-minikube
```

By hand, they are plain Docker build arguments on
[`src/vision/Dockerfile.worker`](src/vision/Dockerfile.worker):

```sh
docker build --build-arg VISION_GPU=1 --build-arg VISION_TRT=1 \
             -f src/vision/Dockerfile.worker -t industrial-cognition/vision:dev .
```

There are two independent choices and it pays to keep them apart:

1. **Which engine the worker runs** — `VISION_BACKEND` (`auto`, `owl2` for the ONNX
   graph, `owl2-torch` for PyTorch) and `VISION_DEVICE` (`auto`, `tensorrt`, `cuda`,
   `cpu`). `auto` picks the fastest thing that actually loads.
2. **Which libraries the image contains** — the `VISION_*` build arguments above.
   Asking for TensorRT in an image built without `VISION_TRT=1` does not fail: the
   backend drops that rung, logs why, and serves on the next one. `GET /status` and
   the worker log always name the engine that ran, so "it's slower than expected" is
   never because of a silent CPU fallback.

For the ONNX path the provider chain is set with
`OWL2_EXECUTION_PROVIDER=tensorrt,cuda,cpu` (the base manifests already do this), and
each missing rung removes itself with a reason — see
[`doc/tracking-and-backends.md`](doc/tracking-and-backends.md) §3.

> [!NOTE]
> **The kernel is not the GPU.** Kubernetes also needs the driver exposed to the
> container runtime, or a `nvidia.com/gpu` request leaves the pod `Pending` forever.
> On a real GPU node add the device plugin (a `minikube addons enable
> nvidia-device-plugin` or the NVIDIA k8s-device-plugin DaemonSet), then apply the GPU
> request patch. On Docker Desktop for Windows the GPU is often visible to Windows but
> **not** to WSL2 — `docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi`
> is the one-line test; if it fails there, no Kubernetes configuration will fix it.

<!-- USAGE EXAMPLES -->
## Usage

For more examples, please refer to the [Documentation](https://github.com/rusoil-software/industrial-cognition/wiki)

### Reading what the system publishes to Modbus

Every tracked object is published as a **block of holding registers** starting at
`40100`: an 8-register header, then up to 8 records of 8 registers each from `40110`,
then a trigger at `40199` written last. The full contract — field by field, with the
CRC-free framing notes and the class table — is
[`doc/modbus-block.md`](doc/modbus-block.md). This is the short version.

Two switches decide whether anything moves at all, and they are independent:

* **Start/pause stream** (the robot panel, or `POST /robot/stream`) — whether frames are
  written to the controller. It starts **paused** after every restart. Start it when the
  controller is discovered or selected.
* **Arm/disarm** (`POST /robot/arm`) — whether the arm may act on a detection. It is
  never automatic and never survives a restart.

So a commissioning engineer can fill the PLC's view of the cell without letting the arm
move, and a controller on another subnet can be reached by typing its host and port
into the panel when discovery (which only sweeps the configured hosts) cannot find it.

The header says *which* frame the block describes, so a reader never has to trust the
records alone:

| Register | Field | Notes |
| --- | --- | --- |
| `40100` | `magic` | `0x4943` (`IC`). Refuse anything else. |
| `40101` | `version` | `2`. A v1 reader must refuse v2 data rather than misread it. |
| `40102` | `sequence` | `+1` per published frame; the same value twice means a stale block. |
| `40103` | `count` | Valid records, `0`…`8`. |
| `40104` | `flags` | bit 0 any record, bit 1 frame stale, bit 2 dry run. |
| `40105` | `camera_height_mm` | the height the millimetres were computed with. |
| `40106` | `floor_width_mm` | the visible floor width the projection assumed. |

Record `i` lives at `40110 + 8i`. All values are unsigned 16-bit, big-endian on the
wire: `class_id` (table in `doc/modbus-block.md` §3, `0x00FF` = unmapped),
`confidence × 10000`, `x_mm`, `y_mm` from the **top-left corner of the frame**,
`width_mm`, `height_mm`, `track_id` (`0` when the frame produced no track), and a
`flags` word (bit 0 valid, bit 1 inside the workspace, bit 2 stale detection). Slots
past `count` are zeroed on every write, so ignoring `count` cannot show a ghost.

Reading it from a PLC is three FC03 reads — header, records, trigger — then act only
when `magic`, `version` and a *new* `sequence` all check out. The image below is the
short form; the millimetre values assume the top-down camera geometry from
`PUT /settings/camera` (default 2.5 m, 60° horizontal field of view, ~2887 mm of
floor across the frame):

```text
FC03 40100 x8   -> 49 43 | 00 02 | seq | count | flags | height | floor | 0
FC03 40110 x64  -> record 0 .. record 7 (8 registers each, zero-padded)
FC03 40199 x1   -> 1 when the block above is complete
```

Two things surprise everyone the first time. First, the block is written **records,
then header, then trigger**, so a controller that polls only the trigger always sees a
consistent frame. Second, `x_mm`/`y_mm` are **not** the workspace coordinates the
2026-11 code used: they are distances across the floor from the frame's left and top
edges, computed from the camera height, so they stay correct when someone raises the
camera. Convert them to workspace coordinates with the offsets the cell needs.

The legacy pair at `40001`/`40003` is still written for a PLC built against the old
contract; the block is the contract to build against now.

## Development & Process Guide

The following files detail *how* to build and *how* to maintain the system:

* **`doc/workflow.md`**: Mandatory step-by-step guide for all feature development, emphasizing sequential workflow adherence.
* **`doc/conventions.md`**: Contains the hard rules (KISS, SRP, Modbus usage) that every line of code must follow.
* **`doc/tasklist.md`**: The master tracker for tracking all remaining development tasks.
* **`doc/k8s.md`**: The Kubernetes deployment model, operator runbook and manifest validation contract.
* **`doc/camera.md`**: Camera discovery, the camera registry, password handling and the sources panel.
* **`doc/modbus-block.md`**: The register contract a PLC program is written against — block layout, class ids, the geometry that turns boxes into millimetres and how to read the block.
* **`doc/robot-integration.md`**: Why the bridge sits where it does, the arming gates, discovery, and what the simulator is for.
* **`doc/detector-benchmark.md`**: How candidate detectors are compared - the station protocol, the CSV columns, the licences, and how to re-run it.

<!-- ROADMAP -->
## Roadmap

See the [open issues](https://github.com/rusoil-software/industrial-cognition/issues) for a list of proposed features (and known issues).

<!-- CONTRIBUTING -->
## Contributing

Contributions are what make the open source community such an amazing place to be learn, inspire, and create. Any contributions you make are **greatly appreciated**.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

<!-- LICENSE -->
## License

Distributed under the Apache 2 License. See [LICENSE](https://github.com/rusoil-software/industrial-cognition/blob/master/LICENSE) for more information.

<!-- CONTACT -->
## Contact

Konstantin Ustiuzhanin - [email](ustyuzhaninky@hotmail.com)

Project Link: [Industrial Cognition](https://github.com/rusoil-software/industrial-cognition)

<!-- ACKNOWLEDGEMENTS -->
## Acknowledgements

* [Kubernetes](https://kubernetes.io)
* [Docker](https://docker.com)
* [FFMPEG](https://ffmpeg.org/)
* [Modbus](https://modbus.org)
* [FastAPI](https://fastapi.tiangolo.com/)
* [PostgreSQL](https://www.postgresql.org/)
* [RabbitMQ](https://rabbitmq.com)
* [Celery](https://docs.celeryq.dev/en/v5.4.0/getting-started/backends-and-brokers/rabbitmq.html)
* [Redis](https://redis.io)
* [MinIO](https://min.io)
* [NVIDIA RTX](https://www.nvidia.com/en-us/geforce/rtx/)
* [Loki](https://github.com/grafana/loki)
* [Alloy](https://github.com/grafana/alloy)
* [Prometheus](https://prometheus.io)
* [Grafana](https://grafana.com)

<!-- MARKDOWN LINKS & IMAGES -->
<!-- https://www.markdownguide.org/basic-syntax/#reference-style-links -->
[contributors-shield]: https://img.shields.io/github/contributors/rusoil-software/industrial-cognition.svg?style=for-the-badge
[contributors-url]: https://github.com/rusoil-software/industrial-cognition/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/rusoil-software/industrial-cognition.svg?style=for-the-badge
[forks-url]: https://github.com/rusoil-software/industrial-cognition/network/members
[stars-shield]: https://img.shields.io/github/stars/rusoil-software/industrial-cognition.svg?style=for-the-badge
[stars-url]: https://github.com/rusoil-software/industrial-cognition/stargazers
[issues-shield]: https://img.shields.io/github/issues/rusoil-software/industrial-cognition.svg?style=for-the-badge
[issues-url]: https://github.com/rusoil-software/industrial-cognition/issues
[license-shield]: https://img.shields.io/github/license/rusoil-software/industrial-cognition.svg?style=for-the-badge
[license-url]: https://github.com/rusoil-software/industrial-cognition/blob/master/LICENSE
[linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=for-the-badge&logo=linkedin&colorB=555
[linkedin-url]: https://www.linkedin.com/in/konstantine-ustyuzhanin-544551131/
[product-screenshot]: images/screenshot.png
[product-architecture]: images/achitecture.png

### The Operator Console container

The console is a separate image (`industrial-cognition/ui`, built from
`ui/Dockerfile`): nginx serving the static frontend and proxying the API paths on
one origin. `install.cmd` builds and loads all three images (`api`, `vision`, `ui`)
and restarts the deployments so a rebuilt tag is actually served.

Building it on its own after a frontend-only change:

```powershell
docker build -f ui/Dockerfile -t industrial-cognition/ui:dev .
minikube image load industrial-cognition/ui:dev
kubectl -n cogni-ns rollout restart deploy/console
```

`console.cmd` forwards `svc/console` (port 80) and opens the tokenised URL; the
console reaches the API through the same origin, so no CORS or cookie configuration
is involved. See `doc/operator-console.md` for the responsive behaviour and
`doc/k8s.md` for the manifest.
### Access control: who may see the plant

The console has three identities, and `doc/access-control.md` is the contract:

| Identity | How it is obtained | May watch | May administer |
| --- | --- | --- | --- |
| **station** | automatically, from the machine running the cluster (`127.0.0.1` / `::1`) | yes | no |
| **operator** | username + password issued by an administrator | yes | no |
| **admin** | username + password with the `admin` role | yes | yes |

The station is deliberately the *weakest* identity: an unattended console on the
plant floor may watch the line, but it cannot create accounts, mint API tokens or
revoke anything. Those actions all require a real login, which is why the machine
on the shop floor is not a single master key.

Everywhere else on the network the first page is a login page. **No API is
readable without an identity**: an anonymous request to `/cameras`, `/status`,
`/robot` or `/settings` answers `401`, whether it comes from a browser or a
script. A machine caller uses an API token:

```bash
curl -H "Authorization: Bearer ic_…" http://industrial-cognition.local:30080/status
curl -H "X-API-Key: ic_…"            http://industrial-cognition.local:30080/status
```

Tokens are minted per account from **my API tokens** in the top bar, shown exactly
once (only their SHA-256 is stored), and revoked from the same dialog or from the
administrator page. The installation token printed by `console.ps1` still works as
a shortcut URL, but it produces a **station** session - it never grants
administration.

First run: the console on the station shows a single "create administrator" form
while no account exists (`POST /admin/bootstrap`, refused from anywhere else and
refused once an account exists). After that, administrators open **administration**
in the top bar: service links (Prometheus, Grafana, Loki, RabbitMQ, object
storage), the account list with *revoke*, every live session with its address and
last-seen time, and every API token.
