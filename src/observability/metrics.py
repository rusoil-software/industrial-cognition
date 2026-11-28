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
# date   : 2026-Nov-28
# ==============================================================================
"""The metric definitions this project emits.

Two groups, registered separately because they run in different processes: the API
(`register_api_metrics`) and the Celery vision worker (`register_worker_metrics`).
Registering both would be harmless - the unused half would render zeros - but it
would also make a scrape of the API claim to know about worker throughput that it
never observed, which is worse than a missing series.

The contract (names, types, labels, meaning) is documented in `doc/observability.md`
§3; keep the two in step.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from src.observability.registry import (
    REGISTRY,
    Counter,
    Gauge,
    Histogram,
    Registry,
)

__all__ = [
    "API_INFLIGHT",
    "API_LATENCY",
    "API_REQUESTS",
    "API_UP",
    "PIPELINE_COUNTERS",
    "PIPELINE_FPS",
    "PIPELINE_IN_FLIGHT",
    "PIPELINE_LATENCY",
    "PIPELINE_RUNNING",
    "VISION_DETECTIONS",
    "VISION_FRAMES",
    "VISION_INFO",
    "VISION_INFERENCE",
    "VISION_QUEUE_MS",
    "VISION_TASK",
    "VISION_UP",
    "record_vision_frame",
    "refresh_pipeline_metrics",
    "register_api_metrics",
    "register_worker_metrics",
]

# --------------------------------------------------------------------------- API

API_REQUESTS = Counter(
    "ic_api_requests_total",
    "HTTP requests served, by matched route and status class.",
    ("method", "route", "status"),
)
API_LATENCY = Histogram(
    "ic_api_request_seconds",
    "Time to serve an HTTP request, measured inside the middleware.",
    ("method", "route"),
)
API_INFLIGHT = Gauge(
    "ic_api_inflight_requests", "Requests currently being served by this process."
)
API_UP = Gauge("ic_api_up", "1 while this API process can serve metrics.")

PIPELINE_RUNNING = Gauge(
    "ic_pipeline_running", "1 when the capture/detection pipeline is running."
)
PIPELINE_COUNTERS = Counter(
    "ic_pipeline_frames_total",
    "Pipeline frame counters, copied from the runner snapshot at scrape time.",
    ("stage",),
)
PIPELINE_FPS = Gauge(
    "ic_pipeline_fps", "Pipeline throughput as reported by the runner.", ("stage",)
)
PIPELINE_LATENCY = Gauge(
    "ic_pipeline_latency_ms",
    "Pipeline latency quantiles in milliseconds, as reported by the runner.",
    ("stage", "quantile"),
)
PIPELINE_IN_FLIGHT = Gauge(
    "ic_pipeline_dispatcher_inflight",
    "Frames currently inside the dispatcher window (back-pressure signal).",
)

#: From the runner snapshot: ``pipeline.counters`` keys that are monotonic counters.
_PIPELINE_COUNTER_KEYS = (
    "captured",
    "encoded",
    "dispatched",
    "completed",
    "failed",
    "dropped_capacity",
    "dropped_stale",
    "dropped_encode",
    "shed_sampling",
)

#: From the runner snapshot: ``pipeline.rates`` keys that are instantaneous rates.
_PIPELINE_RATE_KEYS = ("capture_fps", "dispatch_fps", "completion_fps")

#: From the runner snapshot: ``pipeline.latency_ms`` stages and their quantiles.
_PIPELINE_LATENCY_STAGES = ("end_to_end", "queue", "inference", "encode")
_PIPELINE_QUANTILES = ("p50", "p95", "p99", "max")


def refresh_pipeline_metrics(snapshot: Mapping[str, Any]) -> None:
    """Copy a runner snapshot into the pipeline gauges and counters.

    Called by a registry collector at scrape time, not on the pipeline's own thread:
    the pipeline must never wait on metrics, and a scrape already pays the cost of
    serialising the snapshot.

    The two halves of the snapshot get different treatment when a key is absent, and
    the difference is the point:

    * **Counters** (``frames_total``) are monotonic and keep their last sample. A
      counter that vanished and reappeared as zero would look like a restart, and
      ``rate()`` over that gap produces a nonsense spike.
    * **Gauges describing the present** (``fps``, ``latency_ms``, dispatcher
      ``in_flight``) fall back to zero. They describe *now*; a stopped pipeline that
      keeps reporting 59.8 fps is a dashboard that lies, and it lies in the direction
      that hides the fault. ``ic_pipeline_running`` carries the "there is no pipeline"
      signal, so panels should gate on it rather than on a stale rate.
    """
    PIPELINE_RUNNING.set(1.0 if snapshot.get("running") else 0.0)

    pipeline = snapshot.get("pipeline") or {}

    counters = pipeline.get("counters") or {}
    for key in _PIPELINE_COUNTER_KEYS:
        value = counters.get(key)
        if value is not None:
            PIPELINE_COUNTERS.set(float(value), (key,))

    rates = pipeline.get("rates") or {}
    for key in _PIPELINE_RATE_KEYS:
        PIPELINE_FPS.set(float(rates.get(key) or 0.0), (key,))

    latencies = pipeline.get("latency_ms") or {}
    for stage in _PIPELINE_LATENCY_STAGES:
        stage_stats = latencies.get(stage) or {}
        for quantile in _PIPELINE_QUANTILES:
            PIPELINE_LATENCY.set(float(stage_stats.get(quantile) or 0.0), (stage, quantile))

    # The dispatcher window is the back-pressure signal: when it is pinned at its
    # limit, frames are being shed, which is a different problem from a slow model.
    # Nothing in the window when nothing reports it, so zero is the honest value.
    PIPELINE_IN_FLIGHT.set(float(snapshot.get("in_flight") or 0.0))


# ------------------------------------------------------------------------ worker

VISION_FRAMES = Counter(
    "ic_vision_frames_total", "Frames analysed, by outcome.", ("status",)
)
VISION_TASK = Histogram(
    "ic_vision_task_seconds",
    "Wall time of one Celery task, from dispatch receipt to result.",
)
VISION_INFERENCE = Histogram(
    "ic_vision_inference_seconds",
    "ONNX Runtime forward pass alone, as reported by the worker timings.",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0),
)
VISION_QUEUE_MS = Histogram(
    "ic_vision_queue_ms",
    "How stale a frame was when it reached inference.",
    buckets=(10, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000),
)
VISION_DETECTIONS = Histogram(
    "ic_vision_detections",
    "Detections produced per frame; zero is a legitimate observation, not an error.",
    buckets=(0, 1, 2, 3, 5, 8, 13, 21, 34),
)
VISION_INFO = Gauge(
    "ic_vision_worker_info",
    "Always 1; the label identifies which worker process served this scrape.",
    ("worker_id",),
)
VISION_UP = Gauge("ic_vision_up", "1 while this worker process can serve metrics.")


def record_vision_frame(
    result: Mapping[str, Any],
    elapsed_seconds: float,
    *,
    worker_id: str = "unknown",
) -> None:
    """Record one finished task from its result payload.

    The worker returns failures as results rather than raising (see
    `src/vision/worker.py`), so the outcome is read from the ``error`` field. A frame
    with an error still carries timings; it simply produced no detections.
    """
    failed = bool(result.get("error"))
    VISION_FRAMES.inc(("error" if failed else "ok",))
    VISION_TASK.observe(elapsed_seconds)
    VISION_INFO.set(1.0, (str(worker_id),))

    timings = result.get("timings") or {}
    inference_ms = timings.get("inference_ms")
    if inference_ms is not None:
        VISION_INFERENCE.observe(float(inference_ms) / 1000.0)

    queue_ms = result.get("queue_ms")
    if queue_ms is not None:
        VISION_QUEUE_MS.observe(float(queue_ms))

    if not failed:
        VISION_DETECTIONS.observe(float(len(result.get("detections") or ())))


# --------------------------------------------------------------------- registers

# The metrics are module-level singletons, so "already registered" is a property of the
# target registry, not of this module: asking the registry is both the honest test and
# the safe one. An id()-keyed set would misfire as soon as a short-lived registry in a
# test was collected and the next allocation reused its address, skipping registration
# for a registry that has nothing in it yet.
def register_api_metrics(registry: Optional[Registry] = None) -> None:
    """Register the API metrics once per process (and per registry in tests)."""
    target = registry or REGISTRY
    if target.metric("ic_api_up") is not None:
        return
    target.register(
        API_REQUESTS,
        API_LATENCY,
        API_INFLIGHT,
        API_UP,
        PIPELINE_RUNNING,
        PIPELINE_COUNTERS,
        PIPELINE_FPS,
        PIPELINE_LATENCY,
        PIPELINE_IN_FLIGHT,
    )


def register_worker_metrics(registry: Optional[Registry] = None) -> None:
    """Register the worker metrics once per process (and per registry in tests)."""
    target = registry or REGISTRY
    if target.metric("ic_vision_up") is not None:
        return
    target.register(
        VISION_FRAMES,
        VISION_TASK,
        VISION_INFERENCE,
        VISION_QUEUE_MS,
        VISION_DETECTIONS,
        VISION_INFO,
        VISION_UP,
    )
