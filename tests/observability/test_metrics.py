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
# ==============================================================================
"""Tests for the concrete metrics this application exposes.

Two properties matter more than the numbers themselves:

* the pipeline gauges are *copied* from a runner snapshot at scrape time, so a
  snapshot that predates the pipeline - `{"running": False, "reason": ...}` - must not
  raise and must not report invented values;
* the worker records failures from the result payload rather than from an exception,
  so a failed frame still lands in the counters (with `status="error"`) and is simply
  not counted as a detection sample.

The metric objects are module-level singletons, so every assertion here is a *delta*
or a presence check rather than an absolute value; the exact totals belong to a running
process, not to a test run.
"""

from __future__ import annotations

import pytest

from src.observability import metrics as metrics_module
from src.observability.metrics import (
    record_vision_frame,
    refresh_pipeline_metrics,
    register_api_metrics,
    register_worker_metrics,
)
from src.observability.registry import Registry


def _value(text: str, sample_prefix: str) -> float:
    """Return one sample's value, or 0.0 when the sample is not exposed yet."""
    for line in text.splitlines():
        if line.startswith(sample_prefix + " ") or line.startswith(sample_prefix + "{"):
            return float(line.rsplit(" ", 1)[1])
    return 0.0


@pytest.fixture()
def registry() -> Registry:
    """A fresh registry with both metric groups registered into it."""
    fresh = Registry()
    register_api_metrics(fresh)
    register_worker_metrics(fresh)
    return fresh


def _snapshot(**overrides) -> dict:
    snapshot = {
        "running": True,
        "pipeline": {
            "counters": {
                "captured": 1200,
                "encoded": 1180,
                "dispatched": 1150,
                "completed": 1140,
                "failed": 3,
                "dropped_capacity": 10,
                "dropped_stale": 20,
                "dropped_encode": 30,
                "shed_sampling": 40,
            },
            "rates": {
                "capture_fps": 59.8,
                "dispatch_fps": 57.2,
                "completion_fps": 56.9,
                "completion_ratio": 0.95,
            },
            "latency_ms": {
                "end_to_end": {"p50": 42.0, "p95": 61.0, "p99": 75.0, "max": 120.0},
                "queue": {"p50": 5.0, "p95": 9.0, "p99": 12.0, "max": 30.0},
                "inference": {"p50": 28.0, "p95": 33.0, "p99": 40.0, "max": 55.0},
                "encode": {"p50": 4.0, "p95": 6.0, "p99": 8.0, "max": 9.0},
            },
        },
        "in_flight": 7,
    }
    snapshot.update(overrides)
    return snapshot


def test_a_running_pipeline_is_copied_into_the_gauges(registry: Registry) -> None:
    refresh_pipeline_metrics(_snapshot())

    text = registry.render()

    assert _value(text, "ic_pipeline_running") == 1.0
    assert _value(text, 'ic_pipeline_frames_total{stage="captured"}') == 1200.0
    assert _value(text, 'ic_pipeline_frames_total{stage="failed"}') == 3.0
    assert _value(text, 'ic_pipeline_fps{stage="completion_fps"}') == 56.9
    assert _value(text, 'ic_pipeline_latency_ms{stage="end_to_end",quantile="p95"}') == 61.0
    assert _value(text, "ic_pipeline_dispatcher_inflight") == 7.0


def test_a_pipeline_that_never_started_reports_zero_throughput() -> None:
    """This is the shape `pipeline_status()` returns before the runner exists.

    Only the gauges are asserted. The counters are module-level and keep their last
    sample by design (see the test below), so their value here would depend on which
    test ran earlier - an order-dependent assertion dressed up as a contract.
    """
    registry = Registry()
    register_api_metrics(registry)
    refresh_pipeline_metrics({"running": False, "reason": "no camera configured"})

    text = registry.render()

    assert _value(text, "ic_pipeline_running") == 0.0
    assert _value(text, 'ic_pipeline_fps{stage="capture_fps"}') == 0.0
    assert _value(text, 'ic_pipeline_fps{stage="dispatch_fps"}') == 0.0
    assert _value(text, 'ic_pipeline_fps{stage="completion_fps"}') == 0.0
    assert _value(text, 'ic_pipeline_latency_ms{stage="inference",quantile="p50"}') == 0.0
    assert _value(text, "ic_pipeline_dispatcher_inflight") == 0.0


def test_a_counter_missing_from_the_snapshot_keeps_its_last_sample(registry: Registry) -> None:
    """Counters are monotonic; a gap must not look like a restart.

    A counter that dropped to zero because a scrape missed it would make `rate()`
    produce a spike out of nothing, so the last sample stands until the runner reports
    a new one - and the runner resets it itself when the pipeline restarts.
    """
    refresh_pipeline_metrics(_snapshot())

    completed = 'ic_pipeline_frames_total{stage="completed"}'
    before = _value(registry.render(), completed)

    refresh_pipeline_metrics(
        {"running": True, "pipeline": {"counters": {"captured": 5}, "rates": {}}}
    )

    text = registry.render()

    assert _value(text, 'ic_pipeline_frames_total{stage="captured"}') == 5.0
    assert _value(text, completed) == before


def test_a_rate_missing_from_the_snapshot_is_reported_as_zero(registry: Registry) -> None:
    """Gauges describe now, so they expire; counters do not.

    A stopped pipeline that keeps publishing 59.8 fps is a dashboard that hides the
    fault. `ic_pipeline_running` is the signal that there is no pipeline at all.
    """
    refresh_pipeline_metrics(_snapshot())
    assert _value(registry.render(), 'ic_pipeline_fps{stage="capture_fps"}') == 59.8

    refresh_pipeline_metrics({"running": False, "reason": "pipeline stopped"})

    text = registry.render()

    assert _value(text, "ic_pipeline_running") == 0.0
    assert _value(text, 'ic_pipeline_fps{stage="capture_fps"}') == 0.0
    assert _value(text, 'ic_pipeline_latency_ms{stage="end_to_end",quantile="p95"}') == 0.0


def test_rescraping_the_same_snapshot_does_not_double_count(registry: Registry) -> None:
    """The counters are copied with `set`, not incremented, so a scrape is idempotent."""
    refresh_pipeline_metrics(_snapshot())
    refresh_pipeline_metrics(_snapshot())

    text = registry.render()

    assert _value(text, 'ic_pipeline_frames_total{stage="captured"}') == 1200.0


def test_a_successful_frame_counts_its_detections(registry: Registry) -> None:
    before_ok = _value(registry.render(), 'ic_vision_frames_total{status="ok"}')
    before_detections = _value(registry.render(), "ic_vision_detections_count")

    record_vision_frame(
        {"detections": [{"label": "steel_sheet"}], "timings": {"inference_ms": 25.0}},
        elapsed_seconds=0.030,
        worker_id="pod:1",
    )

    text = registry.render()

    assert _value(text, 'ic_vision_frames_total{status="ok"}') == before_ok + 1
    assert _value(text, "ic_vision_detections_count") == before_detections + 1
    assert _value(text, "ic_vision_inference_seconds_count") >= 1
    assert 'ic_vision_worker_info{worker_id="pod:1"} 1' in text


def test_a_failed_frame_is_counted_but_not_sampled_for_detections(registry: Registry) -> None:
    """Failures arrive as results, not exceptions; `error` is the outcome."""
    before_error = _value(registry.render(), 'ic_vision_frames_total{status="error"}')
    before_detections = _value(registry.render(), "ic_vision_detections_count")

    record_vision_frame(
        {"error": "decode failed", "queue_ms": 12.0}, elapsed_seconds=0.5
    )

    text = registry.render()

    assert _value(text, 'ic_vision_frames_total{status="error"}') == before_error + 1
    assert _value(text, "ic_vision_detections_count") == before_detections
    assert _value(text, "ic_vision_queue_ms_count") >= 1


def test_registration_is_idempotent() -> None:
    """`worker_ready` can fire twice; a duplicate registration would raise."""
    fresh = Registry()
    register_api_metrics(fresh)
    register_api_metrics(fresh)
    register_worker_metrics(fresh)
    register_worker_metrics(fresh)

    assert fresh.metric("ic_api_up") is not None
    assert fresh.metric("ic_vision_up") is not None


def test_the_metrics_path_is_public_so_prometheus_can_scrape_it() -> None:
    """/metrics has to leave `PROTECTED_PREFIXES`: Prometheus scrapes pod IPs and
    cannot present the console cookie, and mounting the session secret into the
    scraper would be a worse trade than an unauthenticated counter page."""
    from src.api.auth import is_protected

    assert is_protected("/metrics") is False
    # The guard is still a guard: neighbours stay closed.
    assert is_protected("/status") is True
    assert is_protected("/cameras") is True


def test_the_worker_registers_no_api_metrics() -> None:
    """Two scrape targets, two disjoint metric sets - otherwise the worker would
    expose phantom API metrics at 0 forever."""
    fresh = Registry()
    register_worker_metrics(fresh)

    assert fresh.metric("ic_api_requests_total") is None
    assert fresh.metric("ic_vision_up") is not None
    assert metrics_module is not None
