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
"""Tests for the text-format exposition itself.

The failure mode this file guards against is quiet: a malformed exposition does not
raise, it makes Prometheus drop the *whole* scrape, so every alert built on it goes
silent at the same moment the metric that would explain why went missing. The cases
below are the ones that produce malformed text - escaping, cardinality, bucket
cumulation - plus the two ways the registry can be reached: a live mutation and a
record replayed from a prefork child.
"""

from __future__ import annotations

import pytest

from src.observability.registry import Counter, Gauge, Histogram, Registry


def render(registry: Registry) -> str:
    return registry.render()


def test_a_counter_renders_its_type_help_and_value() -> None:
    registry = Registry()
    registry.register(Counter("ic_test_total", "How many things."))

    counter = registry.metric("ic_test_total")
    counter.inc()
    counter.inc(amount=2)

    assert render(registry) == (
        "# HELP ic_test_total How many things.\n"
        "# TYPE ic_test_total counter\n"
        "ic_test_total 3\n"
    )


def test_a_counter_rejects_a_negative_increment() -> None:
    """A counter that goes down is a gauge; Prometheus would report a reset instead
    of a rate and the wrong question would be answered."""
    counter = Counter("ic_negative_total", "help")

    with pytest.raises(ValueError):
        counter.inc(amount=-1)


def test_a_gauge_goes_up_and_down() -> None:
    registry = Registry()
    registry.register(Gauge("ic_inflight", "Frames in flight."))
    gauge = registry.metric("ic_inflight")

    gauge.inc()
    gauge.inc(amount=2)
    gauge.dec()

    assert "ic_inflight 2" in render(registry)


def test_a_histogram_exposes_cumulative_buckets_and_a_total() -> None:
    registry = Registry()
    registry.register(Histogram("ic_latency_seconds", "Latency.", buckets=(0.1, 1.0)))
    histogram = registry.metric("ic_latency_seconds")

    for value in (0.05, 0.5, 2.0):
        histogram.observe(value)

    lines = render(registry).splitlines()
    # Cumulative: the 0.1 bucket holds one observation, the 1.0 bucket holds that one
    # plus the 0.5 sample, and +Inf absorbs the rest.
    assert 'ic_latency_seconds_bucket{le="0.1"} 1' in lines
    assert 'ic_latency_seconds_bucket{le="1"} 2' in lines
    assert 'ic_latency_seconds_bucket{le="+Inf"} 3' in lines
    assert "ic_latency_seconds_sum 2.55" in lines
    assert "ic_latency_seconds_count 3" in lines


def test_a_label_value_cannot_break_the_exposition() -> None:
    """A quote or a newline in a label would otherwise end the sample or the file."""
    registry = Registry()
    registry.register(Counter("ic_esc_total", "Escaping.", ("v",)))
    registry.metric("ic_esc_total").inc(('quote "q" backslash \\ newline\nhere',))

    text = render(registry)
    lines = text.splitlines()

    # HELP, TYPE and exactly one sample: the embedded newline did not create a line.
    assert len(lines) == 3
    assert 'quote \\"q\\" backslash \\\\ newline\\nhere' in lines[2]


def test_help_text_keeps_to_one_line() -> None:
    registry = Registry()
    registry.register(Counter("ic_help_total", "first line\nsecond line"))

    lines = render(registry).splitlines()

    assert lines[0] == "# HELP ic_help_total first line\\nsecond line"
    assert lines[1] == "# TYPE ic_help_total counter"


def test_wrong_label_count_is_rejected() -> None:
    """Silently accepting a short label tuple would merge distinct series."""
    registry = Registry()
    registry.register(Counter("ic_labels_total", "help", ("a", "b")))

    with pytest.raises(ValueError):
        registry.metric("ic_labels_total").inc(("only-one",))


def test_an_integer_gauge_has_no_decimal_point() -> None:
    """`1.0` is valid protobuf but reads as noise in a dashboard query."""
    registry = Registry()
    registry.register(Gauge("ic_up", "Liveness."))
    registry.metric("ic_up").set(1.0)

    assert "ic_up 1\n" in render(registry)


def test_a_duplicate_metric_name_is_rejected() -> None:
    registry = Registry()
    registry.register(Counter("ic_dup_total", "help"))

    with pytest.raises(ValueError):
        registry.register(Counter("ic_dup_total", "help"))


def test_collectors_refresh_the_gauges_before_rendering() -> None:
    """The pipeline snapshot is read at scrape time, not pushed from the loop."""
    registry = Registry()
    registry.register(Gauge("ic_frames", "Frames."))

    def collector() -> None:
        registry.metric("ic_frames").set(42)

    registry.add_collector(collector)

    assert "ic_frames 42" in render(registry)


def test_a_broken_collector_does_not_blank_the_scrape() -> None:
    registry = Registry()
    registry.register(Gauge("ic_still_here", "Kept."))
    registry.metric("ic_still_here").set(1)

    def broken() -> None:
        raise RuntimeError("the runner is in a bad state")

    registry.add_collector(broken)

    assert "ic_still_here 1" in render(registry)


def test_apply_replays_a_record_from_a_worker_child() -> None:
    """The prefork worker publishes mutations; the parent replays them here."""
    registry = Registry()
    registry.register(Counter("ic_vision_frames_total", "Frames.", ("status",)))

    assert registry.apply(("c", "ic_vision_frames_total", ("ok",), 2.0)) is True
    assert 'ic_vision_frames_total{status="ok"} 2' in render(registry)


def test_apply_ignores_metrics_this_process_does_not_expose() -> None:
    """An API process receives worker frames too; it must not invent metrics."""
    registry = Registry()

    assert registry.apply(("c", "ic_not_registered_total", (), 1.0)) is False
    assert render(registry).strip() == ""
