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
"""A minimal Prometheus exposition layer.

Why this exists instead of ``prometheus_client``: see `doc/observability.md` §2.1.
The pinned requirements carry no Prometheus client, and adding one would invalidate
the image layer that the deployment currently reuses from cache - a real cost on a
target machine that cannot reach PyPI. What is needed here is small: counters,
gauges and histograms with labels, rendered in the text format Prometheus already
understands.

Deliberately not implemented: summaries/quantiles, exemplars, native histograms,
multiprocess aggregation. If any of those becomes a requirement, switch to the real
client library rather than growing this file - it is a substitute for a dependency,
not a re-implementation of one.
"""

from __future__ import annotations

import threading
from typing import Callable, Iterable, Optional, Sequence

__all__ = [
    "REGISTRY",
    "Counter",
    "Gauge",
    "Histogram",
    "Registry",
    "emit",
    "render_metrics",
    "set_sink",
]

#: Optional cross-process sink. When set, every mutation in this process is also
#: published as ``(kind, name, labels, value)`` so a parent process can apply it to
#: its own copy of the metric. This is how the Celery prefork children's frames reach
#: the one HTTP server in the main process - see `doc/observability.md` §2.3.
_sink: Optional[Callable[[tuple], None]] = None


def set_sink(sink: Optional[Callable[[tuple], None]]) -> None:
    """Install (or clear) the cross-process sink for this process."""
    global _sink
    _sink = sink


def emit(record: tuple) -> None:
    """Publish one mutation to the sink, if this process has one."""
    sink = _sink
    if sink is None:
        return
    try:
        sink(record)
    except Exception:  # noqa: BLE001 - metrics must never break the request/task
        import logging

        logging.getLogger(__name__).debug(
            "could not publish %s to the metrics sink", record[0], exc_info=True
        )


#: Default histogram buckets, in seconds. Chosen for an HTTP API whose fast paths are
#: sub-millisecond and whose slow paths (a database round trip, a MinIO read) are
#: hundreds of milliseconds. A bucket set that cannot resolve the range an operator
#: actually sees produces a p95 that is useless.
DEFAULT_BUCKETS: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)


def _escape_label_value(value: str) -> str:
    """Escape a label value per the exposition format (backslash, quote, newline)."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _escape_help(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\\n")


def _format_labels(
    names: Sequence[str],
    values: Sequence[str],
    extra: Sequence[tuple[str, str]] = (),
) -> str:
    """Render ``{k="v",...}`` from label names/values, plus trailing pairs.

    ``extra`` carries the histogram's ``le`` label, which is not part of the metric's
    declared label set but must sit inside the same braces.
    """
    pairs = [
        f'{name}="{_escape_label_value(str(value))}"'
        for name, value in zip(names, values)
    ]
    pairs.extend(
        f'{name}="{_escape_label_value(str(value))}"' for name, value in extra
    )
    if not pairs:
        return ""
    return "{" + ",".join(pairs) + "}"


class _Metric:
    """Shared bookkeeping: name, help text, label names, one lock."""

    def __init__(
        self, name: str, help_text: str, labelnames: Sequence[str] = ()
    ) -> None:
        if not name or not name.replace("_", "").isalnum():
            raise ValueError(f"invalid metric name: {name!r}")
        self.name = name
        self.help = help_text
        self.labelnames = tuple(labelnames)
        self._lock = threading.Lock()

    def _key(self, labels: Sequence[str]) -> tuple[str, ...]:
        if len(labels) != len(self.labelnames):
            raise ValueError(
                f"{self.name} expects {len(self.labelnames)} labels, got {len(labels)}"
            )
        return tuple(str(label) for label in labels)

    def _header(self, metric_type: str) -> list[str]:
        return [
            f"# HELP {self.name} {_escape_help(self.help)}",
            f"# TYPE {self.name} {metric_type}",
        ]

    def render(self) -> list[str]:
        raise NotImplementedError


class Counter(_Metric):
    """A monotonically increasing value, exposed per label tuple."""

    def __init__(
        self, name: str, help_text: str, labelnames: Sequence[str] = ()
    ) -> None:
        super().__init__(name, help_text, labelnames)
        self._values: dict[tuple[str, ...], float] = {}

    def inc(self, labels: Sequence[str] = (), amount: float = 1.0) -> None:
        """Increment. Negative amounts are rejected: a counter that goes down is a
        gauge, and Prometheus would compute a reset instead of a rate."""
        if amount < 0:
            raise ValueError("counter increments must not be negative")
        key = self._key(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount
        emit(("c", self.name, key, float(amount)))

    def set(self, value: float, labels: Sequence[str] = ()) -> None:
        """Overwrite from an authoritative source (a pipeline snapshot).

        Used where the truth lives in another component and is read at scrape time;
        the value must still be monotonically non-decreasing for that label set, which
        holds for counters copied out of a running pipeline.
        """
        key = self._key(labels)
        with self._lock:
            self._values[key] = float(value)
        emit(("s", self.name, key, float(value)))

    def render(self) -> list[str]:
        lines = self._header("counter")
        with self._lock:
            items = sorted(self._values.items())
        for key, value in items:
            lines.append(
                f"{self.name}{_format_labels(self.labelnames, key)} {_format_number(value)}"
            )
        return lines


class Gauge(_Metric):
    """A value that can go up and down."""

    def __init__(
        self, name: str, help_text: str, labelnames: Sequence[str] = ()
    ) -> None:
        super().__init__(name, help_text, labelnames)
        self._values: dict[tuple[str, ...], float] = {}

    def set(self, value: float, labels: Sequence[str] = ()) -> None:
        key = self._key(labels)
        with self._lock:
            self._values[key] = float(value)
        emit(("s", self.name, key, float(value)))

    def inc(self, labels: Sequence[str] = (), amount: float = 1.0) -> None:
        key = self._key(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount
        emit(("g", self.name, key, float(amount)))

    def dec(self, labels: Sequence[str] = (), amount: float = 1.0) -> None:
        self.inc(labels, -amount)

    def render(self) -> list[str]:
        lines = self._header("gauge")
        with self._lock:
            items = sorted(self._values.items())
        for key, value in items:
            lines.append(
                f"{self.name}{_format_labels(self.labelnames, key)} {_format_number(value)}"
            )
        return lines


class Histogram(_Metric):
    """Cumulative bucket counts plus sum and count, per label tuple."""

    def __init__(
        self,
        name: str,
        help_text: str,
        labelnames: Sequence[str] = (),
        buckets: Sequence[float] = DEFAULT_BUCKETS,
    ) -> None:
        super().__init__(name, help_text, labelnames)
        self.buckets = tuple(sorted(float(bound) for bound in buckets))
        # key -> [per-bucket counts, sum, count]
        self._values: dict[tuple[str, ...], list] = {}

    def observe(self, value: float, labels: Sequence[str] = ()) -> None:
        key = self._key(labels)
        value = float(value)
        with self._lock:
            state = self._values.get(key)
            if state is None:
                state = [[0] * len(self.buckets), 0.0, 0]
                self._values[key] = state
            counts, total, count = state
            # First matching bucket only: the counts stored here are per-bucket, and
            # `render` cumulates them. Bumping every bucket a value satisfies would
            # make the cumulation count it once per bound and move every quantile up.
            for index, bound in enumerate(self.buckets):
                if value <= bound:
                    counts[index] += 1
                    break
            state[1] = total + value
            state[2] = count + 1
        emit(("h", self.name, key, value))

    def render(self) -> list[str]:
        lines = self._header("histogram")
        with self._lock:
            items = sorted(self._values.items())
        for key, (counts, total, count) in items:
            # The exposition format wants cumulative buckets: bucket i counts every
            # observation <= bound_i, which is why the bucket index is not the count.
            cumulative = 0
            for index, bound in enumerate(self.buckets):
                cumulative += counts[index]
                lines.append(
                    f"{self.name}_bucket{_format_labels(self.labelnames, key, extra=[('le', _format_number(bound))])} {cumulative}"
                )
            lines.append(
                f"{self.name}_bucket{_format_labels(self.labelnames, key, extra=[('le', '+Inf')])} {count}"
            )
            lines.append(
                f"{self.name}_sum{_format_labels(self.labelnames, key)} {_format_number(total)}"
            )
            lines.append(
                f"{self.name}_count{_format_labels(self.labelnames, key)} {count}"
            )
        return lines


def _format_number(value: float) -> str:
    """Render a sample value. Integers stay integral; floats avoid exponent noise."""
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return repr(float(value))


class Registry:
    """Ordered collection of metrics plus scrape-time collectors."""

    def __init__(self) -> None:
        self._metrics: list[_Metric] = []
        self._collectors: list[Callable[[], None]] = []
        self._lock = threading.Lock()

    def register(self, *metrics: _Metric) -> None:
        with self._lock:
            for metric in metrics:
                if any(existing.name == metric.name for existing in self._metrics):
                    raise ValueError(f"metric already registered: {metric.name}")
                self._metrics.append(metric)

    def add_collector(self, collector: Callable[[], None]) -> None:
        """Register a callback that refreshes gauges before each render.

        The pipeline snapshot and the worker's queue depth live in other objects; a
        collector is how they reach the exposition without a background thread that
        would have to poll them on its own schedule.
        """
        with self._lock:
            self._collectors.append(collector)

    def metric(self, name: str) -> Optional[_Metric]:
        """Look a metric up by name (used to apply records from a child process)."""
        with self._lock:
            for metric in self._metrics:
                if metric.name == name:
                    return metric
        return None

    def apply(self, record: tuple) -> bool:
        """Apply one record published by :func:`emit` from another process.

        Returns whether the record was understood by a registered metric, which is
        what lets the caller drop records for metrics this process does not expose
        (an API process receiving worker frames, for instance).
        """
        if len(record) != 4:
            return False
        kind, name, labels, value = record
        metric = self.metric(name)
        if metric is None:
            return False
        if kind == "c" and isinstance(metric, Counter):
            metric.inc(labels, float(value))
        elif kind == "s":
            metric.set(float(value), labels)
        elif kind == "g" and isinstance(metric, Gauge):
            metric.inc(labels, float(value))
        elif kind == "h" and isinstance(metric, Histogram):
            metric.observe(float(value), labels)
        else:
            return False
        return True

    def render(self) -> str:
        with self._lock:
            collectors = list(self._collectors)
            metrics = list(self._metrics)
        for collector in collectors:
            try:
                collector()
            except Exception:  # noqa: BLE001 - a broken collector must not blank /metrics
                import logging

                logging.getLogger(__name__).exception(
                    "metrics collector failed; serving the rest of the registry"
                )
        lines: list[str] = []
        for metric in metrics:
            lines.extend(metric.render())
        return "\n".join(lines) + "\n"


#: The process-wide registry. The API and the vision worker are separate processes,
#: so each gets its own instance of this at import time - which is exactly what
#: Prometheus wants: one target, one process's numbers.
REGISTRY = Registry()


def render_metrics() -> str:
    """Render the process-wide registry, refreshing collectors first."""
    return REGISTRY.render()


def rendered_lines() -> Iterable[str]:
    """Convenience for tests: the exposition as a list of lines."""
    return render_metrics().splitlines()
