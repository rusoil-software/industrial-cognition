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
"""Process-local metrics for Prometheus.

Layout:

* :mod:`src.observability.registry` - the exposition layer (counters, gauges,
  histograms, text format). No knowledge of this application.
* :mod:`src.observability.metrics` - the metric definitions and the registration
  functions for the API and for the vision worker.
* :mod:`src.observability.server` - a standalone `/metrics` HTTP server for
  processes that are not a web app (the Celery worker).

Reference: `doc/observability.md`.
"""

from src.observability.metrics import (
    record_vision_frame,
    refresh_pipeline_metrics,
    register_api_metrics,
    register_worker_metrics,
)
from src.observability.registry import REGISTRY, render_metrics
from src.observability.server import start_metrics_server

__all__ = [
    "REGISTRY",
    "record_vision_frame",
    "refresh_pipeline_metrics",
    "register_api_metrics",
    "register_worker_metrics",
    "render_metrics",
    "start_metrics_server",
]
