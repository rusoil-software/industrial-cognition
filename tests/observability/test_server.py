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
"""Tests for the standalone `/metrics` server the Celery worker relies on.

The endpoint is one path and one method on purpose: it is the worker's only listening
socket, and everything else it could answer - a directory listing, an admin page, a
POST - would be surface nobody asked for. The tests bind an ephemeral port, so they do
not collide with a worker already running on 9100.
"""

from __future__ import annotations

import urllib.error
import urllib.request

import pytest

import src.observability.server as server_module
from src.observability.registry import Counter, Registry
from src.observability.server import (
    metrics_content_type,
    start_metrics_server,
    stop_metrics_server,
)


@pytest.fixture()
def served() -> str:
    """Start the server on an ephemeral port and return its base URL."""
    stop_metrics_server()
    registry = Registry()
    registry.register(Counter("ic_served_total", "A counter.", ()))
    registry.metric("ic_served_total").inc(amount=3)

    assert start_metrics_server(port=0, host="127.0.0.1", registry=registry) is True
    port = server_module._server.server_address[1]

    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        stop_metrics_server()


def test_the_endpoint_serves_the_prometheus_text_format(served: str) -> None:
    with urllib.request.urlopen(f"{served}/metrics", timeout=5) as response:
        body = response.read().decode("utf-8")
        assert response.status == 200
        assert response.headers["Content-Type"] == metrics_content_type
        # A scrape is a measurement, not a cached document.
        assert response.headers["Cache-Control"] == "no-store"

    assert "# TYPE ic_served_total counter" in body
    assert "ic_served_total 3" in body


def test_anything_but_metrics_is_not_found(served: str) -> None:
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(f"{served}/", timeout=5)

    assert error.value.code == 404


def test_a_head_request_is_answered_without_a_body(served: str) -> None:
    """Prometheus does not send HEAD, but a load balancer health check might."""
    request = urllib.request.Request(f"{served}/metrics", method="HEAD")
    with urllib.request.urlopen(request, timeout=5) as response:
        assert response.status == 200
        assert response.read() == b""


def test_a_query_string_does_not_change_the_path(served: str) -> None:
    with urllib.request.urlopen(f"{served}/metrics?target=worker", timeout=5) as response:
        assert response.status == 200


def test_starting_twice_does_not_bind_a_second_socket() -> None:
    """`worker_ready` fires again in some restart paths; a second bind would fail."""
    stop_metrics_server()

    assert start_metrics_server(port=0, host="127.0.0.1") is True
    first = server_module._server.server_address[1]

    try:
        assert start_metrics_server(port=0, host="127.0.0.1") is True
        assert server_module._server.server_address[1] == first
    finally:
        stop_metrics_server()


def test_stopping_twice_is_harmless() -> None:
    stop_metrics_server()
    stop_metrics_server()
