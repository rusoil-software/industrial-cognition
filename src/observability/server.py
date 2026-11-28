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
"""A tiny HTTP server that serves ``/metrics`` for a process without an ASGI app.

The API has FastAPI and mounts the endpoint as a route. The vision worker does not:
it is a Celery process, and adding a web framework to its image to expose one text
endpoint would be a dependency for a socket. This module is that socket, in a
library Python already ships.

It is a *metrics* server and nothing else: one path, GET only, no directory
listing, no request body. The handler answers 404 to everything else so the surface
cannot be mistaken for an admin interface.
"""

from __future__ import annotations

import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from src.observability.registry import Registry, render_metrics

__all__ = ["start_metrics_server", "metrics_content_type"]

logger = logging.getLogger(__name__)

#: What Prometheus expects. The 0.0.4 text format is the one every Prometheus since
#: 1.x parses; the OpenMetrics variant is negotiated via Accept, which this server
#: does not do - see doc/observability.md §5.
metrics_content_type = "text/plain; version=0.0.4; charset=utf-8"


def _make_handler(registry: Optional[Registry]):
    render = (registry.render if registry is not None else render_metrics)

    class MetricsHandler(BaseHTTPRequestHandler):
        """GET /metrics only."""

        #: Probe traffic arrives every 15 s per target; logging each scrape would
        #: bury the worker's own logs in access lines nobody reads.
        def log_message(self, fmt: str, *args) -> None:  # noqa: A003 - stdlib name
            logger.debug("metrics server: " + fmt, *args)

        def do_GET(self) -> None:  # noqa: N802 - stdlib naming
            path = self.path.split("?", 1)[0]
            if path not in ("/metrics", "/metrics/"):
                self.send_error(404, "only /metrics is served here")
                return
            try:
                body = render().encode("utf-8")
            except Exception:  # noqa: BLE001 - a scrape must not kill the server
                logger.exception("rendering metrics failed")
                self.send_error(500, "metrics rendering failed")
                return
            self.send_response(200)
            self.send_header("Content-Type", metrics_content_type)
            self.send_header("Content-Length", str(len(body)))
            # No caching: a scrape is the measurement, not a fetch of stale numbers.
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_HEAD(self) -> None:  # noqa: N802 - stdlib naming
            self.send_response(200)
            self.send_header("Content-Type", metrics_content_type)
            self.end_headers()

    return MetricsHandler


#: Set while a server is bound, so a reloaded worker does not try to bind twice.
_server: Optional[ThreadingHTTPServer] = None
_server_lock = threading.Lock()


def start_metrics_server(
    port: int = 9100,
    host: str = "0.0.0.0",
    registry: Optional[Registry] = None,
) -> bool:
    """Serve ``/metrics`` from a daemon thread. Returns whether it is listening.

    Idempotent: a second call for an already-bound port returns True without
    starting another thread, which is what makes it safe to call from
    ``worker_ready`` - Celery fires that signal again in some restart paths.
    """
    global _server

    with _server_lock:
        if _server is not None:
            return True
        try:
            server = ThreadingHTTPServer((host, port), _make_handler(registry))
        except OSError as exc:
            # A port already in use is a deployment error worth knowing about, but it
            # must not stop the worker from doing its actual job.
            logger.warning(
                "metrics server could not bind %s:%s (%s); worker metrics will be "
                "missing from Prometheus",
                host,
                port,
                exc,
            )
            return False
        server.daemon_threads = True
        thread = threading.Thread(
            target=server.serve_forever,
            name="metrics-server",
            daemon=True,
        )
        thread.start()
        _server = server
        logger.info("metrics server listening on http://%s:%s/metrics", host, port)
        return True


def stop_metrics_server() -> None:
    """Shut the server down. Used by tests; production relies on the daemon thread."""
    global _server
    with _server_lock:
        if _server is None:
            return
        _server.shutdown()
        _server.server_close()
        _server = None
