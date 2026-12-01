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
# date   : 2026-Apr-23
# ==============================================================================
"""FastAPI application entry point.

Surface (matching `doc/vision.md` "Presentation/API Layer"):

* ``GET  /health``  - liveness/readiness, plus whether the detection pipeline runs.
  ``status: ok`` is preserved so the Kubernetes probes keep working.
* ``GET  /status``  - pipeline, throughput and fan-out snapshot.
* ``WS   /ws/detections`` - real-time detection stream.
* ``PUT/GET/DELETE /cameras/{camera_id}/prompt`` - per-camera detection prompts.

Startup policy changed deliberately. The previous bootstrap called Modbus, the
camera and the model from the startup handler and raised when any was missing, so
the API pod crash-looped in the cluster: the process could not serve ``/health``
without physical hardware attached. A service that owns an HTTP surface must serve
it and report the pipeline as degraded, which is what
:func:`src.api.runtime.start_pipeline` now does - it never raises, and the reason a
pipeline is down is visible in ``/health``.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response, status
from fastapi.staticfiles import StaticFiles

from src.api import runtime
from src.api.accounts import accounts_router, admin_router
from src.api.accounts.identity import identity_from_request
from src.api.prompts.router import router as prompts_router
from src.api.auth import get_settings as auth_settings
from src.api.realtime import router as realtime_router
from src.api.stream import router as stream_router
from src.api.cameras import router as cameras_router
from src.api.robot import router as robot_router
from src.api.settings.router import router as settings_router
from src.observability.metrics import (
    API_INFLIGHT,
    API_LATENCY,
    API_REQUESTS,
    API_UP,
    refresh_pipeline_metrics,
    register_api_metrics,
)
from src.observability.registry import REGISTRY
from src.observability.server import metrics_content_type

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001 - required signature
    """Start the pipeline if possible; always allow the API to serve."""
    settings = auth_settings()
    if settings.enabled and not settings.login_token:
        logger.warning(
            "AUTH_REQUIRED is on but AUTH_TOKEN is empty: the console cannot be "
            "logged into and every data endpoint will answer 401"
        )
    elif not settings.enabled:
        logger.warning(
            "AUTH_REQUIRED=0 - this deployment is UNAUTHENTICATED; do not expose it"
        )
    if runtime.start_pipeline():
        logger.info("vision pipeline started")
    else:
        logger.warning(
            "vision pipeline not started (%s); the API will serve with detection "
            "degraded",
            runtime.pipeline_status().get("reason"),
        )
    # A measured camera geometry lives in the database, so a restart has to pick it
    # up or the first frames after a redeploy would publish millimetres computed
    # from the defaults.
    runtime.load_stored_geometry()
    try:
        yield
    finally:
        runtime.shutdown_pipeline()


# API documentation is a developer surface, not an operator one: /docs advertises every
# endpoint and its schemas, and it is unauthenticated by design. Useful on a laptop, an
# information leak on a network - so it is a switch, and the prod overlay turns it off.
_docs_enabled = os.getenv("DOCS_ENABLED", "1").strip().lower() not in ("0", "false", "no")

app = FastAPI(
    title="Industrial Cognition Core API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if _docs_enabled else None,
    redoc_url="/redoc" if _docs_enabled else None,
    openapi_url="/openapi.json" if _docs_enabled else None,
)

if not _docs_enabled:
    logger.info("API documentation disabled by DOCS_ENABLED=0")

app.include_router(prompts_router)
app.include_router(realtime_router)
app.include_router(stream_router)
app.include_router(cameras_router)
app.include_router(robot_router)
app.include_router(settings_router)
app.include_router(accounts_router)
app.include_router(admin_router)


@app.middleware("http")
async def require_session(request, call_next):
    """Guard every data endpoint with a real identity.

    Three identities count as authenticated (`doc/access-control.md` §2): the
    loopback station, a logged-in session cookie, and an API token. Anything
    else - including a bare `?token=` on a data path - is anonymous and gets a
    401. A middleware rather than per-route dependencies so that a route added
    later is protected by default; forgetting a dependency is exactly how an
    endpoint ends up public.
    """
    from src.api.auth import is_protected
    from fastapi.responses import JSONResponse

    if request.url.path.startswith("/ws"):
        # WebSockets are not HTTP requests; the handler checks the identity itself.
        return await call_next(request)
    if is_protected(request.url.path):
        if not identity_from_request(request).authenticated:
            return JSONResponse({"detail": "authentication required"}, status_code=401)
    response = await call_next(request)
    if request.url.path.startswith("/ui"):
        # The console is shipped inside this image. Without this header a rebuilt
        # image keeps serving the previous app.js out of the browser cache, and the
        # operator sees yesterday's UI until a hard reload - which reads as "the fix
        # did nothing".
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


# --- Prometheus instrumentation --------------------------------------------
# Registered at import rather than in the lifespan: a scrape can arrive before the
# pipeline starts, and an empty registry would render as "no metrics" instead of
# "zero requests". The collector pulls the pipeline snapshot at scrape time, so the
# pipeline thread never pays for metrics and never blocks on one.
register_api_metrics()
REGISTRY.add_collector(lambda: refresh_pipeline_metrics(runtime.pipeline_status()))
API_UP.set(1.0)


@app.middleware("http")
async def observe_requests(request, call_next):
    """Count and time every request, labelled by *matched route*.

    The raw path would put a camera id in a label value, which creates one time
    series per camera and eventually one per id anyone ever requests. The route
    template (`/cameras/{camera_id}/prompt`) is the stable label; requests that
    matched no route are labelled `unmatched` so 404 storms are still visible.

    `/metrics` itself is excluded: Prometheus scrapes it every 15 s, and counting
    the scrape in the request metrics produces a series about the monitoring system
    rather than about the service.
    """
    started = time.perf_counter()
    API_INFLIGHT.inc()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        API_INFLIGHT.dec()
        route = getattr(request.scope.get("route"), "path", None) or "unmatched"
        if route != "/metrics":
            API_REQUESTS.inc((request.method, route, str(status_code)))
            API_LATENCY.observe(time.perf_counter() - started, (request.method, route))


@app.get("/metrics", tags=["Observability"], include_in_schema=False)
def metrics() -> Response:
    """Prometheus exposition for this API process.

    Unauthenticated on purpose: Prometheus scrapes pod IPs from inside the cluster
    and cannot present the console session. The body carries counters, latencies and
    one pipeline boolean - no cell data, no prompts, no tokens. `/status` stays
    protected. See `doc/observability.md` §2.2.
    """
    return Response(content=REGISTRY.render(), media_type=metrics_content_type)


# Operator UI. Served by the API for the MVP so there is one deployment and no
# CORS surface; a separate static host can replace this mount later without the
# UI code changing (it only talks to relative URLs).
app.mount(
    "/ui",
    StaticFiles(directory=os.getenv("UI_DIR", "ui"), html=True),
    name="ui",
)


@app.get("/health", tags=["Health"])
def health() -> dict:
    """Liveness and readiness.

    Returns 200 whenever the process can answer, even with detection degraded: an
    unplugged camera must not make Kubernetes restart a healthy API. The pipeline's
    real state travels in ``pipeline`` so an operator, or a stricter probe, can act
    on it.
    """
    pipeline = runtime.pipeline_status()
    return {
        "status": "ok",
        "service": "API Gateway",
        "pipeline_running": bool(pipeline.get("running")),
        "pipeline": pipeline,
    }


@app.get("/status", tags=["Health"])
def status() -> dict:
    """Detailed pipeline, throughput and fan-out snapshot."""
    return {
        **runtime.pipeline_status(),
        "registry": runtime.registry_status(),
        "robot": runtime.robot_status(),
    }


@app.get("/readyz", tags=["Health"], response_model=None)
def readyz(response: Response) -> dict:
    """Should traffic be sent to this pod right now?

    Distinct from `/health`, which only says the process is alive. The decision depends on
    the pod's role: a capture pod that cannot capture is useless, while the API stays
    useful - it serves the console, prompts and history, including the page that explains
    what is wrong. `READY_REQUIRE_PIPELINE` selects which role this pod plays.

    Returns 503 when not ready, so a probe acts on it without parsing the body.
    """
    from src.api.readiness import evaluate_readiness

    try:
        from src.api.prompts.dependencies import get_session_factory
        from sqlalchemy import text

        session = get_session_factory()()
        try:
            session.execute(text("select 1"))
            database_ok = True
        finally:
            session.close()
    except Exception:  # noqa: BLE001 - unreachable database is a readiness answer
        logger.exception("readiness probe could not reach the database")
        database_ok = False

    pipeline = runtime.pipeline_status()
    require_pipeline = os.getenv("READY_REQUIRE_PIPELINE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    decision = evaluate_readiness(
        database_ok=database_ok,
        pipeline_running=bool(pipeline.get("running")),
        require_pipeline=require_pipeline,
        pipeline_reason=pipeline.get("reason"),
    )
    if not decision.ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return decision.to_dict()
