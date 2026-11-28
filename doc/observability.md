# Observability: metrics, scraping and what to look at

> Status: Stage 3 "Observability Integration", implemented 2026-Nov-28.
> Scope: the `/metrics` surfaces of the API and the vision worker, the Redis
> exporter, and the Prometheus scrape jobs that consume them.

## 1. What was already there, and what was missing

The Kubernetes half of this was built before the instrumentation: every workload
carries a `prometheus.io/scrape: "true"` annotation plus the port and path to
scrape, and `k8s/components/monitoring/prometheus` runs a Prometheus server whose
`kubernetes-pods` job discovers pods by exactly those annotations. Nothing was
serving the endpoints, so the targets showed up as `down` (or not at all, for the
workloads whose annotation pointed at a port with no listener).

What was missing, and what this change adds:

| Piece | Before | After |
| --- | --- | --- |
| API `/metrics` | none (the path was in `PROTECTED_PREFIXES`, planned only) | `GET /metrics` on the API's port 8000 |
| Vision worker | none | `GET /metrics` on port 9100, served by the Celery main process |
| Redis | annotation pointed at `6379` (the RESP port) | a `redis_exporter` Deployment + Service on `9121` |
| MinIO | annotation existed, auth still on | `MINIO_PROMETHEUS_AUTH_TYPE=public`, job enabled |
| Prometheus jobs | `redis`/`minio`/`vision-worker` commented out | `redis` and `minio` enabled; the pod job already covers the rest |

RabbitMQ was already instrumented (its built-in plugin on `15692`).

## 2. Design decisions

### 2.1 No new dependency

`prometheus_client` is not in the pinned requirements and adding it would rebuild
an image layer that today comes from cache (and, on a target machine, from a
registry that may not be reachable). The exposition format needed here - counters,
gauges, histograms - is small enough to write once and test:
`src/observability/registry.py` is ~150 lines, emits the text format Prometheus
already accepts, and is covered by `tests/observability/test_registry.py`.

The trade-off is explicit: this is not a general-purpose client. It supports
exactly the three metric types this project emits, with labels. Anything more
(quantile summaries, exemplars, multiprocess aggregation) would be the point to
switch to the real client library instead of extending this.

### 2.2 `/metrics` on the API is unauthenticated

Prometheus scrapes pod IPs from inside the cluster. It cannot present the
console's HttpOnly session cookie, and giving it the deployment's `AUTH_TOKEN`
means mounting the secret into the monitoring namespace for a read-only payload
that carries no cell data - counts, status classes, latencies and a pipeline
boolean.

So `/metrics` is public and `/status` (which does describe the pipeline and the
camera registry) stays protected. The documented consequence: whatever can reach
the API's port can see how much traffic it serves and how slow it is. On a
network where that matters, restrict the port at the ingress/NetworkPolicy layer
rather than re-authenticating the scrape.

### 2.3 The worker serves metrics on its own port

The vision worker is a Celery process, not an ASGI app; there is no `app.mount`
to hang a route on. `src/observability/server.py` starts a `ThreadingHTTPServer`
in a daemon thread on port 9100 from Celery's `worker_ready` signal, which fires
in the *main* worker process (with `--concurrency=2` that is one listener per pod,
not one per child).

The server is read-only and idempotent, and `worker_ready` guards against a
second bind, so a reloading worker does not crash on `EADDRINUSE`.

Because Celery runs the tasks in **prefork children** while the listener lives in
the parent, a counter incremented during a task would otherwise die with the child
that incremented it. `METRICS_QUEUE` (created at import, therefore inherited across
the fork) carries one `(kind, name, labels, value)` record per mutation; the parent
drains it into its own registry on each scrape. The visible consequence is correct
aggregation across workers with one unbounded `multiprocessing.Queue` per pod,
drained every 15 s - at the shipped frame rates that is a few hundred tuples.

Where prefork is not used (Celery's `solo` pool, which is what runs on Windows
during local development), there are no children: `worker_ready` still starts the
server and the same process increments the counters directly.

## 3. The metric contract

Names are prefixed `ic_` so that a shared Prometheus cannot confuse them with the
infrastructure exporters' own metrics.

### API (`:8000/metrics`)

| Metric | Type | Labels | Answers |
| --- | --- | --- | --- |
| `ic_api_requests_total` | counter | `method`, `route`, `status` | request rate and error ratio per endpoint |
| `ic_api_request_seconds` | histogram | `method`, `route` | the latency an operator actually waits for |
| `ic_api_inflight_requests` | gauge | - | concurrent requests (saturation) |
| `ic_api_up` | gauge | - | the target is alive (1) |
| `ic_pipeline_running` | gauge | - | 1 if the capture/detection pipeline started |
| `ic_pipeline_frames_total` | counter | `stage` (`captured`, `encoded`, `dispatched`, `completed`, `failed`, `dropped_capacity`, `dropped_stale`, `dropped_encode`, `shed_sampling`) | where frames are, and where they are being lost |
| `ic_pipeline_fps` | gauge | `stage` (`capture_fps`, `dispatch_fps`, `completion_fps`) | throughput as the runner measures it |
| `ic_pipeline_latency_ms` | gauge | `stage` (`end_to_end`, `queue`, `inference`, `encode`), `quantile` (`p50`, `p95`, `p99`, `max`) | where the time goes inside one frame |
| `ic_pipeline_dispatcher_inflight` | gauge | - | frames inside the dispatcher window (back-pressure) |

The pipeline numbers are read from the runtime snapshot at scrape time rather
than pushed from the pipeline thread. They are already monotonic counters in the
runner; exposing them as metric counters keeps this change out of that code path,
and Prometheus computes rates from them either way.

**Missing values are not one policy.** Counters (`ic_pipeline_frames_total`) keep their
last sample when a scrape finds them absent from the snapshot: a counter that briefly
read zero would look like a restart, and `rate()` would turn that gap into a spike.
Gauges that describe the present (`ic_pipeline_fps`, `ic_pipeline_latency_ms`,
`ic_pipeline_dispatcher_inflight`) fall back to **zero**, because a stopped pipeline that
keeps publishing 59.8 fps is a dashboard lying in the direction that hides the fault.
`ic_pipeline_running` is the signal that there is no pipeline — panels should gate on it
rather than trust a rate. `tests/observability/test_metrics.py` pins both halves.

`route` is the **matched route template**
(`/cameras/{camera_id}/prompt`), not the raw path: a per-camera path would
otherwise create a new time series for every camera id. Unmatched requests are
labelled `unmatched`.

### Vision worker (`:9100/metrics`)

| Metric | Type | Labels | Answers |
| --- | --- | --- | --- |
| `ic_vision_frames_total` | counter | `status` (`ok`/`error`) | task throughput and failure ratio |
| `ic_vision_task_seconds` | histogram | - | end-to-end task time inside the worker |
| `ic_vision_inference_seconds` | histogram | - | ONNX Runtime time alone |
| `ic_vision_queue_ms` | histogram | - | how stale a frame was when it was analysed |
| `ic_vision_detections` | histogram | - | detections per frame (0 is a legitimate value) |
| `ic_vision_worker_info` | gauge | `worker_id` | which worker process served the scrape, for joining against pod logs |
| `ic_vision_up` | gauge | - | the target is alive (1) |

A failed frame is recorded as `status="error"` and its result's `error` field is
not turned into a log line here - `src/vision/worker.py` already logs it. The
counter exists so "the worker is up but every frame fails" is visible as a ratio,
which a liveness probe cannot tell you.

## 4. Verification

```bash
# from inside the cluster
kubectl -n cogni-ns exec deploy/api    -- python -c "import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:8000/metrics').read().decode()[:400])"
kubectl -n cogni-ns exec deploy/vision -- python -c "import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:9100/metrics').read().decode()[:400])"

# the scrape side
kubectl -n cogni-ns port-forward svc/prometheus 9090:9090 &
# http://127.0.0.1:9090/targets        -> every cogni-ns pod should be UP
# http://127.0.0.1:9090/query?q=up     -> same, as a query
```

The targets page is the acceptance test: an annotated pod whose port is not
listening is a bug in this document, not a Prometheus misconfiguration.

### What was actually observed on 2026-11-28

The monitoring component is off in the `dev` overlay (see
`k8s/overlays/dev/kustomization.yaml`), so the scrape side was verified by applying
`prometheus/statefulset.yaml` plus the two generated ConfigMaps by hand, then deleting
them again:

| check | result |
| --- | --- |
| `GET /metrics` on `svc/api` (unauthenticated, no cookie) | 200, `text/plain; version=0.0.4`, 13 KB |
| API samples | `ic_api_up 1`, `ic_pipeline_running 1`, `ic_pipeline_frames_total{stage="captured"} 2587`, `ic_api_requests_total{route="/status",status="200"} 80` |
| worker `:9100/metrics` inside the vision pod | `ic_vision_frames_total{status="ok"} 20`, `ic_vision_task_seconds_count 20`, `ic_vision_worker_info{worker_id="vision-54b844b798-mgbx5:9"} 1` |
| redis exporter on `:9121` | `redis_up 1`, `redis_connected_clients 4` |
| Prometheus targets | `up` for `kubernetes-pods` (api x2, vision :9100, minio :9000, rabbitmq :15692, redis-exporter :9121), `prometheus`, `redis`, `minio`, `rabbitmq` |
| Prometheus query | `sum(rate(ic_api_requests_total[1m])) 0.151`, `ic_pipeline_fps{stage="capture_fps"} 5.02` from the api pod |

Two things the numbers themselves confirmed:

* the worker's cross-process sink works - the parent process reported 20 frames while
  the frames were processed in prefork children, and `ic_vision_worker_info` carries
  `host:pid`, so the sample names the child that served it;
* the API's `ic_pipeline_latency_ms{stage="inference",quantile="p50"}` (12266 ms) matched
  the worker's own `ic_vision_task_seconds` (246 s over 20 tasks) - the instrumentation
  agrees with the pipeline's independent `LatencyTracker`, which is the check that a
  copy-at-scrape-time design can get wrong.

That 12 s per frame is the dev replay of a CPU-only OWLv2 on 1280x1024 frames, not a
regression from this change; it is the number the metrics now make visible.


## 5. What is deliberately not here

* **No alerting rules.** `prometheus.yml` already loads
  `/etc/prometheus/rules/*.rules.yml`; rules are a policy decision (what counts as
  too slow, who is paged) that belongs with an operator, not with this change.
* **No Grafana dashboard.** The metrics are queried through Prometheus' own UI
  until a dashboard requirement exists.
* **No tracing.** Latency is measured per stage inside the worker already
  (`preprocess_ms`, `inference_ms`, `decode_ms`); exporting spans needs an
  OpenTelemetry collector, which is another service to run.
* **No business metrics** (frames per camera, prompt usage). Those live in
  `/status` and in Postgres; duplicating them as time series would make the
  dashboard disagree with the console.

## 6. References

* Prometheus exposition format:
  <https://prometheus.io/docs/instrumenting/exposition_formats/>
* Prometheus Kubernetes service discovery:
  <https://prometheus.io/docs/prometheus/latest/configuration/configuration/#kubernetes_sd_config>
* `redis_exporter` metric list: <https://github.com/oliver006/redis_exporter>
* MinIO cluster metrics: <https://min.io/docs/minio/linux/operations/monitoring/collect-minio-metrics-using-prometheus.html>
* RabbitMQ Prometheus plugin: <https://www.rabbitmq.com/docs/prometheus>
