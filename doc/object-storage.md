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
# date   : 2026-Nov-29
# ==============================================================================

# Object storage: replacing MinIO with RustFS

The deployment shipped MinIO because the architecture specifies an S3 endpoint for raw
frames and inference results. By 2026-11 the image could no longer be obtained:

```
$ docker manifest inspect minio/minio:latest
denied: requested access to the resource is denied
unauthorized: authentication required

$ docker manifest inspect quay.io/minio/minio:latest
no such manifest: quay.io/minio/minio:latest
```

`alpine`, `redis`, `postgres`, `rabbitmq`, `prometheus` and `rustfs/rustfs` all resolve
from the same machine, so this is the upstream repository, not the network. The manifests
had fallen back to `bitnamilegacy/minio:latest` — an archive repository that is
explicitly not maintained — and MinIO is AGPL-3.0, which this project refuses for
shipped components for the same reason YOLO-World was refused
(`doc/detector-benchmark.md`).

## 1. What the application actually uses

Nothing. `git grep` for `MINIO_`, `boto3` and any S3 client over `src/` returns two
docstring mentions and no call site: frames and detections are persisted to PostgreSQL
(`persistence` in `/status`), and the buckets were created by `minio-bucket-init` and
then left empty. The MinIO data volume after two weeks of operation was 232 KiB, all of
it `.minio.sys` metadata.

That made this a clean replacement: the S3 contract had to stay, the implementation did
not.

## 2. Candidates

| Candidate | Licence | Fit | Verdict |
|---|---|---|---|
| **RustFS** | Apache-2.0 ([README](https://github.com/rustfs/rustfs#license)) | MinIO-compatible S3 API on the same 9000/9001 ports, console, erasure coding across drives, single binary | **Chosen** |
| SeaweedFS | Apache-2.0 ([LICENSE](https://github.com/seaweedfs/seaweedfs/blob/master/LICENSE)) | Mature (`weed server -s3`), but the S3 layer is a gateway in front of master/volume/filer, each with its own port and failure mode | Runner-up |
| Garage | AGPL-3.0 ([README](https://github.com/deuxfleurs-org/garage#readme): "entirely free software released under the terms of the AGPLv3") | Excellent multi-site design | **Excluded: licence** |
| MinIO | AGPL-3.0 | — | **Excluded: licence + unobtainable** |
| Ceph RGW | LGPL-2.1 + the Ceph operator | Correct at scale, an operator and a control plane to run | Too heavy for one industrial server |
| Versity Gateway | proprietary-adjacent "open core" | Not enough independent operational evidence | Rejected |

RustFS wins on the two properties that matter here: it is Apache-2.0, and it is a
*drop-in* — same ports, same S3 API, same console-on-9001 shape as the manifests already
had, so the Service, the NetworkPolicies, the ingress path and the `MINIO_*` credential
keys keep working.

## 3. Topology: one pod, one drive

The old base manifest ran **four MinIO replicas**, each with one drive, on the theory
that a distributed deployment tolerates a node loss. That only pays off across four
nodes. On the single-server installations this project targets it bought nothing, was
patched down to one replica in the dev overlay, and created the quorum failure the patch
had to work around (`/minio/health/cluster` never ready while quorum was absent).

RustFS's own reference layout is four drives in one process
(`RUSTFS_VOLUMES=/data/rustfs{0...3}`), which gives genuine erasure coding while staying
a single pod. That was the first thing the base encoded, and it **cannot start here**:

```
FATAL Server runtime failed: local erasure endpoints must use distinct physical disks;
detected shared devices [sde => /data/rustfs0, /data/rustfs1, /data/rustfs2, /data/rustfs3]
```

Every PVC on a single-node cluster is a directory on the same physical disk, so the four
"drives" are one device. The server offers an escape hatch -
`RUSTFS_UNSAFE_BYPASS_DISK_CHECK=true`, documented for "local testing or CI" - and using
it in a shipped manifest would trade a real safety check (your redundancy is fake) for
the appearance of it.

So the base runs **one pod on one drive**. It logs, accurately, at startup:

```
WARN automatic storage class has no parity ... drives_per_set: 1, parity: 0
```

*What this means:* the store survives a **process** restart and a **pod** reschedule,
not a **disk** failure. Durability is the PVC's backing plus backups, exactly as for the
database. Real erasure coding needs one drive per physical disk, i.e. a multi-disk host,
and is recorded in `doc/tasklist.md` Stage 4 rather than pretended away.

The dev and prod overlays differ only in drive size (5 GiB vs 100 GiB, and the `bulk`
storage class in prod) - so what the dev cluster exercises is what production runs.

## 4. What stayed the same on purpose

* The Service is still called `minio` on port 9000 (console 9001), and the workload is
  still labelled `app.kubernetes.io/component: minio`. Every NetworkPolicy, the prod
  PodDisruptionBudget, the ingress path `/minio` and the `MINIO_ENDPOINT` /
  `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` / `MINIO_BUCKET_*` keys the deployment already
  uses point at that name. Renaming the endpoint would have touched application config and
  tests to buy nothing on the wire. **The name is historical; the implementation behind
  it is RustFS, and the manifest says so in its header.**
* The bucket-init Job keeps its shape: the RustFS image ships its own S3 client, `rc`
  (a `mc`-compatible successor), so `rc alias set` / `rc mb --ignore-existing` replaced
  the `mc` commands one for one.

## 5. Probes and metrics

`GET /health` on 9000 answers 200 in a fresh instance (and the MinIO-compatible
`/minio/health/live` does too), so all three probes use it. The console health endpoint
`/rustfs/console/health` on 9001 also answers 200 but is not used as a probe: the console
is optional (`RUSTFS_CONSOLE_ENABLE`) and a liveness probe must not depend on it.

`GET /metrics` answers **403** on 9000: RustFS authenticates its cluster metrics, and this
project's Prometheus has no credential for it. Rather than ship a scrape target that can
only ever be DOWN, the pod annotation and the static `minio` job were removed. If
object-store metrics are wanted later, RustFS pushes them over OTLP
(`RUSTFS_OBS_METRIC_ENDPOINT`, `RUSTFS_OBS_METRICS_EXPORT_ENABLED`) into an
OpenTelemetry collector — a different pipeline, not a re-enabled job.

## 6. Verified on this machine (2026-11-29)

| Check | Result |
|---|---|
| Image pulls | `rustfs/rustfs:latest` → digest `sha256:69bd3c4d…`, `rustfs 1.0.7` |
| Bundled client | `/usr/bin/rc` (`rc 0.1.38`), `mc`-compatible |
| Health on 9000 | `/health` → 200, `/minio/health/live` → 200 |
| Console on 9001 | `/rustfs/console/health` → 200 |
| Cluster metrics | `/metrics` → 403 (needs a credential; see §5) |
| Bucket creation | `rc alias set` + `rc mb --ignore-existing` created `frames` and `results` |
| Object round-trip | `rc cp` 12 B → `rc ls` → `rc cat` returned the bytes, `rc stat` gave the ETag |
| Live cluster | `minio-0` 1/1 on the dev overlay, `RustFS server ready … version refs/tags/1.0.7`, single disk (`Scanner … state: single_disk_defaults_applied`) |
| Live buckets | `minio-bucket-init` completed and created `frames` + `results` |
| Live round-trip | `rc cp` 2 B → `rc cat` → `rc rm` against `minio:9000` from inside the pod |
| Restart | `minio-0` deleted and rescheduled; `frames`/`results` still present on the claim |

### 6.1 The volume-ownership trap when replacing a store in place

`local-path` provisions a directory named after the **claim**, not after the volume:
`/tmp/hostpath-provisioner/<namespace>/data-minio-0`. Deleting and recreating the claim
therefore re-binds the *same* directory, which still carries the files the previous server
wrote — and their UID. MinIO ran as UID 1000; RustFS runs as 10001, so the first `PUT`
after the swap failed:

```
WARN reliable_rename failed. … dst_file_path: /proc/self/fd/9/./frames/probe.txt/xl.meta,
     err: Os { code: 13, kind: PermissionDenied }
ERROR … <Code>InternalError</Code><Message>File access denied</Message>
```

The fix is to remove the leftover directory as well as the claim: delete the StatefulSet,
delete the claim **and** the `Released` PersistentVolume that still points at the path, and
let the provisioner create a fresh directory. Deleting only the claim leaves the old
`Released` PV holding the directory, and the next claim lands on it again.

*For a future migration of real data* the alternative is deliberate: run the new server as
the UID that owns the data, or `chown` the volume from an init container. Both are worse
than a clean volume when the old store is empty, which is the case here.

## 7. Not covered

* **Multi-node erasure coding.** The pool layout above is single-pod. Adding a second
  node is a new pool and a deployment decision, not a patch (see §3).
* **Object-store metrics.** Authenticated endpoint; OTLP is the path, see §5.
* **Migrating existing objects.** There were none (§1), so no copy was needed. If a
  future deployment does hold objects, the migration is `rc mirror <old-alias>/<bucket>
  <new-alias>/<bucket>` while both endpoints are reachable.
