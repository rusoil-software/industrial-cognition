# Shipping the model inside the worker image

Written 2026-11-29. Companion to `doc/vision-pipeline.md` §13 (the loader and the
cache), `doc/k8s.md` §4 (the mounted variant) and `doc/tracking-and-backends.md` §3
(the runtime ladder).

## 1. The failure this removes

Until now the worker image was model-agnostic and the artifact arrived out of band:
`k8s/tools/model-loader.yaml` mounted the `industrial-cognition-model-cache` PVC
read-write, a human `kubectl cp`-ed `owl2_model.onnx` and `text_queries.json` into
it, and `deployment-vision.yaml` mounted the same claim read-only at `/app/models`.

That is a two-step delivery with a silent state: a claim that exists, is Bound and
is *empty*. It has already happened twice on this project, both times after
`minikube delete` reclaimed the volume, and the symptom is not "the model is
missing" — it is every Celery task failing with

```
FileNotFoundError: no tokenised text query at /app/models/text_queries.json
```

while the pod stays `1/1 Running`, the API reports healthy, and the camera stream
looks fine. A deployment that is "up" and cannot infer is the worst kind of up.

Baking the artifact into the image removes the claim, the loader, the copy step and
the question "is the artifact in the volume the one the code expects?".

## 2. What ships, and where

| Artifact | Source in the build context | Lands at |
|---|---|---|
| OWLv2 ONNX graph, 293 MiB | `src/owl/models/cuda/owl2_model.onnx` | `/app/models/owl2_model.onnx` |
| Tokenised text query | `k8s/dev/text_queries.json` | `/app/models/text_queries.json` |

Both paths are the ones the application already reads (`OWL2_MODEL_PATH`,
`OWL2_TEXT_IDS_PATH`), so nothing in `src/` changes.

The ONNX file is git-ignored and produced by `scripts/export_model.py`, so it must
exist in the build context on the machine that builds the image. The build fails
with an explicit message rather than producing a worker that cannot infer:

```
VISION_MODEL=1 needs src/owl/models/cuda/owl2_model.onnx in the build context.
Run scripts/export_model.py, or build with VISION_MODEL=0 and mount the claim.
```

## 3. Building

```powershell
# default: model baked in
.\install.cmd

# image stays model-agnostic; mount the claim instead (see §5)
$env:VISION_MODEL = "0"; .\install.cmd

# both the model and the CUDA runtime wheels
$env:VISION_MODEL = "1"; $env:VISION_GPU = "1"; .\install.cmd
```

`VISION_MODEL` defaults to **1** in `install.ps1` and `k8s/scripts/build-images.sh`
and to **0** in the Dockerfile, so CI (which has no artifact) keeps building the
model-agnostic image without a flag.

`src/vision/Dockerfile.worker.dockerignore` exists because the repository-wide
`.dockerignore` excludes `src/owl/models/` and `*.onnx` on purpose — the API image
must not carry a 293 MiB graph it never loads. BuildKit reads the Dockerfile-specific
ignore file instead of the root one for this image only; everything else in it is
copied from the root file so the two stay comparable.

## 4. Trade-offs, stated plainly

* **The image grows by ~293 MiB** and every model change is a new image, not a new
  file. That is the point — the image tag becomes a statement about the model — but
  it also means an image rebuild to swap a model.
* **`minikube image load` copies those 293 MiB into the node** on every rebuild.
  That is the cost the claim avoided; it is also why model delivery and digest
  pinning belong together (`doc/tasklist.md` item 13), because a pinned digest is a
  pinned model.
* **Air-gapped model swaps get worse, not better.** With the claim, a new artifact
  could be dropped into a running system. Now it needs a rebuilt image, unless the
  operator keeps the mounted variant (§5).
* **A TensorRT engine is *not* baked.** An engine is keyed to an exact
  (GPU, driver, TensorRT) triple; baking one produces an image that works on the
  machine that built it and fails obscurely elsewhere. The runtime builds it on
  first use and caches it in memory for the session (`doc/tracking-and-backends.md`
  §3.3). Baking an engine per target machine is a deliberate future exercise, not a
  default.

## 5. The mounted variant, if you still need it

The base Deployment no longer mounts the claim, so `/app/models` resolves inside the
image. To go back to out-of-band delivery for one environment, apply this patch to
that environment's overlay (the claim and the tool pods still exist):

```yaml
patches:
  - target:
      kind: Deployment
      name: vision
    patch: |-
      - op: add
        path: /spec/template/spec/volumes/-
        value:
          name: model-cache
          persistentVolumeClaim:
            claimName: industrial-cognition-model-cache
      - op: add
        path: /spec/template/spec/containers/0/volumeMounts/-
        value: { name: model-cache, mountPath: /app/models, readOnly: true }
```

Pair it with `VISION_MODEL=0` for that build, or the mount shadows the baked files
with whatever the claim holds — which is exactly the silent state §1 describes.

## 6. Verification

| Check | Where | Result |
|---|---|---|
| The image carries both files | `docker run --rm --entrypoint ls industrial-cognition/vision:dev -l /app/models` | `owl2_model.onnx` 307,659,194 B, `text_queries.json` |
| The worker loads from the image | `kubectl logs deploy/vision` | `loading OWLv2 from /app/models/owl2_model.onnx` |
| The claim is not mounted | `kubectl -n cogni-ns get deploy vision -o jsonpath='{.spec.template.spec.volumes[*].name}'` | `tmp` only |
| An empty claim cannot break inference | delete the claim, restart the worker | tasks still succeed |
| Inference still produces detections | `scripts/e2e_pipeline.py` | see `doc/e2e.md` |

## 7. Not covered

* **Publishing the image** and pinning its digest — `doc/tasklist.md` item 13, the
  other half of the same question.
* **Replacing `python:3.11-slim` with a vendor runtime image** (ONNX Runtime GPU or a
  TensorRT container) — item 13(a). Baking the model does not change who owns the
  runtime.
* **Model versioning inside the tag.** The image tag is a build tag (`dev`,
  commit), not a model identifier; a digest pins both. If several models must ship
  side by side later, that is a registry-naming decision, not a Dockerfile one.
