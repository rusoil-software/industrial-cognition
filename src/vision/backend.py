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
# date   : 2026-Oct-17
# ==============================================================================
"""The inference backend seam.

Everything downstream of this module (worker, dispatcher, capture loop) is written
against :class:`InferenceBackend` rather than against ONNX Runtime. Three reasons,
in order of importance:

1. **The 60 FPS target must be testable without a GPU.** The pipeline's ability to
   capture at 60 FPS, shard across workers, shed load and stay under its latency
   budget is a property of the *orchestration*, not of OWLv2. A synthetic backend
   lets `tests/pipeline` prove that property deterministically; the real backend's
   cost per frame is then a capacity input (measured), not an unknown.
2. **GPU/CPU parity.** The provider is a configuration detail; the worker code must
   not branch on it.
3. **Testability.** A backend that returns a known answer makes decode and
   end-to-end assertions exact.

The real backend wraps the exported ONNX graph. Its text conditioning is supplied
as pre-tokenised IDs (see :class:`TextQuery`), because:

* tokenising requires the CLIP tokenizer (a `transformers` dependency the worker
  image does not otherwise need), and the prompt only changes when the model or
  the target class changes - not per frame;
* the graph in this repository was exported with **random** dummy token IDs
  (`src/owl/inference/utils.py::_create_dummy_inputs` uses
  ``torch.randint(0, 30522, ...)``), so the IDs that actually select "metal
  sheet" are deployment data, not something the artifact carries. Passing zeros
  saturates the graph's fp16 text path at -65504 and yields no detections at all;
  :class:`TextQuery` refuses that configuration rather than failing silently.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, Sequence, runtime_checkable

import numpy as np

__all__ = [
    "InferenceBackend",
    "InferenceOutput",
    "Owl2OnnxBackend",
    "SyntheticBackend",
    "TextQuery",
    "TorchOwl2Backend",
    "build_backend",
    "load_text_query",
    "resolve_device",
]

logger = logging.getLogger(__name__)

#: The graph's text input length, read from the artifact: `input_ids` is
#: `(batch, 16)`. Tokenised prompts must be padded/truncated to exactly this.
DEFAULT_TEXT_LENGTH = 16

#: Logits this close to the fp16 maximum are a saturation artefact, not a score.
#: Observed when the text input is degenerate (e.g. all padding): the whole logits
#: tensor reads exactly -65504 and every sigmoid is 0, which looks like "no objects
#: in view" forever. Failing loudly turns a silent production outage into an
#: obvious startup error.
FP16_SATURATION_THRESHOLD = 60000.0

#: The three execution providers this deployment cares about, in the order the
#: fallback chain should try them. ONNX Runtime runs a graph on the first provider
#: that can execute each node, so putting TensorRT first does not prevent the CPU
#: from handling the handful of nodes TensorRT cannot (it does not need to: the
#: parser falls back per node to the next provider in the list).
TRT_PROVIDER = "TensorrtExecutionProvider"
CUDA_PROVIDER = "CUDAExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"

#: Short names accepted in ``OWL2_EXECUTION_PROVIDER`` so a manifest can say
#: ``tensorrt,cuda,cpu`` instead of the long ONNX Runtime identifiers.
PROVIDER_ALIASES = {
    "tensorrt": TRT_PROVIDER,
    "trt": TRT_PROVIDER,
    "cuda": CUDA_PROVIDER,
    "gpu": CUDA_PROVIDER,
    "cpu": CPU_PROVIDER,
}


@dataclass(frozen=True, slots=True)
class InferenceOutput:
    """Raw graph outputs: ``logits (1, Q, C)`` and ``pred_boxes (1, Q, 4)``.

    Kept as the raw arrays (rather than decoded detections) so that decoding
    stays a separate, independently testable step and so a batch of N frames
    decodes with one pass per item.
    """

    logits: np.ndarray
    pred_boxes: np.ndarray


@dataclass(frozen=True, slots=True)
class TextQuery:
    """Pre-tokenised text conditioning for the graph.

    ``labels`` names what the classes mean. The artifact in this repository emits
    a single class per query, so ``labels[0]`` is the object type reported for
    every detection; a multi-query export maps ``labels[i]`` to class ``i``.
    """

    labels: tuple[str, ...]
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.labels:
            raise ValueError("TextQuery needs at least one label")
        if len(self.input_ids) != len(self.attention_mask):
            raise ValueError(
                f"input_ids/attention_mask length mismatch: "
                f"{len(self.input_ids)} vs {len(self.attention_mask)}"
            )
        if not self.input_ids:
            raise ValueError("TextQuery has empty input_ids")
        if all(value == 0 for value in self.input_ids):
            raise ValueError(
                "input_ids are all zero. Zero is the padding token, and feeding "
                "only padding saturates this graph's fp16 text path at -65504, "
                "producing zero detections for every frame. Provide the real "
                "tokenised prompt (scripts/encode_text_queries.py)."
            )
        if not any(self.attention_mask):
            raise ValueError("attention_mask is all zero; nothing would be attended")

    def as_arrays(self, expected_length: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(input_ids, attention_mask)`` shaped ``(1, L)`` int64.

        Raises:
            ValueError: when ``expected_length`` is given and the query does not
                match it. A mismatch means the graph and the tokenised prompt were
                produced by different exports, which cannot work.
        """
        if expected_length is not None and len(self.input_ids) != expected_length:
            raise ValueError(
                f"text query has {len(self.input_ids)} tokens but the model expects "
                f"{expected_length}; re-tokenise with matching padding "
                "(scripts/encode_text_queries.py)"
            )
        ids = np.asarray(self.input_ids, dtype=np.int64)[np.newaxis, ...]
        mask = np.asarray(self.attention_mask, dtype=np.int64)[np.newaxis, ...]
        return ids, mask


def load_text_query(path: str | Path | None = None) -> TextQuery:
    """Load the tokenised prompt from JSON.

    Resolution order: explicit ``path``, then ``OWL2_TEXT_IDS_PATH``, then
    ``src/owl/models/text_queries.json`` next to the model. The file is produced
    once per deployment by ``scripts/encode_text_queries.py`` because tokenising
    needs the CLIP tokenizer.

    Raises:
        FileNotFoundError: with instructions, because "the prompt file is missing"
            is a deployment mistake that deserves a precise message.
    """
    resolved = path or os.getenv("OWL2_TEXT_IDS_PATH")
    if resolved is None:
        resolved = Path(__file__).resolve().parents[1] / "owl" / "models" / "text_queries.json"
    resolved = Path(resolved)

    if not resolved.exists():
        raise FileNotFoundError(
            f"no tokenised text query at {resolved}. Generate it once with:\n"
            "  python scripts/encode_text_queries.py --labels metal_sheet "
            "--output src/owl/models/text_queries.json\n"
            "(needs the `transformers` package; it is an export-time dependency)"
        )

    payload = json.loads(resolved.read_text(encoding="utf-8"))
    try:
        return TextQuery(
            labels=tuple(payload["labels"]),
            input_ids=tuple(int(v) for v in payload["input_ids"]),
            attention_mask=tuple(int(v) for v in payload["attention_mask"]),
        )
    except KeyError as exc:
        raise ValueError(
            f"{resolved} is missing the {exc.args[0]!r} key; expected keys "
            "labels, input_ids, attention_mask"
        ) from exc


@runtime_checkable
class InferenceBackend(Protocol):
    """What the worker needs from an inference engine."""

    name: str

    def warmup(self) -> None:
        """Run one throwaway inference so the first real frame is not slow."""

    def infer(
        self,
        pixel_values: np.ndarray,
        text_query: "TextQuery | None" = None,
    ) -> InferenceOutput:
        """Run inference on a ``(N, 3, H, W)`` float32 batch.

        ``text_query`` overrides the configured prompt for this call,
        which is how a per-camera prompt reaches the graph. Backends that
        do not consume text accept and ignore it.
        """

    def close(self) -> None:
        """Release resources."""


def cgroup_cpu_limit(root: str | Path = "/sys/fs/cgroup") -> Optional[int]:
    """CPU limit imposed by the cgroup, in whole cores, or ``None`` if unlimited.

    Reads cgroup v2 (``cpu.max``) and falls back to v1 (``cpu.cfs_quota_us`` /
    ``cpu.cfs_period_us``). Returns ``None`` for ``max`` / ``-1``, meaning this process
    may use the whole machine. ``root`` is injectable so the parsing is testable
    without being inside a container.
    """
    base = Path(root)
    try:
        v2 = base / "cpu.max"
        if v2.exists():
            fields = v2.read_text(encoding="utf-8").split()
            if len(fields) == 2 and fields[0] != "max":
                quota, period = int(fields[0]), int(fields[1])
                if quota > 0 and period > 0:
                    return max(1, math.ceil(quota / period))
            return None
        quota_file = base / "cpu" / "cpu.cfs_quota_us"
        period_file = base / "cpu" / "cpu.cfs_period_us"
        if quota_file.exists() and period_file.exists():
            quota = int(quota_file.read_text(encoding="utf-8").strip())
            period = int(period_file.read_text(encoding="utf-8").strip())
            if quota > 0 and period > 0:
                return max(1, math.ceil(quota / period))
    except (OSError, ValueError):
        return None
    return None


def effective_cpu_count() -> int:
    """Threads this process should use: the cgroup limit, else the affinity mask.

    ``os.cpu_count()`` reports the host's cores, which is the wrong answer inside a
    pod. ``OWL2_INTRA_OP_THREADS`` still overrides both.
    """
    limit = cgroup_cpu_limit()
    if limit is not None:
        return limit
    try:
        affinity = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
        if affinity > 0:
            return affinity
    except (AttributeError, OSError):
        pass
    return max(1, os.cpu_count() or 1)


def _tensorrt_usable() -> bool:
    """True when the TensorRT execution provider can actually be created.

    ONNX Runtime lists ``TensorrtExecutionProvider`` whenever the wheel was compiled
    with TensorRT support, which the official ``onnxruntime-gpu`` wheel always is.
    Creating a session with it then fails unless the ``tensorrt`` Python package (or
    ``libnvinfer``) is present, because the provider locates the builder libraries
    through that module. Asking for the provider on an image without TensorRT
    therefore turns a *fallback* decision into a startup crash, so the chain drops it
    instead - and says why.
    """
    try:
        import tensorrt  # noqa: F401  # type: ignore[import-not-found]

        return True
    except Exception:  # noqa: BLE001 - ImportError, OSError from a broken install
        if os.getenv("OWL2_TRT_FORCE", "0").strip().lower() in ("1", "true", "yes"):
            return True
        return False


class Owl2OnnxBackend:
    """OWLv2 on ONNX Runtime.

    The session is created lazily and cached for the process lifetime: creating it
    loads ~293 MB of weights, so doing it per task would dominate every frame.

    Provider selection honours ``OWL2_EXECUTION_PROVIDER`` and defaults to CUDA
    when the installed runtime offers it. Note that a CPU-only ``onnxruntime``
    wheel reports only ``CPUExecutionProvider`` - installing ``onnxruntime-gpu``
    is what makes the 60 FPS budget reachable, which `doc/vision-pipeline.md` §5
    quantifies.
    """

    name = "owl2-onnx"

    def __init__(
        self,
        model_path: str | Path,
        *,
        execution_provider: str | None = None,
        text_query: TextQuery | None = None,
        intra_op_threads: int | None = None,
        labels: Sequence[str] | None = None,
    ) -> None:
        self._model_path = Path(model_path)
        self._requested_provider = execution_provider or os.getenv(
            "OWL2_EXECUTION_PROVIDER", ""
        )
        self._text_query = text_query
        if labels:
            # Allow the label vocabulary to come from configuration even when the
            # tokenised file names something else.
            if self._text_query is None:
                raise ValueError("labels= requires a text_query (tokenised prompt)")
            self._text_query = TextQuery(
                labels=tuple(labels),
                input_ids=self._text_query.input_ids,
                attention_mask=self._text_query.attention_mask,
            )
        self._intra_op_threads = intra_op_threads or int(
            os.getenv("OWL2_INTRA_OP_THREADS", "0")
        )
        self._session = None
        self._input_ids: Optional[np.ndarray] = None
        self._attention_mask: Optional[np.ndarray] = None
        self._text_length: Optional[int] = None
        self._providers: tuple[str, ...] = ()

    # -- lifecycle ---------------------------------------------------------
    def _requested_chain(self) -> list[str]:
        """Parse ``OWL2_EXECUTION_PROVIDER`` into an ordered provider chain.

        The value is a comma-separated chain, not a single name, because that is how
        ONNX Runtime thinks about hardware: ``tensorrt,cuda,cpu`` means "compile what
        you can for TensorRT, keep the rest on CUDA, and let the CPU finish the nodes
        nobody can accelerate". A single name keeps working and is treated as a
        one-element chain.
        """
        raw = (self._requested_provider or "").strip()
        if not raw:
            return []
        parts = [p.strip() for p in raw.replace(";", ",").split(",") if p.strip()]
        return [PROVIDER_ALIASES.get(p.lower(), p) for p in parts]

    def _provider_choice(self) -> list[str]:
        import onnxruntime as ort

        available = list(ort.get_available_providers())
        requested = self._requested_chain()
        if TRT_PROVIDER in requested and not _tensorrt_usable():
            logger.warning(
                "TensorRT was requested but the tensorrt package is not importable; "
                "dropping %s from the provider chain (set OWL2_TRT_FORCE=1 to try "
                "anyway)",
                TRT_PROVIDER,
            )
            requested = [name for name in requested if name != TRT_PROVIDER]
        if requested:
            chosen = [name for name in requested if name in available]
            missing = [name for name in requested if name not in available]
            if missing:
                # Not fatal: a machine without TensorRT is a machine that runs on
                # CUDA, and a machine without CUDA runs on the CPU. Printing the
                # installed set is what makes the downgrade visible instead of
                # mysterious ("why is it slow?").
                logger.warning(
                    "OWL2_EXECUTION_PROVIDER asked for %s but the runtime offers "
                    "only %s; continuing with %s",
                    missing,
                    available,
                    chosen or [CPU_PROVIDER],
                )
            if not chosen:
                chosen = [CPU_PROVIDER]
        elif TRT_PROVIDER in available and _tensorrt_usable():
            chosen = [TRT_PROVIDER, CUDA_PROVIDER]
        elif CUDA_PROVIDER in available:
            chosen = [CUDA_PROVIDER]
        else:
            chosen = []
        if CPU_PROVIDER not in chosen:
            # ONNX Runtime requires a provider that can run anything the accelerated
            # ones reject, otherwise session creation fails on the first unsupported
            # node. The CPU entry costs nothing when it is never reached.
            chosen.append(CPU_PROVIDER)
        return chosen

    def _provider_spec(self, chosen: list[str]) -> list:
        """Providers with per-provider options for session creation.

        The CUDA options are the ones that matter on a small laptop GPU: growing the
        arena only as requested avoids pinning a large block up front, and the
        heuristic convolution search is far cheaper than exhaustive on first run.

        TensorRT needs three things that are easy to get wrong:

        * an engine cache, or every process restart re-compiles the graph (tens of
          seconds to minutes for a 3600-query OwlViT graph);
        * a cache directory that actually exists - the worker runs with a read-only
          root filesystem, so the default is `/tmp` and a failure to create it
          disables caching rather than crashing the session;
        * fp16 explicitly, because this graph's text path saturates at fp16 (see
          `FP16_SATURATION_THRESHOLD`), so precision is opt-in via
          ``OWL2_TRT_FP16=1`` and off by default.
        """
        spec: list = []
        for name in chosen:
            if name == CUDA_PROVIDER:
                spec.append(
                    (
                        name,
                        {
                            "arena_extend_strategy": "kSameAsRequested",
                            "cudnn_conv_algo_search": "HEURISTIC",
                            "do_copy_in_default_stream": "1",
                        },
                    )
                )
            elif name == TRT_PROVIDER:
                spec.append((name, self._tensorrt_options()))
            else:
                spec.append(name)
        return spec

    @staticmethod
    def _tensorrt_options() -> dict:
        """TensorRT provider options, with engine caching enabled when possible."""
        options = {
            # The parser reports progress and per-node failures at lower severities;
            # keep the worker log readable.
            "trt_engine_cache_enable": "1",
            "trt_timing_cache_enable": "1",
            "trt_builder_optimization_level": os.getenv("OWL2_TRT_LEVEL", "3"),
            "trt_max_workspace_size": os.getenv("OWL2_TRT_WORKSPACE", str(2 << 30)),
            "trt_detailed_build_log": "0",
        }
        if os.getenv("OWL2_TRT_FP16", "0").strip().lower() in ("1", "true", "yes"):
            options["trt_fp16_enable"] = "1"
        cache = Path(os.getenv("OWL2_TRT_CACHE", "/tmp/owl2-trt"))
        try:
            cache.mkdir(parents=True, exist_ok=True)
            options["trt_engine_cache_path"] = str(cache)
        except OSError as exc:
            # Read-only root filesystem without a writable /tmp: TensorRT still runs,
            # it just pays the build cost on every start.
            logger.warning(
                "TensorRT engine cache at %s is not writable (%s); engines will be "
                "rebuilt on every worker start",
                cache,
                exc,
            )
            options["trt_engine_cache_enable"] = "0"
            options["trt_timing_cache_enable"] = "0"
        return options

    def _ensure_session(self):
        if self._session is not None:
            return self._session

        import onnxruntime as ort

        if not self._model_path.exists():
            raise FileNotFoundError(f"model not found at {self._model_path}")

        providers = self._provider_choice()
        options = ort.SessionOptions()

        # Thread count is the single biggest lever on CPU throughput, and the default
        # is wrong in a container: ONNX Runtime sizes its intra-op pool from the
        # *node's* physical cores, not the pod's CPU limit. On this cluster that is
        # 20 threads inside a pod limited to 2, so the pool spends its time in
        # scheduler contention and cache thrash. Honour the cgroup quota instead.
        threads = self._intra_op_threads or effective_cpu_count()
        options.intra_op_num_threads = max(1, threads)
        # One frame at a time per process: sequential execution keeps memory flat and
        # avoids a second pool competing for the same cores.
        options.inter_op_num_threads = int(os.getenv("OWL2_INTER_OP_THREADS", "1"))
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # ORT_ENABLE_ALL is the default, but state it: `scripts/inspect_model.py`
        # reports latency from a plain session, and a pipeline that silently runs with
        # optimisations off looks like a slow model rather than a misconfiguration.
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # CPU memory arena OFF by default. Measured with scripts/measure_footprint.py in the
        # worker image (doc/vision-pipeline.md §13):
        #
        #   arena on   3465 MiB peak, 6825 ms/frame
        #   arena off  2042 MiB peak, 6463 ms/frame
        #
        # A 41% smaller footprint for the same latency. The arena exists to avoid
        # re-allocating between runs, which matters for thousands of small inferences per
        # second - not for one 960x960 pass every few seconds, where it simply holds a large
        # reservation for the process lifetime. Turning it off is what makes two workers fit
        # a 10 GiB node (2 x ~2.0 GiB instead of 2 x ~3.4 GiB).
        # OWL2_CPU_ARENA=1 restores the old behaviour for throughput experiments.
        arena_enabled = os.getenv("OWL2_CPU_ARENA", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        options.enable_cpu_mem_arena = arena_enabled
        # Memory pattern stays ON: disabling it as well cost latency (12.2 s/frame) for no
        # further memory saving (2027 MiB).
        options.enable_mem_pattern = True
        options.log_severity_level = 3

        logger.info(
            "loading OWLv2 from %s with providers %s (intra_op=%d, inter_op=%d)",
            self._model_path,
            providers,
            options.intra_op_num_threads,
            options.inter_op_num_threads,
        )
        started = time.perf_counter()
        session = ort.InferenceSession(
            str(self._model_path), options, providers=self._provider_spec(providers)
        )
        self._session = session
        self._providers = tuple(session.get_providers())
        logger.info(
            "OWLv2 loaded in %.1fs using %s with %d intra-op thread(s)",
            time.perf_counter() - started,
            self._providers,
            session.get_session_options().intra_op_num_threads,
        )

        # The text inputs are static per deployment: validate once, then reuse.
        text_input = next(
            (i for i in session.get_inputs() if i.name == "input_ids"), None
        )
        expected_length = None
        if text_input is not None and isinstance(text_input.shape[-1], int):
            expected_length = text_input.shape[-1]
        if self._text_query is None:
            self._text_query = load_text_query()
        self._text_length = expected_length
        self._input_ids, self._attention_mask = self._text_query.as_arrays(
            expected_length
        )
        return session

    def warmup(self) -> None:
        """One throwaway pass, so the first real frame is not the slow one."""
        session = self._ensure_session()
        height, width = self._expected_image_size(session)
        dummy = np.zeros((1, 3, height, width), dtype=np.float32)
        self.infer(dummy)

    @staticmethod
    def _expected_image_size(session) -> tuple[int, int]:
        shape = next(i for i in session.get_inputs() if i.name == "pixel_values").shape
        try:
            return int(shape[2]), int(shape[3])
        except (TypeError, ValueError) as exc:  # pragma: no cover - dynamic export
            raise RuntimeError(
                f"pixel_values has a dynamic spatial shape {shape}; this pipeline "
                "expects the fixed 960x960 export"
            ) from exc

    def close(self) -> None:
        self._session = None

    # -- inference ---------------------------------------------------------
    @property
    def providers(self) -> tuple[str, ...]:
        return self._providers

    @property
    def text_query(self) -> Optional[TextQuery]:
        return self._text_query

    def infer(
        self,
        pixel_values: np.ndarray,
        text_query: TextQuery | None = None,
    ) -> InferenceOutput:
        session = self._ensure_session()
        if pixel_values.ndim != 4:
            raise ValueError(
                f"expected a (N, 3, H, W) batch, got shape {pixel_values.shape}"
            )
        if pixel_values.dtype != np.float32:
            # Copy explicitly rather than letting ONNX Runtime do it internally,
            # where the cost is invisible.
            pixel_values = pixel_values.astype(np.float32, copy=False)

        batch = pixel_values.shape[0]
        if text_query is not None:
            # Per-camera prompt: validated against the graph's text length.
            ids, mask = text_query.as_arrays(self._text_length)
        else:
            ids = self._input_ids
            mask = self._attention_mask
        if batch != 1:
            ids = np.repeat(ids, batch, axis=0)
            mask = np.repeat(mask, batch, axis=0)

        logits, pred_boxes = session.run(
            None,
            {
                "pixel_values": pixel_values,
                "input_ids": ids,
                "attention_mask": mask,
            },
        )
        self._assert_not_saturated(logits)
        return InferenceOutput(logits=logits, pred_boxes=pred_boxes)

    @staticmethod
    def _assert_not_saturated(logits: np.ndarray) -> None:
        peak = float(np.abs(np.asarray(logits, dtype=np.float32)).max())
        if peak >= FP16_SATURATION_THRESHOLD:
            raise RuntimeError(
                f"model logits saturated at {peak:.0f} (fp16 limit). This happens "
                "when the text input is degenerate (e.g. all padding tokens) and "
                "would produce zero detections forever. Check "
                "OWL2_TEXT_IDS_PATH / scripts/encode_text_queries.py."
            )


#: The device ladder, best first. ``auto`` walks it and stops at the first rung the
#: machine can actually serve, which is what a deployment wants: the same image runs
#: on a workstation with a GPU and on a laptop without one.
DEVICE_CHOICES = ("auto", "tensorrt", "cuda", "cpu")


def _import_torch():
    """Import torch, or return ``None``.

    The pinned worker image does not install torch unless the transformers backend is
    enabled, so every caller must treat its absence as a configuration state rather
    than a crash.
    """
    try:
        import torch  # noqa: PLC0415 - optional dependency, imported lazily

        return torch
    except Exception:  # noqa: BLE001 - a missing or broken torch is the same outcome
        return None


def resolve_device(requested: Optional[str] = None) -> tuple[str, str, str]:
    """Resolve the inference device and engine.

    Returns:
        ``(device, engine, reason)`` where ``device`` is what to pass to ``.to()``,
        ``engine`` is one of ``tensorrt``/``cuda``/``cpu``, and ``reason`` explains a
        downgrade (empty when the request was served as asked).

    The ladder exists because the three rungs differ by an order of magnitude in
    throughput, not in correctness: the same weights produce the same boxes whether
    they run through a TensorRT engine, eager CUDA, or the CPU.
    """
    wanted = (requested or os.getenv("VISION_DEVICE", "auto")).strip().lower()
    if wanted not in DEVICE_CHOICES:
        wanted = "auto"

    # An explicit cpu request is served as asked, so it is answered before torch is
    # even imported: `reason` documents a downgrade, and there is none here. Reporting
    # "torch is not installed" for it (as this did) was both a lie about the request
    # and a test that passed only on machines that had torch.
    if wanted == "cpu":
        return "cpu", "cpu", ""

    torch = _import_torch()
    if torch is None:
        return "cpu", "cpu", "torch is not installed; the transformers backend cannot run"

    cuda_available = bool(torch.cuda.is_available())

    if wanted in ("cuda", "gpu"):
        if cuda_available:
            return "cuda", "cuda", ""
        return "cpu", "cpu", "no CUDA device is visible; using the CPU rung"
    if wanted in ("tensorrt", "trt"):
        if not cuda_available:
            return "cpu", "cpu", "TensorRT needs a CUDA device; using the CPU rung"
        if _tensorrt_available():
            return "cuda", "tensorrt", ""
        return (
            "cuda",
            "cuda",
            "torch-tensorrt is not installed; using eager CUDA (install torch-tensorrt "
            "for the TensorRT rung)",
        )

    # auto
    if not cuda_available:
        return "cpu", "cpu", "no CUDA device is visible; using the CPU rung"
    if _tensorrt_available():
        return "cuda", "tensorrt", ""
    return "cuda", "cuda", "torch-tensorrt is not installed; using eager CUDA"


def _tensorrt_available() -> bool:
    try:
        import torch_tensorrt  # noqa: F401, PLC0415 - capability probe

        return True
    except Exception:  # noqa: BLE001 - not installed or not loadable
        return False


class TorchOwl2Backend:
    """OWLv2 through ``transformers``, on the fastest device this machine can serve.

    Why this exists next to the ONNX artifact:

    * the exported graph bakes the text query in at export time - changing a prompt
      means re-exporting the model, which is why the operator console's prompt editor
      and the graph disagree about what is being asked for;
    * the transformers path takes the prompt per call, so a camera's prompts and
      thresholds are applied without a rebuild;
    * the exported artifact only has a CUDA provider and a CPU one. This backend adds
      the TensorRT rung and keeps the same text-per-call contract.

    It is deliberately lazy: construction does no I/O, so ``build_backend`` can be
    called at import time and a machine without torch still reports a useful status.
    """

    name = "owl2-torch"

    def __init__(
        self,
        model_id: Optional[str] = None,
        *,
        device: Optional[str] = None,
        text_query: TextQuery | None = None,
    ) -> None:
        self.model_id = (
            model_id
            or os.getenv("VISION_MODEL_ID", "").strip()
            or "google/owlv2-base-patch16-ensemble"
        )
        self.device, self.engine, self.reason = resolve_device(device)
        self._text_query = text_query
        self._model = None
        self._torch = None
        self._dtype = None

    # -- lifecycle --------------------------------------------------------- #

    def _ensure_model(self):
        if self._model is not None:
            return self._model

        torch = _import_torch()
        if torch is None:
            raise RuntimeError(
                "VISION_BACKEND=owl2-torch requires torch and transformers in the "
                "worker image (requirements/vision.txt)"
            )
        try:
            from transformers import Owlv2ForObjectDetection  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001 - report the real import error
            raise RuntimeError(
                f"the transformers backend needs the transformers package: {exc}"
            ) from exc

        self._dtype = torch.float16 if self.engine != "cpu" else torch.float32
        logger.info(
            "loading %s on %s (%s) as %s",
            self.model_id,
            self.device,
            self.engine,
            self._dtype,
        )
        model = Owlv2ForObjectDetection.from_pretrained(
            self.model_id, torch_dtype=self._dtype
        )
        model = model.to(self.device).eval()

        if self.engine == "tensorrt":
            model = self._compile_tensorrt(model)
        self._torch = torch
        self._model = model
        return model

    def _compile_tensorrt(self, model):
        """Compile the forward pass with torch-tensorrt, or fall back to eager CUDA.

        TensorRT builds its engine on the first forward, so the compile call itself is
        cheap and the cost lands in :meth:`warmup`. A failure here is not fatal: eager
        CUDA is a correct, slower rung of the same ladder.
        """
        try:
            import torch_tensorrt  # noqa: F401, PLC0415 - the backend resolves it

            logger.info("compiling the model with torch-tensorrt (first call builds the engine)")
            return self._torch.compile(model, backend="tensorrt")
        except Exception as exc:  # noqa: BLE001 - degrade, never fail
            logger.warning(
                "torch-tensorrt compilation unavailable (%s); using eager CUDA", exc
            )
            self.engine = "cuda"
            self.reason = f"torch-tensorrt failed: {exc}"
            return model

    def warmup(self) -> None:
        """Run one forward so the lazy load, the engine build and any fp16 cast happen
        before the first real frame - otherwise the first capture is seconds slower and
        looks like a dropped frame."""
        torch = _import_torch()
        if torch is None:
            raise RuntimeError("torch is not installed")
        dummy = np.zeros((1, 3, 960, 960), dtype=np.float32)
        self.infer(dummy)

    def close(self) -> None:
        self._model = None

    # -- inference --------------------------------------------------------- #

    def infer(
        self,
        pixel_values: np.ndarray,
        text_query: TextQuery | None = None,
    ) -> InferenceOutput:
        """One forward pass; returns the same raw shapes the ONNX path returns.

        ``pixel_values`` is already normalised and batched by the worker
        (`src.vision.preprocess`), so the processor is deliberately not used here: two
        preprocessing paths would be two sources of truth for what the model sees.
        """
        # Validate before loading: a caller passing the wrong shape or no prompt should
        # get that answer without waiting for a 600 MB download.
        if pixel_values.ndim != 4:
            raise ValueError(
                f"expected a (N, 3, H, W) batch, got shape {pixel_values.shape}"
            )

        query = text_query or self._text_query
        if query is None:
            raise ValueError(
                "the transformers backend needs a text query; pass one or set "
                "OWL2_TEXT_IDS_PATH"
            )
        ids, mask = query.as_arrays()

        torch = _import_torch()
        if torch is None:
            raise RuntimeError(
                "VISION_BACKEND=owl2-torch requires torch and transformers in the "
                "worker image (requirements/vision.txt)"
            )
        model = self._ensure_model()
        torch = self._torch

        with torch.no_grad():
            inputs = torch.from_numpy(np.ascontiguousarray(pixel_values, dtype=np.float32))
            out = model(
                pixel_values=inputs.to(self.device, self._dtype),
                input_ids=torch.from_numpy(ids).to(self.device),
                attention_mask=torch.from_numpy(mask).to(self.device),
            )

        logits = out.logits.float().cpu().numpy()
        pred_boxes = out.pred_boxes.float().cpu().numpy()
        Owl2OnnxBackend._assert_not_saturated(logits)
        return InferenceOutput(logits=logits, pred_boxes=pred_boxes)

    # -- status ------------------------------------------------------------ #

    @property
    def text_query(self) -> Optional[TextQuery]:
        return self._text_query

    @property
    def precision(self) -> str:
        return "float16" if self.engine != "cpu" else "float32"

    def status(self) -> dict:
        """What ``/status`` reports; loading is deferred, so it says so instead of
        pretending the model is resident."""
        return {
            "backend": self.name,
            "model_id": self.model_id,
            "device": self.device,
            "engine": self.engine,
            "precision": self.precision,
            "loaded": self._model is not None,
            "reason": self.reason or None,
        }


class SyntheticBackend:
    """Deterministic stand-in for load tests and pipeline tests.

    Returns a fixed number of high-confidence boxes derived from a hash of the
    image, so results are reproducible while still varying frame to frame. This is
    what allows `tests/pipeline` to prove the 60 FPS orchestration without a GPU.

    Cost is intentionally ~0 ms; add ``simulate_latency_ms`` to model a slow
    backend and exercise the backpressure/drop paths realistically.
    """

    name = "synthetic"

    def __init__(
        self,
        *,
        num_queries: int = 3600,
        num_detections: int = 2,
        score: float = 0.9,
        simulate_latency_ms: float = 0.0,
    ) -> None:
        self._num_queries = num_queries
        self._num_detections = min(num_detections, num_queries)
        self._score = score
        self._simulate_latency_ms = simulate_latency_ms

    def warmup(self) -> None:  # pragma: no cover - nothing to warm up
        return

    def close(self) -> None:  # pragma: no cover - nothing to release
        return

    def infer(
        self,
        pixel_values: np.ndarray,
        text_query: TextQuery | None = None,
    ) -> InferenceOutput:
        del text_query  # no text conditioning in the synthetic backend
        if self._simulate_latency_ms > 0:
            time.sleep(self._simulate_latency_ms / 1000.0)

        batch = pixel_values.shape[0]
        # A cheap content signature so frames differ deterministically.
        seed = int(abs(float(pixel_values.reshape(batch, -1).mean())) * 1e6) % 1000

        logits = np.full((batch, self._num_queries, 1), -20.0, dtype=np.float32)
        boxes = np.zeros((batch, self._num_queries, 4), dtype=np.float16)

        # Logit that sigmoids to `self._score`.
        score_logit = float(np.log(self._score / (1.0 - self._score)))
        rng = np.random.default_rng(seed)
        for b in range(batch):
            picks = rng.choice(self._num_queries, size=self._num_detections, replace=False)
            logits[b, picks, 0] = score_logit
            # Distinct, well-separated boxes in (cx, cy, w, h) form.
            for ordinal, index in enumerate(picks):
                cx = 0.2 + 0.15 * (ordinal % 4)
                cy = 0.3 + 0.1 * (ordinal // 4)
                boxes[b, index] = np.asarray([cx, cy, 0.1, 0.08], dtype=np.float16)
        return InferenceOutput(logits=logits, pred_boxes=boxes)


def build_backend(
    kind: str | None = None,
    *,
    model_path: str | Path | None = None,
    text_query: TextQuery | None = None,
    simulate_latency_ms: float = 0.0,
) -> InferenceBackend:
    """Construct the backend named by ``VISION_BACKEND`` (``owl2`` by default).

    Kinds:

    * ``owl2`` / ``owl2-onnx`` / ``onnx`` - the exported graph through ONNX Runtime.
    * ``owl2-torch`` / ``torch`` / ``transformers`` - OWLv2 through transformers, on
      the best device :func:`resolve_device` can serve (TensorRT, then CUDA, then CPU).
    * ``auto`` - ``owl2-torch`` when torch is importable, otherwise the ONNX graph.
      This is what the deployment sets: the same image serves a GPU node and a CPU one.
    * ``synthetic`` - exists so the orchestration can be load-tested and unit-tested
      without the 293 MB model or a GPU; it must never be selected in production.
    """
    resolved = (kind or os.getenv("VISION_BACKEND", "owl2")).strip().lower()

    if resolved == "auto":
        # The deployment default. Logged, because a silent downgrade to the ONNX graph
        # on a machine that was supposed to have torch is exactly the kind of change a
        # performance regression report needs to be able to see.
        resolved = "owl2-torch" if _import_torch() is not None else "owl2"
        logger.info("VISION_BACKEND=auto resolved to %s", resolved)

    if resolved in ("owl2-torch", "torch", "transformers"):
        if text_query is None:
            # Not fatal here, unlike the ONNX path: the transformers backend takes the
            # prompt per call, and a pipeline that always sends per-camera queries does
            # not need a baked-in one. Missing tokeniser files are therefore logged,
            # not raised.
            try:
                text_query = load_text_query()
            except Exception as exc:  # noqa: BLE001 - reported, not fatal
                logger.info(
                    "no tokenised prompt available (%s); the worker will pass "
                    "per-camera queries",
                    exc,
                )
        return TorchOwl2Backend(model_path, text_query=text_query)

    if resolved in ("synthetic", "mock", "fake"):
        logger.warning(
            "VISION_BACKEND=%s - the synthetic backend returns fabricated "
            "detections; never use it in production",
            resolved,
        )
        return SyntheticBackend(simulate_latency_ms=simulate_latency_ms)

    if resolved in ("owl2", "owl2-onnx", "onnx"):
        resolved_model = model_path or os.getenv(
            "OWL2_MODEL_PATH",
            str(
                Path(__file__).resolve().parents[1]
                / "owl"
                / "models"
                / "cuda"
                / "owl2_model.onnx"
            ),
        )
        # Load the tokenised prompt from OWL2_TEXT_IDS_PATH when the caller did not
        # supply one. Omitting this made the deployed backend unconstructible: it
        # passed text_query=None together with VISION_LABELS and tripped its own
        # "labels= requires a text_query" check, so every real task failed. Unit
        # tests always injected a TextQuery, which is exactly why it was invisible
        # until the first live cluster run.
        if text_query is None:
            text_query = load_text_query()
        extra_labels = tuple(
            label.strip()
            for label in os.getenv("VISION_LABELS", "").split(",")
            if label.strip()
        )
        return Owl2OnnxBackend(
            resolved_model,
            text_query=text_query,
            labels=extra_labels or None,
        )

    raise ValueError(
        f"unknown VISION_BACKEND={resolved!r}; expected 'owl2', 'owl2-torch', "
        "'auto' or 'synthetic'"
    )
