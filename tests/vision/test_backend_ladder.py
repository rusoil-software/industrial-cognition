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
"""The device ladder and the transformers backend's contract.

Torch is not installed in the pinned development venv, so these tests assert the
*decisions* rather than run inference: which rung is chosen on a machine with and
without CUDA, what happens when the requested rung is unavailable, and that the
backend refuses to guess a prompt. That is the part that has gone wrong before - a
backend that silently fell back to something slower, or to an empty text query, and
reported nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.vision.backend import (
    DEVICE_CHOICES,
    Owl2OnnxBackend,
    SyntheticBackend,
    TextQuery,
    TorchOwl2Backend,
    build_backend,
    resolve_device,
)

PROMPT = TextQuery(
    labels=("metal_sheet",),
    input_ids=(49406, 3208, 2368) + (49407,) * 13,
    attention_mask=(1, 1, 1) + (0,) * 13,
)


class _FakeCuda:
    """Stand-in for ``torch`` so the ladder can be exercised without torch."""

    def __init__(self, available: bool) -> None:
        self.cuda = type("Cuda", (), {"is_available": staticmethod(lambda: available)})()


def test_the_ladder_names_are_stable():
    assert DEVICE_CHOICES == ("auto", "tensorrt", "cuda", "cpu")


def test_cpu_is_always_accepted(monkeypatch):
    """An explicit cpu request is served as asked, whether or not torch is installed.

    This assertion used to depend on the machine: torch is present in the development
    venv and absent in CI, and the ladder reported "torch is not installed" as if a
    downgrade had happened. Pin the CI condition here so the two cannot drift again.
    """
    import src.vision.backend as backend_module

    monkeypatch.setattr(backend_module, "_import_torch", lambda: None)
    device, engine, reason = resolve_device("cpu")
    assert (device, engine) == ("cpu", "cpu")
    assert reason == ""


def test_cpu_does_not_import_torch_at_all(monkeypatch):
    """Asking for the CPU rung must not pay for importing torch - on a GPU-less edge
    box that import is the difference between a 3 s and a 20 s start."""
    import src.vision.backend as backend_module

    def _explode():
        raise AssertionError("resolve_device('cpu') must not import torch")

    monkeypatch.setattr(backend_module, "_import_torch", _explode)
    assert resolve_device("cpu") == ("cpu", "cpu", "")


def test_an_unknown_device_is_treated_as_auto(monkeypatch):
    monkeypatch.setenv("VISION_DEVICE", "nonsense")
    device, engine, _reason = resolve_device(None)
    assert engine in ("tensorrt", "cuda", "cpu")
    assert device in ("cuda", "cpu")


def test_without_torch_the_ladder_says_so(monkeypatch):
    import src.vision.backend as backend_module

    monkeypatch.setattr(backend_module, "_import_torch", lambda: None)
    device, engine, reason = resolve_device("auto")
    assert (device, engine) == ("cpu", "cpu")
    assert "torch is not installed" in reason


def test_cuda_requested_without_a_device_downgrades_to_cpu(monkeypatch):
    import src.vision.backend as backend_module

    monkeypatch.setattr(backend_module, "_import_torch", lambda: _FakeCuda(False))
    device, engine, reason = resolve_device("cuda")
    assert (device, engine) == ("cpu", "cpu")
    assert "no CUDA device" in reason


def test_tensorrt_requested_without_cuda_downgrades_to_cpu(monkeypatch):
    import src.vision.backend as backend_module

    monkeypatch.setattr(backend_module, "_import_torch", lambda: _FakeCuda(False))
    device, engine, reason = resolve_device("tensorrt")
    assert (device, engine) == ("cpu", "cpu")
    assert "TensorRT needs a CUDA device" in reason


def test_cuda_requested_with_a_device_is_served(monkeypatch):
    import src.vision.backend as backend_module

    monkeypatch.setattr(backend_module, "_import_torch", lambda: _FakeCuda(True))
    monkeypatch.setattr(backend_module, "_tensorrt_available", lambda: False)
    device, engine, reason = resolve_device("cuda")
    assert (device, engine) == ("cuda", "cuda")
    assert reason == ""


def test_tensorrt_is_preferred_when_it_is_installed(monkeypatch):
    import src.vision.backend as backend_module

    monkeypatch.setattr(backend_module, "_import_torch", lambda: _FakeCuda(True))
    monkeypatch.setattr(backend_module, "_tensorrt_available", lambda: True)
    device, engine, reason = resolve_device("auto")
    assert (device, engine) == ("cuda", "tensorrt")
    assert reason == ""


def test_auto_falls_to_eager_cuda_when_tensorrt_is_missing(monkeypatch):
    import src.vision.backend as backend_module

    monkeypatch.setattr(backend_module, "_import_torch", lambda: _FakeCuda(True))
    monkeypatch.setattr(backend_module, "_tensorrt_available", lambda: False)
    device, engine, reason = resolve_device("auto")
    assert (device, engine) == ("cuda", "cuda")
    assert "torch-tensorrt is not installed" in reason


def test_the_torch_backend_does_no_io_until_it_is_used(monkeypatch):
    """``build_backend`` runs at worker start; loading weights there would make an
    unconfigured machine slow rather than wrong."""
    import src.vision.backend as backend_module

    monkeypatch.setattr(backend_module, "_import_torch", lambda: None)
    backend = TorchOwl2Backend("google/owlv2-base-patch16-ensemble", device="cpu")
    status = backend.status()
    assert status["backend"] == "owl2-torch"
    assert status["loaded"] is False
    assert status["precision"] == "float32"
    assert status["model_id"] == "google/owlv2-base-patch16-ensemble"


def test_the_torch_backend_reports_fp16_only_off_the_cpu(monkeypatch):
    import src.vision.backend as backend_module

    monkeypatch.setattr(backend_module, "_import_torch", lambda: _FakeCuda(True))
    monkeypatch.setattr(backend_module, "_tensorrt_available", lambda: False)
    backend = TorchOwl2Backend("x", device="cuda")
    assert backend.precision == "float16"
    assert backend.status()["engine"] == "cuda"


def test_the_torch_backend_requires_a_prompt():
    backend = TorchOwl2Backend("x", device="cpu")
    with pytest.raises(ValueError, match="needs a text query"):
        backend.infer(np.zeros((1, 3, 960, 960), dtype=np.float32))


def test_the_torch_backend_checks_the_batch_shape():
    backend = TorchOwl2Backend("x", device="cpu", text_query=PROMPT)
    with pytest.raises(ValueError, match="expected a \\(N, 3, H, W\\) batch"):
        backend.infer(np.zeros((3, 960, 960), dtype=np.float32))


def test_the_torch_backend_explains_missing_torch(monkeypatch):
    import src.vision.backend as backend_module

    backend = TorchOwl2Backend("x", device="cpu", text_query=PROMPT)
    monkeypatch.setattr(backend_module, "_import_torch", lambda: None)
    with pytest.raises(RuntimeError, match="requires torch"):
        backend.infer(np.zeros((1, 3, 960, 960), dtype=np.float32))


def test_build_backend_selects_the_torch_backend_by_name(monkeypatch):
    import src.vision.backend as backend_module

    monkeypatch.setattr(backend_module, "_import_torch", lambda: None)
    backend = build_backend("owl2-torch", text_query=PROMPT)
    assert isinstance(backend, TorchOwl2Backend)
    assert backend.text_query is PROMPT


def test_auto_resolves_to_the_torch_backend_when_torch_exists(monkeypatch):
    import src.vision.backend as backend_module

    monkeypatch.setattr(backend_module, "_import_torch", lambda: _FakeCuda(False))
    backend = build_backend("auto", text_query=PROMPT)
    assert isinstance(backend, TorchOwl2Backend)


def test_auto_resolves_to_the_graph_when_torch_is_absent(monkeypatch, tmp_path):
    import src.vision.backend as backend_module

    monkeypatch.setattr(backend_module, "_import_torch", lambda: None)
    monkeypatch.setenv("OWL2_MODEL_PATH", str(tmp_path / "model.onnx"))
    backend = build_backend("auto", text_query=PROMPT)
    assert isinstance(backend, Owl2OnnxBackend)


def test_the_synthetic_backend_is_still_selectable():
    assert isinstance(build_backend("synthetic"), SyntheticBackend)


def test_an_unknown_backend_names_the_options():
    with pytest.raises(ValueError, match="owl2-torch"):
        build_backend("magic")
