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
"""Contract tests for the ONNX Runtime provider chain (ladder A).

The chain is the whole GPU story for the shipped artifact: `onnxruntime-gpu`
advertises `CUDAExecutionProvider` and `TensorrtExecutionProvider`, but whether a
session really gets one of them depends on the CUDA runtime being loadable and on the
`tensorrt` Python package being importable. These tests pin the decisions that are
easy to regress:

* a requested rung that is missing is DROPPED, not fatal - a worker that refuses to
  start is worse than one that serves on the next rung and says so;
* the CPU provider always ends the chain, because ONNX Runtime needs a provider that
  can run the nodes TensorRT and CUDA reject;
* TensorRT gets an engine cache (otherwise every restart recompiles the graph) and
  fp16 stays off unless asked for, because this graph's text path saturates at fp16.

These tests never create a session: `_provider_choice` and `_provider_spec` are the
seam, and `onnxruntime.get_available_providers` is the only thing faked.
"""

from __future__ import annotations

import logging

import pytest

from src.vision.backend import (
    CPU_PROVIDER,
    CUDA_PROVIDER,
    TRT_PROVIDER,
    Owl2OnnxBackend,
)


def _backend(**kwargs) -> Owl2OnnxBackend:
    return Owl2OnnxBackend("unused.onnx", **kwargs)


def _fake_providers(monkeypatch, providers):
    """Replace the ONNX Runtime capability list, keeping the module importable."""
    ort = pytest.importorskip("onnxruntime")
    monkeypatch.setattr(ort, "get_available_providers", lambda: list(providers))


def _fake_tensorrt(monkeypatch, usable: bool):
    from src.vision import backend as backend_module

    monkeypatch.setattr(backend_module, "_tensorrt_usable", lambda: usable)


def test_a_short_chain_is_expanded_to_provider_names(monkeypatch):
    _fake_tensorrt(monkeypatch, True)
    backend = _backend(execution_provider="tensorrt,cuda,cpu")

    assert backend._requested_chain() == [TRT_PROVIDER, CUDA_PROVIDER, CPU_PROVIDER]


def test_semicolons_and_case_are_tolerated(monkeypatch):
    _fake_tensorrt(monkeypatch, True)
    backend = _backend(execution_provider=" TRT ; Gpu ")

    assert backend._requested_chain() == [TRT_PROVIDER, CUDA_PROVIDER]


def test_an_unset_value_means_automatic():
    assert _backend()._requested_chain() == []


def test_the_cpu_provider_always_ends_the_chain(monkeypatch):
    _fake_providers(monkeypatch, [CUDA_PROVIDER, CPU_PROVIDER])
    backend = _backend(execution_provider="cuda")

    chosen = backend._provider_choice()

    assert chosen == [CUDA_PROVIDER, CPU_PROVIDER]


def test_a_missing_rung_is_dropped_instead_of_raising(monkeypatch, caplog):
    # A CPU-only onnxruntime wheel: asking for CUDA must degrade, not crash.
    _fake_providers(monkeypatch, [CPU_PROVIDER])
    backend = _backend(execution_provider="cuda,cpu")

    caplog.set_level(logging.WARNING)
    chosen = backend._provider_choice()

    assert chosen == [CPU_PROVIDER]
    assert "asked for" in caplog.text


def test_tensorrt_is_dropped_when_the_package_is_missing(monkeypatch, caplog):
    # onnxruntime-gpu advertises the provider; creating it needs the tensorrt module.
    _fake_providers(monkeypatch, [TRT_PROVIDER, CUDA_PROVIDER, CPU_PROVIDER])
    _fake_tensorrt(monkeypatch, False)
    backend = _backend(execution_provider="tensorrt,cuda,cpu")

    caplog.set_level(logging.WARNING)
    chosen = backend._provider_choice()

    assert chosen == [CUDA_PROVIDER, CPU_PROVIDER]
    assert TRT_PROVIDER not in chosen
    assert "tensorrt package is not importable" in caplog.text


def test_tensorrt_is_kept_when_the_package_imports(monkeypatch):
    _fake_providers(monkeypatch, [TRT_PROVIDER, CUDA_PROVIDER, CPU_PROVIDER])
    _fake_tensorrt(monkeypatch, True)
    backend = _backend(execution_provider="tensorrt,cuda,cpu")

    assert backend._provider_choice() == [TRT_PROVIDER, CUDA_PROVIDER, CPU_PROVIDER]


def test_automatic_prefers_tensorrt_then_cuda(monkeypatch):
    _fake_providers(monkeypatch, [TRT_PROVIDER, CUDA_PROVIDER, CPU_PROVIDER])
    _fake_tensorrt(monkeypatch, True)

    assert _backend()._provider_choice() == [
        TRT_PROVIDER,
        CUDA_PROVIDER,
        CPU_PROVIDER,
    ]


def test_automatic_without_tensorrt_uses_cuda(monkeypatch):
    _fake_providers(monkeypatch, [TRT_PROVIDER, CUDA_PROVIDER, CPU_PROVIDER])
    _fake_tensorrt(monkeypatch, False)

    assert _backend()._provider_choice() == [CUDA_PROVIDER, CPU_PROVIDER]


def test_automatic_without_a_gpu_is_cpu_only(monkeypatch):
    _fake_providers(monkeypatch, [CPU_PROVIDER])

    assert _backend()._provider_choice() == [CPU_PROVIDER]


def test_tensorrt_gets_an_engine_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("OWL2_TRT_CACHE", str(tmp_path / "engines"))
    options = Owl2OnnxBackend._tensorrt_options()

    assert options["trt_engine_cache_enable"] == "1"
    assert options["trt_engine_cache_path"] == str(tmp_path / "engines")
    assert (tmp_path / "engines").is_dir()


def test_fp16_is_off_unless_asked_for(monkeypatch):
    monkeypatch.delenv("OWL2_TRT_FP16", raising=False)

    assert "trt_fp16_enable" not in Owl2OnnxBackend._tensorrt_options()

    monkeypatch.setenv("OWL2_TRT_FP16", "1")
    assert Owl2OnnxBackend._tensorrt_options()["trt_fp16_enable"] == "1"


def test_an_unwritable_cache_disables_caching_rather_than_failing(
    monkeypatch, tmp_path, caplog
):
    # The worker runs with a read-only root filesystem unless a volume is mounted.
    block = tmp_path / "file-not-a-dir"
    block.write_text("occupied")
    monkeypatch.setenv("OWL2_TRT_CACHE", str(block / "engines"))

    caplog.set_level(logging.WARNING)
    options = Owl2OnnxBackend._tensorrt_options()

    assert options["trt_engine_cache_enable"] == "0"
    assert "not writable" in caplog.text


def test_the_cuda_provider_keeps_its_small_gpu_options(monkeypatch):
    _fake_providers(monkeypatch, [CUDA_PROVIDER, CPU_PROVIDER])
    backend = _backend(execution_provider="cuda,cpu")

    spec = backend._provider_spec(backend._provider_choice())

    assert spec[0][0] == CUDA_PROVIDER
    assert spec[0][1]["arena_extend_strategy"] == "kSameAsRequested"
    assert spec[1] == CPU_PROVIDER
