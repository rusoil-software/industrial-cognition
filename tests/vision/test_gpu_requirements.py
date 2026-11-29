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

"""The GPU wheel set is a hand-pinned compatibility claim; pin it down.

`onnxruntime-gpu` does not declare its CUDA or cuDNN dependency. Install it without those
libraries and it does not fail: it publishes only `CPUExecutionProvider` and serves at
9.5 s/frame while looking healthy. `requirements/vision-gpu.txt` is therefore the only thing
that makes the GPU rung real, and a careless edit there costs a silent 10x slowdown rather
than a red test — unless something asserts the contract. That is this module.

`doc/runtime-image.md` records why the wheels are used at all instead of a vendor base image.
"""

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[2]
VISION_REQUIREMENTS = REPO_ROOT / "requirements" / "vision.txt"
GPU_REQUIREMENTS = REPO_ROOT / "requirements" / "vision-gpu.txt"
WORKER_DOCKERFILE = REPO_ROOT / "src" / "vision" / "Dockerfile.worker"
INSTALL_PS1 = REPO_ROOT / "install.ps1"
BUILD_IMAGES = REPO_ROOT / "k8s" / "scripts" / "build-images.sh"
DECISION_DOC = REPO_ROOT / "doc" / "runtime-image.md"


def _requirements(path):
    """Return the requirement lines, comments and blanks removed."""
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            lines.append(line)
    return lines


def shared_object_dirs(names):
    """Map `nvidia-<name>-cu12` to the directory the wheel installs under site-packages.

    The wheels install to `site-packages/nvidia/<name>/lib`, with hyphens turned into
    underscores: `nvidia-cuda-runtime-cu12` -> `cuda_runtime`.
    """
    directories = []
    for name in names:
        stem = name.split("==")[0]
        if not stem.startswith("nvidia-") or not stem.endswith("-cu12"):
            continue
        directories.append(stem[len("nvidia-"):-len("-cu12")].replace("-", "_"))
    return directories


def test_the_worker_pins_exactly_one_onnxruntime_build():
    """Two runtimes in one image is a build failure; a floating one is a compatibility bet."""
    runtimes = [line for line in _requirements(VISION_REQUIREMENTS) if line.startswith("onnxruntime")]
    assert len(runtimes) == 1, f"expected one runtime pin, found {runtimes}"
    assert re.fullmatch(r"onnxruntime-gpu==\d+\.\d+\.\d+", runtimes[0]), (
        "the worker must pin an exact onnxruntime-gpu build, not a range: "
        f"got {runtimes[0]!r}"
    )


def test_the_cuda_wheels_are_the_cuda12_builds():
    """cuDNN 9 and CUDA 12 are what ORT 1.24 links against.

    A `-cu11` wheel next to a `-cu12` runtime loads without complaint and then fails at the
    first kernel launch, which is the least debuggable shape this failure can take.
    """
    wheels = _requirements(GPU_REQUIREMENTS)
    assert wheels, "requirements/vision-gpu.txt must pin the CUDA wheels"
    for wheel in wheels:
        assert wheel.endswith("-cu12") or "-cu12==" in wheel, f"{wheel} is not a CUDA 12 wheel"

    joined = "\n".join(wheels)
    assert "nvidia-cudnn-cu12==9." in joined, joined
    assert "nvidia-cuda-runtime-cu12==12." in joined, joined
    assert "nvidia-cublas-cu12==12." in joined, joined


def test_the_dockerfile_exports_a_library_path_for_every_wheel():
    """`onnxruntime-gpu` dlopen()s these by name, so the loader must be told where they are.

    Each wheel keeps its libraries in `site-packages/nvidia/<name>/lib`; a wheel that is
    installed but absent from LD_LIBRARY_PATH is the silent-CPU trap again.
    """
    dockerfile = WORKER_DOCKERFILE.read_text(encoding="utf-8")
    env_lines = [line for line in dockerfile.splitlines() if line.startswith("ENV LD_LIBRARY_PATH=")]
    assert env_lines, "the worker must extend LD_LIBRARY_PATH for the CUDA wheels"

    library_path = "\n".join(env_lines)
    for directory in shared_object_dirs(_requirements(GPU_REQUIREMENTS)):
        assert f"site-packages/nvidia/{directory}/lib" in library_path, (
            f"nvidia/{directory}/lib is installed but missing from LD_LIBRARY_PATH"
        )


def test_the_gpu_layer_is_opt_in_and_does_not_invalidate_the_worker_stack():
    """The expensive `pip install -r vision.txt` layer above must stay cached.

    `VISION_GPU` defaults to 0 in the Dockerfile so CI and the CPU rung build the same image,
    and the CUDA layer has to sit *after* the worker stack for that to hold.
    """
    dockerfile = WORKER_DOCKERFILE.read_text(encoding="utf-8")
    assert "ARG VISION_GPU=0" in dockerfile
    assert 'if [ "$VISION_GPU" = "1" ]' in dockerfile

    worker_stack = dockerfile.index("pip install --no-cache-dir -r requirements/vision.txt")
    gpu_layer = dockerfile.index('if [ "$VISION_GPU" = "1" ]')
    assert worker_stack < gpu_layer, "the GPU layer must come after the worker stack"


def test_both_installers_can_request_the_gpu_image():
    """A build argument nobody passes is a feature nobody can reach."""
    installer = INSTALL_PS1.read_text(encoding="utf-8")
    script = BUILD_IMAGES.read_text(encoding="utf-8")

    assert '--build-arg "VISION_GPU=' in installer
    assert "--build-arg \"VISION_GPU=" in script
    assert '$env:VISION_GPU' in installer
    assert "${VISION_GPU:-" in script


def test_the_decision_not_to_use_a_vendor_base_image_is_written_down():
    """The next reader will otherwise "simplify" the wheel set back into a base image."""
    doc = DECISION_DOC.read_text(encoding="utf-8")
    for rejected in ("azureml/onnxruntime", "nvcr.io/nvidia/onnxruntime", "nvidia/cuda"):
        assert rejected in doc, f"{rejected} is a candidate the document must account for"
    assert "CUDA 10.2" in doc
    assert "denied: requested access" in doc or "unauthorized" in doc
    assert "python:3.11-slim" in doc
