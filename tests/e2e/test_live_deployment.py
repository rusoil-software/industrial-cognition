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
"""End-to-end assertions against a *running* deployment.

The checks themselves live in `scripts/e2e_pipeline.py`, because the same file
has to run inside the api pod where pytest is not installed. This module is the
pytest face of it: one skip-able test that holds a release to the same standard
as the manual `pytest -m e2e` run.

Enable with a reachable deployment:

    kubectl -n cogni-ns port-forward svc/api 8080:80 &
    IC_E2E_URL=http://127.0.0.1:8080 IC_E2E_TOKEN=$(kubectl -n cogni-ns get secret \\
        industrial-cognition-secrets -o jsonpath='{.data.AUTH_TOKEN}' | base64 -d) \\
        pytest -m e2e -v

Without `IC_E2E_URL` the test skips, so a workstation or a CI job with no cluster
stays green - the same contract `tests/db` uses for `DATABASE_URL`.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "e2e_pipeline.py"

pytestmark = pytest.mark.e2e


def _load_checks_module():
    """Import `scripts/e2e_pipeline.py` by path; `scripts` is not a package."""
    spec = importlib.util.spec_from_file_location("e2e_pipeline", SCRIPT)
    assert spec is not None and spec.loader is not None, f"cannot load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def e2e_results() -> object:
    """Run the whole suite once and hand the outcomes to the test."""
    base_url = os.getenv("IC_E2E_URL")
    if not base_url:
        pytest.skip("set IC_E2E_URL to a reachable deployment to run the e2e suite")

    module = _load_checks_module()
    return module.run_all(
        module.Run(),
        base_url,
        os.getenv("IC_E2E_TOKEN") or os.getenv("AUTH_TOKEN", ""),
        vision_timeout=float(os.getenv("IC_E2E_VISION_TIMEOUT", "180")),
        detection_timeout=float(os.getenv("IC_E2E_DETECTION_TIMEOUT", "90")),
        skip_vision=os.getenv("IC_E2E_SKIP_VISION") == "1",
        skip_detection=os.getenv("IC_E2E_SKIP_DETECTION") == "1",
        skip_modbus=os.getenv("IC_E2E_SKIP_MODBUS") == "1",
    )


def test_live_deployment(e2e_results) -> None:
    """Every e2e check passes; the report names the ones that did not."""
    checks = e2e_results.checks
    assert checks, "the e2e suite produced no checks at all"

    for check in checks:
        print(f"[{check.status}] {check.name} - {check.detail}")

    failed = e2e_results.failed
    assert not failed, "e2e checks failed:\n" + "\n".join(
        f"  {check.name}: {check.detail}" for check in failed
    )
