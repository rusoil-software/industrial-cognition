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
"""The recreate guard in `scripts/cluster-up.ps1`.

`minikube delete` takes the node's volumes with it, so the delete has to sit behind a
check that reads the bound claims first and refuses without `-AllowDataLoss`. The
script is PowerShell, which the unit job cannot execute on Linux, so these tests read
the source and assert the *order* of the two operations - the property that is silent
when it breaks and expensive when it does.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CLUSTER_UP = REPO_ROOT / "scripts" / "cluster-up.ps1"
INSTALL_PS1 = REPO_ROOT / "install.ps1"
K8S_DOC = REPO_ROOT / "doc" / "k8s.md"


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_the_delete_is_guarded_by_a_data_check() -> None:
    text = _source(CLUSTER_UP)
    check = text.index("Get-DataAtRisk")
    delete = text.index('Invoke-Native "minikube" @("delete")')
    assert check < delete, "the volume check must run before minikube delete"


def test_recreate_is_refused_without_allow_data_loss() -> None:
    text = _source(CLUSTER_UP)
    guard = text[text.index("if ($Recreate) {") :]
    refusal = guard.index("-not $AllowDataLoss")
    delete = guard.index('Invoke-Native "minikube" @("delete")')
    assert refusal < delete, "the -AllowDataLoss refusal must precede the delete"


def test_the_guard_both_parameters_exist_and_are_documented() -> None:
    cluster = _source(CLUSTER_UP)
    install = _source(INSTALL_PS1)
    assert "[switch]$AllowDataLoss" in cluster
    assert "[switch]$AllowDataLoss" in install
    # `install.cmd --allow-data-loss` arrives as `-allow-data-loss`, which only binds
    # through an explicit alias; a hyphenated name is not matched by PowerShell.
    assert '[Alias("allow-data-loss")]' in install
    assert ".PARAMETER AllowDataLoss" in cluster
    assert ".PARAMETER AllowDataLoss" in install


def test_install_forwards_the_flag_and_the_namespace() -> None:
    install = _source(INSTALL_PS1)
    # The invocation itself uses `$clusterUp`; only the Join-Path above it spells the file.
    invocation = next(
        line for line in install.splitlines() if "$clusterUp" in line and "-Recreate:" in line
    )
    assert "-AllowDataLoss:$AllowDataLoss" in invocation
    assert "-Namespace $Namespace" in invocation


def test_the_guard_only_counts_bound_claims() -> None:
    text = _source(CLUSTER_UP)
    function = text[text.index("function Get-DataAtRisk") : text.index("if ($SkipMinikube)")]
    assert '$_.status.phase -eq "Bound"' in function
    # A missing namespace, or one with no claims, must not block a first install.
    assert "if (-not $parsed.items) { return @() }" in function


def test_the_backup_the_refusal_prints_is_documented() -> None:
    doc = _source(K8S_DOC)
    section = doc[doc.index("### `-Recreate` refuses to delete data") :]
    assert "pg_dump -U cogni -d cogni_db" in section
    assert "owl2_model.onnx" in section
    assert "-AllowDataLoss" in section


def test_the_refusal_names_every_volume_it_would_destroy() -> None:
    text = _source(CLUSTER_UP)
    guard = text[text.index("if ($Recreate) {") :]
    # The message is built from the collected list, not hard-coded, so a new claim
    # cannot be destroyed silently by a stale sentence.
    assert "would destroy $($atRisk.Count) volume(s)" in guard
    assert re.search(r"\$atRisk -join", guard) is not None
