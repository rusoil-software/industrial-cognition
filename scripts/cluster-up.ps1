#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Bring the Docker engine and the minikube node up - offline when asked.

.DESCRIPTION
    Docker Desktop and minikube do not survive being switched off, and a `minikube start`
    that runs while the engine is still booting fails in a way that looks like a broken
    cluster. Both entry points need exactly the same two repairs, so they live here once
    instead of drifting apart in `install.ps1` and `scripts/console.ps1`.

    With -Offline nothing is downloaded:

      * `--preload=false` - by default `minikube start` fetches a ~200 MB preloaded-image
        tarball on every start. That is the download a target machine with no route to the
        internet (or a metered link) cannot afford.
      * `--cache-images=false` - skip the cached-image step, which pulls anything missing.
      * `--auto-update-drivers=false` - no driver manifest refresh.
      * `--base-image` is pinned to the kicbase image already in the local Docker daemon,
        so a node that has to be re-created uses the copy on disk instead of gcr.io.
      * `--kubernetes-version` is pinned to the version in the existing profile, because
        an empty `--kubernetes-version` means "resolve stable", which is a network call.
      * the update-check and error-report prompts are switched off through their
        environment variables; they are small requests, but they are still requests.

    Restoring a *stopped* node needs none of this - minikube starts the existing
    container - but the flags cost nothing and keep the path honest when Docker has
    thrown the container away.

.PARAMETER MemoryMB
    Memory for the minikube node (default 10240).

.PARAMETER Cpus
    CPUs for the minikube node (default 8).

.PARAMETER Offline
    Use only what is already cached on this machine; fail rather than download.

.PARAMETER Recreate
    Delete the cluster before starting it. Destroys every volume in the node - the
    database, the object store and the model cache. Refused while any claim in
    -Namespace is Bound, unless -AllowDataLoss is also given.

.PARAMETER AllowDataLoss
    Confirm that the volumes listed by the recreate guard really should be destroyed.

.PARAMETER Namespace
    Namespace inspected by the recreate guard (default `cogni-ns`).

.PARAMETER SkipMinikube
    Only make sure the Docker engine is up (used by `install.ps1 -SkipCluster`).

.PARAMETER Gpus
    GPU request for the node container, passed to `minikube start --gpus=...` (for
    example `all`). This is fixed when the node is created, so it needs `-Recreate` to
    take effect on an existing cluster. On this host Docker Desktop registers the
    `nvidia` runtime and the node then sees the card; without it the vision worker
    silently runs on CPU.

.PARAMETER DockerTimeoutSeconds
    How long to wait for Docker Desktop to start (default 180).

.PARAMETER StartTimeoutSeconds
    How long minikube may spend starting the cluster (default 900).

.EXAMPLE
    ./scripts/cluster-up.ps1
    ./scripts/cluster-up.ps1 -Offline -MemoryMB 12288
#>
param(
    [int]$MemoryMB = 10240,
    [int]$Cpus = 8,
    [switch]$Offline,
    [switch]$Recreate,
    [switch]$AllowDataLoss,
    [string]$Namespace = "cogni-ns",
    [switch]$SkipMinikube,
    [string]$Gpus = "",
    [int]$DockerTimeoutSeconds = 180,
    [int]$StartTimeoutSeconds = 900
)

$ErrorActionPreference = "Continue"

function Step([string]$Message) { Write-Host "`n==> $Message" -ForegroundColor Cyan }
function Good([string]$Message) { Write-Host "    $Message" -ForegroundColor Green }
function Warn([string]$Message) { Write-Host "warning: $Message" -ForegroundColor Yellow }
function Fail([string]$Message, [string]$Hint = "") {
    Write-Host "error: $Message" -ForegroundColor Red
    if ($Hint) { Write-Host $Hint -ForegroundColor Yellow }
    exit 1
}

# Native stderr is not fatal here (see scripts/console.ps1 for the full story): minikube
# and docker both write progress and deprecation notices there.
#
# Resolving the executable matters. `Get-Command docker -CommandType Application` returns
# EVERY application called docker, and Docker Desktop's bin directory ships two: a
# docker.exe and an extension-less docker shim for the POSIX shells. `& $app.Source`
# then receives an array, PowerShell joins the array with spaces into one command name,
# and the result is 'The term "C:\...\docker.exe C:\...\docker" is not recognized'. Pick
# one .exe path, and use .Path (the full path) with .Source as the fallback.
function Resolve-NativeExe([string]$Exe) {
    $candidates = @(Get-Command $Exe -CommandType Application -All -ErrorAction SilentlyContinue)
    if ($candidates.Count -eq 0) { return $null }

    # Do not name this $exe: variables are case-insensitive, so it would be the
    # [string]-constrained parameter $Exe, and assigning an array to it stringifies the
    # array into one long name -- the very failure this function exists to prevent.
    $matched = @($candidates | Where-Object { $_.Source -like "*.exe" })
    if ($matched.Count -eq 0) { $matched = $candidates }

    $first = $matched[0]
    if ($first.Path) { return $first.Path }
    return $first.Source
}

function Invoke-Native([string]$Exe, [string[]]$Arguments) {
    $path = Resolve-NativeExe $Exe
    if (-not $path) {
        $global:LASTEXITCODE = 127
        return $null
    }
    $out = & $path @Arguments 2>$null
    $global:LASTEXITCODE = $LASTEXITCODE
    return $out
}

function Get-DockerServerVersion {
    $version = Invoke-Native "docker" @("version", "--format", "{{.Server.Version}}")
    if ($LASTEXITCODE -ne 0 -or -not $version) { return $null }
    return ($version | Select-Object -First 1).ToString().Trim()
}

function Start-DockerEngine {
    <#
        Docker Desktop takes 20-90 s to answer after the process exists, and its failure
        mode is silence rather than an error, so the only honest test is asking the daemon
        for its version until it answers.
    #>
    $desktop = "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    if (-not (Test-Path $desktop)) { return $null }

    Step "starting Docker Desktop"
    Start-Process $desktop | Out-Null
    $deadline = (Get-Date).AddSeconds($DockerTimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 3
        $version = Get-DockerServerVersion
        if ($version) { return $version }
    }
    return $null
}

function Get-CachedKicBaseImage {
    <#
        The most recently built kicbase image already in the local Docker daemon, if any.

        Pinning `--base-image` is what turns "minikube will pull whatever it needs" into
        "use the copy that is already here". Creation time, not tag order, decides: tags
        sort as strings (v0.0.9 > v0.0.51), and the newest cached copy is the one the
        profile on this machine was most likely created with.
    #>
    $rows = Invoke-Native "docker" @(
        "image", "ls",
        "--filter", "reference=gcr.io/k8s-minikube/kicbase",
        "--format", "{{.CreatedAt}}|{{.Repository}}:{{.Tag}}"
    )
    if (-not $rows) { return $null }

    $usable = @($rows | Where-Object {
        $_ -match '\|gcr\.io/k8s-minikube/kicbase:[^|]+$' -and $_ -notmatch ':<none>$'
    })
    if ($usable.Count -eq 0) { return $null }

    $newest = ($usable | Sort-Object -Descending | Select-Object -First 1)
    return ($newest -split '\|')[-1].Trim()
}

function Get-ProfileKubernetesVersion {
    <#
        The Kubernetes version the existing profile was created with, read from disk.

        `--kubernetes-version` unset means "stable", and resolving that is a network call.
        When the profile exists the answer is already in its config file.
    #>
    $config = Join-Path $env:USERPROFILE ".minikube\profiles\minikube\config.json"
    if (-not (Test-Path $config)) { return $null }
    try {
        $json = Get-Content -Raw $config | ConvertFrom-Json
    } catch {
        return $null
    }
    $version = $json.KubernetesConfig.KubernetesVersion
    if ([string]::IsNullOrWhiteSpace($version)) { return $null }
    return $version.Trim()
}

# --------------------------------------------------------------------------- #
# Docker engine
# --------------------------------------------------------------------------- #
if (-not (Get-Command docker -CommandType Application -ErrorAction SilentlyContinue)) {
    Fail "docker is not installed or not on PATH."
}

Step "docker engine"
$engine = Get-DockerServerVersion
if (-not $engine) { $engine = Start-DockerEngine }
if (-not $engine) {
    Fail "the Docker engine is not responding." @"
  Start Docker Desktop, wait until it says "Engine running", and re-run this command.
  Nothing else here can work before the daemon answers.
"@
}
Good "docker $engine"

# `minikube delete` takes the node's volumes with it: the database, the object store and
# the 300 MB OWLv2 model cache. The flag that triggers it is called "Recreate", which
# sounds like "start over", not "delete my data" - so it is guarded here rather than
# trusted to whoever typed it.
#
# Only Bound claims count. A Pending claim holds nothing, and a namespace that does not
# exist yet (first install) yields no items at all, so both paths proceed normally.
function Get-DataAtRisk([string]$Namespace) {
    if (-not (Resolve-NativeExe "kubectl")) { return @() }
    $json = (Invoke-Native "kubectl" @("-n", $Namespace, "get", "persistentvolumeclaims", "-o", "json")) -join "`n"
    if (-not $json) { return @() }
    try { $parsed = $json | ConvertFrom-Json } catch { return @() }
    if (-not $parsed.items) { return @() }
    return @($parsed.items | Where-Object { $_.status.phase -eq "Bound" } | ForEach-Object {
            $size = $_.status.capacity.storage
            if (-not $size) { $size = $_.spec.resources.requests.storage }
            "{0} ({1})" -f $_.metadata.name, $size
        })
}

if ($SkipMinikube) {
    Good "cluster left as-is (-SkipMinikube)"
    exit 0
}

if (-not (Get-Command minikube -CommandType Application -ErrorAction SilentlyContinue)) {
    Fail "minikube is not installed or not on PATH."
}

if ($Recreate) {
    Step "checking what a delete would destroy"
    $atRisk = @(Get-DataAtRisk $Namespace)
    if ($atRisk.Count -eq 0) {
        Good "no bound volumes in namespace '$Namespace' - nothing to lose"
    }
    else {
        if (-not $AllowDataLoss) {
            Fail ("recreating the cluster would destroy $($atRisk.Count) volume(s) in '$Namespace':`n        " + ($atRisk -join "`n        ")) @"
    The cluster was NOT deleted.

    Back up first, then re-run with -AllowDataLoss:

      # database (row counts, schemas, alembic version)
      kubectl -n $Namespace exec postgres-0 -- pg_dump -U cogni -d cogni_db > cogni_db.sql

      # the model cache (skip if you can re-export it from src/owl/models/)
      kubectl -n $Namespace cp vision-<pod>:/app/models/owlv2_model.onnx ./owl2_model.onnx
      kubectl -n $Namespace cp vision-<pod>:/app/models/text_queries.json ./text_queries.json

    Then:  ./install.ps1 -Recreate -AllowDataLoss
    If the goal is only a bigger/smaller node, try -MemoryMB/-Cpus without -Recreate first:
    minikube can often grow in place, and `./console.cmd` restores a stopped cluster.
"@
        }
        Warn "$($atRisk.Count) volume(s) will be destroyed with the node: $($atRisk -join '; ')"
    }
    Step "deleting the minikube cluster"
    Invoke-Native "minikube" @("delete") | Out-Null
    Good "deleted"
}

# `minikube status --format` prints "Running" while still exiting 6 when the kubeconfig
# endpoint is stale, so the exit code is useless here and the text is the only signal.
# Match the whole output: a single line may be a warning rather than the state asked for.
#
# The host state alone is not proof of a working cluster. A Docker Desktop restart or a
# laptop resume routinely leaves `host: Running` with `kubelet: Stopped` and
# `apiserver: Stopped` - the node is there, the control plane is not, and every kubectl
# call fails with a connection error that looks identical to "minikube is down".
$statusLines = @(Invoke-Native "minikube" @("status", "--format", "{{.Host}}"))
$hostStatus = ($statusLines -join " ").Trim()
if (-not $hostStatus) { $hostStatus = "Nonexistent" }

$apiLines = @(Invoke-Native "minikube" @("status", "--format", "{{.APIServer}}"))
$apiStatus = ($apiLines -join " ").Trim()
if (-not $apiStatus) { $apiStatus = "Unknown" }

if (($hostStatus -like "*Running*") -and ($apiStatus -like "*Running*")) {
    Step "cluster"
    Good "minikube is already running"
    # A Docker Desktop restart can move the API server port while the kubeconfig keeps
    # pointing at the old one - which is indistinguishable from "the cluster is down".
    Invoke-Native "minikube" @("update-context") | Out-Null
    exit 0
}

if ($hostStatus -like "*Running*") {
    Step "cluster (node is up, control plane is '$apiStatus') - restarting it in place"
} else {
    Step "cluster (minikube, ${MemoryMB} MB, $Cpus CPUs) - was '$hostStatus'"
}
$startArgs = @(
    "start",
    "--driver=docker",
    "--memory=$MemoryMB",
    "--cpus=$Cpus",
    "--interactive=false",
    "--wait=apiserver,system_pods",
    "--wait-timeout=${StartTimeoutSeconds}s"
)

# GPU passthrough. This is a property of the *node container*, so it can only take
# effect when the node is created - `minikube delete` first (`-Recreate`). Naming a
# request here on an existing node is a no-op with a warning from minikube, which is
# why the flag is reported rather than assumed.
#
# The runtime switch is not optional: minikube refuses `--gpus` outright on containerd
# ("The gpus flag can only be used with the docker driver and docker container-runtime"),
# because the NVIDIA container runtime hook it relies on is a dockerd feature. So asking
# for a GPU changes the node's container runtime to docker for the whole profile - which
# also means `minikube image load` goes through `docker load` instead of `ctr`. Both
# work; the images are loaded by the installer either way.
if ($Gpus) {
    $startArgs += "--container-runtime=docker"
    $startArgs += "--gpus=$Gpus"
    Good "requesting GPU passthrough from Docker Desktop (--gpus=$Gpus, node runtime: docker)"
}

if ($Offline) {
    $env:MINIKUBE_WANTUPDATENOTIFICATION = "false"
    $env:MINIKUBE_WANTREPORTERRORPROMPT = "false"
    $startArgs += @(
        "--preload=false",
        "--cache-images=false",
        "--auto-update-drivers=false",
        "--download-only=false"
    )

    $baseImage = Get-CachedKicBaseImage
    if ($baseImage) {
        $startArgs += "--base-image=$baseImage"
        Good "using the cached base image $baseImage"
    } else {
        Warn "no cached kicbase image; a node that has to be re-created will need network access"
    }

    $kubeVersion = Get-ProfileKubernetesVersion
    if ($kubeVersion) {
        $startArgs += "--kubernetes-version=$kubeVersion"
        Good "pinning kubernetes $kubeVersion from the existing profile"
    }
}

& (Resolve-NativeExe "minikube") @startArgs
if ($LASTEXITCODE -ne 0) {
    if ($Offline) {
        Fail "minikube could not start without downloading anything (exit $LASTEXITCODE)." @"
  Offline mode only reuses a node that already exists on this machine. If Docker
  Desktop removed it, or minikube needs a new base image or Kubernetes version, this
  machine needs network access - run ./install.ps1 where it has one.
"@
    }
    Fail "minikube start failed (exit $LASTEXITCODE)." @"
  'No space left on device' and 'apiserver did not become healthy' are both fixed by a
  smaller node or a clean one:  ./install.ps1 -Recreate -MemoryMB 12288
"@
}

Invoke-Native "minikube" @("update-context") | Out-Null
Good "minikube is running"

# The device plugin is the second half of GPU passthrough, and the half that is easy to
# forget: `--gpus` lets the node container see the card, but nothing advertises it as a
# schedulable `nvidia.com/gpu` resource until this addon runs. Without it a Deployment
# that asks for a GPU stays Pending forever with "0/1 nodes are available: 1
# Insufficient nvidia.com/gpu" - which reads like a broken manifest rather than a
# missing plugin. Only done when a GPU was requested: on a CPU-only machine the addon
# would install a DaemonSet that can never work.
if ($Gpus) {
    Step "nvidia device plugin"
    Invoke-Native "minikube" @("addons", "enable", "nvidia-device-plugin") | Out-Null
    if ($global:LASTEXITCODE -ne 0) {
        Warn "the nvidia-device-plugin addon could not be enabled; a GPU Deployment will stay Pending"
    } else {
        Good "device plugin enabled (the addon may still be pulling its image)"
    }
}

exit 0
