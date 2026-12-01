#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Build, deploy and open Industrial Cognition on a local Kubernetes cluster.

.DESCRIPTION
    The whole sequence in one place, so nobody has to remember the order or paste six
    commands that half-fail:

      1. preflight   - docker, minikube, kubectl, and a *working* Docker engine
      2. cluster     - start minikube if needed, and refresh kubeconfig
      3. images      - build api + vision, load them into the node
      4. deploy      - kubectl apply -k
      5. database    - run Alembic as a Job
      6. rollout     - wait for the API
      7. console     - print the tokenised URL and open the browser

    Two things this deliberately does NOT do, because both were sources of confusing
    failures: it never `kubectl exec`s into a pod (a Pending pod cannot be exec'd into -
    "does not have a host assigned"), and it never port-forwards a Deployment. Migrations
    run as a Job; the console attaches to the Service.

    Idempotent: re-running rebuilds the images, re-applies the manifests and restarts the
    rollouts. Safe to run as a repair command.

.PARAMETER MemoryMB
    Memory for the minikube node (default 10240). The 293 MB model plus Postgres,
    RabbitMQ, Redis and MinIO do not fit in the default 2 GB.

.PARAMETER Cpus
    CPUs for the minikube node (default 8).

.PARAMETER Overlay
    Kustomize overlay to deploy: dev or prod (default dev).

.PARAMETER SkipCluster
    Use the current cluster as-is; do not start or recreate minikube.

.PARAMETER Recreate
    Delete the minikube cluster first. This destroys its volumes - the database, the
    object store and the model cache - so it is refused while data is present unless
    `-AllowDataLoss` is also passed.

.PARAMETER AllowDataLoss
    Confirm destroying the volumes the recreate guard found. Back up first; the guard
    prints the exact commands.

.PARAMETER SkipBuild
    Do not build: load the images that are already in the local Docker daemon and restart
    the workloads onto them. Faster iteration on manifests, and the offline repair path -
    fail if the image is not on the machine.

.PARAMETER NoCache
    Build with `--no-cache`. Use it when a dependency changed but the image still looks
    stale, or when the base image must be re-resolved. Slower: every layer runs again.

.PARAMETER Offline
    Use only what is already cached on this machine - no image pulls, no minikube preload
    tarball, no update checks. For a target machine with no route to the internet or a
    metered link. Building under -Offline only works when every Dockerfile step is cached.

.PARAMETER NoConsole
    Stop after the rollout instead of opening the console.

.EXAMPLE
    ./install.ps1
    ./install.ps1 -Recreate -MemoryMB 12288
    ./install.ps1 -SkipBuild -NoConsole
#>
param(
    [int]$MemoryMB = 10240,
    [int]$Cpus = 8,
    [ValidateSet("dev", "prod")][string]$Overlay = "dev",
    [string]$Namespace = "cogni-ns",
    [string]$Tag = "dev",
    [Alias("skip-cluster")][switch]$SkipCluster,
    [switch]$Recreate,
    [Alias("allow-data-loss")][switch]$AllowDataLoss,
    [Alias("skip-build")][switch]$SkipBuild,
    [Alias("no-cache")][switch]$NoCache,
    [switch]$Offline,
    [string]$Gpus = "",
    [Alias("no-console")][switch]$NoConsole,
    #: Expose the console on the local network over TLS. Off by default: a console
    #: that answers the plant's ethernet by accident is a decision, not a setting.
    [switch]$Lan,
    #: Name the certificate is issued for. Defaults to the machine name; clients
    #: that reach the box by address are covered by the IP names in the SANs.
    [string]$LanHost = "",
    #: Remove the ingress instead of installing it (the switch that takes the
    #: console back off the network without touching anything else).
    [Alias("no-lan")][switch]$NoLan,
    #: Re-issue the certificate (a new machine name, a new address, an expiry).
    [switch]$RotateTls
)

# "Continue", not "Stop": under Stop, PowerShell 5.1 turns *any* stderr line from a native
# program (kubectl and minikube both emit deprecation notices and progress there) into a
# terminating NativeCommandError. That killed the console launcher on kubectl's
# "v1 Endpoints is deprecated" warning. Every step below checks $LASTEXITCODE explicitly
# through Invoke-Checked/Fail, so a real failure still stops the install.
$ErrorActionPreference = "Continue"
# install.ps1 lives at the repository root, so $PSScriptRoot IS the root. Taking its
# parent - the natural-looking choice - walks above the checkout, and `docker build .`
# then fails with "The system cannot find the file specified" for src/.
$RepoRoot = $PSScriptRoot
Set-Location $RepoRoot

function Step([string]$Message) { Write-Host "`n==> $Message" -ForegroundColor Cyan }
function Ok([string]$Message) { Write-Host "    $Message" -ForegroundColor Green }
function Warn([string]$Message) { Write-Host "warning: $Message" -ForegroundColor Yellow }
function Fail([string]$Message, [string]$Hint = "") {
    Write-Host "error: $Message" -ForegroundColor Red
    if ($Hint) { Write-Host $Hint -ForegroundColor Yellow }
    exit 1
}

function Ensure-Secrets {
    <#
        Create k8s/base/secrets.env from the committed example with random values.

        The real file is git-ignored: a committed credential has been in every clone and
        every backup, and rotating it later does not undo that. Generated once per checkout;
        re-running the installer never rotates existing values, because changing the
        database password here would not change it inside the database itself and the pods
        would simply stop connecting.
    #>
    $target = Join-Path $RepoRoot "k8s/base/secrets.env"
    if (Test-Path $target) {
        # A file from an older checkout may still carry the example token. Rotating
        # it here is safe: it invalidates old token links, not the database.
        $existing = Get-Content $target -Raw
        if ($existing -match "AUTH_TOKEN=cogni-dev-console-token") {
            $token = & $sha256Token
            $existing = $existing -replace "AUTH_TOKEN=cogni-dev-console-token", "AUTH_TOKEN=$token"
            [System.IO.File]::WriteAllText($target, $existing, (New-Object System.Text.UTF8Encoding($false)))
            Warn "rotated the placeholder AUTH_TOKEN in k8s/base/secrets.env to a 64-hex value"
        }
        Ok "k8s/base/secrets.env exists (left untouched)"
        return
    }

    $example = Join-Path $RepoRoot "k8s/base/secrets.env.example"
    if (-not (Test-Path $example)) { Fail "k8s/base/secrets.env.example is missing" }

    $random = { -join ((48..57) + (97..122) | Get-Random -Count 32 | ForEach-Object { [char]$_ }) }
    # The installation token is what an operator pastes into the console, so it is
    # a SHA-256-shaped 64 hex characters: long enough to be a real secret, short
    # enough to be copied by hand, and clearly not a placeholder when it changes.
    $sha256Token = {
        $bytes = New-Object byte[] 32
        $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
        try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
        -join ($bytes | ForEach-Object { $_.ToString('x2') })
    }
    # A Fernet key is 32 random bytes, urlsafe-base64 - not 32 random characters. The
    # vault rejects anything else, so it must be generated as bytes, not via $random.
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try {
        $buffer = New-Object byte[] 32
        $rng.GetBytes($buffer)
        $fernet = ([Convert]::ToBase64String($buffer)).Replace('+', '-').Replace('/', '_')
    } finally {
        $rng.Dispose()
    }
    $lines = foreach ($line in Get-Content $example) {
        if ($line -match '^([A-Z0-9_]+)=') {
            $key = $Matches[1]
            if ($key -eq 'CAMERA_CRED_KEY') {
                "$key=$fernet"
            }
            elseif ($key -eq 'AUTH_TOKEN') {
                "$key=$(& $sha256Token)"
            }
            # Keep identifiers stable (they appear in manifests); rotate every secret.
            elseif ($key -match '_(USER|DB|NAME|URL|KEY)$' -and $key -notmatch 'SECRET|PASS|TOKEN|COOKIE') {
                $line
            } else {
                "$key=$(& $random)"
            }
        } else {
            $line
        }
    }
    $lines | Set-Content -Path $target -Encoding utf8 -NoNewline:$false
    Ok "generated k8s/base/secrets.env with random credentials"
}

function Invoke-Checked([string]$What, [scriptblock]$Action) {
    & $Action
    if ($LASTEXITCODE -ne 0) { Fail "$What failed (exit $LASTEXITCODE)" }
}

# --------------------------------------------------------------------------- #
# 1. preflight
# --------------------------------------------------------------------------- #
Step "preflight"
foreach ($tool in @("docker", "minikube", "kubectl")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Fail "$tool is not installed or not on PATH."
    }
}

# --------------------------------------------------------------------------- #
# 2. cluster
# --------------------------------------------------------------------------- #
# The Docker engine and the minikube node are brought up by one shared script, because
# the console has to be able to apply the same two repairs without rebuilding anything.
# Two copies of this logic drifted apart once already: the installer learned to start
# Docker Desktop and the console never did, so a Docker restart left the console dead
# until somebody ran the installer again.
$clusterUp = Join-Path $RepoRoot "scripts/cluster-up.ps1"
& $clusterUp -MemoryMB $MemoryMB -Cpus $Cpus -Recreate:$Recreate -AllowDataLoss:$AllowDataLoss -Namespace $Namespace -SkipMinikube:$SkipCluster -Offline:$Offline -Gpus $Gpus
if ($LASTEXITCODE -ne 0) {
    Fail "the cluster could not be brought up (see the output above)."
}

# The cluster can be up and still be unusable: if minikube's addons failed while the
# API server was coming up, there is no default StorageClass, every PVC stays Pending,
# and the install fails much later with a misleading scheduling error. The doctor
# checks the dependencies in order and repairs the addons.
$doctor = Join-Path $RepoRoot "scripts/cluster-doctor.ps1"
& $doctor -Fix
if ($LASTEXITCODE -ne 0) {
    Fail "the cluster is not ready (see the doctor output above)."
}
Ok "cluster ready"

# --------------------------------------------------------------------------- #
# 3. images
# --------------------------------------------------------------------------- #
# The tag does not change between builds, so "which image is in the daemon" is not the
# question - "is it the one I just built" is. Printing id and creation time makes a
# cached, unchanged build visible instead of silently pretending to rebuild.
$apiImage = "industrial-cognition/api:$Tag"
$visionImage = "industrial-cognition/vision:$Tag"
# The console is its own image (nginx + ui/): a stylesheet change should not
# rebuild the 3.5 GB worker, and a static console keeps answering while the API
# pod crash-loops - which is exactly when an operator needs it.
$consoleImage = "industrial-cognition/ui:$Tag"

if (-not $SkipBuild) {
    Step "building images"
    if ($Offline) {
        Warn "-Offline: a build only succeeds while every Dockerfile layer is still cached"
    }
    $cacheFlags = @()
    if ($NoCache) {
        $cacheFlags = @("--no-cache")
        Ok "layer cache disabled (-NoCache)"
    }
    # The torch inference rung is opt-in (see requirements/vision-torch.txt): it costs
    # ~2.5 GB in the worker image. Set VISION_TORCH=1 in the environment to build it
    # into the image; VISION_BACKEND=owl2-torch then becomes selectable at run time.
    $visionTorch = if ($env:VISION_TORCH) { $env:VISION_TORCH } else { "0" }
    if ($visionTorch -ne "0") {
        Warn "VISION_TORCH=$visionTorch - the worker image will install torch (about 2.5 GB)"
    }
    # The CUDA runtime is opt-in for the same reason (a few hundred MB of shared
    # libraries). VISION_GPU=1 makes `onnxruntime-gpu` able to publish
    # CUDAExecutionProvider instead of silently serving on the CPU.
    $visionGpu = if ($env:VISION_GPU) { $env:VISION_GPU } else { "0" }
    if ($visionGpu -ne "0") {
        Ok "VISION_GPU=$visionGpu - the worker image will carry the CUDA 12 / cuDNN 9 runtime"
    }
    # TensorRT is the top rung of the ONNX provider chain. Opt-in for the same reason
    # torch is: engines are keyed to one (GPU, driver, TensorRT) triple.
    $visionTrt = if ($env:VISION_TRT) { $env:VISION_TRT } else { "0" }
    if ($visionTrt -ne "0") {
        Ok "VISION_TRT=$visionTrt - the worker image will carry the TensorRT runtime"
    }
    Invoke-Checked "api image build" {
        docker build @cacheFlags -f src/api/Dockerfile -t $apiImage .
    }
    # VISION_MODEL=1 bakes the OWLv2 graph and its tokenised text query into the
    # worker image, which is what removes the model-cache claim, the loader pod and
    # the "Bound but empty" failure mode (doc/model-image.md). On by default here and
    # in k8s/scripts/build-images.sh; the Dockerfile defaults to 0 so CI - which has
    # no artifact - keeps building the model-agnostic image.
    $visionModel = if ($env:VISION_MODEL) { $env:VISION_MODEL } else { "1" }
    if ($visionModel -eq "1") {
        $modelPath = Join-Path $RepoRoot "src/owl/models/cuda/owl2_model.onnx"
        if (-not (Test-Path $modelPath)) {
            Fail "VISION_MODEL=1 needs src/owl/models/cuda/owl2_model.onnx. Run scripts/export_model.py, or set VISION_MODEL=0 to build a worker that mounts the claim."
        }
        Ok "VISION_MODEL=1 - the worker image will carry the OWLv2 artifact"
    }
    Invoke-Checked "vision image build" {
        docker build @cacheFlags --build-arg "VISION_TORCH=$visionTorch" --build-arg "VISION_GPU=$visionGpu" --build-arg "VISION_TRT=$visionTrt" --build-arg "VISION_MODEL=$visionModel" -f src/vision/Dockerfile.worker -t $visionImage .
    }
    Invoke-Checked "console image build" {
        docker build @cacheFlags -f ui/Dockerfile -t $consoleImage .
    }
} else {
    Step "images (-SkipBuild: reusing what is already in the Docker daemon)"
}

foreach ($image in @($apiImage, $visionImage, $consoleImage)) {
    $identity = (docker image inspect $image --format '{{.Id}} {{.Created}}' 2>$null)
    if ($LASTEXITCODE -ne 0 -or -not $identity) {
        Fail "$image is not in the local Docker daemon." @"
  -SkipBuild reuses an existing build; there is none to reuse. Drop -SkipBuild, or build
  it first:  docker build -f src/api/Dockerfile -t $image .
"@
    }
    Ok ("{0}  {1}" -f $image, ($identity | Select-Object -First 1))
}

# Loading happens with or without -SkipBuild. A node that Docker Desktop re-created is
# empty even though this machine still has both images, and that is exactly the state
# `console` has to be able to repair without a network.
Step "loading images into the node"
# `minikube docker-env` does not work with the containerd runtime on Windows
# ("SSH_AGENT_START ... not yet supported"), so images are built with the default
# daemon and loaded explicitly.
Invoke-Checked "load api image" { minikube image load $apiImage }
Invoke-Checked "load vision image" { minikube image load $visionImage }
Invoke-Checked "load console image" { minikube image load $consoleImage }
Ok "loaded"

# --------------------------------------------------------------------------- #
# 4. deploy
# --------------------------------------------------------------------------- #
Step "credentials"
Ensure-Secrets

Step "applying k8s/overlays/$Overlay"
Invoke-Checked "kubectl apply" {
    kubectl apply -k "k8s/overlays/$Overlay" --request-timeout=120s
}

# --------------------------------------------------------------------------- #
# 5. database (a Job, not exec: exec needs a scheduled pod and this must not)
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# TLS for the local network
# --------------------------------------------------------------------------- #
#
# Two switches, one decision: `-Lan` puts the console on the network behind TLS,
# `-NoLan` takes it back off. The certificate is generated here, once, from the
# project's own internal CA (scripts/tls-selfsigned.ps1); re-running with
# `-RotateTls` re-issues it without touching the CA, so clients that imported the
# CA keep trusting the box.
if ($NoLan) {
    Step "removing the LAN ingress"
    kubectl -n $Namespace delete ingress industrial-cognition --ignore-not-found | Out-Null
} else {
    if (-not $LanHost) { $LanHost = ($env:COMPUTERNAME).ToLower() }

    if (-not $Lan) {
        Warn "the console is reachable from this machine only (no -Lan)"
    } else {
        Step "TLS for the local network ($LanHost)"
        $certificate = kubectl -n $Namespace get secret industrial-cognition-tls --ignore-not-found -o name
        if (-not $certificate -or $RotateTls) {
            # Every address the box answers on, minus loopback and the APIPA range:
            # a browser that typed https://<address> verifies an IP SAN.
            $addresses = @()
            try {
                $addresses = @(
                    Get-NetIPAddress -AddressFamily IPv4 -ErrorAction Stop |
                        Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
                        Select-Object -ExpandProperty IPAddress
                )
            } catch {
                Warn "could not enumerate local addresses; the certificate covers $LanHost only"
            }
            & "$PSScriptRoot/scripts/tls-selfsigned.ps1" -HostName $LanHost -Namespace $Namespace -ExtraIPs $addresses
            if ($LASTEXITCODE -ne 0) { Fail "the TLS certificate could not be created (see scripts/tls-selfsigned.ps1)" }
        } else {
            Ok "keeping the existing certificate (use -RotateTls to re-issue it)"
        }

        # The certificate is only half of it: an ingress with no controller is an
        # object nothing routes traffic for, which looks exactly like "it worked".
        $classes = kubectl get ingressclass -o name 2>$null
        if (-not $classes) {
            Warn "no ingress controller in the cluster: run 'minikube addons enable ingress' once"
            Warn "(it downloads the controller image the first time; afterwards it works offline)"
        }
        # A patch file, not `-p`: PowerShell re-quotes JSON on the way to a native
        # command line and kubectl then answers "invalid JSON patch", which reads
        # like a server error and is not one.
        $patchFile = Join-Path $env:TEMP "cogni-ingress-patch.json"
        # Two rules: the machine name (what the certificate's subject says) and a
        # catch-all with no host, so an operator who types the box's address gets
        # the console instead of the controller's default-backend 404.
        $rulePaths = '[{"path":"/","pathType":"Prefix","backend":{"service":{"name":"console","port":{"name":"http"}}}}]'
        $patchBody = '{"spec":{"rules":[' +
            '{"host":"' + $LanHost + '","http":{"paths":' + $rulePaths + '}},' +
            '{"http":{"paths":' + $rulePaths + '}}' +
            '],"tls":[{"hosts":["' + $LanHost + '"],"secretName":"industrial-cognition-tls"}]}}'
        [System.IO.File]::WriteAllText($patchFile, $patchBody, (New-Object System.Text.UTF8Encoding($false)))
        kubectl -n $Namespace patch ingress industrial-cognition --type=merge --patch-file=$patchFile | Out-Null
        if ($LASTEXITCODE -ne 0) { Warn "the ingress host could not be set to $LanHost" }
    }
}
Step "running database migrations as a Job"
$jobName = "alembic-migrate"
kubectl -n $Namespace delete job $jobName --ignore-not-found --request-timeout=30s | Out-Null

# Postgres must be *ready* before the Job is created. Creating it first "works" only
# because the Job retries: the first three attempts were lost to
# "connection to server ... port 5432 failed: Connection refused", and the fourth
# succeeded. That is three wasted minutes and a scary log full of tracebacks for anyone
# reading it. Waiting first turns it into one clean run.
Invoke-Checked "postgres ready" {
    kubectl -n $Namespace wait --for=condition=ready pod/postgres-0 --timeout=300s
}

$job = @"
apiVersion: batch/v1
kind: Job
metadata:
  name: $jobName
  namespace: $Namespace
spec:
  backoffLimit: 3
  ttlSecondsAfterFinished: 600
  template:
    spec:
      restartPolicy: Never
      containers:
        - name: migrate
          image: industrial-cognition/api:$Tag
          imagePullPolicy: IfNotPresent
          command: ["alembic", "upgrade", "head"]
          envFrom:
            - configMapRef: { name: industrial-cognition-config }
            - secretRef: { name: industrial-cognition-secrets }
"@
$jobPath = Join-Path ([IO.Path]::GetTempPath()) "cogni-migrate-job.yaml"
$job | Set-Content -Path $jobPath -Encoding utf8
Invoke-Checked "migration job" { kubectl apply -f $jobPath --request-timeout=60s }

Invoke-Checked "migration completed" {
    kubectl -n $Namespace wait --for=condition=complete "job/$jobName" --timeout=300s
}
Ok "alembic upgrade head"
kubectl -n $Namespace logs "job/$jobName" --tail=5 2>$null | ForEach-Object { "    $_" }

# --------------------------------------------------------------------------- #
# 6. rollout
# --------------------------------------------------------------------------- #
Step "restarting the workloads onto the new images"
# A rebuilt image keeps its tag, and the manifests use `imagePullPolicy: IfNotPresent`,
# so a pod that is already running never looks at the image again - even after
# `minikube image load` replaced it inside the node. Without this restart the installer
# builds and loads an image that nothing ever runs, which is exactly the "it says it
# rebuilt, but the service is still the old build" report.
$restarted = @()
foreach ($workload in @("api", "vision", "camera", "robot", "console")) {
    $existing = (kubectl -n $Namespace get deploy $workload --ignore-not-found -o name 2>$null)
    if ($existing) {
        Invoke-Checked "restart $workload" { kubectl -n $Namespace rollout restart "deploy/$workload" }
        $restarted += $workload
    }
}
if ($restarted.Count -eq 0) {
    Warn "no api/vision/camera/robot/console Deployment was found to restart"
} else {
    Ok ("restarted: " + ($restarted -join ", "))
}

Step "waiting for the api rollout"
Invoke-Checked "api rollout" {
    kubectl -n $Namespace rollout status deploy/api --timeout=420s
}
$visionWorkload = (kubectl -n $Namespace get deploy vision --ignore-not-found -o name 2>$null)
if ($visionWorkload) {
    Invoke-Checked "vision rollout" {
        kubectl -n $Namespace rollout status deploy/vision --timeout=420s
    }
}
$consoleWorkload = (kubectl -n $Namespace get deploy console --ignore-not-found -o name 2>$null)
if ($consoleWorkload) {
    Invoke-Checked "console rollout" {
        kubectl -n $Namespace rollout status deploy/console --timeout=120s
    }
}

if ($NoConsole) {
    Step "done"
    Write-Host "    Start the console with: ./scripts/console.ps1"
    exit 0
}

# --------------------------------------------------------------------------- #
# 7. console
# --------------------------------------------------------------------------- #
& "$PSScriptRoot/scripts/console.ps1" -Namespace $Namespace
