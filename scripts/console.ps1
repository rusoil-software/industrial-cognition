#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Open the Industrial Cognition operator console, like `jupyter lab` does.

.DESCRIPTION
    Resolves the deployment token, forwards the API service to localhost, waits until it
    actually answers, prints the URL and opens the browser.

    Before it forwards anything it makes sure there is something worth forwarding to. A
    Docker Desktop restart, or minikube stopped with the machine, leaves the cluster
    unreachable - and this script used to answer that with "run install.ps1", which
    rebuilds images and re-runs migrations to fix a container that is merely stopped.
    Now it starts the Docker engine and the existing minikube node itself, offline: the
    node comes back from its own container, and if Docker has thrown that container away
    the manifests and images are restored from what this machine already has. Nothing is
    downloaded - the network path stays `install.ps1`, which is the only step allowed to
    pull anything.

    Two deliberate choices, both learned from trying to do this by hand:

    * It forwards the **Service**, not a pod. `kubectl port-forward deploy/api` fails while
      a pod is Pending ("does not have a host assigned") and `exec` needs a scheduled pod,
      but the Service has endpoints as soon as one replica is ready - and this script waits
      for that instead of failing.
    * It never uses `kubectl exec`. Nothing about reaching the console should depend on a
      pod being schedulable.

    The token is printed because that is what Jupyter does: it is a throwaway development
    credential, and hiding it in a Secret while asking a human to type it is friction
    without security. Rotate AUTH_TOKEN/JWT_SECRET for anything shared.

.PARAMETER Port
    Local port to forward to (default 8080).

.PARAMETER Namespace
    Namespace of the deployment (default cogni-ns).

.PARAMETER MemoryMB
    Memory to give minikube if the console has to start it (default 10240).

.PARAMETER Cpus
    CPUs to give minikube if the console has to start it (default 8).

.PARAMETER Overlay
    Kustomize overlay to re-apply if the stack has to be restored from local images
    (default dev).

.PARAMETER NoRestore
    Do not touch Docker or minikube: fail if the cluster is not answering.

.PARAMETER PrintOnly
    Print the URL and exit without forwarding or opening a browser.

.PARAMETER NoBrowser
    Forward and print, but do not open a browser.

.PARAMETER TimeoutSeconds
    How long to wait for the API to answer (default 180).

.EXAMPLE
    ./scripts/console.ps1
    ./scripts/console.ps1 -Port 9000 -NoBrowser
#>
param(
    [int]$Port = 8080,
    [string]$Namespace = "cogni-ns",
    # The console Service (nginx + ui/) is what an operator opens. The API is
    # still reachable with `-Service api` for a curl session, and the port
    # mapping below assumes 80 on the Service either way.
    [string]$Service = "console",
    [string]$Overlay = "dev",
    [int]$MemoryMB = 10240,
    [int]$Cpus = 8,
    [Alias("print-only")][switch]$PrintOnly,
    [Alias("no-browser")][switch]$NoBrowser,
    [Alias("no-restore")][switch]$NoRestore,
    [int]$TimeoutSeconds = 180
)

$ErrorActionPreference = "Stop"

function Write-Step([string]$Message) {
    Write-Host "==> $Message" -ForegroundColor Cyan
}
function Write-Warn([string]$Message) {
    Write-Host "warning: $Message" -ForegroundColor Yellow
}
function Fail([string]$Message, [string]$Hint = "") {
    Write-Host "error: $Message" -ForegroundColor Red
    if ($Hint) { Write-Host $Hint -ForegroundColor Yellow }
    exit 1
}

# Native commands write progress and deprecation notices to stderr, and under
# $ErrorActionPreference = 'Stop' PowerShell 5.1 turns *any* stderr line from a native
# program into a terminating NativeCommandError. That is exactly what killed this script:
# "Warning: v1 Endpoints is deprecated in v1.33+" was treated as a fatal error at the
# readiness check. Shadowing `kubectl` with a function that swallows stderr and
# re-publishes the exit code fixes it once, instead of at every call site, and keeps
# stdout parsing intact.
function Resolve-NativeExe([string]$Exe) {
    # `Get-Command kubectl -CommandType Application` can return more than one match (Docker
    # Desktop ships both kubectl.exe and an extension-less shim); splicing an array into
    # `&` produces one nonsense command name. Take a single .exe path.
    $candidates = @(Get-Command $Exe -CommandType Application -All -ErrorAction SilentlyContinue)
    if ($candidates.Count -eq 0) { return $null }

    # $exe would be the same variable as the [string] parameter $Exe (case-insensitive),
    # and assigning an array to it stringifies the array instead of holding it.
    $matched = @($candidates | Where-Object { $_.Source -like "*.exe" })
    if ($matched.Count -eq 0) { $matched = $candidates }

    $first = $matched[0]
    if ($first.Path) { return $first.Path }
    return $first.Source
}

function kubectl {
    $path = Resolve-NativeExe "kubectl.exe"
    if (-not $path) { $path = Resolve-NativeExe "kubectl" }
    if (-not $path) { throw "kubectl is not on PATH" }

    # The stderr of a healthy kubectl is noise; under this script's
    # $ErrorActionPreference = 'Stop' that noise would be a terminating error. Drop the
    # preference for the duration of the call instead of relying on redirection alone.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $output = & $path @args 2>$null
        $global:LASTEXITCODE = $LASTEXITCODE
        return $output
    } finally {
        $ErrorActionPreference = $previous
    }
}

function Test-Cluster {
    $null = kubectl get --raw /healthz --request-timeout=10s 2>&1
    if ($LASTEXITCODE -ne 0) {
        Fail "the Kubernetes API server is not answering (context: $(kubectl config current-context 2>$null))." @"
  It could not be restored automatically either. Check Docker Desktop and the node:

      ./scripts/cluster-doctor.ps1

  A node that has to be re-created needs the installer, which is the only step allowed
  to download anything:

      ./install.ps1 -Recreate -MemoryMB 12288
"@
    }
}

function Test-ApiServer {
    $null = kubectl get --raw /healthz --request-timeout=5s 2>&1
    return ($LASTEXITCODE -eq 0)
}

function Restore-Cluster {
    <#
        Make the cluster reachable again without rebuilding or downloading anything.

        Three states, roughly in the order a laptop reaches them:

          1. Docker Desktop is off         -> start it and wait for the daemon
          2. the minikube node is stopped  -> start the existing container
          3. the node came back empty      -> re-apply the manifests and the images that
                                              are already in the local Docker daemon

        Every step is local. A node that no longer exists, or an image that is not on this
        machine, is the installer's job: it is the only step allowed to pull anything.
    #>
    if (Test-ApiServer) { return }

    Write-Step "the cluster is not answering; restoring it from local state"
    $clusterUp = Join-Path $PSScriptRoot "cluster-up.ps1"
    & $clusterUp -MemoryMB $MemoryMB -Cpus $Cpus -Offline
    if ($LASTEXITCODE -ne 0) {
        Fail "the cluster could not be restored without downloading anything." @"
  Offline restore only revives a node and images that already exist on this machine. If
  Docker Desktop removed the node, this machine needs network access:

      ./install.ps1
"@
    }

    $doctor = Join-Path $PSScriptRoot "cluster-doctor.ps1"
    & $doctor -Fix
    if ($LASTEXITCODE -ne 0) {
        Fail "the cluster is up but not ready (see the doctor output above)."
    }

    if (-not (Test-ApiServer)) {
        Fail "the API server still does not answer after starting the cluster." @"
  Inspect the node:  kubectl get nodes  |  minikube status
  If it cannot be repaired in place:  ./install.ps1 -Recreate -MemoryMB 12288
"@
    }

    $deployed = kubectl -n $Namespace get deploy api --ignore-not-found -o name 2>$null
    if ($deployed) { return }

    # Docker Desktop can come back with the node deleted while this machine still holds
    # both images - the stack is then gone from a cluster that starts fine. Re-applying the
    # overlay and loading the cached images puts it back with no registry involved.
    Write-Step "the stack is missing from the node; re-deploying from the local images"
    $installer = Join-Path (Split-Path $PSScriptRoot -Parent) "install.ps1"
    if (-not (Test-Path $installer)) {
        Fail "install.ps1 not found at $installer; cannot re-deploy the stack."
    }
    & $installer -Overlay $Overlay -Namespace $Namespace -MemoryMB $MemoryMB -Cpus $Cpus `
        -Offline -SkipBuild -SkipCluster -NoConsole
    if ($LASTEXITCODE -ne 0) {
        Fail "re-deploying the stack from the local images failed (see above)."
    }
}

function Get-ConsoleToken {
    $encoded = kubectl -n $Namespace get secret industrial-cognition-secrets `
        --request-timeout=15s -o jsonpath='{.data.AUTH_TOKEN}' 2>$null
    if ([string]::IsNullOrWhiteSpace($encoded)) {
        Fail "the deployment has no AUTH_TOKEN in secret '$Namespace/industrial-cognition-secrets'." @"
  Deploy first (./install.ps1). To see the console without auth, set AUTH_REQUIRED=0 on the
  api Deployment - but only on a throwaway cluster.
"@
    }
    # Secret data is base64; jsonpath returns it raw.
    try {
        return [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($encoded)).Trim()
    } catch {
        return $encoded.Trim()
    }
}

function Get-ReadyEndpointAddresses {
    <#
        Ready endpoint addresses for a Service, via EndpointSlices.

        JSON, not `-o jsonpath`, deliberately: kubectl's jsonpath needs a quoted newline
        ({end}{"\n"}), and PowerShell strips the inner double quotes when building a
        native command line, so kubectl receives a bare \n and fails with "unrecognized
        character in action: U+005C". Parsing JSON sidesteps Windows quoting entirely.

        EndpointSlices rather than v1 Endpoints because the latter is deprecated from
        v1.33 and prints a warning on every call; a slice also carries per-endpoint
        readiness, which is the question actually being asked.
    #>
    param([string]$Namespace, [string]$Service)

    $json = kubectl -n $Namespace get endpointslice `
        -l "kubernetes.io/service-name=$Service" --request-timeout=10s -o json 2>$null
    if ([string]::IsNullOrWhiteSpace($json)) { return @() }

    try {
        $parsed = $json | ConvertFrom-Json
    } catch {
        return @()
    }

    $addresses = @()
    foreach ($slice in $parsed.items) {
        foreach ($endpoint in $slice.endpoints) {
            # `conditions` may be absent on older API versions; treat that as ready.
            if ($null -eq $endpoint.conditions -or $endpoint.conditions.ready -ne $false) {
                $addresses += $endpoint.addresses
            }
        }
    }
    return $addresses
}

function Find-FreePort {
    <#
        First free local port at or after $Preferred.

        A previous run that died leaves an orphan `kubectl port-forward` holding 8080. The
        next run then starts kubectl, which fails to bind and either exits or (worse) stays
        alive while forwarding to a pod that no longer exists - the symptom was "the API
        did not answer within 60s" with a healthy cluster. Probing for a free port is
        cheaper and safer than hunting for stale processes to kill.
    #>
    param([int]$Preferred, [int]$Range = 20)

    for ($candidate = $Preferred; $candidate -lt ($Preferred + $Range); $candidate++) {
        $listener = $null
        try {
            $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $candidate)
            $listener.Start()
            return $candidate
        } catch {
            continue
        } finally {
            if ($listener) { $listener.Stop() }
        }
    }
    Fail "no free port in ${Preferred}..$($Preferred + $Range)"
}

function Wait-ForEndpoints {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    $announced = $false
    while ((Get-Date) -lt $deadline) {
        if ((Get-ReadyEndpointAddresses -Namespace $Namespace -Service $Service).Count -gt 0) {
            return
        }

        if (-not $announced) {
            Write-Warn "no ready endpoints for service '$Service' yet; waiting..."
            # A short, honest diagnosis beats a silent wait: the usual cause on a laptop
            # is a Pending pod because the node is out of memory.
            $pods = kubectl -n $Namespace get pods --request-timeout=10s `
                -o custom-columns='NAME:.metadata.name,PHASE:.status.phase,NODE:.spec.nodeName,REASON:.status.containerStatuses[0].state.waiting.reason' 2>$null
            if ($pods) {
                $pods | Select-Object -First 12 | ForEach-Object { Write-Host "    $_" }
            }
            $pending = kubectl -n $Namespace get pods --field-selector=status.phase=Pending `
                --request-timeout=10s -o name 2>$null
            if ($pending) {
                Write-Host "    Pending pods usually mean the node is out of CPU or memory." -ForegroundColor Yellow
                Write-Host "    Check: kubectl -n $Namespace describe pod <name>  |  kubectl top node" -ForegroundColor Yellow
            }
            $announced = $true
        }
        Start-Sleep -Seconds 3
    }
    Fail "service '$Service' still has no ready endpoints after ${TimeoutSeconds}s."
}

# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
Write-Host ""
Write-Host "Industrial Cognition - operator console" -ForegroundColor White
Write-Host ""

if (-not $NoRestore) { Restore-Cluster }

Test-Cluster
$token = Get-ConsoleToken

if ($PrintOnly) {
    Write-Output "http://127.0.0.1:$Port/auth/login?token=$([uri]::EscapeDataString($token))"
    exit 0
}

Wait-ForEndpoints

# Bind a port that is actually free: a previous run that died leaves an orphan forward
# holding 8080, and reusing it produces a confusing "did not answer within 60s".
$requested = $Port
$Port = Find-FreePort -Preferred $Port
if ($Port -ne $requested) {
    Write-Warn "port $requested is busy; using $Port instead"
}
$url = "http://127.0.0.1:$Port/auth/login?token=$([uri]::EscapeDataString($token))"
# The console image serves the dashboard at "/" and proxies the API paths, so the
# operator-facing URL has no path of its own. ("/ui/" was the API-mounted static
# directory before the console became a container; forwarding svc/console to
# 127.0.0.1:$Port/ui/ would 404 against nginx.)
$console = "http://127.0.0.1:$Port/"

Write-Step "forwarding $Namespace/$Service to 127.0.0.1:$Port"
$logOut = Join-Path ([IO.Path]::GetTempPath()) "cogni-portforward.out"
$logErr = Join-Path ([IO.Path]::GetTempPath()) "cogni-portforward.err"
$forward = Start-Process -FilePath "kubectl" `
    -ArgumentList @("-n", $Namespace, "port-forward", "svc/$Service", "${Port}:80") `
    -RedirectStandardOutput $logOut -RedirectStandardError $logErr `
    -NoNewWindow -PassThru

try {
    $ready = $false
    $deadline = (Get-Date).AddSeconds(60)
    while ((Get-Date) -lt $deadline) {
        if ($forward.HasExited) {
            $err = if (Test-Path $logErr) { (Get-Content $logErr -Raw) } else { "" }
            Fail "port-forward exited unexpectedly: $err"
        }
        try {
            $response = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" `
                -TimeoutSec 3 -UseBasicParsing
            if ($response.StatusCode -eq 200) {
                $ready = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if (-not $ready) {
        Fail "the API did not answer on 127.0.0.1:$Port within 60s."
    }

    Write-Host ""
    Write-Host "  Console is up." -ForegroundColor Green
    Write-Host ""
    Write-Host "    $url"
    Write-Host ""
    Write-Host "  The token in that URL is exchanged for a session cookie and you are"
    Write-Host "  redirected to $console . After that the browser stays signed in."
    Write-Host ""
    Write-Host "  Token: $token" -ForegroundColor DarkGray
    Write-Host "  Press Ctrl-C to stop the forward." -ForegroundColor DarkGray
    Write-Host ""

    if (-not $NoBrowser) {
        Start-Process $url | Out-Null
    }

    while (-not $forward.HasExited) {
        Start-Sleep -Seconds 1
    }
} finally {
    if ($forward -and -not $forward.HasExited) {
        Write-Step "stopping the forward"
        $forward.Kill()
    }
}
