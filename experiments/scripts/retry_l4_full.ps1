<#
.SYNOPSIS
Retry allocating the Colab L4 session (`instruct10-full-l4`) until available, then mount Drive and launch the resumable full worker.
#>
param(
    [string]$Session = "instruct10-full-l4",
    [int]$WaitSeconds = 30,
    [int]$MaxAttempts = 0,  # 0 = unlimited until Ctrl+C
    [switch]$NoLaunch
)

$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = "1"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RepoRoot

$attempt = 0
while ($true) {
    $attempt++
    if ($MaxAttempts -gt 0 -and $attempt -gt $MaxAttempts) {
        Write-Host "[retry] Reached MaxAttempts=$MaxAttempts without L4 allocation." -ForegroundColor Red
        exit 1
    }

    $sessionsOut = colab sessions 2>&1 | Out-String
    if ($sessionsOut -match [regex]::Escape("[$Session]")) {
        Write-Host "[retry] Session '$Session' is already active." -ForegroundColor Green
        break
    }

    $ts = Get-Date -Format "HH:mm:ss"
    Write-Host "[$ts] Attempt #$attempt : colab new -s $Session --gpu L4 ..." -ForegroundColor Cyan
    colab new -s $Session --gpu L4
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[retry] L4 session '$Session' READY!" -ForegroundColor Green
        break
    }

    Write-Host "[retry] L4 unavailable (exit=$LASTEXITCODE). Waiting $WaitSeconds s before retry..." -ForegroundColor Yellow
    Start-Sleep -Seconds $WaitSeconds
}

if ($NoLaunch) {
    exit 0
}

Write-Host "[retry] Mounting Google Drive (confirm OAuth in browser if prompted, then press Enter)..." -ForegroundColor Cyan
colab drivemount -s $Session /content/drive
if ($LASTEXITCODE -ne 0) {
    Write-Host "[retry] drivemount failed (exit=$LASTEXITCODE). Stopping to avoid idle CU burn." -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host "[retry] Launching resumable full L4 worker..." -ForegroundColor Cyan
colab exec -s $Session --timeout 0 -f experiments/scripts/launch_instruct10_full_l4.py
exit $LASTEXITCODE
