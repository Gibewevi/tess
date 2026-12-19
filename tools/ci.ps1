# CI locale TESS : memes etapes que .github/workflows/ci.yml, plus le benchmark GPU.
# (fichier en ASCII : Windows PowerShell 5.1 lit les scripts sans BOM en ANSI)
# Usage : powershell -File tools/ci.ps1 [-Offline] [-SkipBenchmark]
param(
    [switch]$Offline,
    [switch]$SkipBenchmark
)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$cargoFlags = @()
if ($Offline) { $cargoFlags += '--offline' }

function Invoke-Step([string]$Name, [string[]]$CargoArgs) {
    Write-Host "==> $Name" -ForegroundColor Cyan
    & cargo @CargoArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ECHEC : $Name" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

Invoke-Step 'fmt' @('fmt', '--all', '--', '--check')
Invoke-Step 'clippy' (@('clippy') + $cargoFlags + @('--workspace', '--all-targets', '--', '-D', 'warnings'))
Invoke-Step 'tests' (@('test') + $cargoFlags + @('--workspace'))
Invoke-Step 'validation shaders' (@('run') + $cargoFlags + @('-p', 'tess-benchmark', '--', '--validate-shaders'))
if (-not $SkipBenchmark) {
    Invoke-Step 'benchmark GPU' (@('run') + $cargoFlags + @('--release', '-p', 'tess-benchmark', '--', '--require-gpu'))
}
Write-Host 'CI locale : OK' -ForegroundColor Green
