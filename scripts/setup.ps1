# ============================================================================
# DigitalFly — first-time environment setup
# ============================================================================
# Creates the two virtualenvs, installs the locked dependencies, and fetches
# the MaleCNS connectome files. Safe to re-run.
#
#   .\scripts\setup.ps1
#   .\scripts\setup.ps1 -DryRun
#   .\scripts\setup.ps1 -SkipVis -SkipData
#   .\scripts\setup.ps1 -Python "C:\Python312\python.exe"
#
# Requirements: Windows, Python 3.12, NVIDIA GPU / CUDA 12 for the simulation
# environment. The visualization environment does not require CUDA.
# ============================================================================

[CmdletBinding()]
param(
    [string]$Python = "python",
    [switch]$SkipSim,
    [switch]$SkipVis,
    [switch]$SkipData,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

function Resolve-PythonPath {
    param([string]$Name)
    if (Test-Path -LiteralPath $Name) {
        return (Resolve-Path -LiteralPath $Name).Path
    }
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) { return $cmd.Source }
    throw "Python executable not found: $Name. Pass -Python <path-to-python.exe>."
}

function Invoke-SetupCommand {
    param(
        [string]$Exe,
        [string[]]$Arguments
    )
    $shown = "$Exe $($Arguments -join ' ')"
    Write-Host "> $shown" -ForegroundColor DarkGray
    if ($DryRun) { return }
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE`: $shown"
    }
}

$pythonExe = Resolve-PythonPath $Python
$version = & $pythonExe -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"
if ($LASTEXITCODE -ne 0) { throw "Could not run $pythonExe." }
$version = $version.Trim()
if ($version -ne "3.12") {
    throw "DigitalFly requires Python 3.12 (found $version). Pass -Python <python312.exe>."
}
Write-Host "Repository: $root" -ForegroundColor Cyan
Write-Host "Python    : $pythonExe ($version)" -ForegroundColor Cyan

if (-not $SkipSim) {
    $simDir = Join-Path $root ".venv"
    $simPy = Join-Path $simDir "Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $simPy)) {
        Invoke-SetupCommand $pythonExe @("-m", "venv", $simDir)
    } else {
        Write-Host ".venv already exists; ensuring its dependencies." -ForegroundColor Yellow
    }
    Invoke-SetupCommand $simPy @("-m", "pip", "install", "--upgrade", "pip")
    Invoke-SetupCommand $simPy @("-m", "pip", "install", "-r", "$root\requirements-lock.txt")
}

if (-not $SkipVis) {
    $visDir = Join-Path $root ".venv-vis"
    $visPy = Join-Path $visDir "Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $visPy)) {
        Invoke-SetupCommand $pythonExe @("-m", "venv", $visDir)
    } else {
        Write-Host ".venv-vis already exists; ensuring its dependencies." -ForegroundColor Yellow
    }
    Invoke-SetupCommand $visPy @("-m", "pip", "install", "--upgrade", "pip")
    Invoke-SetupCommand $visPy @("-m", "pip", "install", "-r", "$root\requirements-vis-lock.txt")
}

if (-not $SkipData) {
    $dataDir = Join-Path $root "data\flybrain"
    $brain = Join-Path $dataDir "brain.npz"
    $weights = Join-Path $dataDir "weights.npz"
    if ((Test-Path -LiteralPath $brain) -and (Test-Path -LiteralPath $weights)) {
        Write-Host "Connectome data already present in $dataDir" -ForegroundColor Green
    } else {
        $downloadPy = $null
        $simPy = Join-Path $root ".venv\Scripts\python.exe"
        $visPy = Join-Path $root ".venv-vis\Scripts\python.exe"
        if (Test-Path -LiteralPath $simPy) { $downloadPy = $simPy }
        elseif (Test-Path -LiteralPath $visPy) { $downloadPy = $visPy }
        elseif ($DryRun) { $downloadPy = "(python in one of the venvs)" }
        else { throw "No virtualenv is available to download the data. Re-run without -SkipSim/-SkipVis." }
        Invoke-SetupCommand $downloadPy @("-m", "flybrain", "download", "--data", $dataDir)
    }
}

$resolvedData = Join-Path $root "data\flybrain"
if ($env:FLY_DATA -and (($env:FLY_DATA.TrimEnd("\")) -ne ($resolvedData.TrimEnd("\")))) {
    Write-Host ""
    Write-Host "Note: FLY_DATA is set to $env:FLY_DATA" -ForegroundColor Yellow
    Write-Host "      The launcher falls back to $resolvedData if that path is missing." -ForegroundColor DarkGray
}

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  `$env:FLY_DATA = `"$root\data\flybrain`""
Write-Host "  .\scripts\run.ps1"
