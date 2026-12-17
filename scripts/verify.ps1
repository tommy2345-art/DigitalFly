# Full environment verification for the digital fly project.
# Run with:  powershell -ExecutionPolicy Bypass -File .\scripts\verify.ps1

$ErrorActionPreference = "Continue"
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $env:FLY_DATA) { $env:FLY_DATA = Join-Path $root 'data\flybrain' }
$py = "$root\.venv\Scripts\python.exe"

Write-Host "=== Python / packages ===" -ForegroundColor Cyan
& $py -c "import sys,importlib.metadata as m; print('python', sys.version.split()[0]); [print(p, m.version(p)) for p in ['flybrain','flygym','mujoco','cupy-cuda12x','numpy','scipy','numba']]"

Write-Host "`n=== CUDA ===" -ForegroundColor Cyan
& $py -c "import cupy as cp; print('devices:', cp.cuda.runtime.getDeviceCount()); print(cp.cuda.Device(0))"

Write-Host "`n=== flybrain data ===" -ForegroundColor Cyan
& "$root\.venv\Scripts\flybrain.exe" info

Write-Host "`n=== Brain benchmark ===" -ForegroundColor Cyan
& $py "$root\tests\bench_brain.py"

Write-Host "`n=== Body test ===" -ForegroundColor Cyan
& $py "$root\tests\test_body.py"
