# Convenience launcher for the digital fly.
# Activates the venv, sets env vars, runs the simulator.
# Usage:  .\run.ps1 [--seconds 60]

$ErrorActionPreference = "Stop"
$root = "D:\DigitalFly"

$env:FLY_DATA = "$root\data\flybrain"
$env:CUDA_PATH = "$root\.venv\Lib\site-packages\nvidia\cuda_runtime"

& "$root\.venv\Scripts\python.exe" "$root\src\main.py" @args
