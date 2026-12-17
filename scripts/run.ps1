# ============================================================================
# DigitalFly — unified launcher
# ============================================================================
# One command, then pick what you want to do.
#
#   .\scripts\run.ps1                 -> interactive menu
#   .\scripts\run.ps1 1               -> run a simulation (prompts for ticks)
#   .\scripts\run.ps1 2               -> open the replay cockpit
#   .\scripts\run.ps1 3               -> analyze a recording
#   .\scripts\run.ps1 4               -> verify environment
#   .\scripts\run.ps1 5               -> export the demo video
#   .\scripts\run.ps1 6               -> list recordings
#
# Two Python environments are used, on purpose:
#   .venv      = simulation stack  (CuPy / CUDA / MuJoCo)      -> option 1
#   .venv-vis  = visualization stack (Qt / VisPy / pyqtgraph)  -> options 2,3,5
#
# Nothing here writes to the canonical recording unless you ask it to.
# ============================================================================

$ErrorActionPreference = "Stop"

$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$localData = Join-Path $root 'data\flybrain'
if (-not $env:FLY_DATA) {
    $env:FLY_DATA = $localData
} elseif (-not (Test-Path -LiteralPath (Join-Path $env:FLY_DATA 'brain.npz')) -and
          (Test-Path -LiteralPath (Join-Path $localData 'brain.npz'))) {
    Write-Host "  FLY_DATA points to a directory without brain.npz; using $localData" -ForegroundColor Yellow
    $env:FLY_DATA = $localData
}

$pySim = "$root\.venv\Scripts\python.exe"
$pyVis = "$root\.venv-vis\Scripts\python.exe"

$canonical = "$root\recordings\demo\v1.1_canonical_full"

function Show-Banner {
    Write-Host ""
    Write-Host "  DigitalFly" -ForegroundColor Cyan
    Write-Host "  MaleCNS connectome + NeuroMechFly body" -ForegroundColor DarkGray
    Write-Host "  (V1.2 A1 anatomy layer over the V1.1.1 replay line; replay is read-only)" -ForegroundColor DarkGray
    Write-Host ""
}

function Show-Menu {
    Write-Host "  What do you want to do?" -ForegroundColor White
    Write-Host ""
    Write-Host "   1  Run a simulation        " -NoNewline -ForegroundColor Green
    Write-Host "(sim + record)  [.venv]"
    Write-Host "   2  Open replay cockpit     " -NoNewline -ForegroundColor Green
    Write-Host "(watch a recording)  [.venv-vis]"
    Write-Host "   3  Analyze a recording     " -NoNewline -ForegroundColor Green
    Write-Host "(numbers + plots)  [.venv-vis]"
    Write-Host "   4  Verify environment      " -NoNewline -ForegroundColor Green
    Write-Host "(CUDA / data / brain / body)"
    Write-Host "   5  Export the demo video   " -NoNewline -ForegroundColor Green
    Write-Host "(1500 frames, 30.000 s)  [.venv-vis]"
    Write-Host "   6  List recordings"
    Write-Host "   q  Quit"
    Write-Host ""
}

# ---------------------------------------------------------------------------
function List-Recordings {
    $dirs = Get-ChildItem "$root\recordings" -Directory -ErrorAction SilentlyContinue |
        ForEach-Object { Get-ChildItem $_.FullName -Directory -ErrorAction SilentlyContinue }
    Write-Host ""
    Write-Host "  Recordings under $root\recordings :" -ForegroundColor Cyan
    foreach ($d in $dirs) {
        $rel = $d.FullName.Substring("$root\".Length)
        $ticks = "?"
        $status = ""
        $man = Join-Path $d.FullName "manifest.json"
        if (Test-Path $man) {
            try {
                $m = Get-Content $man -Raw | ConvertFrom-Json
                if ($m.ticks_recorded) { $ticks = $m.ticks_recorded }
                $status = $m.status
            } catch {}
        }
        $tag = ""
        if ($rel -like "*v1.1_canonical_full*") { $tag = "  <-- CANONICAL DEMO (read-only)" }
        Write-Host ("   {0,-42} ticks={1,-6} {2}{3}" -f $rel, $ticks, $status, $tag)
    }
    Write-Host ""
    Write-Host "  Tier guide:" -ForegroundColor DarkGray
    Write-Host "   v1.1_canonical_full : FULL_BRAIN, 1500 ticks - the standard demo" -ForegroundColor DarkGray
    Write-Host "   vis2a1/run_full     : FULL_BRAIN audit, 50 ticks (tick 290 event)" -ForegroundColor DarkGray
    Write-Host "   vis2a1/run_over     : OVERVIEW - whole-brain panel shows NOT RECORDED" -ForegroundColor DarkGray
    Write-Host "   vis1b/run_core, run_dec : neural stream is all zero (legacy assets)" -ForegroundColor DarkGray
    Write-Host ""
}

# ---------------------------------------------------------------------------
function Ask-Ticks {
    Write-Host ""
    Write-Host "  How many brain ticks? (50 Hz; 1500 ticks = 30 s)" -ForegroundColor White
    Write-Host "   Enter = 1500 (full demo length)" -ForegroundColor DarkGray
    $t = Read-Host "   ticks"
    if ([string]::IsNullOrWhiteSpace($t)) { $t = "1500" }
    return $t
}

function Ask-Out {
    param([string]$default)
    Write-Host ""
    Write-Host "  Output recording folder." -ForegroundColor White
    Write-Host "   Default = $default" -ForegroundColor DarkGray
    $o = Read-Host "   out"
    if ([string]::IsNullOrWhiteSpace($o)) { return $default }
    return $o
}

# ---------------------------------------------------------------------------
function Do-Run {
    $ticks = Ask-Ticks
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $default = "recordings/experiments/run_$stamp"
    $out = Ask-Out $default
    Write-Host ""
    Write-Host "  [sim] ticks=$ticks -> $out" -ForegroundColor Cyan
    Write-Host "  NOTE: canonical demo recording is NOT touched." -ForegroundColor DarkGray
    Write-Host ""
    & $pySim -X utf8 "$root\scripts\run_v11_demo_recording.py" --ticks $ticks --out $out
}

function Do-Cockpit {
    Write-Host ""
    Write-Host "  Which recording? (Enter = canonical demo)" -ForegroundColor White
    Write-Host "   Default = $canonical" -ForegroundColor DarkGray
    $rec = Read-Host "   recording"
    if ([string]::IsNullOrWhiteSpace($rec)) {
        $rec = $canonical
    } elseif (-not [System.IO.Path]::IsPathRooted($rec)) {
        $rec = Join-Path "$root\recordings" $rec
    }
    if (-not (Test-Path $rec)) {
        Write-Host "  Not found: $rec" -ForegroundColor Red
        if ($rec -eq $canonical) {
            Write-Host "  The canonical demo is a Release asset. Run: .\scripts\fetch_demo_assets.ps1" -ForegroundColor Yellow
        }
        return
    }
    Write-Host "  [cockpit] opening $rec" -ForegroundColor Cyan
    & $pyVis -X utf8 "$root\src\visualization\cockpit.py" $rec
}

function Do-Analyze {
    $script = "$root\scripts\analyze_recording.py"
    if (-not (Test-Path $script)) {
        Write-Host "  analyze_recording.py not found in this checkout." -ForegroundColor Red
        return
    }
    Write-Host ""
    Write-Host "  Which recording? (Enter = canonical demo)" -ForegroundColor White
    $rec = Read-Host "   recording"
    if ([string]::IsNullOrWhiteSpace($rec)) {
        $rec = $canonical
    } elseif (-not [System.IO.Path]::IsPathRooted($rec)) {
        $rec = Join-Path "$root\recordings" $rec
    }
    & $pyVis -X utf8 $script $rec
}

function Do-Verify {
    Write-Host "  [verify] running full environment check..." -ForegroundColor Cyan
    & powershell -ExecutionPolicy Bypass -File "$root\scripts\verify.ps1"
}

function Do-ExportVideo {
    if (-not (Test-Path $canonical)) {
        Write-Host "  Canonical demo recording not found: $canonical" -ForegroundColor Red
        Write-Host "  Run .\scripts\fetch_demo_assets.ps1 first." -ForegroundColor Yellow
        return
    }
    Write-Host ""
    Write-Host "  Export needs a REAL desktop (not offscreen) and takes several minutes." -ForegroundColor Yellow
    $go = Read-Host "  Continue? (y/N)"
    if ($go -notin @("y","Y")) { return }
    Remove-Item Env:\QT_QPA_PLATFORM -ErrorAction SilentlyContinue
    & $pyVis -X utf8 "$root\scripts\export_v11_demo_video.py"
}

# ---------------------------------------------------------------------------
Show-Banner

# Non-interactive: option given as first arg
$choice = $args[0]
if (-not $choice) {
    Show-Menu
    $choice = Read-Host "  choice"
}

switch ($choice) {
    "1" { Do-Run }
    "2" { Do-Cockpit }
    "3" { Do-Analyze }
    "4" { Do-Verify }
    "5" { Do-ExportVideo }
    "6" { List-Recordings }
    "q" { }
    "Q" { }
    default {
        Write-Host "  Unknown choice: $choice" -ForegroundColor Red
        Show-Menu
    }
}

Write-Host ""
