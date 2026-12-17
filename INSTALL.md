# Installation and verification

This is the detailed setup guide. For a one-command setup, start with
`.\scripts\setup.ps1`; see the [README](README.md) for the short version.

## Requirements

| Requirement | Notes |
|---|---|
| Windows 10/11 | The validated platform. PowerShell 5.1 or PowerShell 7. |
| Python 3.12 | The exact version used for the frozen environments. |
| NVIDIA GPU + CUDA 12 | Tested on an RTX 3060 (6 GB). Required for the simulation environment. |
| Disk | About 3.8 GB for the two virtualenvs, plus ~260 MB connectome data. |
| Git | Any recent Git for Windows. |

The visualization environment (`.venv-vis`) does not need CUDA. The simulation
environment (`.venv`) does.

DigitalFly uses two virtualenvs on purpose:

| venv | stack | used by |
|---|---|---|
| `.venv` | CuPy / CUDA / MuJoCo simulation | option 1, full environment check |
| `.venv-vis` | Qt / VisPy / pyqtgraph replay | options 2, 3, 5 |

## One-command setup

From the repository root:

```powershell
.\scripts\setup.ps1
```

The script:

1. checks for Python 3.12 (use `-Python <path-to-python.exe>` if `python` is not on
   `PATH`);
2. creates `.venv` and installs `requirements-lock.txt`;
3. creates `.venv-vis` and installs `requirements-vis-lock.txt`;
4. downloads `brain.npz` and `weights.npz` into `data\flybrain` if they are missing.

Useful switches:

```powershell
.\scripts\setup.ps1 -DryRun          # print the commands, change nothing
.\scripts\setup.ps1 -SkipSim         # skip .venv
.\scripts\setup.ps1 -SkipVis         # skip .venv-vis
.\scripts\setup.ps1 -SkipData        # skip the connectome download
```

If PowerShell blocks local scripts:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

## Manual setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt

python -m venv .venv-vis
.\.venv-vis\Scripts\python.exe -m pip install --upgrade pip
.\.venv-vis\Scripts\python.exe -m pip install -r requirements-vis-lock.txt

$env:FLY_DATA = "$PWD\data\flybrain"
.\.venv\Scripts\python.exe -m flybrain download --data "$PWD\data\flybrain"
```

`requirements-lock.txt` and `requirements-vis-lock.txt` are the exact validated
environments. `requirements.txt` and `requirements-vis.txt` are the unpinned
top-level requirement sets, provided for convenience when a different resolution is
needed.

### Path resolution

`src/config.py` resolves the repository root from its own location, so the clone can
live anywhere. Two environment variables override paths:

| variable | purpose |
|---|---|
| `DIGITALFLY_ROOT` | repository root (optional) |
| `FLY_DATA` | connectome data directory (default `<repo>\data\flybrain`) |

`run.ps1` and `verify.ps1` derive the root from their own location and set `FLY_DATA`
if it is not already set. If `FLY_DATA` is set but points to a directory without
`brain.npz`, they fall back to this checkout's `data\flybrain` when it exists, so a
stale user-level variable does not hide a valid local data directory. For direct
Python commands, set it yourself:

```powershell
$env:FLY_DATA = "$PWD\data\flybrain"
```

The same fallback is applied by `src/config.py` and by `Brain`; the visualization
model reads `config.FLYBRAIN_DATA`. If you move or delete an old checkout, update or
remove a user-level `FLY_DATA` value for tools that bypass this project's launcher.

## Data files

The connectome data are not stored in Git. The upstream `flybrain` package downloads
the prebuilt files from its public release; they are about 260 MB in total. The two
files are:

```text
brain.npz    53.4 MB
weights.npz  205.3 MB
```

The download is checked against these SHA-256 values by `flybrain`:

```text
brain.npz    cc9bd1ecd00bd703a6fa648bc6ad145c93c7c1ee53debdcc9ce0d1f4305e6aca
weights.npz  c29919aa44069a271b1ee978abe05fa9bf6e45e4ba3e436e92b624ef1b5be40c
```

To fetch explicitly:

```powershell
$env:FLY_DATA = "$PWD\data\flybrain"
.\.venv\Scripts\python.exe -m flybrain download --data "$PWD\data\flybrain"
```

`flybrain info` prints the data folder, file presence, and CUDA availability. The
dataset comes from the MaleCNS v1.0 release; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Demo assets

The canonical demo recording and the 1080p video are distributed as GitHub Release
assets, not in Git. Fetch and verify them with:

```powershell
.\scripts\fetch_demo_assets.ps1
```

This writes the MP4 and ZIP to `recordings\demo`, verifies their SHA-256 hashes, and
extracts the recording to `recordings\demo\v1.1_canonical_full`. Use `-Force` to
redownload. Without these assets, launcher options 2 and 5 cannot open the canonical
demo, but the simulation and environment checks still work.

## Verification

```powershell
# Lightweight repository checks (no GPU / data / recording required)
python tests\ci_static_checks.py

# Full environment: package versions, CUDA, flybrain data, brain benchmark, body
.\scripts\run.ps1 4
```

The A1 anatomy gate needs the data and a FULL_BRAIN recording. After downloading the
canonical demo assets, pass that recording explicitly:

```powershell
$env:FLY_DATA = "$PWD\data\flybrain"
.\scripts\fetch_demo_assets.ps1
.\.venv-vis\Scripts\python.exe -X utf8 tests\a1_anatomy_gate.py recordings\demo\v1.1_canonical_full
```

The original audit recording `recordings\vis2a1\run_full` is the default if no path is
given, but it is not distributed with the repository.

Most other tests are standalone gate scripts under `tests\`. Many require a GPU,
the connectome data, and/or a recording. They are not all run by `run.ps1 4`.

## Troubleshooting

**`python` is not recognized.** Install Python 3.12 and pass its executable:
`.\scripts\setup.ps1 -Python "C:\Path\To\Python312\python.exe"`.

**`ModuleNotFoundError: telemetry`.** Run from the repository root, or use the
launcher, which sets `sys.path` for the source tree.

**`brain.npz not found` / `FLY_DATA` errors.** Set `FLY_DATA` to the directory
containing `brain.npz` and `weights.npz`, or run the data download above.

**CUDA not available.** Check the NVIDIA driver and CUDA 12 support. The simulation
environment needs `cupy-cuda12x` and a working CUDA device. `.\scripts\run.ps1 4`
prints the detected CUDA device.

**Qt fails to create an OpenGL context.** The cockpit needs an interactive desktop.
Headless/CI environments should use the offscreen test paths rather than the full
cockpit; see `docs/USER_GUIDE_VISUALIZATION.md` and the gate scripts.

**Launcher option 2 or 5 says the recording is missing.** Run
`.\scripts\fetch_demo_assets.ps1`, or choose another recording with option 6.

**PowerShell execution policy.** Use a process-scoped bypass:
`powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1`.
