# DigitalFly

[![CI](https://github.com/tommy2345-art/DigitalFly/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/tommy2345-art/DigitalFly/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)

**A connectome-constrained, embodied fruit-fly simulation platform.**

DigitalFly closes the loop from a simulated world, through a compound-eye retina and
frozen sensory encoders, into the **MaleCNS v1.0 connectome (166,700 neurons)** and a
**NeuroMechFly body** in MuJoCo, and back into the world. The brain runs on the GPU
(CuPy/CUDA); physics runs on the CPU (MuJoCo). Recorded runs can be replayed and
analysed read-only on one shared `brain_tick` timeline.

> **中文简介**：DigitalFly 是一个将 MaleCNS 果蝇全连接组（166,700 个神经元）接入
> FlyGym / NeuroMechFly 身体的闭环感觉—运动仿真平台，包含冻结的视觉编码器、转向/
> 逃逸解码器、多速率控制器、遥测录制和只读回放可视化。它是研究原型，不是完整
> 生物数字孪生，也尚未经过同行评审；能力边界见 [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md)。

![DigitalFly cockpit demo](docs/assets/demo_preview.gif)

*30-second canonical demo (V1.1.1): recorded body replay, whole-brain activity, and the
population dashboard. The full 1080p video and the canonical FULL_BRAIN recording are
distributed as GitHub Release assets; download them with
`.\scripts\fetch_demo_assets.ps1`.*

## Project status

- **Current development line:** `v1.2 A1` — anatomical presentation layer over the
  V1.1.1 viewer. It adds compartment colouring, layer/side filters, camera presets,
  cell-type highlighting, and per-region activity; the default is still the V1.1.1
  grey-cloud / red-active view.
- **V1.1.1 release line:** closed and tagged (`digitalfly-v1.1.1-visualization`).
  The release closures, reconstruction test, canonical recording, and video are
  documented under [`docs/release/`](docs/release/).
- **Repository snapshot:** `digitalfly-v1.2-a1-r1` marks the clean-clone-ready
  snapshot (portable data fallback and the tracked eye-layout input). The original
  `digitalfly-v1.2-a1` tag is the initial A1 code snapshot.
- **Evidence:** the scientific claims are self-validated by pre-registered gates,
  fresh-seed hold-outs, and frozen parameter hashes. They are **not peer-reviewed**
  results. Capability boundaries are part of the claim and are documented in
  [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md).
- **Model identity:** the connectome is from an adult **male**; the body is based on
  an adult **female** micro-CT. This is a hybrid model, not a perfect twin of one
  animal.

## What DigitalFly does

- Runs a **whole-connectome spiking network** (166,700 neurons, 25,582,938
  connections) at 50 Hz on an NVIDIA GPU through `flybrain`.
- Embodies it with a **FlyGym / NeuroMechFly** body: compound-eye observations, a
  canonical arena, and a 10 kHz MuJoCo physics loop.
- Uses explicit, swappable sensory and motor interfaces:
  - vision feature channels (LC4/LPLC2 looming, LC10a directional onset, ...);
  - descending-neuron steering decoder **V2** with a frozen population readout;
  - a validated escape state machine and forward/backward/turn locomotion.
- Runs a validated **multi-rate** loop: 50 Hz brain, 1 kHz controller, 10 kHz physics
  (decimation 10, zero-order hold, 200 physics steps per brain tick).
- Records full-brain runs with a declarative telemetry schema, then replays them
  **without re-simulation**.
- Provides a replay cockpit: body state, neural populations, whole-brain activity map,
  decoder outputs, behaviour state, and an optional anatomy layer.

### What it does not claim

- It is **not** a full biological digital twin and **not** a consciousness emulation.
- Robust continuous target tracking during natural locomotion is **not** validated.
- Robust external looming discrimination while freely walking is **not** validated;
  self-motion/self-view saturates the frozen V1 looming channel.
- 26,062 of 166,700 neurons have no anatomical coordinates and are never plotted at
  invented positions.

See [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md) for the full boundaries.

## Quick start

**Supported path:** Windows 10/11, PowerShell, Python 3.12, NVIDIA GPU with CUDA 12
(tested on an RTX 3060 with 6 GB VRAM). The visualization environment does not need
CUDA. Linux may work but is not the validated path.

```powershell
git clone https://github.com/tommy2345-art/DigitalFly.git
cd DigitalFly
.\scripts\setup.ps1
.\scripts\run.ps1
```

`setup.ps1` creates `.venv` and `.venv-vis`, installs the locked dependencies, and
downloads the connectome files (~260 MB) into `data\flybrain`. If script execution is
blocked, run:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

The launcher menu:

```text
   1  Run a simulation        (sim + record)  [.venv]
   2  Open replay cockpit     (watch a recording)  [.venv-vis]
   3  Analyze a recording     (numbers + plots)  [.venv-vis]
   4  Verify environment      (CUDA / data / brain / body)
   5  Export the demo video   (1500 frames, 30.000 s)  [.venv-vis]
   6  List recordings
   q  Quit
```

Non-interactive use is supported, e.g. `.\scripts\run.ps1 6`. For manual installation,
data-acquisition details, and troubleshooting, see [`INSTALL.md`](INSTALL.md).

### Demo assets

The input recording and the 1080p video are **not stored in Git** (they are large
binary assets). Fetch the canonical V1.1.1 assets from the GitHub Release:

```powershell
.\scripts\fetch_demo_assets.ps1
```

This downloads the 30-second MP4 and the FULL_BRAIN recording ZIP, verifies their
SHA-256 hashes, and extracts the recording under `recordings\demo\`. Run
`.\scripts\run.ps1 2` afterwards to open the cockpit.

## Architecture

```text
FlyGym world  (ground / obstacles / food / light)
        |
   compound-eye observations
        |
   vision encoders (LC4 / LPLC2 / LC10a, frozen V1)
        |
   MaleCNS v1.0 connectome  (166,700 neurons, 25.58M connections, 50 Hz, CuPy/CUDA)
        |
   descending neurons  (DNg100 / DNa02 / MDN / DNp01 ...)
        |
   steering decoder V2 / escape state machine / behaviour runtime v1.1
        |
   1 kHz locomotion controller  (decimation 10, zero-order hold)
        |
   10 kHz MuJoCo physics -> NeuroMechFly body -> back to the world
```

`src/sensors.py` and `src/motor.py` are deliberately explicit bridges between the
connectome and the simulated body. Recorded telemetry is replayed from the recorded
state; the viewer never re-simulates a run.

### Clocks

| loop | dt | rate | notes |
|---|---:|---:|---|
| brain | 0.020 s | 50 Hz | MaleCNS step |
| controller | 0.001 s | 1000 Hz | `control_dt = decimation × physics_dt`, decimation = 10 |
| physics | 0.0001 s | 10 kHz | MuJoCo timestep |

=> 200 physics steps per brain tick; 20 controller calls per brain tick.

## Repository layout

```text
src/
  brain.py, body*.py, sensors.py, motor.py, steering_v2.py, behavior_runtime.py
  vision/            retinal features, looming/target encoders
  telemetry/         schema, recorder, reader, run metadata
  visualization/     cockpit, whole-brain viewer, anatomy layer, replay clock
scripts/
  run.ps1, setup.ps1, verify.ps1, fetch_demo_assets.ps1
  archive/           one-off research/evidence scripts, kept for provenance
tests/               standalone verification gates and materialized checks
config/              frozen parameters, calibration, seed registry
docs/                release notes, pre-registered gates, limitations, user guide
docs/assets/         screenshots used by this README
logs/                tracked summaries; logs/step6a0/ommatidia_centroids.npy is a
                     required simulation input; heavy .npy/.npz payloads are ignored
data/                downloaded connectome data (ignored by Git)
recordings/          recordings and demo media (ignored by Git)
state/               disposable runtime state (ignored by Git)
```

Files under `scripts/archive/` are historical one-off analysis scripts. They are not
needed by the runtime and may retain paths from the original workstation; frozen
configs and release docs may still refer to them by their original `scripts/_*.py`
names.

## Verification

The project uses standalone gate scripts rather than a single `pytest` suite. Most
gates print a pass/fail block and a final `*_PASS` / `*_FAIL` marker.

```powershell
# Lightweight repository checks (no GPU / data required; also run in CI)
python tests\ci_static_checks.py

# Environment check: CUDA, version pins, data files, brain and body
.\scripts\run.ps1 4

# V1.2 A1 anatomical presentation gate (requires data + a recording).
# Fetch the canonical demo assets first if you have not already done so.
.\.venv-vis\Scripts\python.exe -X utf8 tests\a1_anatomy_gate.py recordings\demo\v1.1_canonical_full
```

The A1 gate currently reports `A1_ANATOMY_PASS` (65/65). The V1.1.1 release closure
records the other official gate results; the key hold-outs are:

- **5.6C steering decoder V2:** PASS on fresh seeds 1000–1004, tag
  `step56c-steering-v2-frozen`.
- **6C final system-integrity hold-out:** PASS on fresh seeds 3000–3004.
- **7B stability:** 10-minute and 1-hour soak runs passed without leak/NaN/regression.

See [`docs/release/v1.1.1_release_closure.md`](docs/release/v1.1.1_release_closure.md)
for the complete inventory, gate results, frozen hashes, and reconstruction notes.

## Frozen assets

Several configuration files are frozen because the regression gates hash them as raw
bytes. **Do not edit** these files unless you are deliberately creating a new version
and updating the associated gate and documentation:

```text
config/vision_encoder_v1.json          0826c75e0b5d9f6c
config/steering_decoder_v2.json        ccf56fac1798fa8b
config/behavior_runtime_v1.1.json      60ebbecfeab23b04
config/calibration/motor_calibration.json  87623ce2a7e70132
```

`config/**` is pinned to `-text` in `.gitattributes` so Git does not rewrite line
endings on Windows. The static CI check verifies the frozen hashes.

## Data

The connectome files are **not redistributed** here. `flybrain` downloads them from its
public release on first use, or explicitly with:

```powershell
$env:FLY_DATA = "$PWD\data\flybrain"
.\.venv\Scripts\python.exe -m flybrain download --data "$PWD\data\flybrain"
```

| file | size | SHA-256 |
|---|---:|---|
| `brain.npz` | 53.4 MB | `cc9bd1ecd00bd703a6fa648bc6ad145c93c7c1ee53debdcc9ce0d1f4305e6aca` |
| `weights.npz` | 205.3 MB | `c29919aa44069a271b1ee978abe05fa9bf6e45e4ba3e436e92b624ef1b5be40c` |

The data come from the **MaleCNS v1.0** connectome release
(<https://male-cns.janelia.org>) and the `flybrain` runtime
(<https://github.com/alextitonis/fly.ai>). See
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for provenance.

If an older shell or user-level environment still sets `FLY_DATA` to a directory that
no longer contains `brain.npz`, the launcher and `src/config.py` fall back to this
checkout's `data\flybrain` when it exists. For direct use of the `flybrain` CLI or
other tools, update or remove the stale `FLY_DATA` variable after moving a checkout.

## License and citation

The project code, configuration, and documentation are released under the
**Apache License 2.0** ([`LICENSE`](LICENSE)). Upstream software and data remain under
their own terms; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

If you use DigitalFly in academic work, please cite this repository and the upstream
resources. [`CITATION.cff`](CITATION.cff) is provided for GitHub's "Cite this
repository" feature. DigitalFly is an independent research project and is not
affiliated with or endorsed by the upstream authors.

## Acknowledgements

DigitalFly builds on the work of the FlyWire / MaleCNS consortium and Janelia Research
Campus, the `flybrain` project, the FlyGym / NeuroMechFly team at EPFL's Neuroengineering
Laboratory, and the MuJoCo team. Thank you to everyone maintaining these open resources.
