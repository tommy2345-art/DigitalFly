# DigitalFly

A long-running embodied digital fruit fly:

> **MaleCNS v1.0 full connectome (166,700 neurons) + NeuroMechFly body, sensing the
> environment and acting in a closed loop.**

Brain runs on the **RTX 3060 (6 GB) via CuPy/CUDA**.
Physics runs on the **i7-11800H (CPU) via MuJoCo**.

## Quick start (one command)

```powershell
cd D:\DigitalFly
.\scripts\run.ps1
```

This opens an interactive menu:

```
   1  Run a simulation        (sim + record)  [.venv]
   2  Open replay cockpit     (watch a recording)  [.venv-vis]
   3  Analyze a recording     (numbers + plots)  [.venv-vis]
   4  Verify environment      (CUDA / data / brain / body)
   5  Export the demo video   (1500 frames, 30.000 s)  [.venv-vis]
   6  List recordings
   q  Quit
```

Non-interactive use is supported: `.\scripts\run.ps1 2` (open cockpit),
`.\scripts\run.ps1 6` (list recordings), etc. The launcher sets `FLY_DATA`,
selects the correct virtualenv per task, and — for runs — defaults the output to
a timestamped `recordings\experiments\` folder so the canonical demo recording is
never touched.

### Two virtualenvs (on purpose)

| venv | stack | used by |
|---|---|---|
| `.venv` | simulation (CuPy / CUDA / MuJoCo) | option 1 (run) |
| `.venv-vis` | visualization (Qt / VisPy / pyqtgraph) | options 2, 3, 5 |

### What the release is

This is the **V1.1.1 release line (CLOSED)**. It is a *read-only replay and
analysis system* over already-recorded runs, plus a production simulation stack
that can record new runs. It **never re-simulates during replay** — the data
contract is `recorded state -> visualization`, never `seed -> re-run -> hope it
matches`. See `docs/release/v1.1.1_release_closure.md` for the full inventory,
`docs/USER_GUIDE_VISUALIZATION.md` for the replay manual, and
`docs/KNOWN_LIMITATIONS.md` for the capability boundaries.

## Architecture

```
FlyGym World (ground / obstacles / food / light)
        |
   vision / touch / smell
        |
   src/sensors.py      (feature-detector level: LC4 / LPLC2 / LC10a ...)
        v
   src/brain.py        (MaleCNS connectome, 166,700 neurons, GPU)
        |
   descending neurons  (DNg100 / DNa02 / MDN / DNp01)
        v
   src/motor.py        (rate-window decoder -> forward/turn/reverse/escape)
        v
   locomotion controller -> NeuroMechFly body (src/body.py)
        |
        +--> back into the environment
```

`src/sensors.py` and `src/motor.py` are the bridge between the real connectome
and the simulated body. They are deliberately explicit and swappable.

## Clocks

| loop       | dt          | rate      | notes |
|------------|-------------|-----------|-------|
| brain      | 0.020 s     | 50 Hz     | MaleCNS step |
| controller | 0.001 s     | **1000 Hz** | `control_dt = decimation × physics_dt`, decimation=10 |
| physics    | 0.0001 s    | 10 kHz    | MuJoCo timestep, unchanged |

=> **200 physics steps per brain tick.**
=> **20 controller calls per brain tick** (decimation=10, zero-order hold between them).

### Multi-rate runtime (Step 5.5, FROZEN)

```
physics_dt      = 0.1 ms   (10 kHz)   <- never changed
decimation      = 10
control_dt      = 1.0 ms   (1000 Hz)  control_hz = 1 / control_dt
```
Chosen as the **lowest control frequency that passed 3-seed stable-metric
regression** against the decimation=1 reference (see `logs/validate55_stable.json`).
`src/body_multirate.py` builds the controller with `timestep=control_dt` and calls
it only every `decimation` physics steps; the resulting action is zero-order held.
See the report appendix for the full sweep.

> ⚠️ Provenance note: the controller rate for decimation=10 is **1000 Hz**, not
> 100 Hz. `control_hz = 1 / 0.001 s`. The 10 000 Hz figure is the *physics* rate.


## Environment

- Python 3.12 (venv at `.venv`)
- flybrain 0.1.0 (`[gpu]`, CuPy CUDA 12)
- flygym 2.1.0 + MuJoCo 3.9.0
- Data: `data/flybrain` (brain.npz + weights.npz, ~205 MB)

Environment variable `FLY_DATA=D:\DigitalFly\data\flybrain` (set at user scope).

## Usage

```powershell
D:\DigitalFly\.venv\Scripts\Activate.ps1
cd D:\DigitalFly
python src\main.py --seconds 60
```

Logs go to `logs/`, recordings to `recordings/`, life-state to `state/`.

## Verification tests

```powershell
python tests\test_brain.py     # load connectome + basic stepping
python tests\bench_brain.py    # steady-state brain speed (expect ~1.5 ms/step)
python tests\test_body.py      # compose + step the NeuroMechFly body
```

## Steering decoder V2 (Step 5.6B / 5.6C)

The single-cell DNa02 steering path has been replaced by an equal-weight
population readout (`src/steering_v2.py`):

```
dnb01, DNae002, DNg111, DNp54, DNae001, DNa02   (6 cells/side, L/R matched)
delta_pop   = rate_R - rate_L                    [Hz/neuron]
delta_corr  = delta_pop - baseline_delta         (per-instance median)
effective   = 0 if |delta_corr|<=dz else sign(delta_corr)*(|delta_corr|-dz)
turn        = clip(gain * effective, -turn_max, +turn_max)
```

Forward / backward / escape channels are UNCHANGED. DNa02 is retained as a
biological anchor (logged, never used for the turn command).

**Frozen parameters** (`config/steering_decoder_v2.json`):

| param | value |
|---|---|
| window / update | 200 ms / 20 ms |
| baseline estimator | per-instance median (state, not a constant) |
| dead-zone | symmetric soft-subtractive, 0.3333 (baseline p99) |
| gain | 0.05552 (1.0 × g0) |
| turn_max / safety cap | 0.25 / 0.40 |
| spawn_pos | [0, 0, 0.8] |
| injection_v cap | 0.8 |

Status: **final_frozen** (Step 5.6C hold-out PASSED on 5 fresh seeds
1000-1004; tag `step56c-steering-v2-frozen`). `known_baseline_asymmetry` is
recorded in the config; the hold-out confirmed it is decoder-side but
behaviourally negligible (no persistent body directional bias over 30 s), so
no compensation was applied.

**Hold-out results (5.6C, seeds 1000-1004):**

| check | result |
|---|---|
| baseline each seed quiet (\|yaw\|<0.1) | ✅ (0.0006-0.007 rad/s) |
| baseline no fall / NaN | ✅ |
| bias diagnostic (neural vs body-only) | neural +0.0040 / body-only -0.0002 rad/s |
| L/R sign 100% correct | ✅ |
| dose monotone (ends) | ✅ |
| strong v=0.8 yaw in [0.7,1.1] | ✅ (0.877 rad/s) |
| bilateral ≈ baseline | ✅ |
| escape LC4 trigger ≥95% | ✅ (100%; LPLC2 100%) |

```
LC10a-L yaw (rad/s): -0.179 -0.282 -0.490 -0.758 -0.893   (v = 0.1..0.8)
LC10a-R yaw (rad/s): +0.146 +0.292 +0.644 +0.912 +0.860   (v = 0.1..0.8)
```

**Freeze policy (strict):**
- During 5.6C, NO steering parameter may change. The hold-out seeds
  (`config/seed_registry.json`, currently 1000-1004) were drawn once and must
  never be used for tuning.
- If 5.6C PASSES → `status=final_frozen`, tag `step56c-steering-v2-frozen`.
- If 5.6C FAILS → those seeds become diagnostic; bump to v2.1 and draw a fresh
  unseen seed set. Never retune and re-label the same seeds as hold-out.
- After final freeze, a Step 6 closed-loop problem must be traced to the sensory
  encoder / environment mapping FIRST, not back into this decoder.

## Anatomical presentation (V1.2 A1)

An optional, read-only anatomy layer over the whole-brain map. Default OFF keeps
VIS-3 behaviour identical (grey cloud, red active).

Derived from fields already in `brain.npz`:

| compartment (DERIVED from `superclass`) | neurons | located |
|---|---:|---:|
| Optic lobe | 105,267 | 91,457 |
| Central brain | 37,229 | 32,249 |
| Ventral nerve cord | 20,429 | 13,772 |
| Ascending | 2,393 | 1,847 |
| Descending | 1,332 | 1,312 |
| Other / ENS | 50 | 1 |

Compartments are a **label organisation, not a neuropil annotation**. No EM
volume, mesh or region atlas is used. 26,062 neurons have no coordinate and are
never plotted.

Interactive:

```powershell
$env:FLY_DATA="D:\DigitalFly\data\flybrain"
.\.venv-vis\Scripts\python.exe -X utf8 src\visualization\whole_brain_viewer.py `
    recordings\demo\v1.1_canonical_full --anatomy --preset BRAIN
# flags: --anatomy --anatomy-level compartment|superclass
#        --regions DESCENDING,ASCENDING --side L|R|ALL --preset <name>
```

In the cockpit: option 2, then tick `anatomy colours`.

Analysis report (region table + per-tick activity):

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\a1_anatomy_report.py `
    recordings\demo\v1.1_canonical_full
```

Gate: `.venv-vis\Scripts\python.exe -X utf8 tests\a1_anatomy_gate.py`
(`A1_ANATOMY_PASS`, 58/58). Docs: `docs/release/v1.2_a1_anatomy_scope.md`,
`docs/release/v1.2_a1_anatomy_result.md`.

## Roadmap (implementation order)

Revised after review (Step 2.5 inserted; Step 3 split into 3A/3B).

1. **Brain-only** - done (166,700 neurons, ~1.5 ms/step warm).
2. **Body-only** - done (stands, ~0.92x realtime physics).
2.5 **Baseline & repeatability** - done. 5 seeds x 10 sim-min.
   - brain not silent: ~13,000 spikes/step total
   - forward / escape groups essentially silent (0.0004 / 0.0008 per step)
   - punch / backward / steer have real baseline activity -> the "false positive" trap
   - strong baseline L/R asymmetry (steer +0.57, backward -0.57)
   - tick timing: mean 1.35 ms, p99 1.66 ms, max 3.9 ms
3A. **Sensory -> DN calibration** - done. 8 conditions x 20 trials.
   - LC4 / LPLC2 (looming) -> **escape** (d>19, latency 20-34 ms), lateralised
   - LC10a (moving target) -> **steering** (d>7, latency 59-88 ms), lateralised
3B. **Motor decoder calibration** - done. Thresholds from 2.5 + 3A.
   - validated: baseline silent, LC4-L -> escape 98.5%, LC10a-R -> turn +0.11,
     repeatability std 0.000
4. Locomotion controller - done (gait: forward / backward / turn via FlyGym).
5. Brain -> body open loop - done.
5.5 Multi-rate runtime (decimation=10, 1000 Hz) - done.
5.6A/B Sensory->DN audit, body transfer (B0), V2 population discovery (B0.5/B1a/B1b).
5.6B2 V2 decoder calibration (baseline / dead-zone / gain / turn_max) - PASS for holdout.
5.6C Steering V2 final hold-out (fresh seeds) — PASS (seeds 1000-1004).
6. Vision/touch -> brain -> body closed loop.
7. Looming assay (control / LC4 silence / LPLC2 silence / DNp01 silence).
8. 10-min / 1-hour stability.

V1.2 A1: anatomical presentation (compartments / layer+side filters / camera
presets / per-region activity) - done, `A1_ANATOMY_PASS` 58/58, additive and
read-only; no frozen artefact touched.

**First milestone (reached 2026-09-21):** identical stimuli reproducibly produce
distinguishable, lateralised MaleCNS descending activity that the calibrated
decoder turns into a reproducible command.

## Step 2.5 / 3 data files (state/)

- `baseline.json` - per-seed firing stats + tick timing
- `sensory_calibration.json` - stimulus -> DN effect sizes, latencies
- `motor_calibration.json` - decoder thresholds/gains (consumed by src/motor.py)

## Scientific note

This is a **hybrid** model:
- **MaleCNS** = connectome of an **adult male** fly.
- **NeuroMechFly** = body based on a **micro-CT of an adult female** fly.

It is not a perfect twin of one real animal, and that distinction matters for
any publication or demo.

## Not installed (intentionally)

WSL2, Docker, full CUDA Toolkit, PyTorch/TensorFlow, Brian2, NEST, EM volumes,
synapse position/partner tables (~19 GB), Blender, full skeleton dataset,
FlyGym Warp GPU backend, RL frameworks.
