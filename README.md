# DigitalFly

A long-running embodied digital fruit fly:

> **MaleCNS v1.0 full connectome (166,700 neurons) + NeuroMechFly body, sensing the
> environment and acting in a closed loop.**

Brain runs on the **RTX 3060 (6 GB) via CuPy/CUDA**.
Physics runs on the **i7-11800H (CPU) via MuJoCo**.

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

## Roadmap (implementation order)

Revised after review (Step 2.5 inserted; Step 3 split into 3A/3B).

1. **Brain-only** — done (166,700 neurons, ~1.5 ms/step warm).
2. **Body-only** — done (stands, ~0.92x realtime physics).
2.5 **Baseline & repeatability** — done. 5 seeds x 10 sim-min.
   - brain not silent: ~13,000 spikes/step total
   - forward / escape groups essentially silent (0.0004 / 0.0008 per step)
   - punch / backward / steer have real baseline activity -> the "false positive" trap
   - strong baseline L/R asymmetry (steer +0.57, backward -0.57)
   - tick timing: mean 1.35 ms, p99 1.66 ms, max 3.9 ms
3A. **Sensory -> DN calibration** — done. 8 conditions x 20 trials.
   - LC4 / LPLC2 (looming) -> **escape** (d>19, latency 20-34 ms), lateralised
   - LC10a (moving target) -> **steering** (d>7, latency 59-88 ms), lateralised
3B. **Motor decoder calibration** — done. Thresholds from 2.5 + 3A.
   - validated: baseline silent, LC4-L -> escape 98.5%, LC10a-R -> turn +0.11,
     repeatability std 0.000
4. Locomotion controller — next (gait: forward / backward / turn via FlyGym).
5. Brain -> body open loop.
6. Vision/touch -> brain -> body closed loop.
7. Looming assay (control / LC4 silence / LPLC2 silence / DNp01 silence).
8. 10-min / 1-hour stability.

**First milestone (reached 2026-09-21):** identical stimuli reproducibly produce
distinguishable, lateralised MaleCNS descending activity that the calibrated
decoder turns into a reproducible command.

## Step 2.5 / 3 data files (state/)

- `baseline.json` — per-seed firing stats + tick timing
- `sensory_calibration.json` — stimulus -> DN effect sizes, latencies
- `motor_calibration.json` — decoder thresholds/gains (consumed by src/motor.py)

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
