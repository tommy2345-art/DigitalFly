# DigitalFly Visualization — User Guide

**Release: `digitalfly-v1.1-visualization` (commit `5662462`)**

DigitalFly V1.1 is a **read-only replay viewer**. You open an already-recorded
run and watch, on ONE shared `brain_tick` timeline, the recorded body posture,
the recorded neural population activity, the whole-brain firing map, and the
recorded decoder / behaviour state — all at the same instant.

> **It never re-simulates.** The data contract is
> **recorded state → visualization**, never *seed → re-run → hope it matches*.

---

## 1. Quick start (the common case)

PowerShell, from the repo root `D:\DigitalFly`:

```powershell
cd D:\DigitalFly
$env:FLY_DATA = "D:\DigitalFly\data\flybrain"
.\.venv-vis\Scripts\python.exe -X utf8 src\visualization\cockpit.py recordings\vis2a1\run_full
```

- `-X utf8` is required (encoding).
- `FLY_DATA` must point at the directory containing `brain.npz`.
- Use **`.venv-vis`** (has Qt / VisPy / pyqtgraph). `.venv` has no Qt.
- Omitting the recording argument opens `recordings/vis2a1/run_full` by default.

---

## 2. Which recording should I open?

Not all recordings are equally useful for visualisation. They are tiered:

| Recording | Tier | What you see |
|---|---|---|
| `recordings/vis2a1/run_full` | **RECOMMENDED — real FULL_BRAIN audit recording** | 50 brain ticks (250–299). Real neural activity and a strongly lateralised event (tick 290). |
| `recordings/vis2a1/run_over` | **TEST ASSET — graceful-degradation demonstration** | OVERVIEW capture: body / dashboard / behaviour / anatomy all render; the whole-brain panel shows `FULL-BRAIN FIRING NOT RECORDED`. |
| `recordings/vis1b/run_core` | **LEGACY TEST ASSET — not suitable for neural visualisation** | 250 ticks; body + decoder are real, but the neural stream is all zero (pre-neural-capture recording). |
| `recordings/vis2a1/run_dec` | **DECODER TEST ASSET — not suitable for neural visualisation** | Decoder-focused; neural stream all zero. |

A canonical, longer demo recording (`recordings/demo/v1.1_canonical_full`) is
planned as a separate *demonstration artifact* (see the release closure checklist).

---

## 3. Interface layout

```
┌──────────────────────────────────────────────────────────────┐
│ header:   brain_tick / sim_time / play-pause / speed           │
├────────────────────────────┬─────────────────────────────────┤
│  VIS-1  3D fly  (top-left)  │  VIS-3  whole-brain map (top-right)
│  recorded body posture      │  166,700-neuron point cloud      │
├────────────────────────────┴─────────────────────────────────┤
│  VIS-2  population dashboard (bottom)                          │
│    A: LC10a / LC4 / LPLC2  L & R   (mean-rate lines)           │
│    B: DNp01 / MDN / DNg100 L & R   (impulse / raster)          │
│    C: Steering V2 decoder  (200 ms rolling) + delta + turn_cmd │
│    D: behaviour timeline  (state bands + escape markers)       │
├──────────────────────────────────────────────────────────────┤
│  <──│──────────── shared timeline slider ────────────│──>       │
└──────────────────────────────────────────────────────────────┘
```

All four panels always show the **same `brain_tick`**.

### Controls

| Control | Effect |
|---|---|
| Drag the bottom **slider** | Seek precisely to a tick; all panels jump together |
| **Click** anywhere on the dashboard | Cursor seeks to that tick (click-to-seek) |
| **▶ / ⏸** | Play / pause (one timer drives everything, ~50 Hz presentation) |
| **speed** | Cycle **0.25× / 1× / 2×** — changes ONLY the wall-clock presentation speed; never changes any recorded value |
| **header** | Current `brain_tick`, corresponding `sim_time` (display only), play state, speed |

Speed changes presentation rate only. It never modifies `brain_tick`,
recorded `sim_time`, or any recorded value, and never interpolates between
ticks. If rendering cannot keep up, display frames are skipped — the tick index
still advances correctly.

---

## 4. Reading the whole-brain map (VIS-3)

- **Grey cloud** = the 140,638 neurons that HAVE anatomical coordinates (static
  background).
- **Red points** = neurons firing at the current tick that ALSO have coordinates.
- **HUD (top-left of the panel)** permanently shows:
  - `Anatomy: 140,638 located / 166,700 total (26,062 unlocated)`
  - per tick: `Fired: N total | M located/rendered | K unlocated`

> ⚠️ **The number of red points is NOT the number of firing neurons.** About 12%
> of firing neurons have **no coordinates** and cannot be placed in space; they
> are disclosed only as the `K unlocated` count. This is a real property of the
> dataset, not a defect, and unlocated neurons are **never** faked onto the
> origin or given invented coordinates.

Axes are labelled **Dataset X / Y / Z** (biological axis names are not asserted).

---

## 5. Correct reading of the counters (important)

Two different quantities appear and must NOT be conflated:

| Quantity | Source | Meaning |
|---|---|---|
| **`spike_count`** (e.g. **8,640** for `run_full`) | neural stream, per population | sum over ticks of the **12 curated visual / descending populations only** (LC10a, LC4, LPLC2, DNp01, MDN, DNg100). A **population-subset aggregate.** |
| **`fired_count`** (per tick; e.g. **14,504** max, 13,004 at tick 290) | neural stream, per tick | **whole-brain** fired neurons across ALL 166,700 MaleCNS neurons that tick. |

For `run_full`: `fired_count` sums to **666,664** over the 50 ticks. These are
different units — a population spike aggregate is not a whole-brain event count.

---

## 6. Headless verification (no GUI)

```powershell
cd D:\DigitalFly
$env:QT_QPA_PLATFORM = "offscreen"
$env:FLY_DATA = "D:\DigitalFly\data\flybrain"

# synchronisation / fidelity gate
.\.venv-vis\Scripts\python.exe -X utf8 tests\vis4c_cockpit_gate.py     # -> VIS4_PASS
# performance numbers (recorded, not gated)
.\.venv-vis\Scripts\python.exe -X utf8 tests\vis4d_perf_probe.py
```

The models used for scientific inspection (read-only, single entry point):

```
RecordedRunReader  ->  PopulationSeriesModel   (VIS-2)
                   ->  WholeBrainActivityModel (VIS-3)
```

---

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: telemetry` | Run from `D:\DigitalFly` (or ensure `src` is on `sys.path`) |
| Encoding errors | Missing `-X utf8` |
| `FLY_DATA` errors / `brain.npz` not found | Set `$env:FLY_DATA="D:\DigitalFly\data\flybrain"` |
| Wrong interpreter | Use `.venv-vis` (`.venv` has no Qt) |
| `QOpenGLWidget: Failed to create context` | Harmless on headless paths; ignore |
| Whole-brain panel blank / `FULL-BRAIN FIRING NOT RECORDED` | You opened an OVERVIEW recording (`run_over`) — use `run_full` |
| Neural traces flat / all zero | You opened `run_core` or `run_dec` — use `run_full` |

---

## 8. Known limitations (V1.1 scope boundary — not debt)

1. **Same-seed re-simulation is not guaranteed to reproduce the same closed-loop
   trajectory.** Recorded-run replay is authoritative. (Tiny numerical variation
   amplifies through threshold → gate → activity → decoder → body → changed
   retinal image.)
2. **Body replay is faithful body-state replay in a canonical arena**, not a
   complete historical world replay (world / target geometry is not recorded).
3. **26,062 of 166,700 neurons lack anatomical coordinates** and are therefore
   not spatially rendered; their firing is reported numerically.
4. **FULL_BRAIN visualisation requires a FULL_BRAIN recording.**
5. **The 25.6M connectome edges are not rendered.**
6. **Offline / read-only replay**, not live visualisation or control.
7. **No AI narrator.**

---

## 9. What V1.1 is, in one line

One timeline, one clock: recorded body motion + neural population change + which
coordinate-bearing neurons of the 166,700-neuron MaleCNS are firing + decoder /
behaviour state — **without ever feeding back into the simulation.**
