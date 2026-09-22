"""Step 5.6A.1 - Sensory injection UNIT AUDIT (no body, no decoder).

Question: is the LC10a 'plateau at drive~1.5' an LIF input saturation, or a real
LC10a dynamic-range limit?

We measure, for a range of injection voltages, the LC10a population firing rate
ONLY. Then also (optionally) the downstream steering-DN differential, so we can
see WHICH layer saturates.

Source facts (flybrain 0.1.0, brain.py):
    v += inject_amount                      # RAW voltage added to membrane
    fired = v >= 1.0 ;  v[fired] = 0        # threshold 1, reset
    dt = 0.020  ->  per-neuron ceiling = 50 Hz (one spike / step)
    official encoder caps every channel at `cap = 0.8` (< threshold)
      chase (LC10a): 0.6 + 0.2*angle  -> 0.6..0.8 voltage

So the calibrated operating range is [0, 0.8]. Values >1.0 guarantee a spike
every tick -> 50 Hz ceiling.

Run:  python tests/step56a1_injection_audit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from brain import Brain

OUT = config.LOGS_DIR / "step56a1"
OUT.mkdir(parents=True, exist_ok=True)

INJECT_V = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50,
            0.60, 0.80, 1.00, 1.25, 1.50, 2.00]
SEEDS = [0, 1, 2]
STEPS = 100          # 2 s at 20 ms; first 25 steps (0.5 s) discarded as settle

BRAIN_DT = config.BRAIN_DT
CEIL_HZ = 1.0 / BRAIN_DT        # 50 Hz


def measure(brain, idx, amount, seed):
    """Run STEPS brain steps injecting `amount` into idx every step.
    Return firing statistics for that population."""
    brain.reset(seed=seed)
    n_idx = len(idx)
    counts = np.zeros(STEPS, dtype=np.int64)
    for k in range(STEPS):
        fired = brain.step(injections=[(idx, amount)] if amount > 0 else [])
        counts[k] = int(np.isin(fired, idx, assume_unique=False).sum())
    # discard settling steps
    c = counts[25:]
    rate_per_cell = c / n_idx / BRAIN_DT         # Hz averaged over population
    frac_firing_per_tick = c / n_idx             # fraction of cells that spiked that tick
    # per-cell firing frequency over the window
    per_cell_freq = (c / len(c)) / BRAIN_DT      # mean Hz of a cell (population mean)
    # fraction of cells AT ceiling: cells that fired on EVERY retained tick
    # we approximate with the max per-tick fraction hitting 1.0
    ceiling_frac = float((frac_firing_per_tick >= 1.0).mean())
    return {
        "mean_hz_per_neuron": float(rate_per_cell.mean()),
        "median_hz_per_neuron": float(np.median(rate_per_cell)),
        "p95_hz_per_neuron": float(np.percentile(rate_per_cell, 95)),
        "frac_firing_per_tick_mean": float(frac_firing_per_tick.mean()),
        "ceiling_fraction": ceiling_frac,     # ticks where the WHOLE population fired
        "pop_size": int(n_idx),
    }


def main():
    brain = Brain(seed=SEEDS[0])
    lc10a_L = brain.sensory["LC10a_L"]
    lc10a_R = brain.sensory["LC10a_R"]
    print(f"Step 5.6A.1 injection unit audit")
    print(f"  brain dt = {BRAIN_DT}s -> per-neuron ceiling = {CEIL_HZ:.0f} Hz")
    print(f"  threshold = 1.0 (spike + reset); official encoder cap = 0.8")
    print(f"  LC10a_L n={len(lc10a_L)}  LC10a_R n={len(lc10a_R)}")

    rows = []
    print(f"\n{'inject_v':>8} | {'LC10a rate Hz':>14} | {'pop frac/tick':>13} | "
          f"{'ceiling?':>9} | {'DN steer delta':>14}")
    for v in INJECT_V:
        stats_L = [measure(brain, lc10a_L, v, s) for s in SEEDS]
        stats_R = [measure(brain, lc10a_R, v, s) for s in SEEDS]
        hz = np.mean([s["mean_hz_per_neuron"] for s in stats_L + stats_R])
        frac = np.mean([s["frac_firing_per_tick_mean"] for s in stats_L + stats_R])
        ceil = np.mean([s["ceiling_fraction"] for s in stats_L + stats_R])
        # downstream steering DN differential (L vs R), same injection on L only
        brain.reset(seed=0)
        dl = []
        for k in range(STEPS):
            fired = brain.step(injections=[(lc10a_L, v)] if v > 0 else [])
            if k >= 25:
                sl = int(np.isin(fired, brain.group_index("steer_L")).sum())
                sr = int(np.isin(fired, brain.group_index("steer_R")).sum())
                dl.append(sr - sl)
        dn = float(np.mean(dl)) if dl else 0.0
        rows.append({"inject_v": v, "lc10a_mean_hz": hz, "pop_frac_per_tick": frac,
                     "ceiling_fraction": float(ceil), "steer_dn_delta_Linj": dn,
                     "lc10a_L_stats": stats_L, "lc10a_R_stats": stats_R})
        print(f"{v:>8.3f} | {hz:>14.2f} | {frac:>13.4f} | {ceil:>9.3f} | {dn:>+14.4f}")

    # ---- derive the firing-curve landmarks the encoder should use
    vs = np.array([r["inject_v"] for r in rows])
    hzs = np.array([r["lc10a_mean_hz"] for r in rows])
    land = {}
    for target in (0.10, 0.25, 0.50, 0.75, 0.90):
        th = CEIL_HZ * target
        j = np.argmin(np.abs(hzs - th)) if hzs.max() >= th else None
        land[f"{int(target*100)}pct_of_ceiling"] = {
            "target_hz": float(th),
            "nearest_inject_v": float(vs[j]) if j is not None else None,
            "achieved_hz": float(hzs[j]) if j is not None else None}
    (OUT / "step56a1_audit.json").write_text(
        json.dumps({"brain_dt": BRAIN_DT, "ceiling_hz": CEIL_HZ,
                    "threshold": 1.0, "official_cap": 0.8,
                    "seeds": SEEDS, "steps": STEPS,
                    "rows": rows, "firing_curve_landmarks": land}, indent=2),
        encoding="utf-8")

    # human table
    lines = ["| inject_v | LC10a rate Hz | pop frac/tick | ceiling_frac | DN steer delta |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['inject_v']:g} | {r['lc10a_mean_hz']:.2f} | "
                     f"{r['pop_frac_per_tick']:.4f} | {r['ceiling_fraction']:.3f} | "
                     f"{r['steer_dn_delta_Linj']:+.4f} |")
    (OUT / "step56a1_table.csv").write_text("\n".join(lines), encoding="utf-8")

    print("\n--- firing curve landmarks (fraction of 50 Hz ceiling) ---")
    for k, val in land.items():
        print(f"  {k:18s} target {val['target_hz']:6.2f} Hz  "
              f"-> inject {val['nearest_inject_v']} (got {val['achieved_hz']:.2f} Hz)")
    print(f"\nsaved -> {OUT}")
    print("AUDIT COMPLETE.")


if __name__ == "__main__":
    main()

