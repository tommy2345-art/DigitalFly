"""Step 5.6B1 - Baseline estimator + dead-zone calibration.

Design (frozen with reviewer):
- A real running fly does a short startup baseline calibration: N s of no-visual
  warm-up, then baseline_delta = median(delta samples). This is per-INSTANCE, not
  a global average (seeds even flip sign).
- Dead-zone width comes from the STATISTICS of |delta_corr| on independent baseline
  data: evaluate p95 / p99 / p99.5. Start with p99 (p99.5 may eat the weak 0.05/0.10
  real response). Acceptance: baseline false-turn ~= 0 while preserving 0.10 direction.
- The controller form must be SOFT-threshold (subtractive), not a hard jump:
      eff = 0 if |d|<=dz else sign(d)*(|d|-dz)
      turn = clip(gain*eff, -turn_max, +turn_max)

This script only MEASURES the baseline delta distributions and produces the
startup estimator. No decoder gain is set here. B2 uses these numbers.

Run:  python tests/step56b1_baseline.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from brain import Brain
from sensors import SensorEncoder
from body_multirate import MultiRateBody
from motor import MotorDecoder

OUT = config.LOGS_DIR / "step56b1"
OUT.mkdir(parents=True, exist_ok=True)

DT = config.PHYSICS_DT
DECIMATION = 10
BRAIN_DT = config.BRAIN_DT
PHYS_PER_BRAIN = int(round(BRAIN_DT / DT))

# startup calibration window choices
WARMUP_OPTIONS = [5.0, 10.0, 20.0]     # seconds of no-stimulus warm-up
SEEDS = list(range(8))                  # 8 seeds for a robust baseline distribution
RUN_S = 30.0                            # total baseline run per seed


def baseline_run(seed):
    """No stimulus. Collect raw delta at brain-tick resolution across the run.
    Returns the full delta series plus per-warmup-length startup estimates."""
    brain = Brain(seed=seed)
    enc = SensorEncoder(brain)
    decoder = MotorDecoder(brain)
    brain.reset(seed=seed)
    decoder.window.clear()
    n_brain = int(round(RUN_S / BRAIN_DT))
    delta = np.zeros(n_brain)
    for k in range(n_brain):
        fired = brain.step(injections=[])
        decoder.update(fired)
        delta[k] = decoder._rate("steer_R") - decoder._rate("steer_L")
    est = {}
    for w in WARMUP_OPTIONS:
        nw = int(round(w / BRAIN_DT))
        est[f"warmup_{w:g}s"] = float(np.median(delta[:nw]))
    return delta, est


def main():
    print(f"Step 5.6B1 baseline estimator + dead-zone  (no stimulus, {RUN_S:g}s/seed, seeds={SEEDS})")
    print("Raw delta = steer_R rate - steer_L rate (uncalibrated).\n")

    alldelta = []
    startup = {f"warmup_{w:g}s": [] for w in WARMUP_OPTIONS}
    print(f"{'seed':>5} | {'mean':>9} | {'median':>9} | {'sd':>8} | " +
          " | ".join(f"est@{w:g}s" for w in WARMUP_OPTIONS))
    for s in SEEDS:
        d, est = baseline_run(s)
        alldelta.append(d)
        for k, v in est.items():
            startup[k].append(v)
        print(f"{s:>5} | {d.mean():>+9.4f} | {np.median(d):>+9.4f} | {d.std():>8.4f} | " +
              " | ".join(f"{est[f'warmup_{w:g}s']:>+9.4f}" for w in WARMUP_OPTIONS))

    pooled = np.concatenate(alldelta)
    # startup estimates: use median over long window as per-seed baseline, then residuals
    per_seed_base = np.array(startup[f"warmup_{WARMUP_OPTIONS[-1]:g}s"])
    # corrected delta for each seed using ITS OWN long-window estimate
    corr = np.concatenate([d - b for d, b in zip(alldelta, per_seed_base)])
    absC = np.abs(corr)

    dz = {f"p{q}": float(np.percentile(absC, q)) for q in (95, 99, 99.5)}

    # also: pooled (single global) baseline as an alternative estimator, for comparison
    pooled_base = float(np.median(pooled))
    corr_pooled = np.abs(pooled - pooled_base)
    dz_pooled = {f"p{q}": float(np.percentile(corr_pooled, q)) for q in (95, 99, 99.5)}

    # false-turn rate at a candidate dz (given seed-wise startup correction)
    res = {"per_seed_baseline_est": {str(s): float(b) for s, b in zip(SEEDS, per_seed_base)},
           "baseline_delta_stats": {"mean": float(pooled.mean()), "median": float(np.median(pooled)),
                                    "sd": float(pooled.std()), "sign_flips": int(np.sum(np.diff(np.sign(per_seed_base)) != 0))},
           "dead_zone_per_seed_corrected": dz,
           "dead_zone_pooled_median_corrected": dz_pooled,
           "warmup_estimator_agreement_sd": {k: float(np.std(v)) for k, v in startup.items()}}

    # false-turn fraction for dz=p99 (per-seed corrected)
    for name, val in (("p95", dz["p95"]), ("p99", dz["p99"]), ("p99.5", dz["p99.5"])):
        ft = float((absC > val).mean())
        res[f"false_turn_frac_at_{name}"] = ft

    (OUT / "step56b1_baseline.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    np.savez_compressed(OUT / "step56b1_delta.npz",
                        per_seed_base=per_seed_base,
                        **{f"seed{s}": d for s, d in zip(SEEDS, alldelta)})

    print("\n--- pooled raw baseline delta ---")
    print(f"  mean={pooled.mean():+.4f}  median={np.median(pooled):+.4f}  sd={pooled.std():.4f}")
    print(f"  per-seed baseline sign flips across 8 seeds: {res['baseline_delta_stats']['sign_flips']}")
    print("\n--- dead-zone candidates (per-seed startup-corrected |delta|) ---")
    for k, v in dz.items():
        print(f"  {k:>5} = {v:.5f}   false-turn frac = {res[f'false_turn_frac_at_{k}']:.4f}")
    print("\n--- dead-zone candidates (single pooled-median correction) ---")
    for k, v in dz_pooled.items():
        print(f"  {k:>5} = {v:.5f}")
    print(f"\nsaved -> {OUT}")
    print("5.6B1 COMPLETE. Decoder gain NOT set here.")


if __name__ == "__main__":
    main()
