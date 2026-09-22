"""Step 5.6B2.1/2.2 - per-instance baseline + dead-zone + theoretical g0.

Uses B1a baseline trains (8 seeds x 30 s, 200 ms rolling window) to derive the
dead-zone from the |delta_corr| distribution, and B1b strong-drive to derive g0.

V2 scaling note: delta_pop = rate_R - rate_L is now in Hz/neuron, so the old
gain~2-3 is INVALID. g0 = (target_yaw / 4.95) / strong_effective_delta.

Output: config/steering_decoder_v2.json  (baseline policy + dz + g0; gains NOT
final until B2.3 confirmation).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config

LOG = config.LOGS_DIR
CFG = Path(__file__).resolve().parent.parent / "config"
BRAIN_DT = config.BRAIN_DT
WINDOW_TICKS = 10           # 200 ms frozen
BODY_GAIN = 4.95            # yaw_rate per turn_cmd (B0, rad/s per cmd)
TARGET_YAW = 0.9            # rad/s
TARGET_TURN = TARGET_YAW / BODY_GAIN
TURN_MAX = 0.25
SAFETY_CAP = 0.40


def ramp_mean(a, w):
    a = np.asarray(a, float); c = np.cumsum(a); out = np.empty_like(a); out[:] = np.nan
    out[w-1:] = (c[w-1:] - np.concatenate([[0.0], c[:-w]])) / w
    return out


def main():
    npz = np.load(LOG / "step56b1a" / "step56b1a_trains.npz")
    Lmat, Rmat = npz["Lmat"], npz["Rmat"]     # (seeds, N, n_cells)
    nL = Lmat.shape[2]; nR = Rmat.shape[2]
    w = WINDOW_TICKS; T = w * BRAIN_DT

    # population delta_pop (Hz/neuron), 200 ms rolling, per seed
    deltas = []
    for si in range(Lmat.shape[0]):
        rL = ramp_mean(Lmat[si].sum(1), w) / (nL * T)
        rR = ramp_mean(Rmat[si].sum(1), w) / (nR * T)
        deltas.append((rR - rL)[~np.isnan(rR - rL)])
    deltas = np.concatenate(deltas)

    # per-instance baseline = median of its own warm-up (here: whole 30 s run as proxy)
    per_seed = []
    for si in range(Lmat.shape[0]):
        rL = ramp_mean(Lmat[si].sum(1), w) / (nL * T)
        rR = ramp_mean(Rmat[si].sum(1), w) / (nR * T)
        seg = (rR - rL)[~np.isnan(rR - rL)]
        per_seed.append(float(np.median(seg)))

    # corrected delta = raw - per-instance median
    corr = []
    for si in range(Lmat.shape[0]):
        rL = ramp_mean(Lmat[si].sum(1), w) / (nL * T)
        rR = ramp_mean(Rmat[si].sum(1), w) / (nR * T)
        seg = (rR - rL)[~np.isnan(rR - rL)]
        corr.append(seg - per_seed[si])
    corr = np.concatenate(corr)

    dz = {f"p{p}": float(np.percentile(np.abs(corr), p)) for p in (95, 99, 99.5)}
    # false-turn fraction at each dz (should be ~0 for baseline)
    ft = {f"p{p}": float((np.abs(corr) > np.percentile(np.abs(corr), p)).mean())
          for p in (95, 99, 99.5)}

    # ---- B1b strong drive effective delta
    b1b = json.load(open(LOG / "step56b1b" / "step56b1b_doseresponse.json", encoding="utf-8"))
    tbl = {f"{r['side']}_{r['v']}": r for r in b1b["table"]}
    strong = [abs(tbl[f"{s}_0.8"]["delta"]) for s in ("L", "R")]

    # choose dz = p99 (pending confirmation it preserves v=0.1 response)
    dz_choice = dz["p99"]
    strong_effective = [max(0.0, a - dz_choice) for a in strong]
    g0 = TARGET_TURN / float(np.median(strong_effective))

    # dead-zone impact on weak drive (v=0.1): |delta| vs dz
    weak = {s: abs(tbl[f"{s}_0.1"]["delta"]) for s in ("L", "R")}
    weak_survives = {s: bool(weak[s] > dz_choice) for s in weak}

    out = {
        "version": "steering-decoder-v2",
        "readout": "steering_population_v2 (6 cells/side, 200 ms rolling)",
        "delta_units": "Hz/neuron",
        "baseline_policy": {
            "method": "per-instance median of no-stimulus warm-up delta_pop",
            "warmup_s": "10-20",
            "per_seed_median_Hz_per_neuron": per_seed,
        },
        "dead_zone": {
            "candidates": dz,
            "false_turn_frac": ft,
            "chosen": dz_choice,
            "chosen_name": "p99",
            "soft_threshold": "eff = 0 if |d|<=dz else sign(d)*(|d|-dz)",
            "weak_drive_v0.1_abs": weak,
            "weak_drive_survives_p99": weak_survives,
        },
        "gain": {
            "body_gain_rad_s_per_cmd": BODY_GAIN,
            "target_yaw_rad_s": TARGET_YAW,
            "target_turn_cmd": TARGET_TURN,
            "strong_raw_delta_0.8": strong,
            "strong_effective_delta": strong_effective,
            "g0_theoretical": g0,
            "g0_range_test": [round(0.8 * g0, 5), round(1.0 * g0, 5), round(1.2 * g0, 5)],
            "status": "theoretical - to be confirmed end-to-end in B2.3",
            "gain_L_equals_R": True,
        },
        "turn_max": TURN_MAX,
        "safety_cap": SAFETY_CAP,
        "window_ms": 200, "update_ms": 20,
    }
    (CFG / "steering_decoder_v2.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Step 5.6B2.1/B2.2")
    print(f"  per-seed baseline median (Hz/neuron): {[round(x,4) for x in per_seed]}")
    print(f"  dead-zone candidates: { {k: round(v,4) for k,v in dz.items()} }")
    print(f"  false-turn frac: { {k: round(v,5) for k,v in ft.items()} }")
    print(f"  weak drive v=0.1 |delta|: { {k: round(v,4) for k,v in weak.items()} }  survives p99={weak_survives}")
    print(f"  strong raw delta @0.8: {[round(x,3) for x in strong]}")
    print(f"  strong effective (after dz={dz_choice:.4f}): {[round(x,3) for x in strong_effective]}")
    print(f"  g0_theoretical = {g0:.5f} cmd/(Hz/neuron)   test set = {[round(x,5) for x in [0.8*g0, g0, 1.2*g0]]}")
    print(f"saved -> {CFG/'steering_decoder_v2.json'}")


if __name__ == "__main__":
    main()
