"""Step 5.6A.2 - System identification at LOW injection voltages.

Builds the four-level causal chain, per injection level, with cross-seed stats:

    injection_v  ->  LC10a firing Hz  ->  DN neural delta  ->  decoder turn_cmd  ->  body yaw_rate

DECODER IS UNTOUCHED. This only identifies the system; 5.6B re-fits the decoder.

Scope decisions (from review):
- Only inject_v <= 0.80 (V1 encoder cap). Values >=1.0 are LIF-dominated (see 5.6A.1).
- Levels: 0, .05, .10, .15, .20, .30, .40, .50, .60, .70, .80 ; both sides ; 3 seeds.
- Naming: `injection_v` (raw LIF voltage, [0,0.8]) is DISTINCT from any future
  `stimulus_strength` ([0,1] normalised). Do not conflate (5.6A.1 unit-confusion fix).
- Stats saved per level: mean, SD, median, IQR, 95% CI -- NOT just cross-seed mean,
  because body-layer variance is large.

Run:  python tests/step56a2_lowdrive.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from brain import Brain
from sensors import SensorEncoder
from body_multirate import MultiRateBody
from motor import MotorDecoder

OUT = config.LOGS_DIR / "step56a2"
OUT.mkdir(parents=True, exist_ok=True)

DT = config.PHYSICS_DT
DECIMATION = 10
CONTROL_DT = DECIMATION * DT
BRAIN_DT = config.BRAIN_DT
PHYS_PER_BRAIN = int(round(BRAIN_DT / DT))
DIAG_EVERY = 10
PRE_S, STIM_S, POST_S = 2.0, 2.0, 3.0
SEEDS = [0, 1, 2]
INJECT_V = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
FALL_Z = 0.2


def stat_block(x):
    """Cross-seed statistics for an array of per-seed values."""
    x = np.asarray(x, float)
    if x.size == 0:
        return {}
    q1, q3 = np.percentile(x, [25, 75])
    se = x.std(ddof=1) / np.sqrt(x.size) if x.size > 1 else 0.0
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if x.size > 1 else 0.0,
            "median": float(np.median(x)), "iqr": float(q3 - q1),
            "q25": float(q1), "q75": float(q3),
            "ci95": [float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)],
            "n": int(x.size)}


def run_trial(brain, enc, body, decoder, side, inject_v, seed):
    """One 7 s trial at fixed injection_v. Returns per-trial scalars + LC10a rate."""
    brain.reset(seed=seed)
    body.reset(seed=seed)
    decoder.window.clear()

    n_phys = int(round((PRE_S + STIM_S + POST_S) / DT))
    on = int(round(PRE_S / DT)); off = int(round((PRE_S + STIM_S) / DT))
    n_diag = n_phys // DIAG_EVERY + 1
    t = np.zeros(n_diag); yaw = np.zeros(n_diag); yaw_rate = np.zeros(n_diag)
    speed = np.zeros(n_diag); delta = np.zeros(n_diag); turn = np.zeros(n_diag)
    x = np.zeros(n_diag); y = np.zeros(n_diag); z = np.zeros(n_diag)
    lc_fires = 0; lc_ticks = 0
    dl_sum = 0.0; dl_n = 0
    lc_idx = enc.idx.get(f"LC10a_{side}") if side in ("L", "R") else None
    nan_count = 0; fall_count = 0
    di = 0; prev_yaw = None; prev_p = None
    current_desc = np.zeros(2)

    t0 = time.perf_counter()
    for k in range(n_phys):
        if k % PHYS_PER_BRAIN == 0:
            inj = []
            if lc_idx is not None and inject_v > 0 and on <= k < off:
                inj = [(lc_idx, inject_v)]
            fired = brain.step(injections=inj)
            if lc_idx is not None and on <= k < off:
                lc_fires += int(np.isin(fired, lc_idx).sum()); lc_ticks += 1
                dl = int(np.isin(fired, brain.group_index("steer_R")).sum()) - \
                     int(np.isin(fired, brain.group_index("steer_L")).sum())
                dl_sum += dl; dl_n += 1
            decoder.update(fired)
            cmd = decoder.decode()
            current_desc = body._command_to_descending(
                {"forward": cmd["forward"], "reverse": cmd["reverse"],
                 "turn": cmd["turn"], "escape": cmd["escape"]})
        if k % DIAG_EVERY == 0 and di < n_diag:
            p = body.get_thorax()
            if not np.all(np.isfinite(p)): nan_count += 1
            if p[2] < FALL_Z and k * DT > 0.1: fall_count += 1
            t[di] = k * DT
            yaw[di] = body.read_yaw()
            if prev_yaw is not None:
                dy = (yaw[di] - prev_yaw + np.pi) % (2*np.pi) - np.pi
                yaw_rate[di] = dy / (DIAG_EVERY * DT)
            prev_yaw = yaw[di]
            if prev_p is not None:
                speed[di] = float(np.hypot(p[0]-prev_p[0], p[1]-prev_p[1]) / (DIAG_EVERY*DT))
            prev_p = p.copy()
            delta[di] = decoder._rate("steer_R") - decoder._rate("steer_L")
            turn[di] = cmd["turn"]
            x[di], y[di], z[di] = p
            di += 1
        body.step_with_descending(current_desc)
    wall = time.perf_counter() - t0
    sl = slice(0, di)
    t = t[sl]; yaw = yaw[sl]; yaw_rate = yaw_rate[sl]
    speed = speed[sl]; delta = delta[sl]; turn = turn[sl]; z = z[sl]

    base_m = (t >= 0.5) & (t < PRE_S)
    early_m = (t >= PRE_S) & (t < PRE_S + 0.5)
    main_m = (t >= PRE_S + 0.5) & (t < PRE_S + STIM_S)

    def mean(m, a): return float(a[m].mean()) if m.any() else 0.0
    return {
        "injection_v": inject_v, "side": side, "seed": seed,
        "lc10a_hz": (lc_fires / lc_idx.size / (lc_ticks * BRAIN_DT)) if (lc_idx is not None and lc_ticks) else 0.0,
        "dn_delta_mean": (dl_sum / dl_n) if dl_n else 0.0,
        "turn_cmd_base": mean(base_m, turn), "turn_cmd_main": mean(main_m, turn),
        "delta_base": mean(base_m, delta), "delta_main": mean(main_m, delta),
        "yaw_rate_base": mean(base_m, yaw_rate), "yaw_rate_early": mean(early_m, yaw_rate),
        "yaw_rate_main": mean(main_m, yaw_rate),
        "speed_main": mean(main_m, speed), "z_mean_main": mean(main_m, z),
        "nan_count": int(nan_count), "fall_count": int(fall_count), "wall_s": float(wall),
    }


def main():
    brain = Brain(seed=SEEDS[0])
    enc = SensorEncoder(brain)
    body = MultiRateBody(decimation=DECIMATION)
    decoder = MotorDecoder(brain)          # UNTOUCHED

    print(f"Step 5.6A.2 low-drive system ID  physics={DT*1000:.2f}ms "
          f"control={CONTROL_DT*1000:.2f}ms ({1/CONTROL_DT:.0f}Hz) dec={DECIMATION}")
    print(f"injection_v levels={INJECT_V}  sides=L,R  seeds={SEEDS}  decoder=UNTOUCHED\n")
    print(f"{'side':>4} {'inj_v':>6} | {'LC10a Hz':>9} | {'DN d':>8} | "
          f"{'turn_main':>10} | {'yawrt_mean':>10} | {'yawrt_sd':>9} | esc fp nan")

    table = []
    for side in ("L", "R"):
        for v in INJECT_V:
            trials = [run_trial(brain, enc, body, decoder, side, v, s) for s in SEEDS]
            agg = {
                "side": side, "injection_v": v,
                "lc10a_hz": stat_block([tr["lc10a_hz"] for tr in trials]),
                "dn_delta": stat_block([tr["dn_delta_mean"] for tr in trials]),
                "turn_cmd_main": stat_block([tr["turn_cmd_main"] for tr in trials]),
                "yaw_rate_main": stat_block([tr["yaw_rate_main"] for tr in trials]),
                "yaw_rate_early": stat_block([tr["yaw_rate_early"] for tr in trials]),
                "yaw_rate_base": stat_block([tr["yaw_rate_base"] for tr in trials]),
                "speed_main": stat_block([tr["speed_main"] for tr in trials]),
                "nan_total": int(sum(tr["nan_count"] for tr in trials)),
                "fall_total": int(sum(tr["fall_count"] for tr in trials)),
                "per_seed": trials,
            }
            table.append(agg)
            ny = agg["yaw_rate_main"]
            print(f"{side:>4} {v:>6.2f} | {agg['lc10a_hz']['mean']:>9.2f} | "
                  f"{agg['dn_delta']['mean']:>+8.4f} | {agg['turn_cmd_main']['mean']:>+10.4f} | "
                  f"{ny['mean']:>+10.4f} | {ny['sd']:>9.4f} | "
                  f"{agg['fall_total']} {agg['nan_total']}")

    (OUT / "step56a2_id.json").write_text(json.dumps({
        "protocol": {"physics_dt_ms": DT*1000, "control_dt_ms": CONTROL_DT*1000,
                     "control_hz": 1/CONTROL_DT, "decimation": DECIMATION,
                     "pre_s": PRE_S, "stim_s": STIM_S, "post_s": POST_S,
                     "seeds": SEEDS, "injection_v": INJECT_V,
                     "decoder": "UNTOUCHED", "provenance": "A.2 (low-drive, <=0.80)"},
        "chain": "injection_v -> LC10a Hz -> DN delta -> decoder turn_cmd -> body yaw_rate",
        "table": table}, indent=2), encoding="utf-8")

    lines = ["| side | injection_v | LC10a Hz (mean±sd) | DN d (mean±sd) | turn_cmd (mean±sd) | "
             "yaw_rate_main (mean±sd) | yaw_rate 95%CI |",
             "|---|---|---|---|---|---|---|"]
    for a in table:
        lines.append(
            f"| {a['side']} | {a['injection_v']:g} | "
            f"{a['lc10a_hz']['mean']:.2f}±{a['lc10a_hz']['sd']:.2f} | "
            f"{a['dn_delta']['mean']:+.4f}±{a['dn_delta']['sd']:.4f} | "
            f"{a['turn_cmd_main']['mean']:+.4f}±{a['turn_cmd_main']['sd']:.4f} | "
            f"{a['yaw_rate_main']['mean']:+.4f}±{a['yaw_rate_main']['sd']:.4f} | "
            f"[{a['yaw_rate_main']['ci95'][0]:+.4f},{a['yaw_rate_main']['ci95'][1]:+.4f}] |")
    (OUT / "step56a2_table.csv").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nsaved -> {OUT}")
    print("5.6A.2 SYSTEM-ID COMPLETE. Decoder untouched.")


if __name__ == "__main__":
    main()
