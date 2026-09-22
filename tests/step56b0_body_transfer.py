"""Step 5.6B0 - Body command -> yaw_rate transfer sweep (NO brain).

We need the TRUE motor transfer curve  turn_cmd -> yaw_rate  before we can size
the decoder gain. Otherwise we mix neural scale (DN delta) with body scale
(rad/s) -- the 5.6A.2 '9x' mistake.

Frozen runtime: physics_dt=0.1ms, control_dt=1.0ms (1000 Hz), decimation=10.
No MaleCNS, no sensory, no decoder. We hand the body a turn command directly,
so the controller still runs its normal ZOH multi-rate path.

Levels: turn_cmd in {0, +-0.05, +-0.1, +-0.2, +-0.4, +-0.6, +-0.8}
forward = 0.6 (walking, as in Step 4B). 3 seeds.
Primary metric: mean yaw_rate over 0.5-2.0 s post-onset (same as 5.6A).

Run:  python tests/step56b0_body_transfer.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from body_multirate import MultiRateBody

OUT = config.LOGS_DIR / "step56b0"
OUT.mkdir(parents=True, exist_ok=True)

DT = config.PHYSICS_DT
DECIMATION = 10
CONTROL_DT = DECIMATION * DT
DIAG_EVERY = 10
PRE_S, STIM_S, POST_S = 2.0, 2.0, 3.0
SEEDS = [0, 1, 2]
TURN_CMDS = [0.0, 0.05, -0.05, 0.1, -0.1, 0.2, -0.2, 0.4, -0.4, 0.6, -0.6, 0.8, -0.8]
FORWARD = 0.6
FALL_Z = 0.2


def stat_block(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return {}
    q1, q3 = np.percentile(x, [25, 75])
    se = x.std(ddof=1) / np.sqrt(x.size) if x.size > 1 else 0.0
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if x.size > 1 else 0.0,
            "median": float(np.median(x)), "iqr": float(q3 - q1),
            "ci95": [float(x.mean() - 1.96*se), float(x.mean() + 1.96*se)], "n": int(x.size)}


def run_trial(body, turn_cmd, seed):
    body.reset(seed=seed)
    n_phys = int(round((PRE_S + STIM_S + POST_S) / DT))
    on = int(round(PRE_S / DT)); off = int(round((PRE_S + STIM_S) / DT))
    n_diag = n_phys // DIAG_EVERY + 1
    t = np.zeros(n_diag); yaw = np.zeros(n_diag); yaw_rate = np.zeros(n_diag)
    speed = np.zeros(n_diag); curv = np.zeros(n_diag); z = np.zeros(n_diag)
    desc_L = np.zeros(n_diag); desc_R = np.zeros(n_diag)
    nan_count = 0; fall_count = 0
    di = 0; prev_yaw = None; prev_p = None
    cur_desc = np.zeros(2)

    t0 = time.perf_counter()
    for k in range(n_phys):
        # command held constant through the whole trial (already a ZOH command)
        cur_desc = body._command_to_descending(
            {"forward": FORWARD, "reverse": 0.0, "turn": turn_cmd, "escape": False})
        if k % DIAG_EVERY == 0 and di < n_diag:
            p = body.get_thorax()
            if not np.all(np.isfinite(p)): nan_count += 1
            if p[2] < FALL_Z and k * DT > 0.1: fall_count += 1
            t[di] = k * DT; yaw[di] = body.read_yaw()
            if prev_yaw is not None:
                dy = (yaw[di] - prev_yaw + np.pi) % (2*np.pi) - np.pi
                yaw_rate[di] = dy / (DIAG_EVERY * DT)
            prev_yaw = yaw[di]
            if prev_p is not None:
                vx = (p[0]-prev_p[0])/(DIAG_EVERY*DT); vy = (p[1]-prev_p[1])/(DIAG_EVERY*DT)
                speed[di] = float(np.hypot(vx, vy))
            prev_p = p.copy()
            z[di] = p[2]; desc_L[di] = cur_desc[0]; desc_R[di] = cur_desc[1]
            di += 1
        body.step_with_descending(cur_desc)
    wall = time.perf_counter() - t0
    sl = slice(0, di)
    t = t[sl]; yaw = yaw[sl]; yaw_rate = yaw_rate[sl]; speed = speed[sl]; z = z[sl]
    with np.errstate(divide="ignore", invalid="ignore"):
        curv = np.where(speed > 1e-6, yaw_rate / speed, 0.0)

    base_m = (t >= 0.5) & (t < PRE_S)
    early_m = (t >= PRE_S) & (t < PRE_S + 0.5)
    main_m = (t >= PRE_S + 0.5) & (t < PRE_S + STIM_S)

    def mean(m, a): return float(a[m].mean()) if m.any() else 0.0

    # onset initial response: mean yaw_rate over first 0.5 s of stim
    return {
        "turn_cmd": turn_cmd, "seed": seed,
        "yaw_rate_base": mean(base_m, yaw_rate),
        "yaw_rate_early": mean(early_m, yaw_rate),
        "yaw_rate_main": mean(main_m, yaw_rate),
        "curv_main": mean(main_m, curv),
        "speed_main": mean(main_m, speed),
        "z_main": mean(main_m, z),
        "yaw_total_change": float(yaw[main_m][-1] - yaw[base_m][-1]) if (main_m.any() and base_m.any()) else 0.0,
        "nan_count": int(nan_count), "fall_count": int(fall_count), "wall_s": float(wall),
    }


def main():
    body = MultiRateBody(decimation=DECIMATION)
    print(f"Step 5.6B0 body transfer  physics={DT*1000:.2f}ms control={CONTROL_DT*1000:.2f}ms "
          f"({1/CONTROL_DT:.0f}Hz) dec={DECIMATION}  forward={FORWARD}")
    print(f"turn_cmd levels={TURN_CMDS}  seeds={SEEDS}\n")
    print(f"{'turn_cmd':>9} | {'yawrt_base':>10} | {'yawrt_early':>11} | {'yawrt_main':>10} | "
          f"{'yawrt_sd':>9} | {'curv_main':>9} | {'speed':>7} | {'z':>6} | nan fall")

    table = []
    for tc in TURN_CMDS:
        trials = [run_trial(body, tc, s) for s in SEEDS]
        agg = {
            "turn_cmd": tc,
            "yaw_rate_base": stat_block([x["yaw_rate_base"] for x in trials]),
            "yaw_rate_early": stat_block([x["yaw_rate_early"] for x in trials]),
            "yaw_rate_main": stat_block([x["yaw_rate_main"] for x in trials]),
            "curv_main": stat_block([x["curv_main"] for x in trials]),
            "speed_main": stat_block([x["speed_main"] for x in trials]),
            "z_main": stat_block([x["z_main"] for x in trials]),
            "yaw_total_change": stat_block([x["yaw_total_change"] for x in trials]),
            "nan_total": int(sum(x["nan_count"] for x in trials)),
            "fall_total": int(sum(x["fall_count"] for x in trials)),
            "per_seed": trials,
        }
        table.append(agg)
        ym = agg["yaw_rate_main"]
        print(f"{tc:>9.3f} | {agg['yaw_rate_base']['mean']:>+10.4f} | "
              f"{agg['yaw_rate_early']['mean']:>+11.4f} | {ym['mean']:>+10.4f} | {ym['sd']:>9.4f} | "
              f"{agg['curv_main']['mean']:>+9.4f} | {agg['speed_main']['mean']:>7.2f} | "
              f"{agg['z_main']['mean']:>6.3f} | {agg['fall_total']} {agg['nan_total']}")

    # ---- fit body transfer on the main window (exclude |turn|>0.6 if it saturates/falls)
    tcs = np.array([a["turn_cmd"] for a in table])
    ys = np.array([a["yaw_rate_main"]["mean"] for a in table])
    good = (np.abs(tcs) <= 0.6) & (np.array([a["fall_total"] for a in table]) == 0)
    if good.sum() >= 3:
        m, b = np.polyfit(tcs[good], ys[good], 1)
        pred = m*tcs[good] + b
        r2 = 1 - ((ys[good]-pred)**2).sum()/((ys[good]-ys[good].mean())**2).sum()
        fit = {"cmd_per_rad_s_slope": float(m), "rad_s_per_cmd": float(1.0/m) if m != 0 else None,
               "intercept_rad_s": float(b), "r2": float(r2), "fit_range": "|turn|<=0.6"}
    else:
        fit = None

    (OUT / "step56b0_transfer.json").write_text(json.dumps({
        "protocol": {"physics_dt_ms": DT*1000, "control_dt_ms": CONTROL_DT*1000,
                     "control_hz": 1/CONTROL_DT, "decimation": DECIMATION, "forward": FORWARD,
                     "seeds": SEEDS, "turn_cmds": TURN_CMDS, "brain": "NONE"},
        "table": table, "linear_fit_main_window": fit}, indent=2), encoding="utf-8")

    lines = ["| turn_cmd | yaw_rate_main (mean±sd) | yaw_rate 95%CI | curvature | speed | z | fall | nan |",
             "|---|---|---|---|---|---|---|---|"]
    for a in table:
        ym = a["yaw_rate_main"]
        lines.append(f"| {a['turn_cmd']:+.2f} | {ym['mean']:+.4f}±{ym['sd']:.4f} | "
                     f"[{ym['ci95'][0]:+.4f},{ym['ci95'][1]:+.4f}] | {a['curv_main']['mean']:+.4f} | "
                     f"{a['speed_main']['mean']:.2f} | {a['z_main']['mean']:.3f} | {a['fall_total']} | {a['nan_total']} |")
    if fit:
        lines += ["", f"LINEAR FIT (|turn|<=0.6): yaw_rate = {fit['cmd_per_rad_s_slope']:.4f}*turn_cmd "
                      f"+ {fit['intercept_rad_s']:.4f}  (R2={fit['r2']:.4f})",
                  f"body gain ~ {fit['rad_s_per_cmd']:.3f} rad/s per unit turn_cmd"]
    (OUT / "step56b0_table.csv").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nsaved -> {OUT}")
    if fit:
        print(f"body transfer (|turn|<=0.6): {fit['rad_s_per_cmd']:.3f} rad/s per turn_cmd  (R2={fit['r2']:.3f})")
    print("5.6B0 COMPLETE.")


if __name__ == "__main__":
    main()
