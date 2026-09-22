"""Step 5.5C (revised) - Seed-robust fidelity validation.

LESSON from the diagnostic: single-seed yaw comparison is invalid because the
REFERENCE itself has 25-160% seed-to-seed yaw spread (chaotic curved path).
Fidelity must be judged on metrics that are STABLE across seeds:

    STABLE (use these):     gait frequency, speed (fwd/rev), thorax height,
                            duty cycle, escape peak speed
    UNSTABLE (do NOT use):  path heading/yaw over a multi-second curved path

So we compare the DISTRIBUTION (mean + spread) of the stable metrics across
3 seeds, candidate vs reference, and require the candidate's metric means to be
within tolerance of the reference's means.

Metrics compared (tol):
    forward speed  10%   |  reverse speed 10%  |  gait freq 5%
    thorax height  10%   |  duty cycle    10%  |  escape peak 15%
    fall 0 / NaN 0
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from body_multirate import MultiRateBody

DT = config.PHYSICS_DT
DIAG_EVERY = 10
FALL_Z = 0.2
SEEDS = [0, 1, 2]
CONDITIONS = [
    ("forward_30s", {"forward": 0.6}, 30.0),
    ("reverse_10s", {"reverse": 0.5}, 10.0),
    ("escape_10s", {"forward": 0.6, "escape": True}, 10.0),
]
TOL = {"speed_fwd": 0.10, "speed_rev": 0.10, "gait": 0.05,
       "height": 0.10, "duty": 0.10, "escape_peak": 0.15}


def run_condition(body, command, seconds, seed=0):
    body.reset(seed=seed)
    n = int(round(seconds / DT)); nd = n // DIAG_EVERY + 1
    x = np.zeros(nd); y = np.zeros(nd); z = np.zeros(nd); sp = np.zeros(nd); ph = np.zeros(nd)
    A = np.zeros((nd, 6), dtype=bool)
    desc = body._command_to_descending(command); prev = None; di = 0
    nan_count = fall_count = 0; peak = 0.0
    for i in range(n):
        body.step_with_descending(desc)
        p = body.get_thorax()
        if not np.all(np.isfinite(p)):
            nan_count += 1
        if p[2] < FALL_Z:
            fall_count += 1
        if i % DIAG_EVERY == 0 and di < nd:
            if prev is None:
                vx = vy = 0.0
            else:
                vx = (p[0]-prev[0])/(DIAG_EVERY*DT); vy = (p[1]-prev[1])/(DIAG_EVERY*DT)
            prev = p.copy(); x[di], y[di], z[di] = p
            sp[di] = float(np.hypot(vx, vy)); peak = max(peak, sp[di])
            ph[di] = body.cpg_diagnostics()["phase_LF"]; A[di] = body.adhesion(); di += 1
    x, y, z, sp, ph, A = x[:di], y[:di], z[:di], sp[:di], ph[:di], A[:di]
    span = np.arange(ph.size) * (DIAG_EVERY*DT)
    gait = float(abs(np.polyfit(span, np.unwrap(ph), 1)[0]) / (2*np.pi))
    duty = A.mean(axis=0)
    return {"dx": float(x[-1]-x[0]), "speed_mean": float(sp.mean()), "speed_peak": peak,
            "z_mean": float(z.mean()), "z_min": float(z.min()), "gait_freq_Hz": gait,
            "duty_left_mean": float(duty[:3].mean()), "duty_right_mean": float(duty[3:].mean()),
            "nan_count": nan_count, "fall_count": fall_count}


def collect(body, seed):
    return {name: run_condition(body, cmd, secs, seed) for name, cmd, secs in CONDITIONS}


def metric_means(by_seed):
    """mean across seeds of a handful of stable metrics."""
    keys = ["speed_fwd", "speed_rev", "gait", "height", "duty", "escape_peak"]
    m = {"speed_fwd": np.mean([by_seed[s]["forward_30s"]["speed_mean"] for s in SEEDS]),
         "speed_rev": np.mean([by_seed[s]["reverse_10s"]["speed_mean"] for s in SEEDS]),
         "gait": np.mean([by_seed[s]["forward_30s"]["gait_freq_Hz"] for s in SEEDS]),
         "height": np.mean([by_seed[s]["forward_30s"]["z_mean"] for s in SEEDS]),
         "duty": np.mean([by_seed[s]["forward_30s"]["duty_left_mean"] for s in SEEDS]),
         "escape_peak": np.mean([by_seed[s]["escape_10s"]["speed_peak"] for s in SEEDS])}
    return m, keys


def main():
    # ---- reference: reuse seeds 0/1/2 already collected if available, else run
    ref_cache = config.LOGS_DIR / "ref55_stable" / "_ref_byseed.json"
    ref_cache.parent.mkdir(parents=True, exist_ok=True)
    if ref_cache.exists():
        ref_by_seed = json.loads(ref_cache.read_text(encoding="utf-8"))
        print("loaded cached reference")
    else:
        print("=== collecting reference (dec=1) 3 seeds ===")
        body = MultiRateBody(decimation=1)
        ref_by_seed = {}
        for s in SEEDS:
            ref_by_seed[str(s)] = collect(body, s)
            print(f"  seed {s} done")
        ref_cache.write_text(json.dumps(ref_by_seed, indent=2), encoding="utf-8")
    ref = {int(k): v for k, v in ref_by_seed.items()}
    ref_m, keys = metric_means(ref)
    print("\nreference stable-metric means:", {k: round(v, 3) for k, v in ref_m.items()})

    out = {"reference_means": ref_m, "candidates": {}}
    for dec in [20, 10, 5]:
        print(f"\n########## candidate decimation={dec} ({dec*DT*1000:.1f} ms, "
              f"{1/(dec*DT):.0f} Hz), 3 seeds ##########")
        body = MultiRateBody(decimation=dec)
        cand = {s: collect(body, s) for s in SEEDS}
        cm, _ = metric_means(cand)
        checks = {}
        for k in keys:
            tol = {"speed_fwd": TOL["speed_fwd"], "speed_rev": TOL["speed_rev"],
                   "gait": TOL["gait"], "height": TOL["height"], "duty": TOL["duty"],
                   "escape_peak": TOL["escape_peak"]}[k]
            d = abs(cm[k] - ref_m[k]) / abs(ref_m[k]) if abs(ref_m[k]) > 1e-9 else abs(cm[k]-ref_m[k])
            checks[k] = {"cand_mean": float(cm[k]), "ref_mean": float(ref_m[k]),
                         "dev": float(d), "tol": tol, "pass": bool(d <= tol)}
            print(f"  {k:12s} cand {cm[k]:8.3f}  ref {ref_m[k]:8.3f}  "
                  f"dev {d*100:5.1f}%  tol {tol*100:3.0f}%  {'ok' if d<=tol else 'XX'}")
        falls = sum(cand[s][c]["fall_count"] for s in SEEDS for c in cand[s])
        nans = sum(cand[s][c]["nan_count"] for s in SEEDS for c in cand[s])
        ok = all(v["pass"] for v in checks.values()) and falls == 0 and nans == 0
        print(f"  -> {'PASS' if ok else 'FAIL'}  (falls {falls}, nan {nans})")
        out["candidates"][f"dec{dec}"] = {"checks": checks, "falls": int(falls),
                                          "nans": int(nans), "verdict": "PASS" if ok else "FAIL",
                                          "by_seed": {str(s): cand[s] for s in SEEDS}}
    p = config.LOGS_DIR / "validate55_stable.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsaved -> {p}")
    passing = [k for k, v in out["candidates"].items() if v["verdict"] == "PASS"]
    print("PASSING decimations (3-seed robust):", passing)
    if passing:
        best = max(int(k[3:]) for k in passing)     # largest decimation = lowest freq
        print(f"CHOSEN (lowest passing frequency): decimation={best} "
              f"({best*DT*1000:.1f} ms, {1/(best*DT):.0f} Hz)")


if __name__ == "__main__":
    main()
