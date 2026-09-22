"""Step 5.5C - Validate the chosen decimation (10 -> 1.0 ms / 1000 Hz).

Runs the full condition set on 3 seeds and checks BOTH:
  1. fidelity vs the 0.1 ms reference (same acceptance rules as 5.5B)
  2. realtime factor with the multi-rate controller

Also reports the component timing at decimation=5 to confirm where the speedup
came from (controller + observation calls drop by 5x).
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

REF = config.LOGS_DIR / "ref55"
OUT = config.LOGS_DIR / "validate55"
OUT.mkdir(parents=True, exist_ok=True)

DT = config.PHYSICS_DT
DIAG_EVERY = 10
FALL_Z = 0.2
DECIMATION = 10
SEEDS = [0, 1, 2]
CONDITIONS = [
    ("forward_30s", {"forward": 0.6}, 30.0),
    ("turn_left_15s", {"forward": 0.5, "turn": -0.8}, 15.0),
    ("turn_right_15s", {"forward": 0.5, "turn": +0.8}, 15.0),
    ("reverse_10s", {"reverse": 0.5}, 10.0),
    ("escape_10s", {"forward": 0.6, "escape": True}, 10.0),
]
TOL = {"speed_fwd": 0.10, "speed_rev": 0.10, "yaw": 0.15, "gait": 0.05,
       "height": 0.10, "duty": 0.10, "escape_peak": 0.15}


def run_condition(body, command, seconds, seed=0, timing=None):
    body.reset(seed=seed)
    n = int(round(seconds / DT))
    n_diag = n // DIAG_EVERY + 1
    x = np.zeros(n_diag); y = np.zeros(n_diag); z = np.zeros(n_diag)
    speed = np.zeros(n_diag); phase = np.zeros(n_diag)
    A = np.zeros((n_diag, 6), dtype=bool)
    nan_count = fall_count = 0
    peak = 0.0
    desc = body._command_to_descending(command)
    prev = None; di = 0
    t0 = time.perf_counter()
    for i in range(n):
        body.step_with_descending(desc, timing=timing)
        p = body.get_thorax()
        if not np.all(np.isfinite(p)):
            nan_count += 1
        if p[2] < FALL_Z:
            fall_count += 1
        if i % DIAG_EVERY == 0 and di < n_diag:
            if prev is None:
                vx = vy = 0.0
            else:
                vx = (p[0] - prev[0]) / (DIAG_EVERY * DT)
                vy = (p[1] - prev[1]) / (DIAG_EVERY * DT)
            prev = p.copy()
            x[di], y[di], z[di] = p
            speed[di] = float(np.hypot(vx, vy)); peak = max(peak, speed[di])
            phase[di] = body.cpg_diagnostics()["phase_LF"]
            A[di] = body.adhesion()
            di += 1
    wall = time.perf_counter() - t0
    x, y, z, speed, phase, A = x[:di], y[:di], z[:di], speed[:di], phase[:di], A[:di]
    deltas = np.stack([np.diff(x), np.diff(y)], 1)
    good = np.linalg.norm(deltas, axis=1) > 1e-9
    heading = (float(np.degrees(np.arctan2(deltas[good,1].mean(), deltas[good,0].mean())))
               if good.sum() else 0.0)
    ph = np.unwrap(phase)
    span = np.arange(ph.size) * (DIAG_EVERY * DT)
    gait = float(abs(np.polyfit(span, ph, 1)[0]) / (2*np.pi)) if ph.size > 3 else 0.0
    duty = A.mean(axis=0)
    return {"dx": float(x[-1]-x[0]), "dy": float(y[-1]-y[0]), "heading_deg": heading,
            "speed_mean": float(speed.mean()), "speed_peak": peak,
            "z_mean": float(z.mean()), "z_min": float(z.min()), "gait_freq_Hz": gait,
            "duty_left_mean": float(duty[:3].mean()), "duty_right_mean": float(duty[3:].mean()),
            "nan_count": nan_count, "fall_count": fall_count,
            "wall_s": float(wall), "realtime": seconds / wall}


def dev(c, r, k):
    return abs(c[k] - r[k]) / abs(r[k]) if abs(r[k]) > 1e-9 else abs(c[k] - r[k])


def compare(cand, ref):
    checks = {
        "forward speed": (dev(cand["forward_30s"], ref["forward_30s"], "speed_mean"), TOL["speed_fwd"]),
        "reverse speed": (dev(cand["reverse_10s"], ref["reverse_10s"], "speed_mean"), TOL["speed_rev"]),
        "left yaw": (dev(cand["turn_left_15s"], ref["turn_left_15s"], "heading_deg"), TOL["yaw"]),
        "right yaw": (dev(cand["turn_right_15s"], ref["turn_right_15s"], "heading_deg"), TOL["yaw"]),
        "gait freq": (dev(cand["forward_30s"], ref["forward_30s"], "gait_freq_Hz"), TOL["gait"]),
        "height": (dev(cand["forward_30s"], ref["forward_30s"], "z_mean"), TOL["height"]),
        "duty": (dev(cand["forward_30s"], ref["forward_30s"], "duty_left_mean"), TOL["duty"]),
        "escape peak": (dev(cand["escape_10s"], ref["escape_10s"], "speed_peak"), TOL["escape_peak"]),
    }
    falls = sum(cand[c]["fall_count"] for c in cand)
    nans = sum(cand[c]["nan_count"] for c in cand)
    ok = all(d <= t for d, t in checks.values()) and falls == 0 and nans == 0
    return checks, falls, nans, ok


def perf(timing):
    out = {}
    for k, v in timing.items():
        a = np.asarray(v)
        if a.size == 0:
            continue
        out[k] = {"n": int(a.size), "mean": float(a.mean()),
                  "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
                  "p99": float(np.percentile(a, 99)), "max": float(a.max())}
    return out


def main():
    ref = json.loads((REF / "_reference_summary.json").read_text(encoding="utf-8"))
    body = MultiRateBody(decimation=DECIMATION)
    print(f"validating decimation={DECIMATION} (control_dt="
          f"{body.control_dt*1000:.2f} ms, {1/body.control_dt:.0f} Hz), seeds {SEEDS}")
    out = {}
    for seed in SEEDS:
        timing = {"controller": [], "observation": [], "apply_physics": []}
        cand = {}
        print(f"\n--- seed {seed} ---")
        for name, cmd, secs in CONDITIONS:
            cand[name] = run_condition(body, cmd, secs, seed=seed, timing=timing)
            c = cand[name]
            print(f"  {name:14s} dx {c['dx']:+8.2f} dy {c['dy']:+7.2f} "
                  f"heading {c['heading_deg']:+7.1f} z {c['z_mean']:.3f} "
                  f"gait {c['gait_freq_Hz']:.2f} fall {c['fall_count']} "
                  f"rt {c['realtime']:.3f}x")
        checks, falls, nans, ok = compare(cand, ref)
        p = perf(timing)
        # projected per-brain-tick cost (200 physics steps) at this decimation
        ctrl_per_phys = p["controller"]["mean"] / DECIMATION if "controller" in p else 0.0
        obs_per_phys = p["observation"]["mean"] / DECIMATION if "observation" in p else 0.0
        phys_per_phys = p["apply_physics"]["mean"] if "apply_physics" in p else 0.0
        tick_ms = (ctrl_per_phys + obs_per_phys + phys_per_phys) * 200 / 1000
        out[f"seed{seed}"] = {"conditions": cand,
                              "checks": {k: {"dev": float(v[0]), "tol": float(v[1]),
                                             "pass": bool(v[0] <= v[1])} for k, v in checks.items()},
                              "falls": int(falls), "nans": int(nans),
                              "verdict": "PASS" if ok else "FAIL",
                              "perf_us": p, "proj_ms_per_brain_tick": tick_ms}
        print(f"  VERDICT: {'PASS' if ok else 'FAIL'} (falls {falls}, nan {nans})")
        for k, (d, t) in checks.items():
            print(f"      {k:14s} dev {d*100:6.1f}%  tol {t*100:4.0f}%  {'ok' if d <= t else 'XX'}")
        print(f"  perf/step: ctrl {ctrl_per_phys:.0f}us obs {obs_per_phys:.0f}us "
              f"apply+phys {phys_per_phys:.0f}us -> proj {tick_ms:.1f} ms/brain-tick")

    (OUT / "_validation_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsaved validation -> {OUT}")


if __name__ == "__main__":
    main()
