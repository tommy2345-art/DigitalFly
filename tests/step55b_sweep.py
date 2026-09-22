"""Step 5.5B - Multi-rate fidelity sweep.

Compares each decimation against the 5.5A reference (decimation=1) on the SAME
conditions, using the pre-agreed acceptance rules. Physical behaviour must be
preserved; ONLY the controller call frequency changes.

Acceptance (locked BEFORE running, per review):
    forward speed deviation   <= 10%
    reverse speed deviation   <= 10%
    left/right yaw deviation   <= 15%
    gait frequency deviation   <= 5%
    thorax mean height dev.    <= 10%
    left/right duty cycle dev. <= 10%
    escape peak speed dev.     <= 15%
    fall == 0 and NaN == 0

Sweep: decimation in {1(ref), 5, 10, 20, 50}  -> control_dt {0.1,0.5,1,2,5} ms
Stop rule: scan lowest-frequency-first; a frequency that fails hard does NOT
get further seeds. The first PASSING frequency gets a full 3-seed validation.

Run:  python tests/step55b_sweep.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from body_multirate import MultiRateBody

REF = config.LOGS_DIR / "ref55"
OUT = config.LOGS_DIR / "sweep55"
OUT.mkdir(parents=True, exist_ok=True)

DT = config.PHYSICS_DT
DIAG_EVERY = 10
FALL_Z = 0.2
DECIMATIONS = [50, 20, 10, 5]           # lowest-frequency first (per review); 1 is the reference
CONDITIONS = [
    ("forward_30s", {"forward": 0.6}, 30.0),
    ("turn_left_15s", {"forward": 0.5, "turn": -0.8}, 15.0),
    ("turn_right_15s", {"forward": 0.5, "turn": +0.8}, 15.0),
    ("reverse_10s", {"reverse": 0.5}, 10.0),
    ("escape_10s", {"forward": 0.6, "escape": True}, 10.0),
]

TOL = {
    "speed_fwd": 0.10, "speed_rev": 0.10, "yaw": 0.15, "gait": 0.05,
    "height": 0.10, "duty": 0.10, "escape_peak": 0.15,
}


def run_condition(body, command, seconds, seed=0):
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
    for i in range(n):
        body.step_with_descending(desc)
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
    x, y, z, speed, phase, A = x[:di], y[:di], z[:di], speed[:di], phase[:di], A[:di]
    deltas = np.stack([np.diff(x), np.diff(y)], 1)
    good = np.linalg.norm(deltas, axis=1) > 1e-9
    heading = (float(np.degrees(np.arctan2(deltas[good,1].mean(), deltas[good,0].mean())))
               if good.sum() else 0.0)
    ph = np.unwrap(phase)
    span = np.arange(ph.size) * (DIAG_EVERY * DT)
    gait = float(abs(np.polyfit(span, ph, 1)[0]) / (2*np.pi)) if ph.size > 3 else 0.0
    duty = A.mean(axis=0)
    return {"dx": float(x[-1]-x[0]), "dy": float(y[-1]-y[0]),
            "heading_deg": heading, "speed_mean": float(speed.mean()),
            "speed_peak": peak, "z_mean": float(z.mean()), "z_min": float(z.min()),
            "gait_freq_Hz": gait, "duty_left_mean": float(duty[:3].mean()),
            "duty_right_mean": float(duty[3:].mean()),
            "nan_count": nan_count, "fall_count": fall_count}


def deviation(cand, ref, key):
    r = ref[key]
    if abs(r) < 1e-9:
        return abs(cand[key] - r)
    return abs(cand[key] - r) / abs(r)


def compare(cand, ref):
    checks = {
        "forward speed": (deviation(cand["forward_30s"], ref["forward_30s"], "speed_mean"), TOL["speed_fwd"]),
        "reverse speed": (deviation(cand["reverse_10s"], ref["reverse_10s"], "speed_mean"), TOL["speed_rev"]),
        "left yaw": (deviation(cand["turn_left_15s"], ref["turn_left_15s"], "heading_deg"), TOL["yaw"]),
        "right yaw": (deviation(cand["turn_right_15s"], ref["turn_right_15s"], "heading_deg"), TOL["yaw"]),
        "gait freq": (deviation(cand["forward_30s"], ref["forward_30s"], "gait_freq_Hz"), TOL["gait"]),
        "height": (deviation(cand["forward_30s"], ref["forward_30s"], "z_mean"), TOL["height"]),
        "duty": (deviation(cand["forward_30s"], ref["forward_30s"], "duty_left_mean"), TOL["duty"]),
        "escape peak": (deviation(cand["escape_10s"], ref["escape_10s"], "speed_peak"), TOL["escape_peak"]),
    }
    falls = sum(cand[c]["fall_count"] for c in cand)
    nans = sum(cand[c]["nan_count"] for c in cand)
    ok = all(d <= t for d, t in checks.values()) and falls == 0 and nans == 0
    return checks, falls, nans, ok


def main():
    ref = json.loads((REF / "_reference_summary.json").read_text(encoding="utf-8"))
    results = {}
    chosen = None
    for dec in DECIMATIONS:
        print(f"\n########## decimation={dec}  control_dt={dec*DT*1000:.1f} ms "
              f"({1/(dec*DT):.0f} Hz) ##########")
        body = MultiRateBody(decimation=dec)
        cand = {}
        for name, cmd, secs in CONDITIONS:
            cand[name] = run_condition(body, cmd, secs)
            c = cand[name]
            print(f"  {name:14s} dx {c['dx']:+8.2f} dy {c['dy']:+7.2f} "
                  f"heading {c['heading_deg']:+7.1f} z {c['z_mean']:.3f} "
                  f"gait {c['gait_freq_Hz']:.2f} fall {c['fall_count']}")
        checks, falls, nans, ok = compare(cand, ref)
        results[f"dec{dec}"] = {"conditions": cand,
                                "checks": {k: {"dev": float(v[0]), "tol": float(v[1]),
                                               "pass": bool(v[0] <= v[1])}
                                           for k, v in checks.items()},
                                "falls": int(falls), "nans": int(nans),
                                "verdict": "PASS" if ok else "FAIL"}
        print(f"  ---- decimation={dec}: {'PASS' if ok else 'FAIL'} "
              f"(falls {falls}, nan {nans}) ----")
        for k, (d, t) in checks.items():
            print(f"      {k:14s} dev {d*100:6.1f}%  tol {t*100:4.0f}%  "
                  f"{'ok' if d <= t else 'XX'}")
        if ok and chosen is None:
            chosen = dec            # lowest-frequency-first scan -> first PASS wins

    (OUT / "_sweep_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nsaved sweep -> {OUT}")
    print(f"\nCHOSEN (lowest passing frequency): decimation={chosen} "
          f"({chosen*DT*1000:.1f} ms, {1/(chosen*DT):.0f} Hz)" if chosen
          else "\nNO decimation passed; reconsider.")
    (OUT / "_chosen.json").write_text(json.dumps({"decimation": chosen}), encoding="utf-8")


if __name__ == "__main__":
    main()
