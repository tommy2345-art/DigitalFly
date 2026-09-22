"""Step 5.5A - Reference run at decimation=1 (control_dt = physics_dt = 0.1 ms).

Produces the GROUND TRUTH for the multi-rate sweep. Records the full schema:
  time/experiment, control (descending/command/escape), CPG (phase/mag/adhesion),
  body (pose/velocity/heading), stability (fall/nan/contact), performance
  (controller/observation/apply/physics/brain us).

Two-tier sampling (per review):
  - physics runs at 10 kHz (0.1 ms)
  - diagnostics sampled at 1 kHz (every 10 physics steps = 1 ms)
  - timing accumulated in memory, percentiles written at the end
  - NEVER csv.writerow inside the physics loop

Outputs (per condition):
  logs/ref55/{condition}.npz   raw arrays
  logs/ref55/{condition}.json  summary (incl. gait frequency, performance)
  logs/ref55/{condition}.csv   human-readable downsampled table

Run:  python tests/step55a_reference.py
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

OUT = config.LOGS_DIR / "ref55"
OUT.mkdir(parents=True, exist_ok=True)

DT = config.PHYSICS_DT                       # 0.0001
DIAG_EVERY = 10                              # 1 kHz diagnostic sampling
FALL_Z = 0.2                                 # mm
CONDITIONS = [
    ("forward_30s", {"forward": 0.6}, 30.0),
    ("turn_left_15s", {"forward": 0.5, "turn": -0.8}, 15.0),
    ("turn_right_15s", {"forward": 0.5, "turn": +0.8}, 15.0),
    ("reverse_10s", {"reverse": 0.5}, 10.0),
    ("escape_10s", {"forward": 0.6, "escape": True}, 10.0),
]


def run_condition(body, command, seconds, seed=0):
    body.reset(seed=seed)
    n = int(round(seconds / DT))
    n_diag = n // DIAG_EVERY + 1

    # ---- pre-allocate raw arrays (diagnostic rate) ----
    R = {k: np.zeros(n_diag) for k in
         ["sim_time", "x", "y", "z", "vx", "vy", "speed", "yaw",
          "phase_LF", "phase_LM", "phase_LH", "phase_RF", "phase_RM", "phase_RH",
          "mag_LF", "mag_LM", "mag_LH", "mag_RF", "mag_RM", "mag_RH",
          "desc_L", "desc_R", "cmd_fwd", "cmd_turn", "escape"]}
    A = np.zeros((n_diag, 6), dtype=bool)       # adhesion per leg
    nan_count = 0
    fall_count = 0
    peak_speed = 0.0

    timing = {"controller": [], "observation": [], "apply_physics": []}
    desc = body._command_to_descending(command)
    prev = None
    di = 0
    wall0 = time.perf_counter()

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
            speed = float(np.hypot(vx, vy))
            peak_speed = max(peak_speed, speed)
            prev = p.copy()
            cpg = body.cpg_diagnostics()
            R["sim_time"][di] = body.time
            R["x"][di], R["y"][di], R["z"][di] = p
            R["vx"][di], R["vy"][di], R["speed"][di] = vx, vy, speed
            for k, v in cpg.items():
                R[k][di] = v
            R["desc_L"][di], R["desc_R"][di] = desc
            R["cmd_fwd"][di] = command.get("forward", 0.0)
            R["cmd_turn"][di] = command.get("turn", 0.0)
            R["escape"][di] = 1.0 if command.get("escape") else 0.0
            A[di] = body.adhesion()
            di += 1

    wall = time.perf_counter() - wall0
    n_used = di
    return {k: v[:n_used] for k, v in R.items()}, A[:n_used], \
        {"nan_count": nan_count, "fall_count": fall_count,
         "peak_speed": peak_speed, "wall_s": wall,
         "sim_s": seconds, "realtime": seconds / wall}, timing


def gait_frequency(phase):
    """CPG frequency from unwrapped phase of one leg. phase in rad, uniform dt."""
    ph = np.unwrap(phase)
    if ph.size < 3:
        return 0.0
    span = np.arange(ph.size) * (DIAG_EVERY * DT)
    slope = np.polyfit(span, ph, 1)[0]          # rad/s
    return float(abs(slope) / (2 * np.pi))      # cycles/s


def summarise(R, A, extra):
    x, y, z = R["x"], R["y"], R["z"]
    dt_diag = DIAG_EVERY * DT
    deltas = np.stack([np.diff(x), np.diff(y)], 1)
    good = np.linalg.norm(deltas, axis=1) > 1e-9
    heading = (float(np.degrees(np.arctan2(deltas[good, 1].mean(), deltas[good, 0].mean())))
               if good.sum() else 0.0)
    # duty cycle: fraction of time each leg has adhesion on
    duty = A.mean(axis=0)
    return {
        "dx": float(x[-1] - x[0]), "dy": float(y[-1] - y[0]),
        "heading_deg": heading,
        "z_mean": float(z.mean()), "z_min": float(z.min()),
        "speed_mean": float(R["speed"].mean()),
        "speed_peak": float(extra["peak_speed"]),
        "gait_freq_Hz": gait_frequency(R["phase_LF"]),
        "duty_LF": float(duty[0]), "duty_RF": float(duty[3]),
        "duty_left_mean": float(duty[:3].mean()), "duty_right_mean": float(duty[3:].mean()),
        "nan_count": extra["nan_count"], "fall_count": extra["fall_count"],
        "wall_s": extra["wall_s"], "sim_s": extra["sim_s"],
        "realtime": extra["realtime"], "n_diag": int(x.size),
    }


def perf(timing):
    out = {}
    for k, v in timing.items():
        a = np.asarray(v)
        if a.size == 0:
            continue
        out[k] = {"n": int(a.size), "mean": float(a.mean()),
                  "p50": float(np.percentile(a, 50)),
                  "p95": float(np.percentile(a, 95)),
                  "p99": float(np.percentile(a, 99)),
                  "max": float(a.max())}
    return out


def main():
    body = MultiRateBody(decimation=1)
    print(f"reference run: control_dt = {body.control_dt*1000:.4f} ms "
          f"(decimation=1), physics_dt = {DT*1000:.4f} ms")
    all_sum = {}
    for name, cmd, secs in CONDITIONS:
        print(f"\n=== REF 0.1ms :: {name} ({secs:.0f}s) ===")
        R, A, extra, timing = run_condition(body, cmd, secs)
        s = summarise(R, A, extra)
        s["perf_us"] = perf(timing)
        all_sum[name] = s
        print(f"  dx {s['dx']:+.2f} dy {s['dy']:+.2f} heading {s['heading_deg']:+.1f} "
              f"z_mean {s['z_mean']:.3f} z_min {s['z_min']:.3f}")
        print(f"  speed mean {s['speed_mean']:.2f} peak {s['speed_peak']:.2f} mm/s  "
              f"gait {s['gait_freq_Hz']:.2f} Hz  duty L/R "
              f"{s['duty_left_mean']:.2f}/{s['duty_right_mean']:.2f}")
        print(f"  nan {s['nan_count']} fall {s['fall_count']}  "
              f"realtime {s['realtime']:.3f}x  wall {s['wall_s']:.1f}s")
        if "controller" in s["perf_us"]:
            print(f"  ctrl {s['perf_us']['controller']['mean']:.0f}us  "
                  f"obs {s['perf_us']['observation']['mean']:.0f}us  "
                  f"apply+phys {s['perf_us']['apply_physics']['mean']:.0f}us")
        # save
        np.savez_compressed(OUT / f"{name}.npz", **R, adhesion=A,
                            **{f"desc_{k}": v for k, v in {}})
        (OUT / f"{name}.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
        # human csv (diagnostic table)
        cols = ["sim_time", "x", "y", "z", "vx", "vy", "speed", "desc_L", "desc_R",
                "mag_LF", "phase_LF"]
        header = ",".join(cols)
        arr = np.column_stack([R[c] for c in cols])
        np.savetxt(OUT / f"{name}.csv", arr, delimiter=",", header=header, comments="")

    (OUT / "_reference_summary.json").write_text(
        json.dumps(all_sum, indent=2), encoding="utf-8")
    print(f"\nsaved reference -> {OUT}")
    print("REFERENCE FROZEN. Do not re-run unless parameters change.")


if __name__ == "__main__":
    main()
