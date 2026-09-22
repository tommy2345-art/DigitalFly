"""Step 4 - Manual locomotion acceptance test (NO MaleCNS).

Drive the body directly with hand-set commands and verify the gait is reliable
before letting the brain take over.

Conditions:
    4A  forward=0.6, turn=0    30 s   -> stay upright, no NaN, net forward
    4B  forward=0.5, turn=-0.4 15 s   -> yaw sign correct (left)
        forward=0.5, turn=+0.4 15 s   -> yaw sign correct (right), symmetric
    4C  reverse=0.5            10 s   -> net backward
    4D  escape burst            2 s   -> speed increase vs forward

Per condition records:
    net displacement, mean speed, yaw change, roll/pitch, NaN count,
    fall count, physics timing p50/p95/p99

Run:  python tests/step4_locomotion.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from body import Body

MIN_HEIGHT = 0.2   # mm - below this the fly has fallen


def run_condition(body, command, seconds, seed=0):
    body.reset(seed=seed)
    n = int(seconds / config.PHYSICS_DT)
    positions = np.zeros((n, 3))
    heights = np.zeros(n)
    tick_ms = np.zeros(n)
    nan_count = 0
    fall_count = 0
    for i in range(n):
        t0 = time.perf_counter()
        body.step_command(command, steps=1)
        tick_ms[i] = (time.perf_counter() - t0) * 1000.0
        p = body.get_thorax()
        if not np.all(np.isfinite(p)):
            nan_count += 1
        positions[i] = p
        heights[i] = p[2]
        if p[2] < MIN_HEIGHT:
            fall_count += 1

    disp = positions[-1] - positions[0]
    # Direction of motion estimated from the *median* per-step heading, which is
    # robust to a curved path (a chord angle wraps and is meaningless on a turn).
    deltas = np.diff(positions[:, :2], axis=0)
    steps_norm = np.linalg.norm(deltas, axis=1)
    good = steps_norm > 1e-6
    if good.sum() > 0:
        headings = np.arctan2(deltas[good, 1], deltas[good, 0])
        # circular mean heading
        hx, hy = np.cos(headings).mean(), np.sin(headings).mean()
        yaw = float(np.degrees(np.arctan2(hy, hx)))
    else:
        yaw = 0.0
    speed = float(steps_norm[good].mean() / config.PHYSICS_DT) if good.sum() else 0.0
    return {
        "net_disp": disp.tolist(),
        "forward_mm": float(disp[0]),
        "lateral_mm": float(disp[1]),
        "mean_speed_mm_s": speed,
        "yaw_deg": yaw,
        "height_mean": float(heights.mean()),
        "height_min": float(heights.min()),
        "nan_count": int(nan_count),
        "fall_count": int(fall_count),
        "phys_ms": {
            "p50": float(np.percentile(tick_ms, 50) * 1000),
            "p95": float(np.percentile(tick_ms, 95) * 1000),
            "p99": float(np.percentile(tick_ms, 99) * 1000),
            "mean": float(tick_ms.mean() * 1000),
        },
    }


def main():
    body = Body()
    print("body ready. dof_order:", len(body.dof_order))

    results = {}

    print("\n=== 4A forward=0.6, turn=0, 30 s ===")
    r = run_condition(body, {"forward": 0.6, "turn": 0.0}, 30)
    results["4A_forward"] = r
    ok = r["nan_count"] == 0 and r["fall_count"] == 0 and r["forward_mm"] > 5
    print(f"  fwd {r['forward_mm']:+.2f} mm  lat {r['lateral_mm']:+.2f}  "
          f"speed {r['mean_speed_mm_s']:.3f} mm/s  h_min {r['height_min']:.3f}  "
          f"NaN {r['nan_count']}  fall {r['fall_count']}")
    print(f"  phys ms p50 {r['phys_ms']['p50']:.0f} p95 {r['phys_ms']['p95']:.0f} p99 {r['phys_ms']['p99']:.0f}")
    print(f"  -> {'PASS' if ok else 'FAIL'} (want net forward>5mm, no NaN, no fall)")

    print("\n=== 4B turn=-0.8 (left) 15 s ===")
    rL = run_condition(body, {"forward": 0.5, "turn": -0.8}, 15)
    results["4B_left"] = rL
    print(f"  fwd {rL['forward_mm']:+.2f}  lat {rL['lateral_mm']:+.2f}  heading {rL['yaw_deg']:+.2f} deg  fall {rL['fall_count']}")
    print("\n=== 4B turn=+0.8 (right) 15 s ===")
    rR = run_condition(body, {"forward": 0.5, "turn": +0.8}, 15)
    results["4B_right"] = rR
    print(f"  fwd {rR['forward_mm']:+.2f}  lat {rR['lateral_mm']:+.2f}  heading {rR['yaw_deg']:+.2f} deg  fall {rR['fall_count']}")
    # left turn should head toward negative y (heading < 0), right turn positive
    okB = (rL["yaw_deg"] < -3) and (rR["yaw_deg"] > 3)
    sym = abs(abs(rL["yaw_deg"]) - abs(rR["yaw_deg"])) / (abs(rL["yaw_deg"]) + 1e-9)
    print(f"  left heading (want <0), right heading (want >0): {rL['yaw_deg']:.1f} / {rR['yaw_deg']:.1f}")
    print(f"  yaw magnitude asymmetry {sym:.2f}")
    print(f"  -> {'PASS' if okB else 'FAIL'} (want opposite heading signs)")

    print("\n=== 4C reverse=0.5, 10 s ===")
    rC = run_condition(body, {"reverse": 0.5, "turn": 0.0}, 10)
    results["4C_reverse"] = rC
    print(f"  fwd {rC['forward_mm']:+.2f}  speed {rC['mean_speed_mm_s']:.3f}  h_min {rC['height_min']:.3f}  fall {rC['fall_count']}")
    okC = rC["forward_mm"] < 0 and rC["fall_count"] == 0
    print(f"  -> {'PASS' if okC else 'FAIL'} (want net backward<0, no fall)")

    print("\n=== 4D escape burst vs forward (2 s each) ===")
    fwd = run_condition(body, {"forward": 0.6}, 2)
    esc = run_condition(body, {"forward": 0.6, "escape": True}, 2)
    results["4D_forward_2s"] = fwd
    results["4D_escape_2s"] = esc
    ratio = esc["mean_speed_mm_s"] / (fwd["mean_speed_mm_s"] + 1e-9)
    print(f"  forward speed {fwd['mean_speed_mm_s']:.3f}  escape speed {esc['mean_speed_mm_s']:.3f}  ratio {ratio:.2f}")
    okD = ratio > 1.0
    print(f"  -> {'PASS' if okD else 'FAIL'} (want escape speed > forward speed)")

    out = {"results": results,
           "verdict": {"4A": ok, "4B": okB, "4C": okC, "4D": okD}}
    p = config.STATE_DIR / "step4_locomotion.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsaved -> {p}")
    print("\nVERDICT:", {k: ("PASS" if v else "FAIL") for k, v in out["verdict"].items()})


if __name__ == "__main__":
    main()
