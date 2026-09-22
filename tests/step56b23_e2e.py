"""Step 5.6B2.3 - small END-TO-END motor confirmation of the V2 steering decoder.

NOT closed-loop (no sensory feedback to MaleCNS): artificial LC10a stimulation ->
MaleCNS -> V2 population decoder -> body motion.

Uses MultiRateBody(decimation=10) = FROZEN runtime (control_dt=1 ms, 1000 Hz),
~0.64x realtime. Yaw read from thorax quaternion (read_yaw).

Protocol:
  gains:   0.8 / 1.0 / 1.2 x g0
  stim:    baseline + injection_v {0.2, 0.4, 0.8} x {L, R}
  seeds:   3
  timing:  1 s baseline + 2 s stim + 1 s recovery (4 s) + 5 s brain warmup
Records: rateL/rateR/delta_pop/baseline/delta_corr/effective/turn_cmd, yaw_rate
(0.5-2.0 s post onset), speed, z, fall/nan, DNa02 anchor; body gain vs B0.

Run: python tests/step56b23_e2e.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from brain import Brain
from motor import MotorDecoder
from body_multirate import MultiRateBody
from steering_v2 import V2SteeringDecoder

CFG = Path(__file__).resolve().parent.parent / "config"
OUT = config.LOGS_DIR / "step56b23"
OUT.mkdir(parents=True, exist_ok=True)

DECIM = 10
POP = json.loads((CFG / "steering_population_v2.json").read_text(encoding="utf-8"))
DEC = json.loads((CFG / "steering_decoder_v2.json").read_text(encoding="utf-8"))
CAL = json.loads(config.MOTOR_CALIBRATION_FILE.read_text(encoding="utf-8"))
BRAIN_DT = config.BRAIN_DT
PHYS_PER_TICK = config.PHYSICS_STEPS_PER_BRAIN   # 200
SEEDS = [0, 1, 2]
GAIN_MULTS = [0.8, 1.0, 1.2]
INJ = [0.2, 0.4, 0.8]
PRE, STIM, POST = 1.0, 2.0, 1.0
TOTAL = PRE + STIM + POST
N = int(TOTAL / BRAIN_DT)
WARM = int(5.0 / BRAIN_DT)


def run_one(gain_mult, injection_v, side, seed):
    brain = Brain(seed=seed)
    motor = MotorDecoder(brain, calibration=CAL)
    dec_cfg = json.loads(json.dumps(DEC))
    dec_cfg["gain"]["g0_theoretical"] = DEC["gain"]["g0_theoretical"] * gain_mult
    dec = V2SteeringDecoder(brain, motor, POP, dec_cfg)
    body = MultiRateBody(decimation=DECIM); body.reset(seed=seed)
    idx = brain.sensory.get(f"LC10a_{side}")

    # brain-only warm-up to set per-instance baseline
    for k in range(WARM):
        dec.update(brain.step())
    base = dec.finalize_baseline()

    log = []
    for k in range(N):
        t = k * BRAIN_DT
        inj = [(idx, injection_v)] if (injection_v > 0 and PRE <= t < PRE + STIM) else None
        dec.update(brain.step(inj))
        cmd = dec.decode()
        # body advances one brain tick = 200 physics steps, controller every DECIM
        for ps in range(PHYS_PER_TICK):
            body.step_with_descending(body._command_to_descending(cmd))
        p = body.get_thorax(); yaw = body.read_yaw()
        d = cmd["_diag"]
        log.append({"t": t, "x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "yaw": yaw,
                    "turn": cmd["turn"], "fwd": cmd["forward"],
                    "rateL": d["rateL"], "rateR": d["rateR"],
                    "delta_pop": d["delta_pop"], "delta_corr": d["delta_corr"],
                    "effective": d["effective"], "anchor_L": d["anchor_L"],
                    "anchor_R": d["anchor_R"]})
    return log, base


def metrics(log):
    t = np.array([r["t"] for r in log])
    x = np.array([r["x"] for r in log]); y = np.array([r["y"] for r in log])
    z = np.array([r["z"] for r in log]); turn = np.array([r["turn"] for r in log])
    yaw = np.unwrap(np.array([r["yaw"] for r in log]))
    yaw_rate = np.gradient(yaw) / BRAIN_DT
    m = (t >= PRE + 0.5) & (t <= PRE + 2.0)
    yaw_m = float(np.nanmean(yaw_rate[m]))
    turn_m = float(np.nanmean(turn[m]))
    body_gain = yaw_m / turn_m if abs(turn_m) > 1e-6 else np.nan
    dx = np.gradient(x); dy = np.gradient(y)
    speed = np.sqrt(dx**2 + dy**2) / BRAIN_DT
    return {"yaw_rate": yaw_m, "turn_cmd": turn_m, "body_gain_measured": float(body_gain),
            "z_min": float(z.min()), "z_mean": float(z.mean()),
            "speed_mean": float(np.nanmean(speed[m])), "nan": int(np.isnan(x).sum()),
            "delta_pop_mean": float(np.nanmean([r["delta_pop"] for r in log if PRE+0.5 <= r["t"] <= PRE+2.0])),
            "anchor_delta_mean": float(np.nanmean([r["anchor_R"]-r["anchor_L"] for r in log if PRE+0.5 <= r["t"] <= PRE+2.0])),
            "fall": bool(z.min() < 0.3)}


def main():
    print("Step 5.6B2.3  end-to-end V2 confirmation (MultiRateBody dec=10)", flush=True)
    print(f"  g0={DEC['gain']['g0_theoretical']:.5f}  mults={GAIN_MULTS}  dz={DEC['dead_zone']['chosen']:.4f}", flush=True)
    results = {}
    for gm in GAIN_MULTS:
        key = f"gain_{gm}x"; results[key] = {}
        blog, _ = run_one(gm, 0.0, "L", SEEDS[0])
        results[key]["baseline"] = metrics(blog)
        b = results[key]["baseline"]
        print(f"\n  == gain {gm}x ==", flush=True)
        print(f"   baseline: yaw={b['yaw_rate']:+.4f} turn={b['turn_cmd']:+.4f} fall={b['fall']}", flush=True)
        for v in INJ:
            for side in ("L", "R"):
                ms = [metrics(run_one(gm, v, side, s)[0]) for s in SEEDS]
                agg = {k: float(np.mean([mm[k] for mm in ms])) for k in
                       ("yaw_rate", "turn_cmd", "body_gain_measured", "z_min", "speed_mean", "delta_pop_mean")}
                agg["nan"] = int(sum(mm["nan"] for mm in ms))
                agg["fall"] = bool(any(mm["fall"] for mm in ms))
                results[key][f"{side}_{v}"] = agg
                print(f"   {side} v={v}: yaw={agg['yaw_rate']:+.3f} turn={agg['turn_cmd']:+.4f} "
                      f"body_gain={agg['body_gain_measured']:+.2f} z_min={agg['z_min']:.2f} "
                      f"speed={agg['speed_mean']:.1f} nan={agg['nan']} fall={agg['fall']}", flush=True)

    (OUT / "step56b23_e2e.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== PASS EVALUATION ===", flush=True)
    best = None
    for gm in GAIN_MULTS:
        r = results[f"gain_{gm}x"]; b = r["baseline"]
        sign_ok = all(np.sign(r[f"{s}_{v}"]["yaw_rate"]) == (1 if s == "R" else -1)
                      for s in ("L", "R") for v in INJ)
        mono = all(abs(r[f"{s}_0.2"]["yaw_rate"]) < abs(r[f"{s}_0.4"]["yaw_rate"]) < abs(r[f"{s}_0.8"]["yaw_rate"])
                   for s in ("L", "R"))
        strong = float(np.mean([abs(r[f"{s}_0.8"]["yaw_rate"]) for s in ("L", "R")]))
        no_issue = (b["nan"] == 0) and (not b["fall"]) and all((not r[k]["fall"]) and r[k]["nan"] == 0 for k in r)
        baseline_quiet = abs(b["yaw_rate"]) < 0.1
        in_band = 0.7 <= strong <= 1.1
        print(f"  {gm}x: baseline_quiet={baseline_quiet} sign_ok={sign_ok} mono={mono} "
              f"strong_yaw={strong:.3f} in_[0.7,1.1]={in_band} no_fall_nan={no_issue}", flush=True)
        score = sum([baseline_quiet, sign_ok, mono, in_band, no_issue])
        if best is None or score > best[1]:
            best = (gm, score)
    print(f"\n  BEST gain multiplier (preference order): {best[0]}x (score {best[1]}/5)", flush=True)
    print("  preference: baseline-quiet > sign > monotonic > strong in [0.7,1.1] > no fall/nan", flush=True)
    print(f"saved -> {OUT/'step56b23_e2e.json'}", flush=True)


if __name__ == "__main__":
    main()
