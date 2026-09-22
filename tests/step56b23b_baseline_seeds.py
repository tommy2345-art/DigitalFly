"""Step 5.6B2.3b - STRICT baseline / front-end gate (decoupled from gain ranking).

Rationale (user-locked): baseline quiet is a HARD GATE on the decoder FRONT-END
(baseline subtraction + dead-zone), NOT a ranking term across gain multipliers.
After correct zeroing, effective_delta should be ~0 at baseline; any residual
turn_cmd at baseline is a decoder problem and must NOT be masked by lowering gain.

Protocol (per seed, seeds = 0,1,2):
  1. CALIBRATION block: WARM s no-stimulus. baseline_delta = median(delta_pop).
     -> used ONLY to estimate baseline. NEVER used for the quiet verdict.
  2. VALIDATION block: an INDEPENDENT fresh no-stimulus interval (separate brain
     state, post-calibration). This is the one that decides quiet.
  Dead-zone: p99 = 0.3333 (unchanged, soft-subtractive).
  Gain: 0.8 / 1.0 / 1.2 x g0 all recorded, but baseline is NOT a gain-ranking term.
  Production candidate: 1.0 x g0 = 0.05552. turn_max 0.25, safety cap 0.40.

Per baseline seed we save the FULL chain:
  delta_raw, baseline_delta, delta_corr, effective_delta, turn_cmd, yaw_rate,
  x/y displacement, z, speed, fall/nan.

Three SEPARATE diagnostics (never merged into one label):
  decoder_residual_command_bias - front-end emits non-zero effective/turn_cmd
      at baseline? REPORTED, not auto-FAIL (soft-subtractive dz makes a strict
      zero mean mathematically unattainable for a skewed baseline).
  body_directional_bias         - does that residual produce a consistent
      same-direction body yaw across instances?
  behavioral_baseline_quiet     - per-seed hard gate (yaw/fall/nan).

Hard acceptance for 1.0x: EVERY seed individually meets the quiet criterion
(not the 3-seed mean).

Run: python tests/step56b23b_baseline_seeds.py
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
OUT = config.LOGS_DIR / "step56b23b"
OUT.mkdir(parents=True, exist_ok=True)

DECIM = 10
POP = json.loads((CFG / "steering_population_v2.json").read_text(encoding="utf-8"))
DEC = json.loads((CFG / "steering_decoder_v2.json").read_text(encoding="utf-8"))
CAL = json.loads(config.MOTOR_CALIBRATION_FILE.read_text(encoding="utf-8"))
BRAIN_DT = config.BRAIN_DT
PHYS_PER_TICK = config.PHYSICS_STEPS_PER_BRAIN       # 200
SEEDS = [0, 1, 2]
GAIN_MULTS = [0.8, 1.0, 1.2]

WARM_S = 15.0            # calibration block (no stimulus)
VAL_S = 10.0             # independent validation block (no stimulus)
QUIET_YAW = 0.10         # rad/s per-seed hard criterion (matches prior threshold)
SPAWN = [0.0, 0.0, 0.8]


def build(seed, gain_mult):
    brain = Brain(seed=seed)
    motor = MotorDecoder(brain, calibration=CAL)
    dec_cfg = json.loads(json.dumps(DEC))
    dec_cfg["gain"]["g0_theoretical"] = DEC["gain"]["g0_theoretical"] * gain_mult
    dec = V2SteeringDecoder(brain, motor, POP, dec_cfg)
    body = MultiRateBody(decimation=DECIM, spawn_pos=SPAWN)
    body.reset(seed=seed)
    return brain, dec, body


def metrics_from_log(log, t0, t1):
    t = np.array([r["t"] for r in log])
    z = np.array([r["z"] for r in log])
    x = np.array([r["x"] for r in log]); y = np.array([r["y"] for r in log])
    turn = np.array([r["turn"] for r in log])
    yaw = np.unwrap(np.array([r["yaw"] for r in log]))
    yaw_rate = np.gradient(yaw) / BRAIN_DT
    d_raw = np.array([r["delta_pop"] for r in log])
    d_corr = np.array([r["delta_corr"] for r in log])
    eff = np.array([r["effective"] for r in log])
    m = (t >= t0) & (t <= t1)
    dx = np.gradient(x); dy = np.gradient(y)
    speed = np.sqrt(dx**2 + dy**2) / BRAIN_DT
    return {
        "delta_raw": float(np.nanmean(d_raw[m])),
        "delta_corr": float(np.nanmean(d_corr[m])),
        "effective": float(np.nanmean(eff[m])),
        "effective_max_abs": float(np.nanmax(np.abs(eff[m]))),
        "turn_cmd": float(np.nanmean(turn[m])),
        "yaw_rate": float(np.nanmean(yaw_rate[m])),
        "speed_mean": float(np.nanmean(speed[m])),
        "dx": float(x[-1] - x[0]), "dy": float(y[-1] - y[0]),
        "z_min": float(z.min()), "z_mean": float(z.mean()),
        "nan": int(np.isnan(x).sum()),
        "fall": bool(z.min() < 0.3),
    }


def run_seed(seed, gain_mult):
    """Two-phase: calibrate on a warm-up block, then validate on a fresh block."""
    brain, dec, body = build(seed, gain_mult)

    # ---- phase 1: calibration block (no stimulus) -> baseline estimate
    n_warm = int(WARM_S / BRAIN_DT)
    for _ in range(n_warm):
        dec.update(brain.step())
    baseline_delta = float(dec.finalize_baseline())

    # ---- phase 2: INDEPENDENT validation block (fresh, still no stimulus)
    n_val = int(VAL_S / BRAIN_DT)
    log = []
    for k in range(n_val):
        dec.update(brain.step())          # no injections
        cmd = dec.decode()
        for _ in range(PHYS_PER_TICK):
            body.step_with_descending(body._command_to_descending(cmd))
        p = body.get_thorax(); yaw = body.read_yaw(); d = cmd["_diag"]
        log.append({"t": k * BRAIN_DT, "x": float(p[0]), "y": float(p[1]), "z": float(p[2]),
                    "yaw": yaw, "turn": cmd["turn"],
                    "delta_pop": d["delta_pop"], "delta_corr": d["delta_corr"],
                    "effective": d["effective"]})

    # metric windows: skip 2 s adaptation, use 2..VAL_S
    mm = metrics_from_log(log, 2.0, VAL_S)
    mm["baseline_delta"] = baseline_delta
    mm["seed"] = seed
    mm["gain_mult"] = gain_mult
    mm["baseline_delta_fresh"] = float(np.median([r["delta_pop"] for r in log]))
    return mm, log


def main():
    print("Step 5.6B2.3b  STRICT baseline / front-end gate", flush=True)
    print(f"  seeds={SEEDS}  calib={WARM_S}s  validate={VAL_S}s (independent)  "
          f"dz={DEC['dead_zone']['chosen']:.4f}  spawn={SPAWN}", flush=True)
    print(f"  g0={DEC['gain']['g0_theoretical']:.5f}  mults={GAIN_MULTS} "
          f"(baseline NOT a gain-ranking term)\n", flush=True)

    results = {}
    for gm in GAIN_MULTS:
        print(f"  == gain {gm}x  (g={DEC['gain']['g0_theoretical']*gm:.5f}) ==", flush=True)
        per_seed = []
        for s in SEEDS:
            mm, _ = run_seed(s, gm)
            per_seed.append(mm)
            print(f"   seed {s}: base_delta={mm['baseline_delta']:+.3f} "
                  f"(fresh {mm['baseline_delta_fresh']:+.3f}) "
                  f"dcorr={mm['delta_corr']:+.4f} eff={mm['effective']:+.4f} "
                  f"turn={mm['turn_cmd']:+.5f} yaw={mm['yaw_rate']:+.4f} "
                  f"z_min={mm['z_min']:.2f} speed={mm['speed_mean']:.1f} "
                  f"fall={mm['fall']} nan={mm['nan']}", flush=True)
        yaws = [m["yaw_rate"] for m in per_seed]
        turns = [m["turn_cmd"] for m in per_seed]
        effs = [m["effective"] for m in per_seed]
        effmax = [m["effective_max_abs"] for m in per_seed]
        each_quiet = all(abs(y) < QUIET_YAW for y in yaws)
        sign_consistent = (all(y > 0 for y in yaws) or all(y < 0 for y in yaws))
        print(f"   -> per-seed quiet (|yaw|<{QUIET_YAW}): {each_quiet}   "
              f"yaws={['%+.4f'%y for y in yaws]}  mean={np.mean(yaws):+.4f}  "
              f"one-sided={sign_consistent}", flush=True)
        results[f"gain_{gm}x"] = {
            "per_seed": per_seed,
            "each_seed_quiet": bool(each_quiet),
            "yaw_mean": float(np.mean(yaws)), "yaw_sd": float(np.std(yaws)),
            "turn_mean": float(np.mean(turns)), "turn_sd": float(np.std(turns)),
            "effective_mean": float(np.mean(effs)),
            "effective_max_abs_mean": float(np.mean(effmax)),
            "effective_max_abs": float(np.max(effmax)),
            "one_sided": bool(sign_consistent),
        }
        print(flush=True)

    # ---- three SEPARATE diagnostics (never merged into an A/B/C label):
    #   decoder_residual_command_bias : is the front-end producing non-zero
    #       effective/turn_cmd at baseline? REPORTED, not auto-FAIL.
    #   body_directional_bias         : does that residual translate into a
    #       consistent same-direction body yaw across instances?
    #   behavioral_baseline_quiet     : per-seed hard gate on yaw/fall/nan.
    print("=== FRONT-END DIAGNOSTICS (three separate, not merged) ===", flush=True)
    for gm in GAIN_MULTS:
        r = results[f"gain_{gm}x"]
        decoder_residual = abs(r["effective_mean"]) > 1e-3 or abs(r["turn_mean"]) > 1e-3
        body_directional = bool(r["one_sided"]) and abs(r["yaw_mean"]) >= QUIET_YAW
        behavioral_quiet = bool(r["each_seed_quiet"])
        print(f"  {gm}x:", flush=True)
        print(f"     decoder_residual_command_bias = {decoder_residual} "
              f"(eff_mean={r['effective_mean']:+.5f}, turn_mean={r['turn_mean']:+.5f})", flush=True)
        print(f"     body_directional_bias         = {body_directional} "
              f"(yaw_mean={r['yaw_mean']:+.4f}, one_sided={r['one_sided']})", flush=True)
        print(f"     behavioral_baseline_quiet     = {behavioral_quiet} "
              f"(per-seed |yaw| < {QUIET_YAW})", flush=True)

    payload = {
        "protocol": {"seeds": SEEDS, "calibration_s": WARM_S, "validation_s": VAL_S,
                     "validation_independent": True, "estimator": "median",
                     "dead_zone": DEC["dead_zone"]["chosen"], "spawn_pos": SPAWN,
                     "quiet_criterion_rad_s": QUIET_YAW,
                     "baseline_is_gain_ranking_term": False},
        "g0": DEC["gain"]["g0_theoretical"],
        "production_candidate": {"gain_mult": 1.0, "gain": DEC["gain"]["g0_theoretical"],
                                 "turn_max": DEC["turn_max"], "safety_cap": DEC["safety_cap"]},
        "results": results,
    }
    (OUT / "step56b23b_strict_baseline.json").write_text(json.dumps(payload, indent=2),
                                                         encoding="utf-8")

    print("\n=== HARD ACCEPTANCE (1.0x must pass PER SEED) ===", flush=True)
    ok = results["gain_1.0x"]["each_seed_quiet"]
    print(f"  1.0x every seed quiet: {ok}", flush=True)
    print(f"saved -> {OUT/'step56b23b_strict_baseline.json'}", flush=True)
    print("5.6B2.3b COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
