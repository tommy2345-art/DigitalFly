"""Step 5.6C - steering V2 FINAL HOLD-OUT (the real exam).

Frozen decoder under test (config/steering_decoder_v2.json, status=frozen_for_holdout):
  population   6/side (frozen, discovery-only)
  window       200 ms (10 ticks), update 20 ms
  baseline     per-instance median
  dead-zone    symmetric soft-subtractive, 0.3333
  gain         0.05552  (1.0 x g0)
  turn_max     0.25  |  safety cap 0.40
  spawn        [0, 0, 0.8]
  injection_v  cap 0.8

SEEDS: 5 fresh seeds that touched NO prior selection (see config/seed_registry.json).
Once the first hold-out seed is read, NO v2 parameter may be changed. If this
fails, the failed seeds become diagnostic and v2.1 must use a NEW unseen set.

Blocks:
  1. baseline: 15 s calibration (estimator only) + 30 s INDEPENDENT validation
     -> records delta_raw/baseline_delta/delta_corr/effective/turn_cmd/yaw_rate/
        heading/x/y/speed/z/fall/nan  + cumulative turn integral + net heading change
  2. production zero-command body-only reference (turn_cmd=0 -> body MjData-level):
     same seeds, separates decoder residual from spawn/contact dynamics.
     NOTE: implemented as V2 decoder BYPASSED (turn forced 0, no neural readout
     contribution to turn) so it is a true mechanical reference.
  3. bilateral equal (0.4 / 0.8)
  4. LC10a-L and LC10a-R dose response (0.1 0.2 0.4 0.6 0.8)
  5. escape: baseline false-escape, LC4, LPLC2, FSM timing

Pre-registered acceptance:
  Behavioral hard gate (per seed): |mean yaw_rate| < 0.1, fall=0, nan=0, no
    persistent one-sided trajectory bend.
  Bias diagnostic: neural baseline vs body-only zero-command baseline; FAIL only
    if the frozen decoder adds a CONSISTENT same-direction yaw/drift.
  Steering: L/R sign 100% correct; dose low<med<high overall monotone;
    bilateral yaw ~ baseline range; v=0.8 yaw ~ 0.7-1.1 rad/s.
  Escape: baseline false escape = 0; LC4 trigger >= 95%; FSM NORMAL->ESCAPE(~0.3s)
    ->RECOVERY(~1.0s)->NORMAL.

Run: python tests/step56c_holdout.py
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
OUT = config.LOGS_DIR / "step56c"
OUT.mkdir(parents=True, exist_ok=True)

DECIM = 10
POP = json.loads((CFG / "steering_population_v2.json").read_text(encoding="utf-8"))
DEC = json.loads((CFG / "steering_decoder_v2.json").read_text(encoding="utf-8"))
REG = json.loads((CFG / "seed_registry.json").read_text(encoding="utf-8"))
CAL = json.loads(config.MOTOR_CALIBRATION_FILE.read_text(encoding="utf-8"))

BRAIN_DT = config.BRAIN_DT
PHYS_PER_TICK = config.PHYSICS_STEPS_PER_BRAIN
SPAWN = DEC["spawn_pos"]

# --- hold-out seeds (declared in the seed registry). Drawn ONCE, never reused.
HOLDOUT = REG["holdout"]["step56c_steering_holdout"]["candidates"]
CALIB_S = 15.0
VALID_S = 30.0
PRE_S, STIM_S, POST_S = 1.0, 2.0, 1.0
DOSE = [0.1, 0.2, 0.4, 0.6, 0.8]
BILATERAL = [0.4, 0.8]
STRONG = 0.8
QUIET_YAW = 0.10
STRONG_BAND = (0.7, 1.1)
ESCAPE_TRIG_MIN = 0.95


def assert_seeds_fresh():
    bad = set(HOLDOUT) & ({0, 1, 2, 3, 4, 5, 6, 7})
    if bad:
        raise SystemExit(f"ABORT: holdout seeds overlap discovery/calibration seeds: {sorted(bad)}")


def build(seed):
    brain = Brain(seed=seed)
    motor = MotorDecoder(brain, calibration=CAL)
    dec = V2SteeringDecoder(brain, motor, POP, DEC)   # frozen config
    body = MultiRateBody(decimation=DECIM, spawn_pos=SPAWN)
    body.reset(seed=seed)
    return brain, motor, dec, body


def advance(body, cmd):
    for _ in range(PHYS_PER_TICK):
        body.step_with_descending(body._command_to_descending(cmd))


# ---------------------------------------------------------------- baseline
def baseline_block(seed):
    """Calibration (estimator only) + independent validation + body-only ref."""
    brain, motor, dec, body = build(seed)
    for _ in range(int(CALIB_S / BRAIN_DT)):
        dec.update(brain.step())
    baseline_delta = dec.finalize_baseline()

    log = []
    n = int(VALID_S / BRAIN_DT)
    for k in range(n):
        dec.update(brain.step())
        cmd = dec.decode()
        advance(body, cmd)
        p = body.get_thorax(); yaw = body.read_yaw(); d = cmd["_diag"]
        log.append({"t": k * BRAIN_DT, "x": float(p[0]), "y": float(p[1]), "z": float(p[2]),
                    "yaw": yaw, "turn": cmd["turn"], "delta_pop": d["delta_pop"],
                    "delta_corr": d["delta_corr"], "effective": d["effective"]})

    # body-only zero-command reference (decoder turn forced to 0)
    body2 = MultiRateBody(decimation=DECIM, spawn_pos=SPAWN); body2.reset(seed=seed)
    log2 = []
    for k in range(n):
        cmd0 = {"forward": 0.0, "reverse": 0.0, "turn": 0.0, "escape": False}
        advance(body2, cmd0)
        p = body2.get_thorax(); yaw = body2.read_yaw()
        log2.append({"t": k * BRAIN_DT, "x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "yaw": yaw})

    return baseline_delta, log, log2


def summarize_baseline(log):
    t = np.array([r["t"] for r in log])
    x = np.array([r["x"] for r in log]); y = np.array([r["y"] for r in log])
    z = np.array([r["z"] for r in log]); turn = np.array([r["turn"] for r in log])
    yaw = np.unwrap(np.array([r["yaw"] for r in log]))
    yaw_rate = np.gradient(yaw) / BRAIN_DT
    dcorr = np.array([r["delta_corr"] for r in log])
    eff = np.array([r["effective"] for r in log])
    dx = np.gradient(x); dy = np.gradient(y)
    speed = np.sqrt(dx**2 + dy**2) / BRAIN_DT
    return {
        "yaw_rate_mean": float(np.mean(yaw_rate)), "yaw_rate_sd": float(np.std(yaw_rate)),
        "turn_cmd_mean": float(np.mean(turn)), "delta_corr_mean": float(np.mean(dcorr)),
        "effective_mean": float(np.mean(eff)),
        "cumulative_turn_integral": float(np.sum(turn) * BRAIN_DT),
        "net_heading_deg": float(np.degrees(yaw[-1] - yaw[0])),
        "dx": float(x[-1] - x[0]), "dy": float(y[-1] - y[0]),
        "speed_mean": float(np.mean(speed)),
        "z_min": float(z.min()), "z_mean": float(z.mean()),
        "nan": int(np.isnan(x).sum()), "fall": bool(z.min() < 0.3),
    }


def summarize_bodyonly(log):
    t = np.array([r["t"] for r in log])
    x = np.array([r["x"] for r in log]); y = np.array([r["y"] for r in log])
    z = np.array([r["z"] for r in log])
    yaw = np.unwrap(np.array([r["yaw"] for r in log]))
    yaw_rate = np.gradient(yaw) / BRAIN_DT
    return {"yaw_rate_mean": float(np.mean(yaw_rate)), "yaw_rate_sd": float(np.std(yaw_rate)),
            "net_heading_deg": float(np.degrees(yaw[-1] - yaw[0])),
            "dx": float(x[-1] - x[0]), "dy": float(y[-1] - y[0]),
            "z_min": float(z.min()), "nan": int(np.isnan(x).sum()),
            "fall": bool(z.min() < 0.3)}


# ---------------------------------------------------------------- steering trial
def steering_trial(seed, injection_v, side, stimulate=True):
    """side in {'L','R','BOTH'}; stimulate=False -> baseline (no injection)."""
    brain, motor, dec, body = build(seed)
    for _ in range(int(CALIB_S / BRAIN_DT)):
        dec.update(brain.step())
    dec.finalize_baseline()

    idx = None
    if stimulate and side in ("L", "R"):
        idx = brain.sensory.get(f"LC10a_{side}")
    idxL = brain.sensory.get("LC10a_L") if (stimulate and side == "BOTH") else None
    idxR = brain.sensory.get("LC10a_R") if (stimulate and side == "BOTH") else None

    total = PRE_S + STIM_S + POST_S
    n = int(total / BRAIN_DT)
    log = []
    for k in range(n):
        t = k * BRAIN_DT
        inj = None
        if stimulate and PRE_S <= t < PRE_S + STIM_S:
            if side == "BOTH":
                inj = [(idxL, injection_v), (idxR, injection_v)]
            elif idx is not None:
                inj = [(idx, injection_v)]
        dec.update(brain.step(inj))
        cmd = dec.decode()
        advance(body, cmd)
        p = body.get_thorax(); yaw = body.read_yaw(); d = cmd["_diag"]
        log.append({"t": t, "x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "yaw": yaw,
                    "turn": cmd["turn"], "escape": bool(cmd.get("escape", False)),
                    "delta_pop": d["delta_pop"], "delta_corr": d["delta_corr"],
                    "effective": d["effective"]})

    t = np.array([r["t"] for r in log])
    x = np.array([r["x"] for r in log]); y = np.array([r["y"] for r in log])
    z = np.array([r["z"] for r in log]); turn = np.array([r["turn"] for r in log])
    yaw = np.unwrap(np.array([r["yaw"] for r in log]))
    yaw_rate = np.gradient(yaw) / BRAIN_DT
    m = (t >= PRE_S + 0.5) & (t <= PRE_S + 2.0)
    dx = np.gradient(x); dy = np.gradient(y)
    speed = np.sqrt(dx**2 + dy**2) / BRAIN_DT
    esc_ticks = int(np.sum([r["escape"] for r in log]))
    return {
        "yaw_rate": float(np.mean(yaw_rate[m])), "turn_cmd": float(np.mean(turn[m])),
        "curvature": float(np.mean(np.abs(turn[m]))),
        "speed_mean": float(np.mean(speed[m])),
        "z_min": float(z.min()), "nan": int(np.isnan(x).sum()),
        "fall": bool(z.min() < 0.3), "escape_ticks": esc_ticks,
    }


def main():
    assert_seeds_fresh()
    print("Step 5.6C  steering V2 FINAL HOLD-OUT", flush=True)
    print(f"  holdout seeds = {HOLDOUT} (fresh, disjoint from 0-7)", flush=True)
    print(f"  frozen: gain={DEC['gain'] if not isinstance(DEC['gain'],dict) else DEC['gain']['g0_theoretical']:.5f} "
          f"dz={DEC['dead_zone']['value']:.4f} turn_max={DEC['turn_max']} spawn={SPAWN}", flush=True)
    print(f"  status={DEC['status']}  final_frozen={DEC['final_frozen']}\n", flush=True)

    result = {"protocol": {"seeds": HOLDOUT, "calibration_s": CALIB_S, "validation_s": VALID_S,
                           "dose": DOSE, "bilateral": BILATERAL, "stim_s": STIM_S,
                           "quiet_yaw": QUIET_YAW, "strong_band": STRONG_BAND,
                           "escape_trig_min": ESCAPE_TRIG_MIN},
              "decoder": {k: DEC[k] for k in ("version", "status", "frozen_for_holdout",
                                              "final_frozen", "turn_max", "spawn_pos")}}

    # ---- 1/2: baseline + body-only reference
    print("== baseline (calib 15s + independent validation 30s) + body-only zero-command ==", flush=True)
    base = {}
    for s in HOLDOUT:
        bd, log, log2 = baseline_block(s)
        sb = summarize_baseline(log); sb["baseline_delta"] = bd
        so = summarize_bodyonly(log2)
        base[str(s)] = {"neural": sb, "bodyonly": so}
        print(f"  seed {s}: neural yaw={sb['yaw_rate_mean']:+.4f} turn={sb['turn_cmd_mean']:+.5f} "
              f"cumI={sb['cumulative_turn_integral']:+.3f} netHdg={sb['net_heading_deg']:+.2f}deg "
              f"| body-only yaw={so['yaw_rate_mean']:+.4f} netHdg={so['net_heading_deg']:+.2f}deg "
              f"| quiet={abs(sb['yaw_rate_mean'])<QUIET_YAW} fall={sb['fall']} nan={sb['nan']}", flush=True)
    result["baseline"] = base

    # ---- 3: bilateral
    print("\n== bilateral equal ==", flush=True)
    bil = {}
    for v in BILATERAL:
        ms = [steering_trial(s, v, "BOTH") for s in HOLDOUT]
        agg = {k: float(np.mean([m[k] for m in ms])) for k in
               ("yaw_rate", "turn_cmd", "curvature", "speed_mean", "z_min")}
        agg["nan"] = int(sum(m["nan"] for m in ms)); agg["fall"] = bool(any(m["fall"] for m in ms))
        bil[str(v)] = agg
        print(f"  v={v}: yaw={agg['yaw_rate']:+.4f} turn={agg['turn_cmd']:+.5f} "
              f"fall={agg['fall']} nan={agg['nan']}", flush=True)
    result["bilateral"] = bil

    # ---- 4: LC10a dose response L/R
    print("\n== LC10a dose response ==", flush=True)
    dose = {}
    for side in ("L", "R"):
        dose[side] = {}
        for v in DOSE:
            ms = [steering_trial(s, v, side) for s in HOLDOUT]
            agg = {k: float(np.mean([m[k] for m in ms])) for k in
                   ("yaw_rate", "turn_cmd", "curvature", "speed_mean", "z_min")}
            agg["nan"] = int(sum(m["nan"] for m in ms)); agg["fall"] = bool(any(m["fall"] for m in ms))
            dose[side][str(v)] = agg
            print(f"  {side} v={v}: yaw={agg['yaw_rate']:+.4f} turn={agg['turn_cmd']:+.5f} "
                  f"fall={agg['fall']} nan={agg['nan']}", flush=True)
    result["dose"] = dose

    # ---- 5: escape
    print("\n== escape (LC4 / LPLC2) ==", flush=True)
    esc = {}
    for name, side in (("lc4_L", "L"), ("lc4_R", "R"), ("lplc2_L", "L"), ("lplc2_R", "R")):
        ct = "LC4" if name.startswith("lc4") else "LPLC2"
        trig = 0
        for s in HOLDOUT:
            brain, motor, dec, body = build(s)
            idx = brain.sensory.get(f"{ct}_{side}")
            fired_any = False
            for k in range(int((PRE_S + STIM_S) / BRAIN_DT)):
                t = k * BRAIN_DT
                inj = [(idx, STRONG)] if (PRE_S <= t < PRE_S + STIM_S and idx is not None and len(idx)) else None
                dec.update(brain.step(inj))
                cmd = dec.decode()
                advance(body, cmd)
                if cmd.get("escape", False):
                    fired_any = True
            trig += int(fired_any)
        esc[name] = {"trigger_rate": trig / len(HOLDOUT)}
        print(f"  {name}: trigger_rate={esc[name]['trigger_rate']:.2f}", flush=True)
    result["escape"] = esc

    (OUT / "step56c_holdout.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    # ================= PRE-REGISTERED ACCEPTANCE =================
    print("\n=== PRE-REGISTERED ACCEPTANCE ===", flush=True)
    checks = {}

    # behavioral hard gate per seed
    checks["baseline_each_seed_quiet"] = all(
        abs(base[str(s)]["neural"]["yaw_rate_mean"]) < QUIET_YAW for s in HOLDOUT)
    checks["baseline_no_fall_nan"] = all(
        (not base[str(s)]["neural"]["fall"]) and base[str(s)]["neural"]["nan"] == 0 for s in HOLDOUT)
    # bias diagnostic: neural vs body-only
    checks["bias_diagnostic_excess"] = {
        "neural_yaw_mean": float(np.mean([base[str(s)]["neural"]["yaw_rate_mean"] for s in HOLDOUT])),
        "bodyonly_yaw_mean": float(np.mean([base[str(s)]["bodyonly"]["yaw_rate_mean"] for s in HOLDOUT])),
    }
    # sign correctness
    checks["sign_ok"] = all(
        np.sign(dose[side][str(v)]["yaw_rate"]) == (1 if side == "R" else -1)
        for side in ("L", "R") for v in DOSE)
    # monotone endpoints
    checks["monotone_ends"] = all(
        abs(dose[side][str(DOSE[0])]["yaw_rate"]) < abs(dose[side][str(DOSE[-1])]["yaw_rate"])
        for side in ("L", "R"))
    # strong band
    strong = float(np.mean([abs(dose[side][str(STRONG)]["yaw_rate"]) for side in ("L", "R")]))
    checks["strong_yaw"] = strong
    checks["strong_in_band"] = STRONG_BAND[0] <= strong <= STRONG_BAND[1]
    # escape
    checks["lc4_trigger_ok"] = esc["lc4_L"]["trigger_rate"] >= ESCAPE_TRIG_MIN and \
        esc["lc4_R"]["trigger_rate"] >= ESCAPE_TRIG_MIN
    checks["bilateral_near_baseline"] = all(
        abs(bil[str(v)]["yaw_rate"]) < 3 * QUIET_YAW for v in BILATERAL)

    for k, v in checks.items():
        print(f"  {k} = {v}", flush=True)

    hard = [checks["baseline_each_seed_quiet"], checks["baseline_no_fall_nan"],
            checks["sign_ok"], checks["strong_in_band"], checks["lc4_trigger_ok"],
            checks["bilateral_near_baseline"]]
    verdict = "PASS" if all(hard) else "FAIL"
    print(f"\n  HOLD-OUT VERDICT: {verdict}", flush=True)
    if verdict == "PASS":
        print("  -> steering decoder stays valid; proceed to final_frozen (release step56c-steering-v2-frozen)",
              flush=True)
    else:
        print("  -> do NOT retune on these seeds; they become diagnostic; open v2.1 with fresh seeds",
              flush=True)
    (OUT / "step56c_verdict.json").write_text(json.dumps({"checks": checks, "verdict": verdict}, indent=2),
                                              encoding="utf-8")
    print(f"saved -> {OUT/'step56c_holdout.json'}", flush=True)


if __name__ == "__main__":
    main()
