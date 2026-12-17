"""step6b0 — behavior_runtime_v1.1 startup + looming hold-out (seeds 2100-2104).

Minimal pre-registered hold-out for the ONLY thing that changed: the system-level
startup-arming lifecycle. It does NOT re-run the target encoder / size / contrast /
laterality / LC4-only / LPLC2-only (those components are final_frozen and unchanged).

Protocol
--------
1. Startup baseline: 5 s NEURAL_SETTLE -> 30 s zero-injection ACTIVE.
   Gate: post-arm false escapes = 0 on 5/5 seeds. Settle-phase escapes are logged as
   diagnostics only (never counted as behavior false positives).
2. Combined looming production path (LC4 + LPLC2, equal per-pathway injection):
   conditions static / receding / abrupt_appearance / slow_approach / rapid_loom.
   Gates (post-arm): static/receding/abrupt false escape 0/5; rapid combined 5/5;
   slow trigger rate < rapid; inj <= 0.8; NaN = 0.
   Latency measured from STIMULUS ONSET (settle time excluded).

Startup self-checks: runtime config status == candidate_for_holdout, final_frozen False,
registry behavior_runtime_holdout == REGISTERED_NOT_YET_RUN, no prior output file.
"""
from __future__ import annotations
import sys, json, subprocess, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src"))
import config
from vision_world import build_vision_sim, luminance
from vision.looming_encoder import LoomingEncoder
from brain import Brain
from motor import MotorDecoder
from behavior_runtime import BehaviorRuntime, load_runtime_config

OUTF = ROOT / "logs" / "step6b0" / "step6b0_runtime_holdout.json"


def sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()[:16]


# ---------------------------------------------------------------- startup checks
RT_CFG = load_runtime_config()
assert RT_CFG["status"] == "candidate_for_holdout", RT_CFG["status"]
assert RT_CFG["final_frozen"] is False
REG = json.loads((ROOT / "config" / "seed_registry.json").read_text(encoding="utf-8"))
brh = REG["behavior_runtime_holdout"]["step6b0_runtime_startup_holdout"]
assert brh["status"] == "REGISTERED_NOT_YET_RUN", brh["status"]
assert brh["candidates"] == [2100, 2101, 2102, 2103, 2104]
assert not OUTF.exists(), f"refusing to overwrite prior output {OUTF}"
# unchanged components must remain final_frozen
VEC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text(encoding="utf-8"))
assert VEC["status"] == "final_frozen" and VEC["final_frozen"] is True
SDC = json.loads((ROOT / "config" / "steering_decoder_v2.json").read_text(encoding="utf-8").replace("\r", ""))
assert SDC.get("final_frozen") is True, "steering v2 must be final_frozen"

HOLDOUT_SEEDS = [2100, 2101, 2102, 2103, 2104]
L = VEC["looming_encoder"]
A_FLOOR = float(L["area_floor"]); R0 = float(L["expansion_rate_noise_floor_R0"])
R_HI = float(L["rapid_reference_rate_R_hi"]); L_CAP = float(L["injection_v_cap"])
FEAT = VEC["features"]
VISION_DT = float(RT_CFG["lifecycle"]["brain_dt_s"])
CAL = config.load_motor_calibration()

PROV = {
    "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True).stdout.strip(),
    "behavior_runtime_sha256": sha("config/behavior_runtime_v1.1.json"),
    "vision_config_sha256": sha("config/vision_encoder_v1.json"),
    "steering_decoder_v2_sha256": sha("config/steering_decoder_v2.json"),
    "motor_calibration_sha256": sha("config/calibration/motor_calibration.json"),
    "seed_registry_sha256": sha("config/seed_registry.json"),
}
print("Step 6B0 behavior_runtime_v1.1 hold-out (unseen seeds 2100-2104)")
print(f"provenance git={PROV['git']} runtime_sha={PROV['behavior_runtime_sha256']}")
print(f"settle={RT_CFG['lifecycle']['startup_settle_s']}s "
      f"({RT_CFG['lifecycle']['startup_settle_ticks']} ticks)")


# ---------------------------------------------------------------- looming protocol (exact 6A2b1)
AXIS_L = np.array([0.45, 0.89, -0.04]); AXIS_L /= np.linalg.norm(AXIS_L)
AXIS_R = np.array([0.45, -0.89, -0.04]); AXIS_R /= np.linalg.norm(AXIS_R)
OBJ_R = 0.1
LE_RADII = {
    "static":        [0.45, 0.45, 0.45, 0.45, 0.45, 0.45],
    "receding":      [0.35, 0.45, 0.55, 0.65, 0.75, 0.85],
    "slow_approach": [0.55, 0.53, 0.51, 0.49, 0.47, 0.45],
    "rapid_loom":    [0.75, 0.66, 0.57, 0.48, 0.39, 0.30],
    "abrupt_appear": [None, None, 0.45, 0.45, 0.45, 0.45],
}
SIDE_OF = {"L": (0, AXIS_L), "R": (1, AXIS_R)}


def loom_areas(axis, radii):
    sim0, _, _ = build_vision_sim(target_pos=None)
    head = sim0.mj_data.cam_xpos[0].copy()
    base = luminance(np.asarray(sim0.get_ommatidia_readouts("my_fly"), dtype=np.float64))
    eye_i = 0 if np.allclose(axis, AXIS_L) else 1
    areas = []
    for r in radii:
        if r is None:
            s, _, _ = build_vision_sim(target_pos=None)
        else:
            s, _, _ = build_vision_sim(target_pos=list(head + axis * r), target_size=OBJ_R,
                                       target_rgb=(0, 0, 0))
        lum = luminance(np.asarray(s.get_ommatidia_readouts("my_fly"), dtype=np.float64))
        ev = np.clip(base - lum, 0, None)
        areas.append(int((ev[eye_i] > FEAT["dark_thresh"]).sum()))
    return areas


# ---------------------------------------------------------------- section 1: startup baseline
print("\n--- STARTUP: 5 s settle -> 30 s zero-injection baseline (5 seeds) ---")
POST_ARM_S = 30.0
n_base = int(POST_ARM_S / VISION_DT)
baseline = {}
for sd in HOLDOUT_SEEDS:
    rt = BehaviorRuntime(RT_CFG)
    b = Brain(seed=sd); m = MotorDecoder(b, calibration=CAL)
    settle_esc = 0
    for _ in range(rt.startup_settle_ticks):
        fired = b.step(); m.update(fired)
        cmd = m.decode()
        if cmd["escape"]:
            settle_esc += 1
        rt.apply(cmd); rt.step()
    post_esc = 0
    for _ in range(n_base):
        fired = b.step(); m.update(fired)
        g = rt.apply(m.decode())
        if g.get("escape"):
            post_esc += 1
        rt.step()
    baseline[sd] = {"settle_escapes": settle_esc, "post_arm_escapes": post_esc}
    print(f"  seed {sd}: settle_escapes(logged)={settle_esc}  post_arm_escapes={post_esc}")
baseline_ok = all(v["post_arm_escapes"] == 0 for v in baseline.values())
print(f"  baseline_ok(post-arm 0 escapes, 5/5) = {baseline_ok}")


# ---------------------------------------------------------------- section 2: combined looming
print("\n--- LOOMING (combined production path, post-arm) ---")

def run_loom(cond, radii, stim_side, seed):
    eye_i, axis = SIDE_OF[stim_side]
    areas = loom_areas(axis, radii)
    rt = BehaviorRuntime(RT_CFG)
    b = Brain(seed=seed); m = MotorDecoder(b, calibration=CAL)
    # NEURAL_SETTLE (no stimulus) — must complete before ACTIVE
    for _ in range(rt.startup_settle_ticks):
        b.step(); rt.step()
    m.window.clear()
    enc = LoomingEncoder(A_FLOOR, R0, R_HI, vision_dt=VISION_DT, injection_cap=L_CAP)
    enc.reset()
    onset_tick = rt.tick()          # stimulus onset = first ACTIVE tick
    trigger = None; nan = False
    inj_max = 0.0
    for t in range(len(radii)):
        area_pair = [areas[t] if eye_i == 0 else 0.0, areas[t] if eye_i == 1 else 0.0]
        s = enc.step(area_pair)
        lv = s["injection_v_L"] if stim_side == "L" else s["injection_v_R"]
        inj_max = max(inj_max, float(lv))
        pop = {"LC4": b.sensory[f"LC4_{stim_side}"], "LPLC2": b.sensory[f"LPLC2_{stim_side}"]}
        inject = []
        if lv > 0:
            inject.append((pop["LC4"], float(lv)))
            inject.append((pop["LPLC2"], float(lv)))
        fired = b.step(inject if inject else None)
        m.update(fired)
        if np.isnan(fired).any() if isinstance(fired, np.ndarray) else False:
            nan = True
        g = rt.apply(m.decode())
        if g.get("escape") and trigger is None:
            trigger = rt.tick()
        rt.step()
    lat = BehaviorRuntime.loom_latency_ticks(onset_tick, trigger)
    return {"seed": seed, "trigger_tick": trigger, "latency_ticks_from_onset": lat,
            "escape_any": trigger is not None, "inj_max": round(inj_max, 4), "nan": nan}


loom = {}
for cond, radii in LE_RADII.items():
    loom[cond] = {}
    for side in ("L", "R"):
        rs = [run_loom(cond, radii, side, sd) for sd in HOLDOUT_SEEDS]
        loom[cond][side] = rs
    nL = sum(1 for r in loom[cond]["L"] if r["escape_any"])
    nR = sum(1 for r in loom[cond]["R"] if r["escape_any"])
    latL = [r["latency_ticks_from_onset"] for r in loom[cond]["L"]]
    latR = [r["latency_ticks_from_onset"] for r in loom[cond]["R"]]
    print(f"  {cond:>14} L:{nL}/5 lat={latL}  R:{nR}/5 lat={latR}")

def cnt(cond, side):
    return sum(1 for r in loom[cond][side] if r["escape_any"])

static_ok = all(cnt("static", s) == 0 for s in ("L", "R"))
reced_ok = all(cnt("receding", s) == 0 for s in ("L", "R"))
abrupt_ok = all(cnt("abrupt_appear", s) == 0 for s in ("L", "R"))
rapid_ok = (cnt("rapid_loom", "L") == 5 and cnt("rapid_loom", "R") == 5)
slow_rate = cnt("slow_approach", "L") + cnt("slow_approach", "R")
rapid_rate = cnt("rapid_loom", "L") + cnt("rapid_loom", "R")
slow_ok = slow_rate < rapid_rate
inj_ok = all(r["inj_max"] <= L_CAP + 1e-9 for c in loom for s in loom[c] for r in loom[c][s])
nan_ok = not any(r["nan"] for c in loom for s in loom[c] for r in loom[c][s])

LOOMING_PASS = static_ok and reced_ok and abrupt_ok and rapid_ok and slow_ok and inj_ok and nan_ok
print(f"  static0={static_ok} receding0={reced_ok} abrupt0={abrupt_ok} rapid5/5={rapid_ok} "
      f"slow<rapid={slow_ok} inj_ok={inj_ok} nan_ok={nan_ok}")

STARTUP_PASS = baseline_ok
print(f"\nSTARTUP_PASS={STARTUP_PASS}  LOOMING_PASS={LOOMING_PASS}")

# ---------------------------------------------------------------- verdicts
VERDICTS = {
    "STARTUP_ARMING_PASS": bool(STARTUP_PASS),
    "LOOMING_PRODUCTION_PATH_PASS": bool(LOOMING_PASS),
    "OVERALL_PASS": bool(STARTUP_PASS and LOOMING_PASS),
}
print(f"\n=== RUNTIME_V1.1 OVERALL_PASS={VERDICTS['OVERALL_PASS']} ===")

OUTF.parent.mkdir(parents=True, exist_ok=True)
OUTF.write_text(json.dumps({
    "provenance": PROV,
    "runtime_config": {k: RT_CFG["lifecycle"][k] for k in
                       ("startup_settle_s", "startup_settle_ticks", "brain_dt_s")},
    "holdout_seeds": HOLDOUT_SEEDS,
    "baseline": {str(k): v for k, v in baseline.items()},
    "looming": loom,
    "verdicts": VERDICTS,
}, indent=2), encoding="utf-8")
print(f"saved -> {OUTF}")
sys.exit(0 if VERDICTS["OVERALL_PASS"] else 1)
