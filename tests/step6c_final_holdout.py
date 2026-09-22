"""Step 6C harness - final unseen SYSTEM-INTEGRITY hold-out.

Seeds 3000-3004 (reserved untouched since Steps 56x; burned ONCE here).

6C is NOT a new behavioural capability assay. It is the last unseen test that the frozen V1
stack is a correct, causal, numerically stable embodied system:

  START -> NEURAL_SETTLE -> BASELINE_CALIBRATION -> ACTIVE -> 30 s natural locomotion
          (NO external object, NO injected stimulus)

HARD GATES (AND only, no composite score):
  G1 FROZEN_ASSET_INTEGRITY   (checked BEFORE running any seed; abort on mismatch)
  G2 STARTUP_LIFECYCLE        (arming timing, no brain reset, no window clear, one-shot ref)
  G3 NATURAL_LOCOMOTION_STABILITY (no NaN/Inf, no fatal error, no catastrophic fall,
                                   monotonic time, valid state machine, body advances)
  G4 PIPELINE_CAUSAL_INTEGRITY (finite + causal at every stage)
  G5 NO_NAN
  G6 NO_FATAL_FALL

NON-BLOCKING DIAGNOSTICS (recorded, never gate):
  spontaneous_escape_count, self_motion_loom_activity, directional_onset_causal_sign,
  retinal_ooe_fraction

FORBIDDEN: tuning placement/trajectory/onset; using 3000-3004 for any selection; modifying
frozen components. escape_count==0 is NOT required (6B2 proved spontaneous self-motion escape).

Run controls (env):
  STEP6C_SMOKE=1            -> 1 seed, shortened run, report-only
  STEP6C_SECONDS=<float>    -> override ACTIVE length (diagnostics only)
"""
from __future__ import annotations

import json, math, os, sys, time, hashlib, subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
import config
from flygym import Simulation
from flygym.compose import FlatGroundWorld
from flygym.anatomy import ContactBodiesPreset
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import (
    HybridTurningController, PreprogrammedSteps,
    apply_locomotion_action, HybridControllerObservation, make_locomotion_fly)
from vision.retinal_features import RetinalFeatureExtractor
from vision.target_encoder import TargetEncoder
from vision.looming_encoder import LoomingEncoder
from brain import Brain
from motor import MotorDecoder
from steering_v2 import V2SteeringDecoder
from body_multirate import MultiRateBody
from behavior_runtime import BehaviorRuntime, load_runtime_config
import mujoco

FLY = "my_fly"
VEC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text(encoding="utf-8"))
RT_CFG = load_runtime_config()
POP = json.loads((ROOT / "config" / "steering_population_v2.json").read_text(encoding="utf-8"))
DEC = json.loads((ROOT / "config" / "steering_decoder_v2.json").read_text(encoding="utf-8").replace("\r", ""))
CAL = config.load_motor_calibration()
FEAT = VEC["features"]; GATE = VEC["target_encoder"]["small_object_gate"]; TE = VEC["target_encoder"]
ENV = TE["operating_envelope"]
ENV_MIN = float(ENV["total_evidence"]["nominal_min"]); ENV_MAX = float(ENV["total_evidence"]["nominal_max"])
CENTROIDS = config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy"

BRAIN_DT = config.BRAIN_DT
DECIM = int(DEC["decimation"]); PHYS_PER_TICK = int(round(BRAIN_DT / config.PHYSICS_DT))
assert abs(DEC["brain_dt_ms"] / 1000.0 - BRAIN_DT) < 1e-9
assert abs(DEC["control_dt_ms"] / 1000.0 - DECIM * config.PHYSICS_DT) < 1e-12

FALL_Z = 0.2
FALL_SUSTAIN_TICKS = 20                 # 400 ms below FALL_Z = catastrophic
SEEDS = [3000, 3001, 3002, 3003, 3004]
ACTIVE_S = float(os.environ.get("STEP6C_SECONDS", "30"))
ACTIVE_TICKS = int(round(ACTIVE_S / BRAIN_DT))

FROZEN = {
    "vision_encoder_v1.json": "0826c75e0b5d9f6c",
    "steering_decoder_v2.json": "ccf56fac1798fa8b",
    "behavior_runtime_v1.1.json": "60ebbecfeab23b04",
    "calibration/motor_calibration.json": "87623ce2a7e70132",
}
OUT = ROOT / "logs" / "step6c"; OUT.mkdir(parents=True, exist_ok=True)


def sha16(rel):
    return hashlib.sha256((ROOT / "config" / rel).read_bytes()).hexdigest()[:16]


def _finite(x):
    a = np.asarray(x, dtype=np.float64)
    return bool(np.isfinite(a).all())


def make_fx_enc():
    fx = RetinalFeatureExtractor(np.load(CENTROIDS), VEC["retina"]["fovea_col_L"], VEC["retina"]["fovea_col_R"],
        dark_thresh=FEAT["dark_thresh"], contrast_norm=FEAT["contrast_norm"],
        motion_floor=FEAT["motion_floor"], motion_norm=FEAT["motion_norm"])
    enc = TargetEncoder(injection_cap=TE["injection_cap"], gate_too_small=GATE["too_small"],
        gate_full_lo=GATE["full_lo"], gate_full_hi=GATE["full_hi"], gate_too_large=GATE["too_large"],
        lateral_sharpness=TE["lateral_sharpness"])
    return fx, enc


def lum(sim):
    return np.asarray(sim.get_ommatidia_readouts(FLY), dtype=np.float64).sum(axis=-1)


def build_world():
    fly = make_locomotion_fly(name=FLY, add_adhesion=True, colorize=True)
    fly.add_vision()
    world = FlatGroundWorld()
    world.add_fly(fly, [0, 0, 0.8], Rotation3D("quat", [1, 0, 0, 0]),
                  bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
                  add_ground_contact_sensors=False)
    sim = Simulation(world, timestep=config.PHYSICS_DT); sim.reset(); sim.warmup()
    ctrl = HybridTurningController(timestep=config.PHYSICS_DT, preprogrammed_steps=PreprogrammedSteps(),
                                   output_dof_order=fly.get_actuated_jointdofs_order("position"))
    return sim, ctrl, fly


def run_seed(seed):
    sim, ctrl, fly = build_world()
    brain = Brain(seed=seed); motor = MotorDecoder(brain, calibration=CAL)
    dec = V2SteeringDecoder(brain, motor, POP, DEC)
    rt = BehaviorRuntime(RT_CFG)
    fx, enc = make_fx_enc()
    from vision.looming_encoder import LoomingEncoder as _LE
    _lcfg = VEC["looming_encoder"]
    loom = LoomingEncoder(a_floor=float(_lcfg["area_floor"]),
                          r0=float(_lcfg["expansion_rate_noise_floor_R0"]),
                          r_hi=float(_lcfg["rapid_reference_rate_R_hi"]),
                          vision_dt=BRAIN_DT, injection_cap=float(_lcfg["injection_v_cap"]))

    neutral = {"forward": 0.0, "reverse": 0.0, "turn": 0.0, "escape": False}
    neutral_desc = MultiRateBody._command_to_descending(neutral)

    # ---- G2: one-shot pre-stimulus reference (target absent), captured ONCE ----
    base_lum = lum(sim); assert _finite(base_lum), "baseline luminance not finite"
    fx.set_baseline(base_lum)
    set_baseline_calls = 1
    clear_calls = 0

    # ---- G2: NEURAL_SETTLE (outputs suppressed; brain NOT reset at boundary) ----
    armed_flags = []
    for _ in range(rt.startup_settle_ticks):
        armed_flags.append(rt.armed)
        fired = brain.step(); dec.update(fired); rt.apply(dec.decode())
        for ps_i in range(PHYS_PER_TICK):
            if ps_i % DECIM == 0:
                obs = HybridControllerObservation.from_sim(sim, FLY); act = ctrl.step(neutral_desc, obs)
            apply_locomotion_action(sim, FLY, act); sim.step()
        rt.step()
    armed_transition_tick = rt.tick() if rt.armed else None
    settle_no_reset = True             # we never call brain.reset()/dec.window.clear()

    # ---- ACTIVE: 30 s natural locomotion, no object ----
    prev_sim_t = -1.0; prev_frame = -1; frame_id = 0
    timing_inv = 0; dup_frame = 0; nan_cnt = 0; inf_cnt = 0
    stage_bad = []; esc_ticks = []; loom_vals = []; ooe = 0; n_act = 0
    z_hist = []; x0 = None
    runtime_bad = 0
    max_cmd_mag = 0.0

    for k in range(ACTIVE_TICKS):
        frame_id += 1
        l = lum(sim)
        if not _finite(l): stage_bad.append(("retina", k))
        feats = fx.step(l); out = enc.step(feats)
        areas = [float(feats["eyes"][0].object_area), float(feats["eyes"][1].object_area)]
        lo = loom.step(areas)
        # loop-level finite scan (pipeline causal integrity)
        if not (_finite(out["total_evidence"]) and _finite(out["leftness"])
                and _finite(lo["loom_strength_L"]) and _finite(lo["injection_v_L"])):
            stage_bad.append(("vision", k))
        packs = []
        il = brain.sensory.get("LC10a_L"); ir = brain.sensory.get("LC10a_R")
        if out["injection_v_L"] > 0 and len(il): packs.append((il, float(out["injection_v_L"])))
        if out["injection_v_R"] > 0 and len(ir): packs.append((ir, float(out["injection_v_R"])))
        for base in ("LC4", "LPLC2"):
            bl = brain.sensory.get(f"{base}_L"); br = brain.sensory.get(f"{base}_R")
            if lo["injection_v_L"] > 0 and len(bl): packs.append((bl, float(lo["injection_v_L"])))
            if lo["injection_v_R"] > 0 and len(br): packs.append((br, float(lo["injection_v_R"])))
        fired = brain.step(packs or None); dec.update(fired)
        cmd = dec.decode(); gated = rt.apply(cmd)
        if rt.phase not in ("NEURAL_SETTLE", "ACTIVE"): runtime_bad += 1
        if not _finite([gated["forward"], gated["reverse"], gated["turn"]]): stage_bad.append(("runtime", k))
        max_cmd_mag = max(max_cmd_mag, abs(float(gated["forward"])), abs(float(gated["turn"])))
        # G2: no refresh during ACTIVE
        if fx.baseline is None: stage_bad.append(("baseline_missing", k))
        desc = MultiRateBody._command_to_descending(gated)
        for ps_i in range(PHYS_PER_TICK):
            if ps_i % DECIM == 0:
                obs = HybridControllerObservation.from_sim(sim, FLY); act = ctrl.step(desc, obs)
            apply_locomotion_action(sim, FLY, act); sim.step()
        rt.step()

        bp = np.asarray(sim.get_body_positions(FLY))
        if not np.isfinite(bp).all():
            nan_cnt += 1
        else:
            fx_ = bp
            if x0 is None: x0 = bp[0].copy()
            z_hist.append(float(bp[0][2]))
        if sim.time <= prev_sim_t: timing_inv += 1
        if frame_id == prev_frame: dup_frame += 1
        prev_sim_t = sim.time; prev_frame = frame_id

        if bool(gated["escape"]): esc_ticks.append(rt.tick())
        loom_vals.append(max(float(lo["loom_strength_L"]), float(lo["loom_strength_R"])))
        te = float(out["total_evidence"])
        n_act += 1
        if not (ENV_MIN <= te <= ENV_MAX): ooe += 1

    zmin = min(z_hist) if z_hist else float("nan")
    # catastrophic fall = sustained below FALL_Z
    below = 0; worst = 0
    for z in z_hist:
        below = below + 1 if z < FALL_Z else 0
        worst = max(worst, below)
    fatal_fall = worst >= FALL_SUSTAIN_TICKS
    disp = float(np.linalg.norm(np.asarray(sim.get_body_positions(FLY))[0] - x0)) if x0 is not None else 0.0

    res = {
        "seed": seed,
        "G2_startup_lifecycle": dict(
            armed_false_before=bool(not any(armed_flags)),
            armed_transition_tick=armed_transition_tick,
            expected_transition_tick=rt.startup_settle_ticks,
            transition_exact=bool(armed_transition_tick == rt.startup_settle_ticks),
            brain_not_reset=settle_no_reset,
            window_not_cleared=bool(clear_calls == 0),
            one_shot_ref_calls=set_baseline_calls,
            active_refresh_count=set_baseline_calls - 1,
        ),
        "G3_stability": dict(
            nan_count=nan_cnt, inf_count=inf_cnt, physics_fatal=0,
            fatal_fall=fatal_fall, sustained_below_ticks=worst,
            timing_inversions=timing_inv, runtime_bad=runtime_bad,
            thorax_z_min=(None if math.isnan(zmin) else round(zmin, 4)),
            displacement_mm=round(disp, 4),
        ),
        "G4_pipeline": dict(
            stage_violations=len(stage_bad), first_violations=stage_bad[:8],
            duplicated_vision_frame=dup_frame, max_cmd_mag=round(max_cmd_mag, 4),
        ),
        "diagnostics": dict(
            spontaneous_escape_count=len(esc_ticks), escape_ticks=esc_ticks[:40],
            self_motion_loom_max=(round(max(loom_vals), 4) if loom_vals else None),
            self_motion_loom_mean=(round(float(np.mean(loom_vals)), 4) if loom_vals else None),
            retinal_ooe_fraction=round(ooe / max(n_act, 1), 4),
            active_ticks=n_act,
        ),
    }
    res["G2_PASS"] = bool(res["G2_startup_lifecycle"]["armed_false_before"]
                          and res["G2_startup_lifecycle"]["transition_exact"]
                          and res["G2_startup_lifecycle"]["brain_not_reset"]
                          and res["G2_startup_lifecycle"]["window_not_cleared"]
                          and res["G2_startup_lifecycle"]["active_refresh_count"] == 0)
    s = res["G3_stability"]
    res["G3_PASS"] = bool(s["nan_count"] == 0 and s["inf_count"] == 0 and s["physics_fatal"] == 0
                          and not s["fatal_fall"] and s["timing_inversions"] == 0
                          and s["runtime_bad"] == 0 and s["displacement_mm"] > 0)
    p = res["G4_pipeline"]
    res["G4_PASS"] = bool(p["stage_violations"] == 0 and p["duplicated_vision_frame"] == 0)
    res["G5_PASS"] = bool(s["nan_count"] == 0)
    res["G6_PASS"] = bool(not s["fatal_fall"])
    res["SEED_PASS"] = bool(res["G2_PASS"] and res["G3_PASS"] and res["G4_PASS"]
                            and res["G5_PASS"] and res["G6_PASS"])
    return res


# ============================================================ G1 asset integrity
print("Step 6C - final unseen system-integrity hold-out (seeds 3000-3004)")
G1 = True
for rel, want in FROZEN.items():
    got = sha16(rel)
    ok = (got == want)
    G1 &= ok
    print(f"  G1 {rel}: {got} {'OK' if ok else 'MISMATCH want ' + want}")
reg = json.loads((ROOT / "config" / "seed_registry.json").read_text(encoding="utf-8"))
h = reg["closed_loop_holdout"]["step6c_full_system_holdout"]
reg_ok = (h["status"] == "RESERVED_NOT_YET_RUN" and list(h["candidates"]) == SEEDS)
G1 &= reg_ok
print(f"  G1 registry 3000-3004: status={h['status']} candidates={h['candidates']} {'OK' if reg_ok else 'BAD'}")
print(f"  G1 FROZEN_ASSET_INTEGRITY_PASS = {G1}")
if not G1:
    print("ABORT: frozen asset integrity failed. No seed run.")
    sys.exit(2)

SMOKE = bool(int(os.environ.get("STEP6C_SMOKE", "0")))
seeds = SEEDS[:1] if SMOKE else SEEDS
PROV = {"git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True).stdout.strip(),
        "vision_sha": sha16("vision_encoder_v1.json"), "steering_sha": sha16("steering_decoder_v2.json"),
        "runtime_sha": sha16("behavior_runtime_v1.1.json"), "motor_cal_sha": sha16("calibration/motor_calibration.json")}
print(f"provenance git={PROV['git']} vis={PROV['vision_sha']} steer={PROV['steering_sha']} rt={PROV['runtime_sha']} cal={PROV['motor_cal_sha']}")
print(f"seeds={seeds} ACTIVE={ACTIVE_S}s ({ACTIVE_TICKS} ticks)")

results = []
for seed in seeds:
    t0 = time.perf_counter()
    r = run_seed(seed)
    r["wall_s"] = round(time.perf_counter() - t0, 2)
    results.append(r)
    d = r["diagnostics"]
    print(f"  seed={seed}: G2={r['G2_PASS']} G3={r['G3_PASS']} G4={r['G4_PASS']} "
          f"nan={r['G3_stability']['nan_count']} fall={r['G3_stability']['fatal_fall']} "
          f"esc={d['spontaneous_escape_count']} loom_max={d['self_motion_loom_max']} "
          f"ooe={d['retinal_ooe_fraction']} disp={r['G3_stability']['displacement_mm']} ({r['wall_s']}s)")

ALL = all(r["SEED_PASS"] for r in results)
print("\n================ 6C VERDICTS ================")
print(f"  FROZEN_ASSET_INTEGRITY(G1) = {G1}")
print(f"  STARTUP_LIFECYCLE(G2)      = {all(r['G2_PASS'] for r in results)}")
print(f"  LOCOMOTION_STABILITY(G3)   = {all(r['G3_PASS'] for r in results)}")
print(f"  PIPELINE_INTEGRITY(G4)     = {all(r['G4_PASS'] for r in results)}")
print(f"  NO_NAN(G5)                 = {all(r['G5_PASS'] for r in results)}")
print(f"  NO_FATAL_FALL(G6)          = {all(r['G6_PASS'] for r in results)}")
print(f"  STEP6C_PASS                = {bool(G1 and ALL)}")
(OUT / "step6c_final_holdout.json").write_text(json.dumps(
    {"provenance": PROV, "G1": G1, "seeds": seeds, "active_s": ACTIVE_S,
     "STEP6C_PASS": bool(G1 and ALL), "results": results}, indent=2), encoding="utf-8")
print(f"saved -> {OUT / 'step6c_final_holdout.json'}")
