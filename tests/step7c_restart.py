"""Step 7C - restart / state recovery (recoverable restart, NOT bit-exact continuation).

  1. run ACTIVE N s on deployment seed 4000 (natural locomotion)
  2. save checkpoint: MuJoCo full state (mj_getState) + config hashes + seed + provenance
  3. tear down
  4. reload world/body from checkpoint + FRESH neural runtime + lifecycle
  5. run ACTIVE M s
  6. PASS = load ok, no NaN/Inf, no fatal fall, lifecycle correct, pipeline resumes,
            body/world continue operating.  (trajectory equality NOT required)

Env:
  STEP7C_PRE_S=<sim s before checkpoint>   (default 3)
  STEP7C_POST_S=<sim s after restore>      (default 5)
  STEP7C_SEED=<seed>                        (default 4000)
"""
from __future__ import annotations
import json, os, sys, time, hashlib, subprocess
from pathlib import Path
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
import config
from flygym import Simulation
from flygym.compose import FlatGroundWorld
from flygym.anatomy import ContactBodiesPreset
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import (HybridTurningController, PreprogrammedSteps,
    apply_locomotion_action, HybridControllerObservation, make_locomotion_fly)
from vision.retinal_features import RetinalFeatureExtractor
from vision.target_encoder import TargetEncoder
from vision.looming_encoder import LoomingEncoder
from brain import Brain
from motor import MotorDecoder
from steering_v2 import V2SteeringDecoder
from body_multirate import MultiRateBody
from behavior_runtime import BehaviorRuntime, load_runtime_config

FLY = "my_fly"
VEC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text(encoding="utf-8"))
RT_CFG = load_runtime_config()
POP = json.loads((ROOT / "config" / "steering_population_v2.json").read_text(encoding="utf-8"))
DEC = json.loads((ROOT / "config" / "steering_decoder_v2.json").read_text(encoding="utf-8").replace("\r", ""))
CAL = config.load_motor_calibration()
FEAT = VEC["features"]; GATE = VEC["target_encoder"]["small_object_gate"]; TE = VEC["target_encoder"]
LE = VEC["looming_encoder"]
CENTROIDS = config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy"
BRAIN_DT = config.BRAIN_DT
DECIM = int(DEC["decimation"]); PHYS_PER_TICK = int(round(BRAIN_DT / config.PHYSICS_DT))
FALL_Z = 0.2; FALL_SUSTAIN = 20
PRE_S = float(os.environ.get("STEP7C_PRE_S", "3"))
POST_S = float(os.environ.get("STEP7C_POST_S", "5"))
SEED = int(os.environ.get("STEP7C_SEED", "4000"))
PRE_TICKS = int(round(PRE_S / BRAIN_DT)); POST_TICKS = int(round(POST_S / BRAIN_DT))
OUT = ROOT / "logs" / "step7c"; OUT.mkdir(parents=True, exist_ok=True)


def sha16(rel): return hashlib.sha256((ROOT / "config" / rel).read_bytes()).hexdigest()[:16]


def make_pipeline(seed):
    brain = Brain(seed=seed); motor = MotorDecoder(brain, calibration=CAL)
    dec = V2SteeringDecoder(brain, motor, POP, DEC); rt = BehaviorRuntime(RT_CFG)
    fx = RetinalFeatureExtractor(np.load(CENTROIDS), VEC["retina"]["fovea_col_L"], VEC["retina"]["fovea_col_R"],
        dark_thresh=FEAT["dark_thresh"], contrast_norm=FEAT["contrast_norm"],
        motion_floor=FEAT["motion_floor"], motion_norm=FEAT["motion_norm"])
    enc = TargetEncoder(injection_cap=TE["injection_cap"], gate_too_small=GATE["too_small"],
        gate_full_lo=GATE["full_lo"], gate_full_hi=GATE["full_hi"], gate_too_large=GATE["too_large"],
        lateral_sharpness=TE["lateral_sharpness"])
    loom = LoomingEncoder(a_floor=float(LE["area_floor"]), r0=float(LE["expansion_rate_noise_floor_R0"]),
                          r_hi=float(LE["rapid_reference_rate_R_hi"]), vision_dt=BRAIN_DT,
                          injection_cap=float(LE["injection_v_cap"]))
    return brain, motor, dec, rt, fx, enc, loom


def build_world():
    fly = make_locomotion_fly(name=FLY, add_adhesion=True, colorize=True); fly.add_vision()
    world = FlatGroundWorld(); world.add_fly(fly, [0, 0, 0.8], Rotation3D("quat", [1, 0, 0, 0]),
        bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY, add_ground_contact_sensors=False)
    sim = Simulation(world, timestep=config.PHYSICS_DT); sim.reset(); sim.warmup()
    ctrl = HybridTurningController(timestep=config.PHYSICS_DT, preprogrammed_steps=PreprogrammedSteps(),
                                   output_dof_order=fly.get_actuated_jointdofs_order("position"))
    return sim, ctrl, fly


def lum(s): return np.asarray(s.get_ommatidia_readouts(FLY), dtype=np.float64).sum(-1)


def settle_and_activate(sim, ctrl, brain, dec, rt, fx, neutral_desc):
    for _ in range(rt.startup_settle_ticks):
        f = brain.step(); dec.update(f); rt.apply(dec.decode())
        for i in range(PHYS_PER_TICK):
            if i % DECIM == 0: obs = HybridControllerObservation.from_sim(sim, FLY); act = ctrl.step(neutral_desc, obs)
            apply_locomotion_action(sim, FLY, act); sim.step()
        rt.step()
    fx.set_baseline(lum(sim)); fx.step(lum(sim))
    return rt.armed


def run_active(sim, ctrl, brain, motor, dec, rt, fx, enc, loom, ticks):
    neutral_desc = MultiRateBody._command_to_descending({"forward": 0.0, "reverse": 0.0, "turn": 0.0, "escape": False})
    nan = 0; inf = 0; timing = 0; below = 0; worst = 0; prev = -1.0
    for _ in range(ticks):
        l = lum(sim); fe = fx.step(l); o = enc.step(fe)
        areas = [float(fe["eyes"][0].object_area), float(fe["eyes"][1].object_area)]
        lo = loom.step(areas)
        packs = []
        il = brain.sensory.get("LC10a_L"); ir = brain.sensory.get("LC10a_R")
        if o["injection_v_L"] > 0 and len(il): packs.append((il, float(o["injection_v_L"])))
        if o["injection_v_R"] > 0 and len(ir): packs.append((ir, float(o["injection_v_R"])))
        for base in ("LC4", "LPLC2"):
            bl = brain.sensory.get(f"{base}_L"); br = brain.sensory.get(f"{base}_R")
            if lo["injection_v_L"] > 0 and len(bl): packs.append((bl, float(lo["injection_v_L"])))
            if lo["injection_v_R"] > 0 and len(br): packs.append((br, float(lo["injection_v_R"])))
        f = brain.step(packs or None); dec.update(f); g = rt.apply(dec.decode())
        desc = MultiRateBody._command_to_descending(g)
        for i in range(PHYS_PER_TICK):
            if i % DECIM == 0: obs = HybridControllerObservation.from_sim(sim, FLY); act = ctrl.step(desc, obs)
            apply_locomotion_action(sim, FLY, act); sim.step()
        rt.step()
        bp = np.asarray(sim.get_body_positions(FLY))
        if not np.isfinite(bp).all():
            nan += 1
            if np.isinf(bp).any(): inf += 1
        else:
            z = float(bp[0][2]); below = below + 1 if z < FALL_Z else 0; worst = max(worst, below)
        if sim.time <= prev: timing += 1
        prev = sim.time
    return dict(nan=nan, inf=inf, timing_inv=timing, worst_below=worst)


PROV = {"git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True).stdout.strip(),
        "vision_sha": sha16("vision_encoder_v1.json"), "steering_sha": sha16("steering_decoder_v2.json"),
        "runtime_sha": sha16("behavior_runtime_v1.1.json"), "motor_cal_sha": sha16("calibration/motor_calibration.json")}
print("Step 7C - restart / state recovery (recoverable restart)")
print(f"seed={SEED} pre={PRE_S}s post={POST_S}s provenance={PROV}")

# ---- phase 1: run, then checkpoint ----
sim, ctrl, fly = build_world()
brain, motor, dec, rt, fx, enc, loom = make_pipeline(SEED)
nd = MultiRateBody._command_to_descending({"forward": 0.0, "reverse": 0.0, "turn": 0.0, "escape": False})
ok1 = settle_and_activate(sim, ctrl, brain, dec, rt, fx, nd)
run_active(sim, ctrl, brain, motor, dec, rt, fx, enc, loom, PRE_TICKS)
ckpt_t = float(sim.time)
nstate = mujoco.mj_stateSize(sim.mj_model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
state = np.zeros(nstate, dtype=np.float64); mujoco.mj_getState(sim.mj_model, sim.mj_data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
pre_pos = np.asarray(sim.get_body_positions(FLY))[0].copy()
print(f"checkpoint at sim_t={ckpt_t:.3f} pos={pre_pos.round(3).tolist()} nstate={nstate}")
ckpt = {"sim_time": ckpt_t, "state_size": int(nstate), "provenance": PROV, "seed": SEED}
(OUT / "checkpoint_meta.json").write_text(json.dumps(ckpt, indent=2), encoding="utf-8")
np.save(OUT / "checkpoint_state.npy", state)
del sim, ctrl, fly, brain, motor, dec, rt, fx, enc, loom
import gc; gc.collect()

# ---- phase 2: reload + fresh runtime + lifecycle ----
sim2, ctrl2, fly2 = build_world()
brain2, motor2, dec2, rt2, fx2, enc2, loom2 = make_pipeline(SEED)
mujoco.mj_setState(sim2.mj_model, sim2.mj_data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
mujoco.mj_forward(sim2.mj_model, sim2.mj_data)
load_pos = np.asarray(sim2.get_body_positions(FLY))[0].copy()
load_ok = bool(np.isfinite(load_pos).all())
print(f"reloaded pos={load_pos.round(3).tolist()} load_ok={load_ok}")
ok2 = settle_and_activate(sim2, ctrl2, brain2, dec2, rt2, fx2, nd)
res = run_active(sim2, ctrl2, brain2, motor2, dec2, rt2, fx2, enc2, loom2, POST_TICKS)
end_pos = np.asarray(sim2.get_body_positions(FLY))[0].copy()
disp = float(np.linalg.norm(end_pos - load_pos))
print(f"post-restore: nan={res['nan']} inf={res['inf']} timing_inv={res['timing_inv']} "
      f"worst_below={res['worst_below']} disp={disp:.4f} armed={ok2}")

checks = {
    "load_succeeds": load_ok,
    "no_nan": res["nan"] == 0,
    "no_inf": res["inf"] == 0,
    "no_fatal_fall": res["worst_below"] < FALL_SUSTAIN,
    "lifecycle_correct": bool(ok1 and ok2 and rt2.tick() > rt2.startup_settle_ticks),
    "pipeline_resumes": res["timing_inv"] == 0,
    "body_world_operate": disp > 0,
}
PASS = all(checks.values())
print("\n================ 7C VERDICT ================")
for k, v in checks.items(): print(f"  {k:22s} {v}")
print(f"  RESTART_PASS = {PASS}")
(OUT / "step7c_restart.json").write_text(json.dumps(
    {"seed": SEED, "pre_s": PRE_S, "post_s": POST_S, "checks": checks, "pass": bool(PASS),
     "ckpt_time": ckpt_t, "displacement_after_restore_mm": round(disp, 4)}, indent=2), encoding="utf-8")
print(f"saved -> {OUT / 'step7c_restart.json'}")
