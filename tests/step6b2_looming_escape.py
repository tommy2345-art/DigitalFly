"""Step 6B2 harness - embodied external looming -> ESCAPE -> RECOVERY -> NORMAL.

Single closed loop:
  WORLD -> RETINA -> Vision Encoder V1 -> MaleCNS -> Steering V2 / Escape
        -> Behavior Runtime v1.1 -> BODY -> WORLD

6B2 focus: under NATURAL locomotion, can an EXTERNAL rapid looming still be individually
identified by the frozen V1 visual pathway and CAUSALLY trigger escape+recovery?

Frozen components are NOT modified. No environment controller. The external looming object
is placed ONCE at onset from the real eye midpoint + optical axis, then follows a pre-fixed
world trajectory (6A2 rapid_loom schedule) that does NOT follow the fly.

Run controls (env):
  STEP6B2_SMOKE=1            -> 1 seed, 1 side, report-only
  STEP6B2_ONLY="L" / "R"     -> restrict side(s)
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
assert VEC["status"] == "final_frozen" and VEC["final_frozen"] is True
RT_CFG = load_runtime_config(); assert RT_CFG["final_frozen"] is True
POP = json.loads((ROOT / "config" / "steering_population_v2.json").read_text(encoding="utf-8"))
DEC = json.loads((ROOT / "config" / "steering_decoder_v2.json").read_text(encoding="utf-8").replace("\r", ""))
CAL = config.load_motor_calibration()
FEAT = VEC["features"]; GATE = VEC["target_encoder"]["small_object_gate"]; TE = VEC["target_encoder"]
LE = VEC["looming_encoder"]
LE_A_FLOOR = float(LE["area_floor"]); LE_R0 = float(LE["expansion_rate_noise_floor_R0"])
LE_R_HI = float(LE["rapid_reference_rate_R_hi"]); LE_CAP = float(LE["injection_v_cap"])
CENTROIDS = config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy"

BRAIN_DT = config.BRAIN_DT
DECIM = int(DEC["decimation"]); PHYS_PER_TICK = int(round(BRAIN_DT / config.PHYSICS_DT))
assert abs(DEC["brain_dt_ms"] / 1000.0 - BRAIN_DT) < 1e-9

SETTLE_S = float(RT_CFG["lifecycle"]["startup_settle_s"])
BASELINE_S = 1.0
ACTIVE_PRE_S = 1.0                    # 1 s natural locomotion, NO external object
POST_S = 2.5                          # observe escape -> recovery -> normal
TOL = 1e-6
RATE_WINDOW = int(config.RATE_WINDOW_STEPS)   # 5 ticks = 100 ms
FALL_Z = 0.2
SEEDS = [1000, 1001, 1002]
SIDES = ("L", "R")
# 6A2 rapid_loom: object radius 0.10, black; along eye axis 0.75 -> 0.30 mm over 6 frames
OBJ_R = 0.10
RAPID_START, RAPID_END, RAPID_FRAMES = 0.75, 0.30, 6

OUT = ROOT / "logs" / "step6b2"; OUT.mkdir(parents=True, exist_ok=True)
PROV = {
    "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True).stdout.strip(),
    "vision_sha": hashlib.sha256((ROOT / "config/vision_encoder_v1.json").read_bytes()).hexdigest()[:16],
    "steering_sha": hashlib.sha256((ROOT / "config/steering_decoder_v2.json").read_bytes()).hexdigest()[:16],
    "runtime_sha": hashlib.sha256((ROOT / "config/behavior_runtime_v1.1.json").read_bytes()).hexdigest()[:16],
}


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


def build_world(target_pos=None, target_size=OBJ_R):
    fly = make_locomotion_fly(name=FLY, add_adhesion=True, colorize=True)
    fly.add_vision()
    world = FlatGroundWorld()
    world.add_fly(fly, [0, 0, 0.8], Rotation3D("quat", [1, 0, 0, 0]),
                  bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
                  add_ground_contact_sensors=False)
    # target geom ALWAYS added (toggled live via pos=[0,0,-10] when absent)
    world.mjcf_root.worldbody.add_geom(
        name="target", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[target_size],
        pos=[0, 0, -10] if target_pos is None else list(target_pos),
        rgba=[0, 0, 0, 1], group=0, contype=0, conaffinity=0)
    sim = Simulation(world, timestep=config.PHYSICS_DT); sim.reset(); sim.warmup()
    ctrl = HybridTurningController(timestep=config.PHYSICS_DT, preprogrammed_steps=PreprogrammedSteps(),
                                   output_dof_order=fly.get_actuated_jointdofs_order("position"))
    return sim, ctrl, fly


def run_trial(side, seed):
    sim, ctrl, fly = build_world(target_pos=None)
    gid = mujoco.mj_name2id(sim.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "target")
    brain = Brain(seed=seed); motor = MotorDecoder(brain, calibration=CAL)
    dec = V2SteeringDecoder(brain, motor, POP, DEC)
    rt = BehaviorRuntime(RT_CFG)
    fx, enc = make_fx_enc()
    # one-shot pre-stimulus reference (target absent) -> appearance channel (unchanged V1)
    fx.set_baseline(lum(sim)); fx.step(lum(sim))
    loom = LoomingEncoder(a_floor=LE_A_FLOOR, r0=LE_R0, r_hi=LE_R_HI, vision_dt=BRAIN_DT, injection_cap=LE_CAP)

    neutral = {"forward": 0.0, "reverse": 0.0, "turn": 0.0, "escape": False}
    neutral_desc = MultiRateBody._command_to_descending(neutral)

    def set_tgt(gp):
        p = [0, 0, -10] if gp is None else list(gp)
        sim.mj_model.geom_pos[gid] = p; sim.mj_data.geom_xpos[gid] = p; sim.step()

    def real_eye_mid_axis():
        cams = np.asarray(sim.mj_data.cam_xpos[:2]); em = cams.mean(axis=0)
        q = np.asarray(sim.get_body_rotations(FLY))[0]; w, x, y, z = q
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        return em, fwd, yaw

    # ---- settle (outputs suppressed) ----
    for _ in range(rt.startup_settle_ticks):
        fired = brain.step(); dec.update(fired); rt.apply(dec.decode())
        for ps_i in range(PHYS_PER_TICK):
            if ps_i % DECIM == 0:
                obs = HybridControllerObservation.from_sim(sim, FLY); act = ctrl.step(neutral_desc, obs)
            apply_locomotion_action(sim, FLY, act); sim.step()
        rt.step()
    assert rt.armed

    # ---- baseline calib + ACTIVE pre (natural locomotion, NO object) ----
    pre_ticks = int((BASELINE_S + ACTIVE_PRE_S) / BRAIN_DT)
    onset_tick = rt.tick() + pre_ticks                 # looming onset = first ACTIVE_PRE tick end
    pre_trace = []
    for _ in range(pre_ticks):
        set_tgt(None)
        l = lum(sim); feats = fx.step(l); out = enc.step(feats)
        areas = [float(feats["eyes"][0].object_area), float(feats["eyes"][1].object_area)]
        lo = loom.step(areas)
        packs = []
        il10 = brain.sensory.get("LC10a_L"); ir10 = brain.sensory.get("LC10a_R")
        if out["injection_v_L"] > 0 and len(il10): packs.append((il10, float(out["injection_v_L"])))
        if out["injection_v_R"] > 0 and len(ir10): packs.append((ir10, float(out["injection_v_R"])))
        for base in ("LC4", "LPLC2"):
            bl = brain.sensory.get(f"{base}_L"); br = brain.sensory.get(f"{base}_R")
            if lo["injection_v_L"] > 0 and len(bl): packs.append((bl, float(lo["injection_v_L"])))
            if lo["injection_v_R"] > 0 and len(br): packs.append((br, float(lo["injection_v_R"])))
        fired = brain.step(packs or None); dec.update(fired); gated = rt.apply(dec.decode())
        desc = MultiRateBody._command_to_descending(gated)
        for ps_i in range(PHYS_PER_TICK):
            if ps_i % DECIM == 0:
                obs = HybridControllerObservation.from_sim(sim, FLY); act = ctrl.step(desc, obs)
            apply_locomotion_action(sim, FLY, act); sim.step()
        rt.step()
        pre_trace.append({"loom_strength": max(float(lo["loom_strength_L"]), float(lo["loom_strength_R"])),
                          "escape": bool(gated["escape"])})

    # ---- one-shot placement at real onset pose + pre-fixed world trajectory ----
    em, fwd, yaw = real_eye_mid_axis()
    post_ticks = int(POST_S / BRAIN_DT)
    trace = []

    def looming_pos_at(u):
        """u = ticks since onset. 6A2 rapid_loom: eye-axis distance 0.75->0.30 over 6 frames."""
        if u < 0:
            return None
        fr = min(u, RAPID_FRAMES - 1)
        frac = fr / max(RAPID_FRAMES - 1, 1)
        dist = RAPID_START + (RAPID_END - RAPID_START) * frac
        # world-fixed direction: +forward (of the onset heading); side sign on lateral axis
        side_sign = +1.0 if side == "L" else -1.0
        # lateral eye axis in world (perpendicular to forward, in horizontal plane)
        lat = np.array([-math.sin(yaw), math.cos(yaw), 0.0]) * side_sign
        # a slightly off-axis approach so it lands on one eye's field
        return em + fwd * dist + lat * 0.05

    for u in range(post_ticks):
        gp = looming_pos_at(u)
        set_tgt(None if gp is None else gp)
        l = lum(sim); feats = fx.step(l); out = enc.step(feats)
        areas = [float(feats["eyes"][0].object_area), float(feats["eyes"][1].object_area)]
        lo = loom.step(areas)
        # inject BOTH the target channel (LC10a) and the looming channel (LC4/LPLC2)
        packs = []
        il10 = brain.sensory.get("LC10a_L"); ir10 = brain.sensory.get("LC10a_R")
        if out["injection_v_L"] > 0 and len(il10): packs.append((il10, float(out["injection_v_L"])))
        if out["injection_v_R"] > 0 and len(ir10): packs.append((ir10, float(out["injection_v_R"])))
        for base in ("LC4", "LPLC2"):
            bl = brain.sensory.get(f"{base}_L"); br = brain.sensory.get(f"{base}_R")
            if lo["injection_v_L"] > 0 and len(bl): packs.append((bl, float(lo["injection_v_L"])))
            if lo["injection_v_R"] > 0 and len(br): packs.append((br, float(lo["injection_v_R"])))
        fired = brain.step(packs or None); dec.update(fired); gated = rt.apply(dec.decode())
        desc = MultiRateBody._command_to_descending(gated)
        for ps_i in range(PHYS_PER_TICK):
            if ps_i % DECIM == 0:
                obs = HybridControllerObservation.from_sim(sim, FLY); act = ctrl.step(desc, obs)
            apply_locomotion_action(sim, FLY, act); sim.step()
        rt.step()
        bp = np.asarray(sim.get_body_positions(FLY))
        trace.append({
            "brain_tick": rt.tick(), "u": u, "sim_time": float(sim.time),
            "loom_strength": max(float(lo["loom_strength_L"]), float(lo["loom_strength_R"])),
            "loom_L": float(lo["loom_strength_L"]), "loom_R": float(lo["loom_strength_R"]),
            "area_L": areas[0], "area_R": areas[1],
            "total_evidence": float(out["total_evidence"]), "leftness": float(out["leftness"]),
            "escape": bool(gated["escape"]), "turn": float(gated["turn"]),
            "thorax_z": float(bp[0][2]), "nan": bool(not np.isfinite(bp).all()),
        })
    return dict(side=side, seed=seed, onset_tick=onset_tick, trace=trace, pre_trace=pre_trace, em=list(map(float, em)))


def analyze(res):
    tr = res["trace"]
    # PRE window: last RATE_WINDOW ticks before onset. We only logged post-onset; reconstruct pre
    # from the dedicated pre-trace captured in run_trial's pre loop? (logged separately below)
    pre = res.get("pre_trace", [])
    pre_loom = [r["loom_strength"] for r in pre[-RATE_WINDOW:]]
    pre_esc = any(r["escape"] for r in pre[-RATE_WINDOW:])
    post_loom = [r["loom_strength"] for r in tr[:RATE_WINDOW]]
    pre_max = max(pre_loom) if pre_loom else 0.0
    post_max = max(post_loom) if post_loom else 0.0
    PRE_CLEAN = (not pre_esc) and (pre_max < 1.0 - TOL)
    STIM_DISTINCT = (post_max >= 1.0 - TOL) and (post_max > pre_max + TOL)
    # escape trigger AFTER stimulus rise
    esc_idx = next((i for i, r in enumerate(tr) if r["escape"]), None)
    esc_after = esc_idx is not None  # onset is t0; any escape in post window is after onset
    latency = esc_idx
    # recovery: escape de-asserts for a contiguous tail after the last escape
    recov = None
    if esc_idx is not None:
        last_esc = max(i for i, r in enumerate(tr) if r["escape"])
        tail = tr[last_esc + 1:]
        if tail and not any(r["escape"] for r in tail):
            recov = len(tail)
    fall = any(r["thorax_z"] < FALL_Z for r in tr)
    nan = any(r["nan"] for r in tr)
    return dict(side=res["side"], seed=res["seed"],
                PRE_CLEAN=PRE_CLEAN, STIM_DISTINCT=STIM_DISTINCT,
                pre_loom_max=round(pre_max, 3), post_loom_max=round(post_max, 3),
                escape=bool(esc_idx is not None), escape_tick=esc_idx,
                latency_ticks=latency, escape_after_stim=bool(esc_after),
                recovery_ticks=recov, fall=fall, nan=nan)


# ============================================================ RUN
SMOKE = bool(int(os.environ.get("STEP6B2_SMOKE", "0")))
ONLY = os.environ.get("STEP6B2_ONLY", "")
sides = tuple(s for s in SIDES if (not ONLY or s in ONLY))
seeds = SEEDS[:1] if SMOKE else SEEDS
print("Step 6B2 - embodied external looming -> escape -> recovery")
print(f"provenance git={PROV['git']} vis={PROV['vision_sha']} steer={PROV['steering_sha']} rt={PROV['runtime_sha']}")
print(f"sides={sides} seeds={seeds} | obj_r={OBJ_R} rapid {RAPID_START}->{RAPID_END} over {RAPID_FRAMES} frames | pre={ACTIVE_PRE_S}s post={POST_S}s")

results = []
for side in sides:
    for seed in seeds:
        t0 = time.perf_counter()
        res = run_trial(side, seed)
        a = analyze(res)
        a["wall_s"] = round(time.perf_counter() - t0, 2)
        results.append(a)
        # full per-tick trace sidecar
        (OUT / f"step6b2_trace_{side}_{seed}.json").write_text(
            json.dumps({"pre_trace": res["pre_trace"], "trace": res["trace"]}, indent=2), encoding="utf-8")
        print(f"  {side} seed={seed}: PRE_CLEAN={a['PRE_CLEAN']} STIM_DISTINCT={a['STIM_DISTINCT']} "
              f"pre_loom={a['pre_loom_max']} post_loom={a['post_loom_max']} esc={a['escape']} "
              f"lat={a['latency_ticks']} recov={a['recovery_ticks']} fall={a['fall']} nan={a['nan']} ({a['wall_s']}s)")

# ---- three-way classification ----
def passing(a):
    return (a["PRE_CLEAN"] and a["STIM_DISTINCT"] and a["escape"] and a["escape_after_stim"]
            and a["recovery_ticks"] is not None and not a["fall"] and not a["nan"])
def saturated(a):
    return not a["PRE_CLEAN"] or not a["STIM_DISTINCT"]
def control_fail(a):
    return a["PRE_CLEAN"] and a["STIM_DISTINCT"] and (not a["escape"] or a["recovery_ticks"] is None)

if all(passing(a) for a in results):
    CLASS = "EMBODIED_LOOMING_PASS"
elif all(control_fail(a) for a in results) and not any(saturated(a) for a in results):
    CLASS = "EMBODIED_LOOMING_CONTROL_FAIL"
else:
    CLASS = "EMBODIED_LOOMING_NOT_VALIDLY_TESTABLE_IN_V1"

print("\n================ 6B2 VERDICTS ================")
print(f"  n_trials={len(results)}  saturated={sum(saturated(a) for a in results)} "
      f"control_fail={sum(control_fail(a) for a in results)} pass={sum(passing(a) for a in results)}")
print(f"  6B2_CLASS = {CLASS}")
(OUT / "step6b2_results.json").write_text(json.dumps(
    {"provenance": PROV, "sides": list(sides), "seeds": seeds, "class": CLASS, "results": results}, indent=2), encoding="utf-8")
print(f"saved -> {OUT / 'step6b2_results.json'}")
