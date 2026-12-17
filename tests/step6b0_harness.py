"""Step 6B0 - closed-loop harness / timing sanity.

ONE sim hosting BOTH the locomotion body (frozen controller stack) AND the eye vision,
with the visual target as a WORLD-BODY geom so the fly's own motion changes the retinal
image (true closed loop). Runs the frozen per-brain-tick order and logs timestamps to
verify causality / cadence alignment. Does NOT test behavior.

Frozen stack (read-only): vision_encoder_v1, steering_decoder_v2, behavior_runtime_v1.1,
MotorDecoder calibration, body/controller stack.
World position is used ONLY for ground-truth logging, never in the control chain.
"""
from __future__ import annotations
import sys, json, time, subprocess, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
import config
from flygym import Simulation
from flygym.compose import FlatGroundWorld
from flygym.anatomy import ContactBodiesPreset
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import (
    HybridTurningController, LocomotionAction, PreprogrammedSteps,
    apply_locomotion_action, HybridControllerObservation, make_locomotion_fly)

from brain import Brain
from motor import MotorDecoder
from steering_v2 import V2SteeringDecoder
from behavior_runtime import BehaviorRuntime, load_runtime_config
from vision.retinal_features import RetinalFeatureExtractor
from vision.target_encoder import TargetEncoder
from body_multirate import MultiRateBody

FLY = "my_fly"
OUT = ROOT / "logs" / "step6b0"; OUT.mkdir(parents=True, exist_ok=True)

VEC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text(encoding="utf-8"))
assert VEC["status"] == "final_frozen" and VEC["final_frozen"] is True
RT_CFG = load_runtime_config(); assert RT_CFG["final_frozen"] is True
POP = json.loads((ROOT / "config" / "steering_population_v2.json").read_text(encoding="utf-8"))
DEC = json.loads((ROOT / "config" / "steering_decoder_v2.json").read_text(encoding="utf-8").replace("\r",""))
CAL = config.load_motor_calibration()
FEAT = VEC["features"]; GATE = VEC["target_encoder"]["small_object_gate"]; TE = VEC["target_encoder"]
ENV = TE["operating_envelope"]
ENV_MIN = float(ENV["total_evidence"]["nominal_min"]); ENV_MAX = float(ENV["total_evidence"]["nominal_max"])
MIN_LEFT = float(ENV["min_abs_leftness"])
CENTROIDS = config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy"

BRAIN_DT = config.BRAIN_DT
DECIM = int(DEC["decimation"])                              # 10 (control 1 kHz)
PHYS_PER_TICK = int(round(BRAIN_DT / config.PHYSICS_DT))    # 200
assert abs(DEC["brain_dt_ms"]/1000.0 - BRAIN_DT) < 1e-9, "brain dt mismatch vs frozen decoder"
assert abs(DEC["control_dt_ms"]/1000.0 - DECIM*config.PHYSICS_DT) < 1e-12, "control cadence mismatch"

PROV = {
    "git": subprocess.run(["git","rev-parse","--short","HEAD"], cwd=ROOT,
                          capture_output=True, text=True).stdout.strip(),
    "vision_sha": hashlib.sha256((ROOT/"config/vision_encoder_v1.json").read_bytes()).hexdigest()[:16],
    "steering_sha": hashlib.sha256((ROOT/"config/steering_decoder_v2.json").read_bytes()).hexdigest()[:16],
    "runtime_sha": hashlib.sha256((ROOT/"config/behavior_runtime_v1.1.json").read_bytes()).hexdigest()[:16],
    "motor_cal_sha": hashlib.sha256((ROOT/"config/calibration/motor_calibration.json").read_bytes()).hexdigest()[:16],
}
print("Step 6B0 closed-loop harness / timing sanity")
print(f"provenance git={PROV['git']} vis={PROV['vision_sha']} steer={PROV['steering_sha']} rt={PROV['runtime_sha']}")


def build_world(target_pos=None, target_size=0.1):
    fly = make_locomotion_fly(name=FLY, add_adhesion=True, colorize=True)
    fly.add_vision()
    world = FlatGroundWorld()
    world.add_fly(fly, [0, 0, 0.8], Rotation3D("quat", [1, 0, 0, 0]),
                  bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
                  add_ground_contact_sensors=False)
    if target_pos is not None:
        import mujoco
        world.mjcf_root.worldbody.add_geom(
            name="target", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[target_size],
            pos=list(target_pos), rgba=[0, 0, 0, 1], group=0, contype=0, conaffinity=0)
    sim = Simulation(world, timestep=config.PHYSICS_DT)
    sim.reset(); sim.warmup()
    dof_order = fly.get_actuated_jointdofs_order("position")
    ctrl = HybridTurningController(timestep=config.PHYSICS_DT,
                                   preprogrammed_steps=PreprogrammedSteps(),
                                   output_dof_order=dof_order)
    return sim, ctrl, fly


def make_fx_enc():
    cents = np.load(CENTROIDS)
    fx = RetinalFeatureExtractor(cents, VEC["retina"]["fovea_col_L"], VEC["retina"]["fovea_col_R"],
                                 dark_thresh=FEAT["dark_thresh"], contrast_norm=FEAT["contrast_norm"],
                                 motion_floor=FEAT["motion_floor"], motion_norm=FEAT["motion_norm"])
    enc = TargetEncoder(injection_cap=TE["injection_cap"], gate_too_small=GATE["too_small"],
                        gate_full_lo=GATE["full_lo"], gate_full_hi=GATE["full_hi"],
                        gate_too_large=GATE["too_large"], lateral_sharpness=TE["lateral_sharpness"])
    return fx, enc


def lum(sim):
    return np.asarray(sim.get_ommatidia_readouts(FLY), dtype=np.float64).sum(axis=-1)


def eye_mid(sim):
    return sim.mj_data.cam_xpos[:2].mean(axis=0).copy()


# ---------------------------------------------------------------- run
N_TICKS = int(6.0 / BRAIN_DT)
FALL_Z = 0.2                                   # mm; frozen body convention (step55a_reference)
# target placement: relative to the eye midpoint + forward + LATERAL offset.
# (from 6B0 visibility probe: +y -> LEFT eye, -y -> RIGHT eye; forward gap ~|offset|<0.2)
FWD, LAT = 0.35, 0.30

# baseline for the appearance encoder = empty scene of the SAME world geometry
sim0, _, _ = build_world(target_pos=None)
baseline_lum = lum(sim0)
_tmp_mid = eye_mid(sim0)
del sim0

target_pos = [float(_tmp_mid[0] + FWD), float(_tmp_mid[1] + LAT), float(_tmp_mid[2])]
sim, ctrl, fly = build_world(target_pos=target_pos)
brain = Brain(seed=0)
motor = MotorDecoder(brain, calibration=CAL)
dec = V2SteeringDecoder(brain, motor, POP, DEC)
rt = BehaviorRuntime(RT_CFG)
fx, enc = make_fx_enc()
fx.set_baseline(baseline_lum)

log = []
timing_inv = 0; nan_count = 0; dup_frame = 0
prev_sim_t = -1.0; prev_frame_id = -1; frame_id = 0
armed_transition = None
enc_first = None

# --- NEURAL_SETTLE phase: brain settles AND the body/world keeps advancing ---
# Behavior outputs are NOT applied (neutral standing hold); the fly stands/settles on
# its legs. Vision runs but its injection is not yet part of an ACTIVE control loop.
neutral = {"forward": 0.0, "reverse": 0.0, "turn": 0.0, "escape": False}
neutral_desc = MultiRateBody._command_to_descending(neutral)
for _ in range(rt.startup_settle_ticks):
    fired = brain.step()
    dec.update(fired)
    rt.apply(dec.decode())          # logged/suppressed, not applied
    for ps_i in range(PHYS_PER_TICK):
        if ps_i % DECIM == 0:
            obs = HybridControllerObservation.from_sim(sim, FLY)
            act = ctrl.step(neutral_desc, obs)
        apply_locomotion_action(sim, FLY, act)
        sim.step()
    rt.step()
assert rt.armed, "runtime must be armed after the settle window"

# locate thorax index for height logging (same convention as MultiRateBody.get_thorax)
from flygym.anatomy import BodySegment
THORAX_IDX = list(fly.get_bodysegs_order()).index(BodySegment("c_thorax")) \
    if hasattr(fly, "get_bodysegs_order") else 0

def thorax_z():
    bp = np.asarray(sim.get_body_positions(FLY))
    return float(bp[THORAX_IDX][2])

t_start = time.perf_counter()
for k in range(N_TICKS):
    # 1. read retina from CURRENT world state
    frame_id += 1
    retina_ts = float(sim.time)
    l = lum(sim)
    # 2. Vision Encoder V1
    feats = fx.step(l)
    out = enc.step(feats)
    if enc_first is None:
        enc_first = {"total_evidence": float(out["total_evidence"]), "leftness": float(out["leftness"]),
                     "injection_v_L": float(out["injection_v_L"]), "injection_v_R": float(out["injection_v_R"])}
    # 3. injection -> MaleCNS
    il = brain.sensory.get("LC10a_L"); ir = brain.sensory.get("LC10a_R")
    packs = []
    if out["injection_v_L"] > 0 and len(il): packs.append((il, float(out["injection_v_L"])))
    if out["injection_v_R"] > 0 and len(ir): packs.append((ir, float(out["injection_v_R"])))
    # 4-5. MaleCNS + steering
    fired = brain.step(packs or None)
    dec.update(fired)
    cmd = dec.decode()
    # 6-7. Behavior Runtime arming + motor target
    gated = rt.apply(cmd)
    if armed_transition is None and rt.armed:
        armed_transition = rt.tick()
    # 8. advance physics 20 ms (controller @1 kHz)
    descending = MultiRateBody._command_to_descending(gated)
    for ps_i in range(PHYS_PER_TICK):
        if ps_i % DECIM == 0:
            obs = HybridControllerObservation.from_sim(sim, FLY)
            act = ctrl.step(descending, obs)
        apply_locomotion_action(sim, FLY, act)
        sim.step()
    rt.step()

    bp = np.asarray(sim.get_body_positions(FLY))
    if not np.isfinite(bp).all():
        nan_count += 1
    if sim.time <= prev_sim_t:
        timing_inv += 1
    if frame_id == prev_frame_id:
        dup_frame += 1
    prev_sim_t = sim.time; prev_frame_id = frame_id
    log.append({"brain_tick": k, "sim_time": float(sim.time),
                "thorax_z": thorax_z(),
                "total_evidence": float(out["total_evidence"]), "leftness": float(out["leftness"]),
                "turn": float(cmd["turn"]), "escape": bool(cmd["escape"])})

wall = time.perf_counter() - t_start
print(f"ran {N_TICKS} ticks = {N_TICKS*BRAIN_DT:.1f}s sim; wall={wall:.1f}s")
print(f"timing_inversions={timing_inv} duplicated_vision_frame={dup_frame} nan_count={nan_count} "
      f"armed_transition_tick={armed_transition}")
print(f"sim_time_end={log[-1]['sim_time']:.3f} thorax_z_end={log[-1]['thorax_z']:.3f}")
print(f"encoder first-ACTIVE-frame: {enc_first}")
zs = [r["thorax_z"] for r in log]
print(f"thorax_z range [{min(zs):.3f},{max(zs):.3f}]  fall(z<{FALL_Z})={min(zs)<FALL_Z}")

PASS = (timing_inv == 0 and dup_frame == 0 and nan_count == 0
        and armed_transition == rt.startup_settle_ticks and min(zs) >= FALL_Z)
print(f"\n6B0 TIMING_SANITY_PASS={PASS}")
(OUT/"step6b0_harness.json").write_text(json.dumps({
    "provenance": PROV, "n_ticks": N_TICKS, "timing_inversions": timing_inv,
    "duplicated_vision_frame": dup_frame, "nan_count": nan_count,
    "armed_transition_tick": armed_transition, "sim_time_end": log[-1]["sim_time"],
    "thorax_z_min": min(zs), "thorax_z_max": max(zs), "encoder_first_frame": enc_first,
    "envelope": {"nominal_min": ENV_MIN, "nominal_max": ENV_MAX, "min_abs_leftness": MIN_LEFT},
    "pass": bool(PASS)}, indent=2), encoding="utf-8")
print(f"saved -> {OUT/'step6b0_harness.json'}")
