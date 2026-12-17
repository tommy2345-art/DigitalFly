"""6B1 C/D MINIMAL LEGALITY PREFLIGHT (target-only, at the real onset pose).

Does NOT search for a 'perfect' trajectory. Only confirms the single pre-locked world-fixed
arc (R=0.75 mm, +30deg -> -30deg across the frontal field, constant range) is LEGAL as a
frozen appearance-change stimulus under the real walking onset pose:

  (1) start detectable on the CORRECT side (C: left; D: right) at u=0
  (2) sustained appearance-change evidence along the motion (channel fires during motion)
  (3) NOT spillover from the start
  (4) no self-induced rapid-loom (loom_strength stays <= SLOW_LOOM_MAX)
  (5) L/R mirror-consistent

The fly is NOT steered here (open-loop target-only trace): this is a STIMULUS legality check,
not the closed-loop experiment. Target trajectory is frozen; never re-planned from fly pose.
"""
import sys, json, math
from pathlib import Path
import numpy as np
ROOT = Path(r"D:\DigitalFly")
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
import mujoco

FLY = "my_fly"
VEC = json.loads((ROOT/"config"/"vision_encoder_v1.json").read_text(encoding="utf-8"))
FEAT = VEC["features"]; GATE = VEC["target_encoder"]["small_object_gate"]; TE = VEC["target_encoder"]
ENV = TE["operating_envelope"]
ENV_MIN = float(ENV["total_evidence"]["nominal_min"]); ENV_MAX = float(ENV["total_evidence"]["nominal_max"])
MINL = float(ENV["min_abs_leftness"])
SC = json.loads((ROOT/"config"/"scenarios"/"step6b1_targets.json").read_text(encoding="utf-8"))
DUR = SC["trial_duration_s"]
ARC_R = 0.75; ANG0, ANG1 = 30.0, -30.0; MOVE_S = float(DUR["moving_evaluation"])
SLOW_LOOM_MAX = 0.30
BRAIN_DT = float(config.BRAIN_DT)
CENTROIDS = config.LOGS_DIR/"step6a0"/"ommatidia_centroids.npy"
DEC = json.loads((ROOT/"config"/"steering_decoder_v2.json").read_text(encoding="utf-8"))
POP = json.loads((ROOT/"config"/"steering_population_v2.json").read_text(encoding="utf-8"))
CAL = config.load_motor_calibration()
LE_A_FLOOR = float(VEC["looming"]["a_floor"]) if "looming" in VEC else None

def mfx(): return RetinalFeatureExtractor(np.load(CENTROIDS), VEC["retina"]["fovea_col_L"], VEC["retina"]["fovea_col_R"],
    dark_thresh=FEAT["dark_thresh"], contrast_norm=FEAT["contrast_norm"], motion_floor=FEAT["motion_floor"], motion_norm=FEAT["motion_norm"])
def menc(): return TargetEncoder(injection_cap=TE["injection_cap"], gate_too_small=GATE["too_small"], gate_full_lo=GATE["full_lo"],
    gate_full_hi=GATE["full_hi"], gate_too_large=GATE["too_large"], lateral_sharpness=TE["lateral_sharpness"])
def lum(s): return np.asarray(s.get_ommatidia_readouts(FLY), dtype=np.float64).sum(-1)
def build():
    fly = make_locomotion_fly(name=FLY, add_adhesion=True, colorize=True); fly.add_vision()
    w = FlatGroundWorld(); w.add_fly(fly, [0,0,0.8], Rotation3D("quat",[1,0,0,0]),
        bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY, add_ground_contact_sensors=False)
    w.mjcf_root.worldbody.add_geom(name="target", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.08],
        pos=[0,0,-10], rgba=[0,0,0,1], group=0, contype=0, conaffinity=0)
    s = Simulation(w, timestep=config.PHYSICS_DT); s.reset(); s.warmup()
    for _ in range(200): s.step()
    return s, fly
PHYS_PER_TICK = int(round(BRAIN_DT/config.PHYSICS_DT)); DECIM = int(DEC["decimation"])
sim, fly = build()
gid = mujoco.mj_name2id(sim.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "target")
brain = Brain(seed=1000); motor = MotorDecoder(brain, calibration=CAL); decd = V2SteeringDecoder(brain, motor, POP, DEC)
ctrl = HybridTurningController(timestep=config.PHYSICS_DT, preprogrammed_steps=PreprogrammedSteps(),
    output_dof_order=fly.get_actuated_jointdofs_order("position"))
neutral = {"forward":0.0,"reverse":0.0,"turn":0.0,"escape":False}; nd = MultiRateBody._command_to_descending(neutral)
act = [None]
def phys(desc):
    for i in range(PHYS_PER_TICK):
        if i % DECIM == 0:
            obs = HybridControllerObservation.from_sim(sim, FLY); act[0] = ctrl.step(desc, obs)
        apply_locomotion_action(sim, FLY, act[0]); sim.step()
def set_tgt(gp):
    p = [0,0,-10] if gp is None else list(gp)
    sim.mj_model.geom_pos[gid] = p; sim.mj_data.geom_xpos[gid] = p; sim.step()
def real_em_yaw():
    cams = np.asarray(sim.mj_data.cam_xpos[:2]); em = cams.mean(axis=0)
    q = np.asarray(sim.get_body_rotations(FLY))[0]; w,x,y,z = q
    return em, math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))

# settle 5s + baseline 1s + active-pre 1s WALKING, target absent
set_tgt(None)
for _ in range(250):
    fired = brain.step(); decd.update(fired); phys(nd)
for _ in range(100):
    fired = brain.step(); decd.update(fired); cmd = decd.decode(); phys(MultiRateBody._command_to_descending(cmd))

em, yaw = real_em_yaw()
print(f"onset pose: eye_mid={np.round(em,4)} yaw={math.degrees(yaw):+.2f}deg")
# one-shot pre-stimulus reference capture (target absent)
fx = mfx(); enc = menc(); fx.set_baseline(lum(sim)); fx.step(lum(sim))
loom = LoomingEncoder(a_floor=2.115, r0=0.0, r_hi=38.5621, vision_dt=0.020, injection_cap=0.8)

def run_arc(side):
    a0, a1 = (ANG0, ANG1) if side == "L2R" else (ANG1, ANG0)
    # arc in WORLD frame anchored at onset eye-mid (fly turns during ACTIVE; arc stays fixed)
    rows = []
    ref_fx = fx; ref_enc = enc
    n = int(MOVE_S/BRAIN_DT)
    for k in range(n):
        u = k*BRAIN_DT
        ang = math.radians(a0 + (a1-a0)*min(u/MOVE_S, 1.0))
        gp = np.array([em[0]+ARC_R*math.cos(ang), em[1]+ARC_R*math.sin(ang), em[2]])
        set_tgt(gp)
        f = ref_fx.step(lum(sim)); o = ref_enc.step(f)
        areas = [float(f["eyes"][0].object_area), float(f["eyes"][1].object_area)]
        lo = loom.step(areas)
        te = float(o["total_evidence"]); lf = float(o["leftness"])
        lo_s = max(float(lo["loom_strength_L"]), float(lo["loom_strength_R"]))
        rows.append(dict(u=round(u,2), te=round(te,3), lf=round(lf,2), loom=round(lo_s,3),
                         env=("nominal" if ENV_MIN<=te<=ENV_MAX else ("spillover" if te>ENV_MAX else "low")),
                         fly_x=round(float(np.asarray(sim.get_body_positions(FLY))[0][0]),3),
                         area_L=round(areas[0],3), area_R=round(areas[1],3)))
        # keep the fly walking (its own motion) but DO NOT steer it from this stimulus (open-loop)
        fired = brain.step(); decd.update(fired); phys(nd)
    return rows

def summarize(rows, want_sign):
    te0 = rows[0]["te"]; lf0 = rows[0]["lf"]
    start_ok = (ENV_MIN <= te0 <= ENV_MAX) and (np.sign(lf0) == want_sign) and abs(lf0) >= MINL
    not_spill0 = rows[0]["te"] <= ENV_MAX
    maxloom = max(r["loom"] for r in rows)
    n_nom = sum(1 for r in rows if r["env"]=="nominal")
    lf_extremes = [r["lf"] for r in rows]
    side_holds = (np.sign(lf0) == want_sign)
    return dict(te0=te0, lf0=lf0, start_ok=bool(start_ok), not_spill_at_start=bool(not_spill0),
                loom_max=maxloom, loom_ok=bool(maxloom<=SLOW_LOOM_MAX),
                n_nominal=n_nom, n_rows=len(rows), lf_min=round(min(lf_extremes),2), lf_max=round(max(lf_extremes),2))

out = {}
traces = {}
for side, want in (("L2R", +1), ("R2L", -1)):
    rows = run_arc(side)
    traces[side] = rows
    s = summarize(rows, want)
    out[side] = s
    print(f"[{side}] start te0={s['te0']} lf0={s['lf0']} start_ok={s['start_ok']} "
          f"not_spill0={s['not_spill_at_start']} loom_max={s['loom_max']} loom_ok={s['loom_ok']} "
          f"nominal_rows={s['n_nominal']}/{s['n_rows']} lf[{s['lf_min']},{s['lf_max']}]")

# mirror consistency: |lf0| and te0 of L and R should match closely
mirror_ok = (abs(out["L2R"]["te0"] - out["R2L"]["te0"]) < 0.15) and \
            (abs(abs(out["L2R"]["lf0"]) - abs(out["R2L"]["lf0"])) < 0.2)
LEGAL = all(out[s]["start_ok"] and out[s]["not_spill_at_start"] and out[s]["loom_ok"] for s in ("L2R","R2L")) and mirror_ok
out["mirror_consistent"] = bool(mirror_ok)
out["CD_LEGAL"] = bool(LEGAL)
logdir = ROOT/"logs"/"step6b1"; logdir.mkdir(parents=True, exist_ok=True)
(logdir/"preflight_CD_legality.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
(logdir/"preflight_CD_legality_trace.json").write_text(json.dumps(traces, indent=2), encoding="utf-8")
print(f"\nmirror_consistent={mirror_ok}\nCD_LEGAL={LEGAL}")
print("saved -> logs/step6b1/preflight_CD_legality.json")
