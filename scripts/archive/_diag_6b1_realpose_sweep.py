"""At the REAL onset pose (walking fly, after 6s), sweep target distance/bearing and check
whether ANY placement gives onset-nominal (te in envelope, |leftness|>=0.8, correct side).
This tests the 'no valid 300ms corridor' question directly, using the real walking pose."""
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
from brain import Brain
from motor import MotorDecoder
from steering_v2 import V2SteeringDecoder
from body_multirate import MultiRateBody
import mujoco
FLY="my_fly"
VEC=json.loads((ROOT/"config"/"vision_encoder_v1.json").read_text(encoding="utf-8"))
FEAT=VEC["features"]; GATE=VEC["target_encoder"]["small_object_gate"]; TE=VEC["target_encoder"]
ENV=TE["operating_envelope"]; ENV_MIN=float(ENV["total_evidence"]["nominal_min"]); ENV_MAX=float(ENV["total_evidence"]["nominal_max"])
MINL=float(ENV["min_abs_leftness"])
CENTROIDS=config.LOGS_DIR/"step6a0"/"ommatidia_centroids.npy"
DEC=json.loads((ROOT/"config"/"steering_decoder_v2.json").read_text(encoding="utf-8"))
POP=json.loads((ROOT/"config"/"steering_population_v2.json").read_text(encoding="utf-8"))
CAL=config.load_motor_calibration()
def mfx(): return RetinalFeatureExtractor(np.load(CENTROIDS),VEC["retina"]["fovea_col_L"],VEC["retina"]["fovea_col_R"],dark_thresh=FEAT["dark_thresh"],contrast_norm=FEAT["contrast_norm"],motion_floor=FEAT["motion_floor"],motion_norm=FEAT["motion_norm"])
def menc(): return TargetEncoder(injection_cap=TE["injection_cap"],gate_too_small=GATE["too_small"],gate_full_lo=GATE["full_lo"],gate_full_hi=GATE["full_hi"],gate_too_large=GATE["too_large"],lateral_sharpness=TE["lateral_sharpness"])
def lum(s): return np.asarray(s.get_ommatidia_readouts(FLY),dtype=np.float64).sum(-1)
def build():
    fly=make_locomotion_fly(name=FLY,add_adhesion=True,colorize=True); fly.add_vision()
    w=FlatGroundWorld(); w.add_fly(fly,[0,0,0.8],Rotation3D("quat",[1,0,0,0]),bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,add_ground_contact_sensors=False)
    w.mjcf_root.worldbody.add_geom(name="target",type=mujoco.mjtGeom.mjGEOM_SPHERE,size=[0.08],pos=[0,0,-10],rgba=[0,0,0,1],group=0,contype=0,conaffinity=0)
    s=Simulation(w,timestep=config.PHYSICS_DT); s.reset(); s.warmup()
    for _ in range(200): s.step()
    return s,fly
PHYS_PER_TICK=int(round(config.BRAIN_DT/config.PHYSICS_DT)); DECIM=int(DEC["decimation"])
sim,fly=build()
brain=Brain(seed=1000); motor=MotorDecoder(brain,calibration=CAL); decd=V2SteeringDecoder(brain,motor,POP,DEC)
ctrl=HybridTurningController(timestep=config.PHYSICS_DT,preprogrammed_steps=PreprogrammedSteps(),output_dof_order=fly.get_actuated_jointdofs_order("position"))
gid=mujoco.mj_name2id(sim.mj_model,mujoco.mjtObj.mjOBJ_GEOM,"target")
neutral={"forward":0.0,"reverse":0.0,"turn":0.0,"escape":False}; nd=MultiRateBody._command_to_descending(neutral)
act=None
def phys(desc):
    global act
    for i in range(PHYS_PER_TICK):
        if i%DECIM==0:
            obs=HybridControllerObservation.from_sim(sim,FLY); act=ctrl.step(desc,obs)
        apply_locomotion_action(sim,FLY,act); sim.step()
# settle 5s + 1s baseline + 1s active pre (walking), target absent
brain=Brain(seed=1000); motor=MotorDecoder(brain,calibration=CAL); decd=V2SteeringDecoder(brain,motor,POP,DEC)
for _ in range(250):
    fired=brain.step(); decd.update(fired); phys(nd)
for _ in range(100):
    fired=brain.step(); decd.update(fired); cmd=decd.decode(); phys(MultiRateBody._command_to_descending(cmd))
# NOW measure the real onset eye pose
cams=np.asarray(sim.mj_data.cam_xpos[:2]); em=cams.mean(axis=0)
q=np.asarray(sim.get_body_rotations(FLY))[0]; w_,x_,y_,z_=q; yaw=math.atan2(2*(w_*z_+x_*y_),1-2*(y_*y_+z_*z_))
print(f"REAL onset pose: eye_mid={np.round(em,4)} yaw={math.degrees(yaw):+.2f}deg (settled nominal eye_mid≈[0.815,0,1.040])")
fx=mfx(); enc=menc()
# sweep distances/bearings, fresh baseline each time (target absent baseline)
for d in (0.5,0.6,0.75,0.9,1.05,1.2,1.5):
    row=[]
    for brg in (10,20,30,40):
        b=math.radians(brg)
        # place target relative to REAL eye mid + yaw heading, LEFT side
        c,s=math.cos(yaw),math.sin(yaw); ox,oy=d*math.cos(b),d*math.sin(b)
        tp=np.array([em[0]+c*ox-s*oy, em[1]+s*ox+c*oy, em[2]])
        sim.mj_model.geom_pos[gid]=[0,0,-10]; sim.mj_data.geom_xpos[gid]=[0,0,-10]; sim.step()
        fx=mfx(); enc=menc(); fx.set_baseline(lum(sim)); fx.step(lum(sim))
        sim.mj_model.geom_pos[gid]=tp; sim.mj_data.geom_xpos[gid]=tp; sim.step()
        f=fx.step(lum(sim)); o=enc.step(f)
        te=float(o["total_evidence"]); lf=float(o["leftness"])
        ok = ENV_MIN<=te<=ENV_MAX and abs(lf)>=MINL
        row.append(f"b{brg}:{te:.2f}/{lf:+.2f}{'*' if ok else ''}")
    print(f"  d={d:.2f}: "+ " ".join(row))
print("(* = onset-nominal)")
