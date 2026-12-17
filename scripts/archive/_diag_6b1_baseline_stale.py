"""Is the ABSENT-phase te>0 caused by STALE BASELINE (scene drift as the fly walks)
or by genuine dark structure (legs/ground) in the fovea?
Run the 6B1 pre-onset sequence and compare:
  (a) baseline captured once early (harness behaviour)  -> te_absent
  (b) baseline re-captured right before measuring        -> te_absent_fresh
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
from flygym_demo.complex_terrain import make_locomotion_fly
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
CENTROIDS=config.LOGS_DIR/"step6a0"/"ommatidia_centroids.npy"
DEC=json.loads((ROOT/"config"/"steering_decoder_v2.json").read_text(encoding="utf-8"))
POP=json.loads((ROOT/"config"/"steering_population_v2.json").read_text(encoding="utf-8"))
CAL=config.load_motor_calibration()
def make_fx():
    return RetinalFeatureExtractor(np.load(CENTROIDS),VEC["retina"]["fovea_col_L"],VEC["retina"]["fovea_col_R"],
        dark_thresh=FEAT["dark_thresh"],contrast_norm=FEAT["contrast_norm"],motion_floor=FEAT["motion_floor"],motion_norm=FEAT["motion_norm"])
def make_enc():
    return TargetEncoder(injection_cap=TE["injection_cap"],gate_too_small=GATE["too_small"],gate_full_lo=GATE["full_lo"],gate_full_hi=GATE["full_hi"],gate_too_large=GATE["too_large"],lateral_sharpness=TE["lateral_sharpness"])
def lum(s): return np.asarray(s.get_ommatidia_readouts(FLY),dtype=np.float64).sum(-1)
def build():
    fly=make_locomotion_fly(name=FLY,add_adhesion=True,colorize=True); fly.add_vision()
    w=FlatGroundWorld(); w.add_fly(fly,[0,0,0.8],Rotation3D("quat",[1,0,0,0]),
        bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,add_ground_contact_sensors=False)
    w.mjcf_root.worldbody.add_geom(name="target",type=mujoco.mjtGeom.mjGEOM_SPHERE,size=[0.08],
        pos=[0,0,-10],rgba=[0,0,0,1],group=0,contype=0,conaffinity=0)
    s=Simulation(w,timestep=config.PHYSICS_DT); s.reset(); s.warmup()
    for _ in range(200): s.step()
    return s,fly

sim0,_=build(); base0=lum(sim0); del sim0
sim,fly=build()
brain=Brain(seed=1000); motor=MotorDecoder(brain,calibration=CAL)
dec=V2SteeringDecoder(brain,motor,POP,DEC)
fx=make_fx(); enc=make_enc(); fx.set_baseline(base0)
PHYS_PER_TICK=int(round(config.BRAIN_DT/config.PHYSICS_DT)); DECIM=int(DEC["decimation"])
from flygym_demo.complex_terrain import (
    HybridTurningController, PreprogrammedSteps,
    apply_locomotion_action, HybridControllerObservation, make_locomotion_fly)
ctrl=HybridTurningController(timestep=config.PHYSICS_DT, preprogrammed_steps=PreprogrammedSteps(), output_dof_order=fly.get_actuated_jointdofs_order("position"))
neutral={"forward":0.0,"reverse":0.0,"turn":0.0,"escape":False}
nd=MultiRateBody._command_to_descending(neutral)
act=None
def phys(desc):
    global act
    for i in range(PHYS_PER_TICK):
        if i%DECIM==0:
            obs=HybridControllerObservation.from_sim(sim,FLY); act=ctrl.step(desc,obs)
        apply_locomotion_action(sim,FLY,act); sim.step()
# settle 5s neutral
for _ in range(250):
    fired=brain.step(); dec.update(fired); phys(nd)
# baseline calibration 1s + active pre 1s with normal decode, target absent
for _ in range(100):
    fired=brain.step(); dec.update(fired); cmd=dec.decode(); phys(MultiRateBody._command_to_descending(cmd))
def measure(desc, n=15, reset=False):
    if reset:
        global fx, enc
        fx = make_fx(); enc = make_enc(); fx.set_baseline(lum(sim))
    ts=[]
    for _ in range(n):
        l=lum(sim); f=fx.step(l); o=enc.step(f); ts.append(float(o["total_evidence"]))
        fired=brain.step(); dec.update(fired); cmd=dec.decode(); phys(desc(fired) if callable(desc) else desc)
    return ts

print("TARGET ABSENT, three conditions:")
t1 = measure(lambda fired: MultiRateBody._command_to_descending(neutral), 15, reset=False)
print(f"  1. walking, STALE baseline : te mean={np.mean(t1):.3f} max={np.max(t1):.3f} {[round(x,2) for x in t1]}")
t2 = measure(lambda fired: MultiRateBody._command_to_descending(neutral), 15, reset=True)
print(f"  2. walking, FRESH baseline : te mean={np.mean(t2):.3f} max={np.max(t2):.3f} {[round(x,2) for x in t2]}")
# 3. standing still: neutral hold + fresh baseline
t3 = measure(lambda fired: nd, 15, reset=True)
print(f"  3. STANDING, FRESH baseline: te mean={np.mean(t3):.3f} max={np.max(t3):.3f} {[round(x,2) for x in t3]}")
