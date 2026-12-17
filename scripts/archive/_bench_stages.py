"""Micro-benchmark the real per-tick stages in the FULL stack context (no CUDA confusion)."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(r"D:\DigitalFly"); sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"tests"))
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
from behavior_runtime import BehaviorRuntime, load_runtime_config

VEC = json.loads((ROOT/"config/vision_encoder_v1.json").read_text(encoding="utf-8"))
POP = json.loads((ROOT/"config/steering_population_v2.json").read_text(encoding="utf-8"))
DEC = json.loads((ROOT/"config/steering_decoder_v2.json").read_text(encoding="utf-8").replace("\r",""))
CAL = config.load_motor_calibration(); RT=load_runtime_config()
FEAT=VEC["features"]; GATE=VEC["target_encoder"]["small_object_gate"]; TE=VEC["target_encoder"]
DECIM=int(DEC["decimation"]); PPT=int(round(config.BRAIN_DT/config.PHYSICS_DT))
FLY="my_fly"
fly=make_locomotion_fly(name=FLY,add_adhesion=True,colorize=True); fly.add_vision()
world=FlatGroundWorld(); world.add_fly(fly,[0,0,0.8],Rotation3D("quat",[1,0,0,0]),
  bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,add_ground_contact_sensors=False)
sim=Simulation(world,timestep=config.PHYSICS_DT); sim.reset(); sim.warmup()
ctrl=HybridTurningController(timestep=config.PHYSICS_DT,preprogrammed_steps=PreprogrammedSteps(),
  output_dof_order=fly.get_actuated_jointdofs_order("position"))
brain=Brain(seed=4000); motor=MotorDecoder(brain,calibration=CAL); dec=V2SteeringDecoder(brain,motor,POP,DEC)
rt=BehaviorRuntime(RT)
cents=np.load(config.LOGS_DIR/"step6a0"/"ommatidia_centroids.npy")
fx=RetinalFeatureExtractor(cents,VEC["retina"]["fovea_col_L"],VEC["retina"]["fovea_col_R"],
  dark_thresh=FEAT["dark_thresh"],contrast_norm=FEAT["contrast_norm"],
  motion_floor=FEAT["motion_floor"],motion_norm=FEAT["motion_norm"])
enc=TargetEncoder(injection_cap=TE["injection_cap"],gate_too_small=GATE["too_small"],
  gate_full_lo=GATE["full_lo"],gate_full_hi=GATE["full_hi"],gate_too_large=GATE["too_large"],
  lateral_sharpness=TE["lateral_sharpness"])
neutral={"forward":0.,"reverse":0.,"turn":0.,"escape":False}; nd=MultiRateBody._command_to_descending(neutral)
for _ in range(rt.startup_settle_ticks):
    f=brain.step(); dec.update(f); rt.apply(dec.decode())
    for i in range(PPT):
        if i%DECIM==0: obs=HybridControllerObservation.from_sim(sim,FLY); act=ctrl.step(nd,obs)
        apply_locomotion_action(sim,FLY,act); sim.step()
    rt.step()
fx.set_baseline(np.asarray(sim.get_ommatidia_readouts(FLY),dtype=np.float64).sum(-1))

S={"lum":0,"feat":0,"mstep":0,"dec":0,"ctrl_read":0,"ctrl_step":0,"apply":0,"simstep":0,"log":0}
N=60
for _ in range(N):
    t=time.perf_counter(); l=np.asarray(sim.get_ommatidia_readouts(FLY),dtype=np.float64).sum(-1); S["lum"]+=time.perf_counter()-t
    t=time.perf_counter(); fe=fx.step(l); o=enc.step(fe); S["feat"]+=time.perf_counter()-t
    packs=[]; il=brain.sensory.get("LC10a_L"); ir=brain.sensory.get("LC10a_R")
    if o["injection_v_L"]>0 and len(il): packs.append((il,float(o["injection_v_L"])))
    if o["injection_v_R"]>0 and len(ir): packs.append((ir,float(o["injection_v_R"])))
    t=time.perf_counter(); f=brain.step(packs or None); S["mstep"]+=time.perf_counter()-t
    t=time.perf_counter(); dec.update(f); c=dec.decode(); g=rt.apply(c); S["dec"]+=time.perf_counter()-t
    desc=MultiRateBody._command_to_descending(g)
    for i in range(PPT):
        if i%DECIM==0:
            t=time.perf_counter(); obs=HybridControllerObservation.from_sim(sim,FLY); S["ctrl_read"]+=time.perf_counter()-t
            t=time.perf_counter(); act=ctrl.step(desc,obs); S["ctrl_step"]+=time.perf_counter()-t
        t=time.perf_counter(); apply_locomotion_action(sim,FLY,act); S["apply"]+=time.perf_counter()-t
        t=time.perf_counter(); sim.step(); S["simstep"]+=time.perf_counter()-t
    t=time.perf_counter(); bp=np.asarray(sim.get_body_positions(FLY)); S["log"]+=time.perf_counter()-t
    rt.step()
print(f"per-20ms-tick stage means (ms), N={N}:")
tot=0
for k,v in S.items():
    ms=v/N*1000; tot+=ms; print(f"  {k:12s} {ms:8.3f}")
print(f"  {'TOTAL':12s} {tot:8.3f}")
print(f"  realtime_factor ~ {config.BRAIN_DT/(tot/1000):.3f}")
