"""Diagnose 6B1: what does the encoder see frame-by-frame with the target ABSENT vs PRESENT,
using the SAME single-sim + parked-target baseline approach the harness uses?"""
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
import mujoco
FLY="my_fly"
VEC=json.loads((ROOT/"config"/"vision_encoder_v1.json").read_text(encoding="utf-8"))
FEAT=VEC["features"]; GATE=VEC["target_encoder"]["small_object_gate"]; TE=VEC["target_encoder"]
CENTROIDS=config.LOGS_DIR/"step6a0"/"ommatidia_centroids.npy"

def build(pos=None,n=200):
    fly=make_locomotion_fly(name=FLY,add_adhesion=True,colorize=True); fly.add_vision()
    w=FlatGroundWorld(); w.add_fly(fly,[0,0,0.8],Rotation3D("quat",[1,0,0,0]),
        bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,add_ground_contact_sensors=False)
    p=[0,0,-10] if pos is None else [float(v) for v in pos]
    w.mjcf_root.worldbody.add_geom(name="target",type=mujoco.mjtGeom.mjGEOM_SPHERE,size=[0.08],
        pos=p,rgba=[0,0,0,1],group=0,contype=0,conaffinity=0)
    s=Simulation(w,timestep=config.PHYSICS_DT); s.reset(); s.warmup()
    for _ in range(n): s.step()
    return s
def lum(s): return np.asarray(s.get_ommatidia_readouts(FLY),dtype=np.float64).sum(-1)
def fxenc():
    fx=RetinalFeatureExtractor(np.load(CENTROIDS),VEC["retina"]["fovea_col_L"],VEC["retina"]["fovea_col_R"],
        dark_thresh=FEAT["dark_thresh"],contrast_norm=FEAT["contrast_norm"],motion_floor=FEAT["motion_floor"],motion_norm=FEAT["motion_norm"])
    return fx,TargetEncoder(injection_cap=TE["injection_cap"],gate_too_small=GATE["too_small"],gate_full_lo=GATE["full_lo"],gate_full_hi=GATE["full_hi"],gate_too_large=GATE["too_large"],lateral_sharpness=TE["lateral_sharpness"])

# --- the harness approach: ONE sim, target parked below, baseline from same sim ---
s=build(None)
base=lum(s)
print("baseline lum: L range", round(base[0].min(),3), round(base[0].max(),3), "| R", round(base[1].min(),3), round(base[1].max(),3))
fx,enc=fxenc(); fx.set_baseline(base)
gid=mujoco.mj_name2id(s.mj_model,mujoco.mjtObj.mjOBJ_GEOM,"target")
def step_at(pos):
    s.mj_model.geom_pos[gid]=pos; s.mj_data.geom_xpos[gid]=pos
    s.step()
    f=fx.step(lum(s)); o=enc.step(f)
    return float(o["total_evidence"]), float(o["leftness"]), [float(f["eyes"][0].object_area),float(f["eyes"][1].object_area)]
P=[1.464291,0.374966,1.040114]
print("\nparked below [0,0,-10]:")
for i in range(4):
    te,lf,ar=step_at([0,0,-10]); print(f"  te={te:.3f} lf={lf:+.3f} area={ar}")
print("target present:")
for i in range(4):
    te,lf,ar=step_at(P); print(f"  te={te:.3f} lf={lf:+.3f} area={ar}")
