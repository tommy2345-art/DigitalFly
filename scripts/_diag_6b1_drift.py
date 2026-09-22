"""Measure the fly's natural forward drift over SETTLE+BASELINE+ACTIVE_PRE (6 s) with NO target.
This is the displacement the corridor preflight must budget for."""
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
from brain import Brain
from motor import MotorDecoder
from steering_v2 import V2SteeringDecoder
from body_multirate import MultiRateBody
import mujoco
FLY="my_fly"
def yaw_deg(sim, idx):
    q = sim.get_body_rotations(FLY)[idx]   # (w,x,y,z)
    w,x,y,z = q
    return math.degrees(math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
def build(n=200):
    fly=make_locomotion_fly(name=FLY,add_adhesion=True,colorize=True); fly.add_vision()
    w=FlatGroundWorld(); w.add_fly(fly,[0,0,0.8],Rotation3D("quat",[1,0,0,0]),
        bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,add_ground_contact_sensors=False)
    w.mjcf_root.worldbody.add_geom(name="target",type=mujoco.mjtGeom.mjGEOM_SPHERE,size=[0.08],
        pos=[0,0,-10],rgba=[0,0,0,1],group=0,contype=0,conaffinity=0)
    s=Simulation(w,timestep=config.PHYSICS_DT); s.reset(); s.warmup()
    for _ in range(n): s.step()
    return s
s=build()
fly=[b for b in [0]][0]
# body idx for thorax
import sys
segs=list(s.get_body_positions(FLY))
print("n bodies:", len(segs))
yaw_idx=0
p0=np.asarray(s.get_body_positions(FLY))[0].copy()
print("t=0 thorax:", np.round(p0,4), "camL=", np.round(s.mj_data.cam_xpos[0],4), "camR=", np.round(s.mj_data.cam_xpos[1],4))
for k in range(300):
    s.step()
    if (k+1)%50==0:
        p=np.asarray(s.get_body_positions(FLY))[0]
        print(f"  {0.1*config.PHYSICS_DT*(k+1)*1:.2f}s? step={k+1} thorax={np.round(p,4)} dx={p[0]-p0[0]:+.4f} dz={p[2]-p0[2]:+.4f} yaw={yaw_deg(s,yaw_idx):+.2f}")
print("NOTE: 300 physics steps = 0.3s only; need BRAIN ticks")
