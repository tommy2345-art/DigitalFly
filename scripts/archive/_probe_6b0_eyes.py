import sys, math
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
import mujoco
FLY="my_fly"
def build(pos=None,size=0.1,n=200):
    fly=make_locomotion_fly(name=FLY,add_adhesion=True,colorize=True); fly.add_vision()
    w=FlatGroundWorld()
    w.add_fly(fly,[0,0,0.8],Rotation3D("quat",[1,0,0,0]),
              bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
              add_ground_contact_sensors=False)
    if pos is not None:
        w.mjcf_root.worldbody.add_geom(name="target",type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[size],pos=list(pos),rgba=[0,0,0,1],group=0,contype=0,conaffinity=0)
    s=Simulation(w,timestep=config.PHYSICS_DT); s.reset(); s.warmup()
    for _ in range(n): s.step()
    return s
sim0=build(); head=sim0.mj_data.cam_xpos[0].copy()
base=np.asarray(sim0.get_ommatidia_readouts(FLY),dtype=np.float64).sum(-1)
print("n eye cams:", len(sim0._intern_eye_camera_ids_by_fly[FLY]))
print("cam ids:", sim0._intern_eye_camera_ids_by_fly[FLY])
print("cam_xpos per eye:\n", np.round(sim0.mj_data.cam_xpos,3))
print("cam_xmat per eye:\n", np.round(sim0.mj_data.cam_xmat,3))
def area(pos):
    s=build(pos)
    l=np.asarray(s.get_ommatidia_readouts(FLY),dtype=np.float64).sum(-1)
    ev=np.clip(base-l,0,None)
    return int((ev[0]>0.15).sum()), int((ev[1]>0.15).sum())
def axis(az):
    a=math.radians(az); return np.array([math.cos(a),math.sin(a),0.0])
print("\naz sweep at eye height, dist 0.35 (LEFT=+y):")
for az in (-60,-40,-20,0,20,40,60):
    p=head+axis(az)*0.35; p[2]=head[2]
    aL,aR=area(list(p)); print(f"  az={az:+4d}: L={aL:4d} R={aR:4d}")
