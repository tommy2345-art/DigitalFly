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
sim0=build(); base=np.asarray(sim0.get_ommatidia_readouts(FLY),dtype=np.float64).sum(-1)
# use head-body-segment center as origin
from flygym.anatomy import BodySegment
fly_order = None
# thorax/head center via body positions: use the legless 'c_thorax' present in locomotion fly
bp = np.asarray(sim0.get_body_positions(FLY))
eye_mid = sim0.mj_data.cam_xpos[:2].mean(axis=0)
print("eye midpoint:", np.round(eye_mid,3), "| all-body x-range:", np.round(bp[:,0].min(),3), np.round(bp[:,0].max(),3))
# Try: place target relative to eye_mid but push forward along +x and sweep y
def area(pos):
    s=build(pos)
    l=np.asarray(s.get_ommatidia_readouts(FLY),dtype=np.float64).sum(-1)
    ev=np.clip(base-l,0,None)
    return int((ev[0]>0.15).sum()), int((ev[1]>0.15).sum())
print("\nplace relative to eye_mid, sweep lateral offset at fixed forward+up:")
for fwd in (0.25, 0.35, 0.45):
    for yoff in (-0.3,-0.2,-0.1,0.0,0.1,0.2,0.3):
        p=[eye_mid[0]+fwd, eye_mid[1]+yoff, eye_mid[2]]
        aL,aR=area(p); print(f"  fwd=+{fwd} yoff={yoff:+.1f}: L={aL:4d} R={aR:4d}")
    print()
