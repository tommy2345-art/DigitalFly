"""6B0 probe v2: place targets RELATIVE TO THE EYE CAMERA (as 6A did)."""
import sys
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
FLY = "my_fly"

def build(target_pos=None, size=0.1, n_settle=200):
    fly = make_locomotion_fly(name=FLY, add_adhesion=True, colorize=True)
    fly.add_vision()
    world = FlatGroundWorld()
    world.add_fly(fly, [0,0,0.8], Rotation3D("quat",[1,0,0,0]),
                  bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
                  add_ground_contact_sensors=False)
    if target_pos is not None:
        world.mjcf_root.worldbody.add_geom(name="target", type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[size], pos=list(target_pos), rgba=[0,0,0,1], group=0, contype=0, conaffinity=0)
    sim = Simulation(world, timestep=config.PHYSICS_DT); sim.reset(); sim.warmup()
    for _ in range(n_settle): sim.step()
    return sim

sim0 = build(None)
head = sim0.mj_data.cam_xpos[0].copy()
base = np.asarray(sim0.get_ommatidia_readouts(FLY),dtype=np.float64).sum(-1)
print("eye cam pos:", np.round(head,3))

# fly faces +x; LEFT = +y. Build axes around the eye position.
import math
def axis(az_deg, el_deg=0.0):
    a=math.radians(az_deg); e=math.radians(el_deg)
    v=np.array([math.cos(e)*math.cos(a), math.cos(e)*math.sin(a), math.sin(e)])
    return v/np.linalg.norm(v)

def area(pos):
    s=build(pos)
    l=np.asarray(s.get_ommatidia_readouts(FLY),dtype=np.float64).sum(-1)
    ev=np.clip(base-l,0,None)
    return int((ev[0]>0.15).sum()), int((ev[1]>0.15).sum())

for dist in (0.35, 0.45, 0.6):
    for az in (-40,-20,0,20,40):
        p = head + axis(az)*dist
        p[2]=head[2]  # keep at eye height
        aL,aR = area(list(p))
        print(f"  dist={dist} az={az:+d}: L={aL:4d} R={aR:4d}")
