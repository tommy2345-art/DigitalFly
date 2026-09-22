import sys, json
from pathlib import Path
import numpy as np
ROOT=Path(r'D:\DigitalFly'); sys.path.insert(0,str(ROOT/'src')); sys.path.insert(0,str(ROOT/'tests'))
import config
from flygym import Simulation
from flygym.compose import FlatGroundWorld
from flygym.anatomy import ContactBodiesPreset, BodySegment
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import make_locomotion_fly
from vision.retinal_features import RetinalFeatureExtractor
import mujoco
VEC=json.loads((ROOT/'config'/'vision_encoder_v1.json').read_text(encoding='utf-8')); FEAT=VEC['features']
CENTROIDS=config.LOGS_DIR/'step6a0'/'ommatidia_centroids.npy'
fly=make_locomotion_fly(name='my_fly',add_adhesion=True,colorize=True); fly.add_vision()
w=FlatGroundWorld(); w.add_fly(fly,[0,0,0.8],Rotation3D('quat',[1,0,0,0]),bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,add_ground_contact_sensors=False)
w.mjcf_root.worldbody.add_geom(name='target',type=mujoco.mjtGeom.mjGEOM_SPHERE,size=[0.08],pos=[0,0,-10],rgba=[0,0,0,1],group=0,contype=0,conaffinity=0)
sim=Simulation(w,timestep=config.PHYSICS_DT); sim.reset(); sim.warmup()
for _ in range(200): sim.step()
print('_internal_bodyids_by_fly keys:', list(sim._internal_bodyids_by_fly.keys()))
rotd=sim.get_body_rotations('my_fly'); print('rotations shape', rotd.shape, 'type', type(rotd))
r=rotd[0] if isinstance(rotd,np.ndarray) else None
print('first rotation:\n', np.round(np.asarray(r),3))
bid=sim._internal_bodyids_by_fly['my_fly']; print('bodyids len', len(bid))
print('c_thorax idx in order:', list(fly.get_bodysegs_order()).index(BodySegment('c_thorax')))
# target movement test
gid=mujoco.mj_name2id(sim.mj_model, mujoco.mjtObj.mjOBJ_GEOM, 'target')
eye_mid=sim.mj_data.cam_xpos[:2].mean(axis=0)
fx=RetinalFeatureExtractor(np.load(CENTROIDS),VEC['retina']['fovea_col_L'],VEC['retina']['fovea_col_R'],dark_thresh=FEAT['dark_thresh'],contrast_norm=FEAT['contrast_norm'],motion_floor=FEAT['motion_floor'],motion_norm=FEAT['motion_norm'])
def lum(): return np.asarray(sim.get_ommatidia_readouts('my_fly'),dtype=np.float64).sum(-1)
def area():
    fx.step(lum()); f2=fx.step(lum()); return f2['eyes'][0].object_area, f2['eyes'][1].object_area
fx.set_baseline(lum())
p=[eye_mid[0]+0.5, eye_mid[1]+0.30, eye_mid[2]]
sim.mj_model.geom_pos[gid]=p; sim.mj_data.geom_xpos[gid]=p
print('target moved -> area:', area())
sim.mj_model.geom_pos[gid]=[0,0,-10]; sim.mj_data.geom_xpos[gid]=[0,0,-10]
print('target away   -> area:', area())
