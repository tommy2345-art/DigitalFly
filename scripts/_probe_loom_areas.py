import sys, json
from pathlib import Path
import numpy as np
ROOT=Path(r'D:\DigitalFly'); sys.path.insert(0,str(ROOT/'tests')); sys.path.insert(0,str(ROOT/'src'))
import config
from vision_world import build_vision_sim, luminance
from vision.looming_encoder import LoomingEncoder
ENC=json.loads((ROOT/'config'/'vision_encoder_v1.json').read_text(encoding='utf-8').replace('\r',''))
LE=ENC['looming_encoder']; FEAT=ENC['features']
AXIS_L=np.array([0.45,0.89,-0.04]); AXIS_L/=np.linalg.norm(AXIS_L)
OBJ_R=0.1
RAD={'static':[0.45]*6,'receding':[0.35,0.45,0.55,0.65,0.75,0.85],
     'slow':[0.55,0.53,0.51,0.49,0.47,0.45],'rapid':[0.75,0.66,0.57,0.48,0.39,0.30],
     'abrupt':[None,None,0.45,0.45,0.45,0.45]}
sim0,_,_=build_vision_sim(target_pos=None); head=sim0.mj_data.cam_xpos[0].copy()
base=luminance(np.asarray(sim0.get_ommatidia_readouts('my_fly'),dtype=np.float64))
def areas(radii):
    out=[]
    for r in radii:
        if r is None: s,_,_=build_vision_sim(target_pos=None)
        else: s,_,_=build_vision_sim(target_pos=list(head+AXIS_L*r),target_size=OBJ_R,target_rgb=(0,0,0))
        lum=luminance(np.asarray(s.get_ommatidia_readouts('my_fly'),dtype=np.float64))
        ev=np.clip(base-lum,0,None)
        out.append(int((ev[0]>FEAT['dark_thresh']).sum()))
    return out
for k,rad in RAD.items():
    a=areas(rad)
    e=LoomingEncoder(LE['area_floor'],LE['expansion_rate_noise_floor_R0'],LE['rapid_reference_rate_R_hi'],vision_dt=0.02,injection_cap=0.8); e.reset()
    looms=[round(e.step([x,0.0])['loom_strength_L'],3) for x in a]
    print(k,'areas=',a,'loom=',looms)
