import sys, json
from pathlib import Path
import numpy as np
ROOT=Path(r'D:\DigitalFly'); sys.path.insert(0,str(ROOT/'tests')); sys.path.insert(0,str(ROOT/'src'))
import config
from vision_world import build_vision_sim
from vision.retinal_features import RetinalFeatureExtractor
from vision.target_encoder import TargetEncoder
ENC=json.loads((ROOT/'config'/'vision_encoder_v1.json').read_text(encoding='utf-8').replace('\r',''))
CENT=np.load(config.LOGS_DIR/'step6a0'/'ommatidia_centroids.npy')
def lum(s): return np.asarray(s.get_ommatidia_readouts('my_fly'),dtype=float).sum(-1)
sim0,_,_=build_vision_sim(target_pos=None); head=sim0.mj_data.cam_xpos[0].copy(); base=lum(sim0)
def enc_for(size, az):
    a=np.deg2rad(az)
    fx=RetinalFeatureExtractor(CENT,ENC['retina']['fovea_col_L'],ENC['retina']['fovea_col_R'],
        dark_thresh=ENC['features']['dark_thresh'],contrast_norm=ENC['features']['contrast_norm'],
        motion_floor=ENC['features']['motion_floor'],motion_norm=ENC['features']['motion_norm'])
    fx.set_baseline(base)
    e=TargetEncoder(injection_cap=ENC['target_encoder']['injection_cap'],
        gate_too_small=ENC['target_encoder']['small_object_gate']['too_small'],
        gate_full_lo=ENC['target_encoder']['small_object_gate']['full_lo'],
        gate_full_hi=ENC['target_encoder']['small_object_gate']['full_hi'],
        gate_too_large=ENC['target_encoder']['small_object_gate']['too_large'],
        lateral_sharpness=ENC['target_encoder']['lateral_sharpness'])
    out=None
    for k in range(4):
        r=0.45-0.01*k
        pos=list(head+np.array([r*np.cos(a),r*np.sin(a),0.0]))
        s,_,_=build_vision_sim(target_pos=pos,target_size=float(size),target_rgb=(0,0,0))
        out=e.step(fx.step(lum(s)))
    return out
for name,size,az in [('nom-low',0.07,20),('nom-mid',0.08,20),('nom-high',0.09,20),('core+40',0.08,40),('near-low',0.05,20),('near-spill',0.11,20),('center',0.08,0)]:
    o=enc_for(size,az)
    print("%-11s tot=%.4f left=%+.3f injL=%.3f injR=%.3f" % (name,o['total_evidence'],o['leftness'],o['injection_v_L'],o['injection_v_R']))
