import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(r"D:\DigitalFly")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
import config
from vision_world import build_vision_sim, read_ommatidia
from vision.retinal_features import RetinalFeatureExtractor

ENC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text())
cent = np.load(config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy")
rc = ENC["retina"]; fc = ENC["features"]
ex = RetinalFeatureExtractor(cent, rc["fovea_col_L"], rc["fovea_col_R"],
                             dark_thresh=fc["dark_thresh"], contrast_norm=fc["contrast_norm"],
                             motion_floor=fc["motion_floor"], motion_norm=fc["motion_norm"])
sim0,_,_ = build_vision_sim(target_pos=None)
ex.set_baseline(np.asarray(sim0.get_ommatidia_readouts("my_fly"),dtype=float).sum(-1))
head = sim0.mj_data.cam_xpos[0].copy()

print("az | ecc_L  ecc_R  | area_L area_R | contrast_L contrast_R")
for az in [-60,-40,-20,-10,0,10,20,40,60]:
    a=np.deg2rad(az)
    for k in range(4):
        r=0.45-0.01*k
        sim,_,_=build_vision_sim(target_pos=list(head+np.array([r*np.cos(a),r*np.sin(a),0])),target_size=0.05,target_rgb=(0,0,0))
        out=ex.step(np.asarray(sim.get_ommatidia_readouts("my_fly"),dtype=float).sum(-1))
    L,R=out["eyes"]
    print(f"{az:+4d} | {L.local_eccentricity:+7.1f} {R.local_eccentricity:+7.1f} | "
          f"{L.object_area:3d} {R.object_area:3d} | {L.contrast_score:.3f} {R.contrast_score:.3f}")
print("fovea_L, fovea_R =", rc["fovea_col_L"], rc["fovea_col_R"])
