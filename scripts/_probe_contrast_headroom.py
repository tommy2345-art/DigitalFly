import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(r"D:\DigitalFly")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
import config
from vision_world import build_vision_sim
from vision.retinal_features import RetinalFeatureExtractor

ENC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text())
CENT = np.load(config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy")
rc = ENC["retina"]; fc = ENC["features"]
ex = RetinalFeatureExtractor(CENT, rc["fovea_col_L"], rc["fovea_col_R"],
    dark_thresh=fc["dark_thresh"], contrast_norm=fc["contrast_norm"],
    motion_floor=fc["motion_floor"], motion_norm=fc["motion_norm"])
sim0, _, _ = build_vision_sim(target_pos=None)
base = np.asarray(sim0.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1)
ex.set_baseline(base)
head = sim0.mj_data.cam_xpos[0].copy()
print("background luminance stats (per ommatidium, summed over 2 channels):")
print(f"  mean={base.mean():.4f} min={base.min():.4f} max={base.max():.4f}")

# Current target: pure black (0,0,0). How dark does it render vs background?
for rgb, label in [((0,0,0),"black(0,0,0)"), ((0.25,0.25,0.25),"gray25"),
                   ((0.5,0.5,0.5),"gray50"), ((0.75,0.75,0.75),"gray75"),
                   ((1,1,1),"white")]:
    a = np.deg2rad(20)
    r = 0.45
    sim, _, _ = build_vision_sim(target_pos=list(head+np.array([r*np.cos(a),r*np.sin(a),0])),
                                 target_size=0.05, target_rgb=rgb)
    e = ex.step(np.asarray(sim.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1))
    L = e["eyes"][0]
    print(f"  {label:12s}: contrast_score_L={L.contrast_score:.4f} dark_evid_sum={float(L.dark_evidence.sum()):.4f} area={L.object_area}")
print("\ncontrast_norm in config =", fc["contrast_norm"], "(score = evidence/contrast_norm, clipped 1)")
