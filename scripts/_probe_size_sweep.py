import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(r"D:\DigitalFly")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
import config
from vision_world import build_vision_sim
from vision.retinal_features import RetinalFeatureExtractor
from vision.target_encoder import TargetEncoder

ENC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text())
CENT = np.load(config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy")
rc = ENC["retina"]; fc = ENC["features"]; tc = ENC["target_encoder"]
ex = RetinalFeatureExtractor(CENT, rc["fovea_col_L"], rc["fovea_col_R"],
    dark_thresh=fc["dark_thresh"], contrast_norm=fc["contrast_norm"],
    motion_floor=fc["motion_floor"], motion_norm=fc["motion_norm"])
enc = TargetEncoder(injection_cap=tc["injection_cap"],
    gate_too_small=tc["small_object_gate"]["too_small"],
    gate_full_lo=tc["small_object_gate"]["full_lo"],
    gate_full_hi=tc["small_object_gate"]["full_hi"],
    gate_too_large=tc["small_object_gate"]["too_large"],
    lateral_sharpness=tc["lateral_sharpness"])
sim0, _, _ = build_vision_sim(target_pos=None)
ex.set_baseline(np.asarray(sim0.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1))
head = sim0.mj_data.cam_xpos[0].copy()

print("size -> retinal evidence (az=+20 and -20), full-black target")
print(f"{'size':>6} {'az':>5} {'area_L':>6} {'area_R':>6} {'contrL':>7} {'contrR':>7} "
      f"{'gateL':>6} {'gateR':>6} {'salL':>6} {'salR':>6} {'injL':>6} {'injR':>6}")
for sz in [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20]:
    for az in (20, -20):
        a = np.deg2rad(az)
        out = None
        for k in range(4):
            r = 0.45 - 0.01 * k
            sim, _, _ = build_vision_sim(target_pos=list(head + np.array([r*np.cos(a), r*np.sin(a), 0])),
                                         target_size=sz, target_rgb=(0, 0, 0))
            out = enc.step(ex.step(np.asarray(sim.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1)))
        eL = out["salience_L"]; eR = out["salience_R"]
        # recover raw gate/contrast
        print(f"{sz:>6.2f} {az:>+5d} {'':>6} {'':>6} {'':>7} {'':>7} {'':>6} {'':>6} "
              f"{eL:>6.3f} {eR:>6.3f} {out['injection_v_L']:>6.3f} {out['injection_v_R']:>6.3f}")
print(f"\ngate params: too_small={tc['small_object_gate']['too_small']} "
      f"full_lo={tc['small_object_gate']['full_lo']} full_hi={tc['small_object_gate']['full_hi']} "
      f"too_large={tc['small_object_gate']['too_large']}")
print(f"contrast_norm={fc['contrast_norm']}  injection_cap={tc['injection_cap']}")
