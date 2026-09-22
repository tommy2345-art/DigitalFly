"""6B1 preflight: find initial target placements that satisfy the FROZEN V1 envelope.

Not encoder tuning - just placing the experiment inside the validated operating envelope.
Allowed to use world coordinates to POSITION the scene (eval/setup only); the runtime
control chain still must not read target world position.

Target must satisfy:
    total_evidence in [0.7756405795613924, 1.047517788492971]
    |leftness| >= 0.8

Sweep: forward distance (avoid binocular spillover) x lateral offset (both sides).
Target size/material FIXED for all scenarios (same as 6A: radius in [0.07,0.08,0.09]... use 0.08).
"""
import sys, math, json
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
from vision.retinal_features import RetinalFeatureExtractor
from vision.target_encoder import TargetEncoder
import mujoco
FLY = "my_fly"

VEC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text(encoding="utf-8"))
FEAT = VEC["features"]; GATE = VEC["target_encoder"]["small_object_gate"]; TE = VEC["target_encoder"]
ENV = TE["operating_envelope"]
ENV_MIN = float(ENV["total_evidence"]["nominal_min"]); ENV_MAX = float(ENV["total_evidence"]["nominal_max"])
MIN_LEFT = float(ENV["min_abs_leftness"])
CENTROIDS = config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy"

def build(pos=None, size=0.08, n=200):
    fly = make_locomotion_fly(name=FLY, add_adhesion=True, colorize=True); fly.add_vision()
    w = FlatGroundWorld()
    w.add_fly(fly, [0,0,0.8], Rotation3D("quat",[1,0,0,0]),
              bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
              add_ground_contact_sensors=False)
    if pos is not None:
        w.mjcf_root.worldbody.add_geom(name="target", type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[size], pos=list(pos), rgba=[0,0,0,1], group=0, contype=0, conaffinity=0)
    s = Simulation(w, timestep=config.PHYSICS_DT); s.reset(); s.warmup()
    for _ in range(n): s.step()
    return s, fly

def make_fx_enc():
    cents = np.load(CENTROIDS)
    fx = RetinalFeatureExtractor(cents, VEC["retina"]["fovea_col_L"], VEC["retina"]["fovea_col_R"],
                                 dark_thresh=FEAT["dark_thresh"], contrast_norm=FEAT["contrast_norm"],
                                 motion_floor=FEAT["motion_floor"], motion_norm=FEAT["motion_norm"])
    enc = TargetEncoder(injection_cap=TE["injection_cap"], gate_too_small=GATE["too_small"],
                        gate_full_lo=GATE["full_lo"], gate_full_hi=GATE["full_hi"],
                        gate_too_large=GATE["too_large"], lateral_sharpness=TE["lateral_sharpness"])
    return fx, enc

def lum(s):
    return np.asarray(s.get_ommatidia_readouts(FLY), dtype=np.float64).sum(-1)

# baseline from empty same-geometry scene
sim0, _ = build(None)
base = lum(sim0); eye_mid = sim0.mj_data.cam_xpos[:2].mean(axis=0).copy()
del sim0
print("eye_mid:", np.round(eye_mid,3))
print(f"envelope: total_evidence in [{ENV_MIN:.6f}, {ENV_MAX:.6f}]  |leftness|>={MIN_LEFT}")

def eval_pos(fwd, lat):
    """lat>0 = LEFT(+y), lat<0 = RIGHT(-y)."""
    pos = [float(eye_mid[0]+fwd), float(eye_mid[1]+lat), float(eye_mid[2])]
    s, _ = build(pos)
    fx, enc = make_fx_enc(); fx.set_baseline(base)
    # one appearance step needs a prior frame; feed neutral then target (static -> change on 1st)
    fx.step(base)                      # warm the extractor with the empty frame
    out = enc.step(fx.step(lum(s)))
    te = float(out["total_evidence"]); lft = float(out["leftness"])
    del s
    return pos, te, lft

print("\nSweep (target size r=0.08):")
best = {}
for fwd in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
    for lat in (0.18, 0.22, 0.26, 0.30, 0.34, 0.38):
        for sign, name in ((+1,"L"), (-1,"R")):
            pos, te, lft = eval_pos(fwd, sign*lat)
            ok = (ENV_MIN <= te <= ENV_MAX) and (abs(lft) >= MIN_LEFT)
            tag = f"{name} fwd={fwd:.2f} lat={lat:.2f}"
            print(f"  {tag}: te={te:.4f} leftness={lft:+.3f} {'OK' if ok else ''}")
            if ok:
                key = name
                d = abs(te - (ENV_MIN+ENV_MAX)/2)
                cand = best.get(key)
                if cand is None or d < cand["_d"]:
                    best[key] = {"pos": [round(v,6) for v in pos], "total_evidence": round(te,6),
                                 "leftness": round(lft,6), "fwd": fwd, "lat": lat, "_d": d}
print("\nBEST per side:")
print(json.dumps(best, indent=2))
(ROOT/"logs"/"step6b1").mkdir(parents=True, exist_ok=True)
(ROOT/"logs"/"step6b1"/"preflight.json").write_text(json.dumps(
    {k: {kk: vv for kk, vv in v.items() if kk != "_d"} for k, v in best.items()}, indent=2), encoding="utf-8")
print("saved -> logs/step6b1/preflight.json")
