"""6B1 preflight v2: find a SYMMETRIC left/right initial placement, well INSIDE the envelope
(not saturated at 1.0, not near the low edge), to avoid spillover ambiguity."""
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
FLY="my_fly"
VEC=json.loads((ROOT/"config"/"vision_encoder_v1.json").read_text(encoding="utf-8"))
FEAT=VEC["features"]; GATE=VEC["target_encoder"]["small_object_gate"]; TE=VEC["target_encoder"]
ENV=TE["operating_envelope"]
ENV_MIN=float(ENV["total_evidence"]["nominal_min"]); ENV_MAX=float(ENV["total_evidence"]["nominal_max"])
MIN_LEFT=float(ENV["min_abs_leftness"]); CENTROIDS=config.LOGS_DIR/"step6a0"/"ommatidia_centroids.npy"

def build(pos=None,size=0.08,n=200):
    fly=make_locomotion_fly(name=FLY,add_adhesion=True,colorize=True); fly.add_vision()
    w=FlatGroundWorld(); w.add_fly(fly,[0,0,0.8],Rotation3D("quat",[1,0,0,0]),
        bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,add_ground_contact_sensors=False)
    if pos is not None:
        w.mjcf_root.worldbody.add_geom(name="target",type=mujoco.mjtGeom.mjGEOM_SPHERE,size=[size],
            pos=list(pos),rgba=[0,0,0,1],group=0,contype=0,conaffinity=0)
    s=Simulation(w,timestep=config.PHYSICS_DT); s.reset(); s.warmup()
    for _ in range(n): s.step()
    return s
def lum(s): return np.asarray(s.get_ommatidia_readouts(FLY),dtype=np.float64).sum(-1)

sim0=build(None); base=lum(sim0); eye_mid=sim0.mj_data.cam_xpos[:2].mean(axis=0).copy(); del sim0
print("eye_mid:",np.round(eye_mid,3))

def ev(fwd,lat,size=0.08):
    pos=[float(eye_mid[0]+fwd),float(eye_mid[1]+lat),float(eye_mid[2])]
    s=build(pos,size=size)
    fx=RetinalFeatureExtractor(np.load(CENTROIDS),VEC["retina"]["fovea_col_L"],VEC["retina"]["fovea_col_R"],
        dark_thresh=FEAT["dark_thresh"],contrast_norm=FEAT["contrast_norm"],
        motion_floor=FEAT["motion_floor"],motion_norm=FEAT["motion_norm"])
    enc=TargetEncoder(injection_cap=TE["injection_cap"],gate_too_small=GATE["too_small"],
        gate_full_lo=GATE["full_lo"],gate_full_hi=GATE["full_hi"],gate_too_large=GATE["too_large"],
        lateral_sharpness=TE["lateral_sharpness"])
    fx.set_baseline(base); fx.step(base); out=enc.step(fx.step(lum(s)))
    del s
    return pos,float(out["total_evidence"]),float(out["leftness"])

print("\nFine sweep for a symmetric interior pair (target r=0.08):")
best=None
for fwd in (0.30,0.35,0.40,0.45,0.50):
    for lat in (0.30,0.32,0.34,0.36,0.38,0.40):
        pL,teL,lfL=ev(fwd,+lat); pR,teR,lfR=ev(fwd,-lat)
        asym=abs(teL-teR)
        interior = (ENV_MIN+0.05 <= teL <= ENV_MAX-0.05) and (ENV_MIN+0.05 <= teR <= ENV_MAX-0.05)
        ok = interior and abs(lfL)>=MIN_LEFT and abs(lfR)>=MIN_LEFT
        print(f"  fwd={fwd:.2f} lat={lat:.2f}: L te={teL:.4f} lf={lfL:+.2f} | R te={teR:.4f} lf={lfR:+.2f} | asym={asym:.4f} {'OK' if ok else ''}")
        if ok and (best is None or asym<best["asym"]):
            best={"fwd":fwd,"lat":lat,"L":{"pos":[round(v,6) for v in pL],"te":round(teL,6),"lf":round(lfL,6)},
                  "R":{"pos":[round(v,6) for v in pR],"te":round(teR,6),"lf":round(lfR,6)},"asym":round(asym,6)}
print("\nBEST symmetric interior pair:")
print(json.dumps(best,indent=2))
(ROOT/"logs"/"step6b1").mkdir(parents=True,exist_ok=True)
(ROOT/"logs"/"step6b1"/"preflight_symmetric.json").write_text(json.dumps(best,indent=2),encoding="utf-8")
print("saved -> logs/step6b1/preflight_symmetric.json")
