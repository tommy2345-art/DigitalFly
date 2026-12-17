"""6B1-P2 (final) TRANSLATION-AWARE 300 ms corridor preflight (PREREGISTERED).

Fixes identified:
  P1 modeled yaw only around a STATIONARY eye -> missed natural forward locomotion.
  This version adds a FIXED conservative forward-translation bound over the 0.30 s
  onset-response window.

Placement:
  Target initialized at onset relative to the fly's REAL eye midpoint + current heading
  (trial init; world pos then FIXED). finite grid, size FIXED 0.08.

Conservative forward-displacement budget (pre-fixed, NOT per-trial):
  Source: no-target ACTIVE locomotion in the 6B1 harness measured ~0.75-1.1 mm/s.
  Bound: 6.7 mm/s ~= 2.0 mm over 0.30 s (2x safety over measured). mm, world units = mm.
  This is a SETUP budget for the corridor only; runtime control chain never reads it.

Corridor (0.30 s, 15 ticks):
  yaw: corrective turn toward the target (relative bearing bearing -> 0), as before.
  forward: eye midpoint translates FORWARD (toward the target's x) by up to FWD_BUDGET_MM.
  Acceptance:
    - initial te nominal, correct side, |leftness|>=MIN_LEFT
    - no high-evidence spillover (te>ENV_MAX) at any step
    - no direct nominal->nominal opposite-side sign flip
    - loom <= SLOW_LOOM_MAX (0.30)
  central low-evidence allowed.
"""
import sys, json, math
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
BRAIN_DT = config.BRAIN_DT

SLOW_LOOM_MAX = 0.30
TARGET_R = 0.08
# finite preregistered grid (distance_mm, bearing_deg)
DISTANCES = [0.6, 0.75, 0.9, 1.05, 1.2]
BEARINGS  = [15, 20, 30]
FWD_BUDGET_MM = 2.0          # over 0.30 s, =~6.7 mm/s (2x measured ACTIVE drift)
N_STEPS = 15                 # 0.30 s / 20 ms


def build(pos=None, n=200):
    fly = make_locomotion_fly(name=FLY, add_adhesion=True, colorize=True); fly.add_vision()
    w = FlatGroundWorld(); w.add_fly(fly, [0,0,0.8], Rotation3D("quat",[1,0,0,0]),
        bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY, add_ground_contact_sensors=False)
    p = [0,0,-10] if pos is None else [float(v) for v in pos]
    w.mjcf_root.worldbody.add_geom(name="target", type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[TARGET_R], pos=p, rgba=[0,0,0,1], group=0, contype=0, conaffinity=0)
    s = Simulation(w, timestep=config.PHYSICS_DT); s.reset(); s.warmup()
    for _ in range(n): s.step()
    return s

def make_fx():
    return RetinalFeatureExtractor(np.load(CENTROIDS), VEC["retina"]["fovea_col_L"], VEC["retina"]["fovea_col_R"],
        dark_thresh=FEAT["dark_thresh"], contrast_norm=FEAT["contrast_norm"],
        motion_floor=FEAT["motion_floor"], motion_norm=FEAT["motion_norm"])
def make_enc():
    return TargetEncoder(injection_cap=TE["injection_cap"], gate_too_small=GATE["too_small"],
        gate_full_lo=GATE["full_lo"], gate_full_hi=GATE["full_hi"], gate_too_large=GATE["too_large"],
        lateral_sharpness=TE["lateral_sharpness"])
def lum(s): return np.asarray(s.get_ommatidia_readouts(FLY), dtype=np.float64).sum(-1)

sim0 = build(None); base = lum(sim0)
EYE_MID = sim0.mj_data.cam_xpos[:2].mean(axis=0).copy(); del sim0
print(f"eye_mid={np.round(EYE_MID,4)} env=[{ENV_MIN:.6f},{ENV_MAX:.6f}] FWD_BUDGET={FWD_BUDGET_MM}mm/{N_STEPS}ticks loom<= {SLOW_LOOM_MAX}")


def measure(target_pos_abs, yaw_deg, fwd_mm):
    """target_pos_abs = absolute world pos (captured at onset). Apply the eye-frame
    rotation for yaw and the forward translation of the eye (target moves -x in eye frame)."""
    a = math.radians(-yaw_deg)
    rel = np.asarray(target_pos_abs, dtype=np.float64) - EYE_MID
    c, s = math.cos(a), math.sin(a)
    rot = np.array([c*rel[0] - s*rel[1], s*rel[0] + c*rel[1], rel[2]])
    rot[0] -= fwd_mm                      # forward translation of the eye
    tp = EYE_MID + rot
    s2 = build(tp)
    fx = make_fx(); enc = make_enc(); fx.set_baseline(base); fx.step(base)
    f = fx.step(lum(s2)); out = enc.step(f)
    ar = [float(f["eyes"][0].object_area), float(f["eyes"][1].object_area)]
    del s2
    return float(out["total_evidence"]), float(out["leftness"]), ar


def eval_placement(distance, bearing_deg, side):
    sgn = side
    b = math.radians(bearing_deg)
    # target in the eye frame at onset (relative to eye midpoint), FIXED world pos
    tp_local = np.array([EYE_MID[0] + distance*math.cos(b),
                         EYE_MID[1] + sgn*distance*math.sin(b), EYE_MID[2]])
    te0, lf0, ar0 = measure(tp_local, 0.0, 0.0)
    initial_ok = (ENV_MIN <= te0 <= ENV_MAX) and abs(lf0) >= MIN_LEFT and np.sign(lf0) == sgn
    corridor = []; prev_te = prev_lf = None
    spill = flip = False
    loom_max = 0.0; prev_area = None
    r0 = float(VEC["looming_encoder"]["expansion_rate_noise_floor_R0"])
    rhi = float(VEC["looming_encoder"]["rapid_reference_rate_R_hi"])
    afloor = float(VEC["looming_encoder"]["area_floor"])
    for k in range(N_STEPS):
        frac = k/(N_STEPS-1) if N_STEPS>1 else 1.0
        yaw = sgn * bearing_deg * frac         # yaw toward target (relative bearing -> 0)
        fwd = FWD_BUDGET_MM * frac
        te, lf, ar = measure(tp_local, yaw, fwd)
        env = "nominal" if (ENV_MIN <= te <= ENV_MAX) else ("low" if te < ENV_MIN else "spillover")
        corridor.append({"t": round(k*BRAIN_DT,3), "yaw": round(yaw,2), "fwd": round(fwd,3),
                         "te": round(te,4), "lf": round(lf,4), "env": env})
        if env == "spillover": spill = True
        if prev_te is not None:
            pn = (ENV_MIN <= prev_te <= ENV_MAX) and abs(prev_lf) >= MIN_LEFT
            cn = (ENV_MIN <= te <= ENV_MAX) and abs(lf) >= MIN_LEFT
            if pn and cn and np.sign(prev_lf) != np.sign(lf): flip = True
        prev_te, prev_lf = te, lf
        a = ar[0]+ar[1]
        if prev_area is not None:
            d = max(a-prev_area, 0.0)
            r = (d/max(prev_area, afloor))/BRAIN_DT
            loom_max = max(loom_max, min(max((r-r0)/(rhi-r0),0.0),1.0))
        prev_area = a
    loom_ok = loom_max <= SLOW_LOOM_MAX
    span = ENV_MAX - ENV_MIN
    margin = min(te0-ENV_MIN, ENV_MAX-te0)/span if initial_ok else -1
    passed = bool(initial_ok and not spill and not flip and loom_ok)
    return {"distance": distance, "bearing_deg": bearing_deg, "side": "L" if sgn>0 else "R",
            "target_pos": [round(float(v),6) for v in tp_local],
            "te0": round(te0,6), "lf0": round(lf0,6), "initial_ok": bool(initial_ok),
            "spillover": bool(spill), "direct_flip": bool(flip), "loom_max": round(loom_max,4),
            "loom_ok": bool(loom_ok), "margin": round(margin,4), "passed": passed, "corridor": corridor}


print("\nTRANSLATION-AWARE 300ms GRID (size 0.08):")
results = []
for dist in DISTANCES:
    for brg in BEARINGS:
        for side in (+1, -1):
            r = eval_placement(dist, brg, side); results.append(r)
            print(f"  {r['side']} d={dist:.2f} b={brg:2d}: te0={r['te0']:.4f} lf0={r['lf0']:+.2f} "
                  f"init={int(r['initial_ok'])} spill={int(r['spillover'])} flip={int(r['direct_flip'])} "
                  f"loom={r['loom_max']:.3f} margin={r['margin']:+.3f} {'PASS' if r['passed'] else ''}")
passed = [r for r in results if r["passed"]]
best = {}
for r in passed:
    if r["side"] not in best or r["margin"] > best[r["side"]]["margin"]:
        best[r["side"]] = r
out = {"protocol": {"size": TARGET_R, "distances": DISTANCES, "bearings": BEARINGS,
                    "fwd_budget_mm": FWD_BUDGET_MM, "n_steps": N_STEPS, "slow_loom_max": SLOW_LOOM_MAX,
                    "envelope": [ENV_MIN, ENV_MAX], "min_abs_leftness": MIN_LEFT},
       "results": results, "best_per_side": best}
(ROOT/"logs"/"step6b1").mkdir(parents=True, exist_ok=True)
(ROOT/"logs"/"step6b1"/"preflight_corridor_300ms.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\nPASS placements: {len(passed)}/{len(results)}")
if best:
    for k, v in best.items():
        print(f"  BEST {k}: d={v['distance']} b={v['bearing_deg']} te0={v['te0']} lf0={v['lf0']} loom={v['loom_max']} margin={v['margin']} pos={v['target_pos']}")
else:
    print("NO PASS in finite grid -> record static-world-onset incompatibility; demote A/B (do NOT tune).")
print("saved -> logs/step6b1/preflight_corridor_300ms.json")
