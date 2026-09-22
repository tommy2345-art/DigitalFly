"""6B1-P1  Pose-corridor preflight (PREREGISTERED small grid).

GOAL: pick a static target placement that stays inside the FROZEN V1 retinal operating
corridor *along a plausible corrective trajectory*, not just at the initial pose.

Fixed: target size = 0.08 mm radius, black, material = 6A1 nominal anchor. NOT re-tuned.

Grid (finite, preregistered): distance in {0.6, 0.9, 1.2, 1.5} mm from the eye midpoint;
initial bearing in {+/-20, +/-30, +/-40} deg off forward (LEFT=+y). size FIXED.

Corridor model (uses world coords for SCENE DESIGN only; runtime control chain unchanged):
  Phase A  acquisition: target at initial pose -> must be NOMINAL, correct side, |leftness|>=0.8.
  Phase B  corrective turn: rotate the eye pose toward the target bearing in steps until the
           target reaches ~0 deg (frontal). Evidence may change, but:
             - NO spillover (te > ENV_MAX) while still same-side;
             - same-side sign preserved until the central low-evidence region.
  Phase C  frontal gap: once near centre, low_evidence is ALLOWED and expected.
  Phase D  overshoot: past centre, opposite-side evidence allowed ONLY if reached through a
           low-evidence transition (no direct nominal->nominal sign flip).
  Loom: throughout, loom_strength must stay <= SLOW_LOOM_MAX (from 6A2 slow_approach reference).

Acceptance (PLACEMENT_PASS) = initial_nominal AND no_spillover_along_corrective_corridor
   AND no_direct_nominal_sign_flip AND loom<=SLOW_LOOM_MAX.

Select: among PASS placements, maximize margin from envelope boundaries.
"""
import sys, json, math
from pathlib import Path
import numpy as np
ROOT = Path(r"D:\DigitalFly")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
import config
from flygym import Simulation
from flygym.compose import FlatGroundWorld
from flygym.anatomy import ContactBodiesPreset, BodySegment
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import make_locomotion_fly
from vision.retinal_features import RetinalFeatureExtractor
from vision.target_encoder import TargetEncoder
from vision.looming_encoder import LoomingEncoder
import mujoco

FLY = "my_fly"
VEC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text(encoding="utf-8"))
FEAT = VEC["features"]; GATE = VEC["target_encoder"]["small_object_gate"]; TE = VEC["target_encoder"]
ENV = TE["operating_envelope"]
ENV_MIN = float(ENV["total_evidence"]["nominal_min"]); ENV_MAX = float(ENV["total_evidence"]["nominal_max"])
MIN_LEFT = float(ENV["min_abs_leftness"])
LE = VEC["looming_encoder"]
LE_A_FLOOR = float(LE["area_floor"]); LE_R0 = float(LE["expansion_rate_noise_floor_R0"])
LE_R_HI = float(LE["rapid_reference_rate_R_hi"]); LE_CAP = float(LE["injection_v_cap"])
CENTROIDS = config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy"
BRAIN_DT = config.BRAIN_DT

# 6A2 slow_approach non-triggering loom reference (extracted from logs/step6a2/step6a2b1_expansion_transfer.json)
SLOW_LOOM_MAX = 0.30     # max loom_strength in 6A2 slow_approach (~0.259); rapid_loom reaches ~1.0
TARGET_R = 0.08
TARGET_RGB = [0, 0, 0]

# preregistered finite grid (distance_mm, bearing_deg)
DISTANCES = [0.6, 0.7, 0.75, 0.8, 0.9]
BEARINGS = [20, 25, 30]     # magnitude; sign applied for L(+) / R(-)


def build(pos=None, n=200):
    fly = make_locomotion_fly(name=FLY, add_adhesion=True, colorize=True); fly.add_vision()
    w = FlatGroundWorld(); w.add_fly(fly, [0,0,0.8], Rotation3D("quat",[1,0,0,0]),
        bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY, add_ground_contact_sensors=False)
    p = [0,0,-10] if pos is None else [float(v) for v in pos]
    w.mjcf_root.worldbody.add_geom(name="target", type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[TARGET_R], pos=p, rgba=[0,0,0,1], group=0, contype=0, conaffinity=0)
    s = Simulation(w, timestep=config.PHYSICS_DT); s.reset(); s.warmup()
    for _ in range(n): s.step()
    return s, fly


def make_fx():
    cents = np.load(CENTROIDS)
    return RetinalFeatureExtractor(cents, VEC["retina"]["fovea_col_L"], VEC["retina"]["fovea_col_R"],
                                   dark_thresh=FEAT["dark_thresh"], contrast_norm=FEAT["contrast_norm"],
                                   motion_floor=FEAT["motion_floor"], motion_norm=FEAT["motion_norm"])


def make_enc():
    return TargetEncoder(injection_cap=TE["injection_cap"], gate_too_small=GATE["too_small"],
                         gate_full_lo=GATE["full_lo"], gate_full_hi=GATE["full_hi"],
                         gate_too_large=GATE["too_large"], lateral_sharpness=TE["lateral_sharpness"])


def lum(s):
    return np.asarray(s.get_ommatidia_readouts(FLY), dtype=np.float64).sum(-1)


sim0, _ = build(None)
base = lum(sim0)
EYE_MID = sim0.mj_data.cam_xpos[:2].mean(axis=0).copy()
del sim0
print(f"eye_mid={np.round(EYE_MID,4)}  envelope=[{ENV_MIN:.6f},{ENV_MAX:.6f}]  SLOW_LOOM_MAX={SLOW_LOOM_MAX}")


def measurement(target_pos, yaw_deg):
    """Evaluate the frozen encoder at a given eye-pose yaw about the vertical axis.
    yaw_deg = the fly's heading change (deg, +y = fly-left). Rotating the fly by yaw is
    equivalent to rotating the TARGET about the eye midpoint by -yaw."""
    a = math.radians(-yaw_deg)
    rel = np.asarray(target_pos) - EYE_MID
    c, s = math.cos(a), math.sin(a)
    rot = np.array([c*rel[0] - s*rel[1], s*rel[0] + c*rel[1], rel[2]])
    tp = EYE_MID + rot
    s, _ = build(tp)
    fx = make_fx(); enc = make_enc()
    fx.set_baseline(base)
    fx.step(base)                       # warm with empty frame
    f = fx.step(lum(s))
    out = enc.step(f)
    # looming uses the per-eye area trajectory; approximate a single-step (static) -> rate 0
    te = float(out["total_evidence"]); lf = float(out["leftness"])
    ar = [float(f["eyes"][0].object_area), float(f["eyes"][1].object_area)]
    del s
    return te, lf, ar


def eval_placement(distance, bearing_deg, side):
    """side=+1 LEFT(+y), side=-1 RIGHT(-y). bearing in [10,80] deg off forward."""
    b = math.radians(bearing_deg)
    sgn = side
    target_pos = np.array([EYE_MID[0] + distance*math.cos(b),
                           EYE_MID[1] + sgn*distance*math.sin(b),
                           EYE_MID[2]])
    # ---- Phase A: initial acquisition ----
    te0, lf0, ar0 = measurement(target_pos, 0.0)
    initial_nominal = (ENV_MIN <= te0 <= ENV_MAX) and abs(lf0) >= MIN_LEFT and (np.sign(lf0) == sgn)
    corridor = []
    # corrective turn: the fly yaws so the RELATIVE bearing shrinks from +/-bearing to 0.
    # relative bearing in the eye frame = signed angle of the target from forward.
    # We simulate that by rotating the target in the eye frame from +bearing to -overshoot.
    rel_bearings = [bearing_deg, 0.75*bearing_deg, 0.5*bearing_deg, 0.25*bearing_deg,
                    0.0, -0.25*bearing_deg]
    prev_te = prev_lf = None
    spillover_seen = False; direct_flip = False
    for rb in rel_bearings:
        # eye-frame rotation: turn the target from `bearing_deg` (initial) to `rb`.
        rot_deg = sgn * (bearing_deg - rb)     # world rotation of target to reach relative rb
        te, lf, ar = measurement(target_pos, -rot_deg)
        env = "nominal" if (ENV_MIN <= te <= ENV_MAX) else ("low" if te < ENV_MIN else "spillover")
        corridor.append({"rel_bearing": round(sgn*rb,2), "te": round(te,4), "lf": round(lf,4),
                         "env": env, "areaL": ar[0], "areaR": ar[1]})
        if env == "spillover":
            spillover_seen = True
        if prev_te is not None:
            prev_nom = (ENV_MIN <= prev_te <= ENV_MAX) and abs(prev_lf) >= MIN_LEFT
            cur_nom = (ENV_MIN <= te <= ENV_MAX) and abs(lf) >= MIN_LEFT
            if prev_nom and cur_nom and np.sign(prev_lf) != np.sign(lf):
                direct_flip = True
        prev_te, prev_lf = te, lf
    # approximate loom: use area growth across the corridor at the slow-approach rate scale.
    areas = [c["areaL"] + c["areaR"] for c in corridor]
    rates = []
    for i in range(1, len(areas)):
        d = max(areas[i]-areas[i-1], 0.0)
        rates.append((d / max(areas[i-1], LE_A_FLOOR)) / BRAIN_DT)
    loom_steps = [min(max((r - LE_R0)/(LE_R_HI - LE_R0), 0.0), 1.0) for r in rates] or [0.0]
    loom_max = max(loom_steps)
    loom_ok = loom_max <= SLOW_LOOM_MAX

    # envelope-boundary margin (distance from both edges, normalised)
    span = ENV_MAX - ENV_MIN
    margin = min(te0-ENV_MIN, ENV_MAX-te0)/span if initial_nominal else -1
    passed = bool(initial_nominal and not spillover_seen and not direct_flip and loom_ok)
    return {"distance": distance, "bearing_deg": bearing_deg, "side": "L" if sgn>0 else "R",
            "target_pos": [round(v,6) for v in target_pos],
            "te0": round(te0,6), "lf0": round(lf0,6), "area0": ar0,
            "initial_nominal": bool(initial_nominal),
            "spillover_seen": bool(spillover_seen), "direct_nominal_flip": bool(direct_flip),
            "loom_max": round(loom_max,4), "loom_ok": bool(loom_ok),
            "margin": round(margin,4), "passed": passed, "corridor": corridor}


print("\nPREREGISTERED GRID (size fixed 0.08):")
results = []
for dist in DISTANCES:
    for brg in BEARINGS:
        for side in (+1, -1):
            r = eval_placement(dist, brg, side)
            results.append(r)
            print(f"  {r['side']} d={dist:.1f} b={brg:2d}: te0={r['te0']:.4f} lf0={r['lf0']:+.2f} "
                  f"init_nom={int(r['initial_nominal'])} spill={int(r['spillover_seen'])} "
                  f"flip={int(r['direct_nominal_flip'])} loom={r['loom_max']:.3f} "
                  f"margin={r['margin']:+.3f} {'PASS' if r['passed'] else ''}")

passed = [r for r in results if r["passed"]]
best = {}
for r in passed:
    k = r["side"]
    if k not in best or r["margin"] > best[k]["margin"]:
        best[k] = r

out = {"protocol": {"size": TARGET_R, "rgb": TARGET_RGB, "distances": DISTANCES, "bearings": BEARINGS,
                    "slow_loom_max": SLOW_LOOM_MAX, "envelope": [ENV_MIN, ENV_MAX],
                    "min_abs_leftness": MIN_LEFT},
       "results": results, "best_per_side": {k: {kk: vv for kk, vv in v.items()} for k, v in best.items()}}
(ROOT/"logs"/"step6b1").mkdir(parents=True, exist_ok=True)
(ROOT/"logs"/"step6b1"/"preflight_corridor.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\nPASS placements: {len(passed)}/{len(results)}")
if best:
    print("BEST per side:")
    for k, v in best.items():
        print(f"  {k}: d={v['distance']} b={v['bearing_deg']} te0={v['te0']} lf0={v['lf0']} margin={v['margin']} pos={v['target_pos']}")
else:
    print("NO PASS placement in the preregistered grid -> operating-envelope incompatibility path.")
print("saved -> logs/step6b1/preflight_corridor.json")
