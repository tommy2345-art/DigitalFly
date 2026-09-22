"""Step 6A2a - retinal expansion (looming) characterization. NO MaleCNS, NO body.

Along EACH eye's own optical axis (established in 6A0; eyes are lateral ~157 deg,
no forward fovea), run 4 pre-registered conditions:
    static_large : a large dark object held still
    receding     : object moves APPROACH->away (negative expansion)
    slow_approach: object approaches slowly
    rapid_loom   : object approaches rapidly

Per frame we record retinal-domain quantities only:
    dark_area(t)        # ommatidia with dark evidence > thresh
    dark_sum(t)         # summed dark evidence (contrast evidence)
    contrast            # clipped dark_sum / contrast_norm
    expansion_abs(t)    = max(0, A(t) - A(t-1))
    expansion_rel(t)    = max(0, (A(t)-A(t-1)) / max(A(t-1), eps))
plus eye identity / leftness (per-eye, so 'side' is well-defined).

First we MEASURE the expansion noise floor from render jitter (fixed scene, no
motion) -> p99 / p99.5. Thresholds come from that distribution, NOT a hand-written
epsilon.

This is characterization; no transfer formula is fixed here.
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "src"))
import config
from vision_world import build_vision_sim
from vision.retinal_features import RetinalFeatureExtractor

OUT = config.LOGS_DIR / "step6a2"; OUT.mkdir(parents=True, exist_ok=True)
ENC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text())
CENT = np.load(config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy")

# eye optical axes (world dir) from 6A0 empirical measurement
AXIS_L = np.array([0.45, 0.89, -0.04]); AXIS_L /= np.linalg.norm(AXIS_L)
AXIS_R = np.array([0.45, -0.89, -0.04]); AXIS_R /= np.linalg.norm(AXIS_R)

DARK_THRESH = ENC["features"]["dark_thresh"]
TARGET_RGB = (0.0, 0.0, 0.0)     # black, max contrast
SIDE = {"left": AXIS_L, "right": AXIS_R}

# (label, radius start, radius end, n_frames)  along the eye axis
CONDITIONS = [
    ("static_large",  0.45, 0.45, 6),   # held still
    ("receding",      0.35, 0.75, 6),   # moves away -> shrinking
    ("slow_approach", 0.55, 0.45, 6),   # approaches slowly
    ("rapid_loom",    0.75, 0.30, 6),   # approaches rapidly
]
# object radius chosen LARGE so it is clearly a "large object" for looming
OBJ_R = 0.10


def make_extractor():
    ex = RetinalFeatureExtractor(CENT, ENC["retina"]["fovea_col_L"], ENC["retina"]["fovea_col_R"],
        dark_thresh=DARK_THRESH, contrast_norm=ENC["features"]["contrast_norm"],
        motion_floor=ENC["features"]["motion_floor"], motion_norm=ENC["features"]["motion_norm"])
    sim0, _, _ = build_vision_sim(target_pos=None)
    ex.set_baseline(np.asarray(sim0.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1))
    head = sim0.mj_data.cam_xpos[0].copy()
    return ex, head


def eye_records(ex, head, side_axis, radii):
    """Step the extractor along one eye axis; return per-frame per-eye records."""
    recs = []
    for r in radii:
        pos = head + side_axis * r
        sim, _, _ = build_vision_sim(target_pos=list(pos), target_size=OBJ_R, target_rgb=TARGET_RGB)
        feats = ex.step(np.asarray(sim.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1))
        frame = []
        for e in feats["eyes"]:
            frame.append({"dark_area": int(e.object_area),
                          "dark_sum": float(e.dark_evidence.sum()),
                          "contrast": float(e.contrast_score)})
        recs.append(frame)
    return recs


def expansion_series(frames):
    """frames: list of per-eye dicts. Return per-eye abs/rel expansion series."""
    n = len(frames)
    out = []
    for e in range(2):
        absx, relx = [], []
        for t in range(1, n):
            a_prev = frames[t-1][e]["dark_area"]; a_now = frames[t][e]["dark_area"]
            d = a_now - a_prev
            absx.append(max(0, d))
            relx.append(max(0.0, d / max(a_prev, 1e-9)))
        out.append({"expansion_abs": absx, "expansion_rel": relx})
    return out


# ---------------------------------------------------------------- noise floor
print("Step 6A2a - retinal expansion characterization (no MaleCNS, no body)\n")
print("== expansion noise floor (fixed scene, repeated renders) ==")
ex, head = make_extractor()
fixed_recs = []
for _ in range(10):
    sim, _, _ = build_vision_sim(target_pos=list(head + AXIS_L * 0.45), target_size=OBJ_R,
                                 target_rgb=TARGET_RGB)
    feats = ex.step(np.asarray(sim.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1))
    # a fixed scene re-fed: baseline-diff jitter -> expansion between identical frames
    fixed_recs.append([{"dark_area": int(e.object_area), "dark_sum": float(e.dark_evidence.sum()),
                        "contrast": float(e.contrast_score)} for e in feats["eyes"]])
jit_abs = []
for t in range(1, len(fixed_recs)):
    for e in range(2):
        a_prev = fixed_recs[t-1][e]["dark_area"]; a_now = fixed_recs[t][e]["dark_area"]
        jit_abs.append(abs(a_now - a_prev))
jit_abs = np.array(jit_abs) if jit_abs else np.array([0.0])
floor_p99 = float(np.percentile(jit_abs, 99))
floor_p995 = float(np.percentile(jit_abs, 99.5))
floor_max = float(jit_abs.max())
print(f"  jitter |dArea| -> p99={floor_p99:.3f} p99.5={floor_p995:.3f} max={floor_max:.3f}")
# also dark_sum jitter
sum_jit = []
for t in range(1, len(fixed_recs)):
    for e in range(2):
        sum_jit.append(abs(fixed_recs[t][e]["dark_sum"] - fixed_recs[t-1][e]["dark_sum"]))
sum_jit = np.array(sum_jit)
print(f"  jitter |dSum|  -> p99={np.percentile(sum_jit,99):.4f} max={sum_jit.max():.4f}")

EXPANSION_FLOOR = max(1.0, floor_p995)   # area-count units; >=1 ommatidium
print(f"  adopted expansion noise floor (area units) = {EXPANSION_FLOOR:.3f}")

# ---------------------------------------------------------------- conditions
results = {}
print("\n== conditions (per eye, along that eye's own axis) ==")
print(f"{'condition':>14} {'eye':>5} | {'A(t) series':>26} | {'dA':>18} | {'relA max':>9} | {'contrast max':>12}")
summary = {}
for label, r0, r1, nf in CONDITIONS:
    radii = np.linspace(r0, r1, nf)
    cond = {}
    for side, axis in SIDE.items():
        ex, head = make_extractor()          # fresh extractor per condition/side
        frames = eye_records(ex, head, axis, radii)
        exp = expansion_series(frames)
        cond[side] = {"frames": frames, "expansion": exp}
    # the RESPONDING eye is the one on whose axis the target moves
    for side, eye_idx in (("left", 0), ("right", 1)):
        fr = cond[side]["frames"]; ex_series = cond[side]["expansion"][eye_idx]
        areas = [f[eye_idx]["dark_area"] for f in fr]
        cs = [f[eye_idx]["contrast"] for f in fr]
        dA = ex_series["expansion_abs"]; relA = ex_series["expansion_rel"]
        print(f"{label:>14} {side:>5} | {str(areas):>26} | {str(dA):>18} | "
              f"{max(relA) if relA else 0:>9.3f} | {max(cs) if cs else 0:>12.3f}")
        summary.setdefault(label, {})[side] = {
            "areas": areas, "dA": dA, "relA": relA,
            "positive_area_above_floor": [x for x in areas if x > 0],
            "max_expansion_abs": max(dA) if dA else 0,
            "max_expansion_rel": max(relA) if relA else 0,
        }

payload = {"protocol": {"obj_radius": OBJ_R, "rgb": list(TARGET_RGB),
                        "dark_thresh": DARK_THRESH, "axis_L": AXIS_L.tolist(),
                        "axis_R": AXIS_R.tolist(),
                        "conditions": [[l, r0, r1, nf] for l, r0, r1, nf in CONDITIONS],
                        "expansion_floor_area_units": EXPANSION_FLOOR,
                        "jitter_dArea": {"p99": floor_p99, "p99.5": floor_p995,
                                         "max": floor_max},
                        "note": "characterization only; no transfer fixed"},
           "conditions": results, "summary": summary}
(OUT / "step6a2a_expansion_characterization.json").write_text(
    json.dumps(payload, indent=2), encoding="utf-8")
print(f"\nsaved -> {OUT/'step6a2a_expansion_characterization.json'}")
