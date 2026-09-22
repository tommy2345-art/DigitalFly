"""Step 6A2b-1 - relative retinal expansion transfer (retinal-only, no MaleCNS).

Defines a unit-cleared expansion variable and a low-parameter transfer:
    A(t)                = retinal object area (ommatidia above dark_thresh), responding eye
    A_floor             = calibrated background apparent-area noise (p99.5)
    relative_growth(t)  = max(0, A(t) - A(t-1)) / max(A(t-1), A_floor)
    expansion_rate(t)   = relative_growth(t) / vision_dt          [s^-1]
    R0                  = max(p99.5(static exp_rate), p99.5(receding positive exp_rate))
    R_hi                = median over rapid trials of peak expansion_rate
    x                   = (expansion_rate - R0) / (R_hi - R0)
    loom_strength       = clip(x, 0, 1)
    injection_v         = 0.8 * loom_strength

Conditions (both eyes' optical axes):
    static_large, receding, slow_approach, rapid_loom,
    abrupt_appearance_then_static   (onset control; NOT PASS/FAIL)

vision_dt = 20 ms (50 Hz, aligned to brain tick).
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "src"))
import config
from vision_world import build_vision_sim

OUT = config.LOGS_DIR / "step6a2"; OUT.mkdir(parents=True, exist_ok=True)
ENC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text())
VISION_DT = ENC["timing"]["vision_dt_s"]           # 0.020
DARK_THRESH = ENC["features"]["dark_thresh"]
TARGET_RGB = (0.0, 0.0, 0.0)
OBJ_R = 0.10
INJ_CAP = 0.8

AXIS_L = np.array([0.45, 0.89, -0.04]); AXIS_L /= np.linalg.norm(AXIS_L)
AXIS_R = np.array([0.45, -0.89, -0.04]); AXIS_R /= np.linalg.norm(AXIS_R)
SIDE = {"left": (0, AXIS_L), "right": (1, AXIS_R)}   # (eye_index_on_axis, axis)

# (label, kind, radii)
CONDS = [
    ("static_large",  "radii", [0.45, 0.45, 0.45, 0.45, 0.45, 0.45]),
    ("receding",      "radii", [0.35, 0.45, 0.55, 0.65, 0.75, 0.85]),
    ("slow_approach", "radii", [0.55, 0.53, 0.51, 0.49, 0.47, 0.45]),
    ("rapid_loom",    "radii", [0.75, 0.66, 0.57, 0.48, 0.39, 0.30]),
    ("abrupt_appear", "abrupt", None),   # empty,empty,then static large x4
]


def eye_areas(head, axis, radii):
    """Return per-frame, per-eye dark_area series over the given radii sequence."""
    series = []
    for r in radii:
        pos = head + axis * r
        sim, _, _ = build_vision_sim(target_pos=list(pos), target_size=OBJ_R, target_rgb=TARGET_RGB)
        lum = np.asarray(sim.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1)
        # baseline = empty scene for this head
        series.append(lum)
    return series


def build_baseline(head):
    sim0, _, _ = build_vision_sim(target_pos=None)
    return np.asarray(sim0.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1)


def areas_from_lum(lum_list, baseline):
    out = []
    for lum in lum_list:
        ev = np.clip(baseline - lum, 0.0, None)
        out.append([int((ev[e] > DARK_THRESH).sum()) for e in range(2)])
    return out


def exp_rate_series(areas_eye):
    """areas_eye: list of A(t) for one eye. Returns (rates, rel_growth) using A_floor."""
    rates = []; rel = []
    for t in range(1, len(areas_eye)):
        a_prev = areas_eye[t-1]; a_now = areas_eye[t]
        d = max(0, a_now - a_prev)
        rg = d / max(a_prev, A_FLOOR)
        rel.append(rg); rates.append(rg / VISION_DT)
    return rates, rel


# ------------------------------------------------------- A_floor from background noise
print("Step 6A2b-1 relative retinal expansion transfer (retinal-only)\n")
# background apparent area noise: empty/near-empty scene, tiny off-axis distractor
# flicker-free render -> measure apparent area of the baseline (residual dark pixels)
ex_head = None
sim0, _, _ = build_vision_sim(target_pos=None)
head0 = sim0.mj_data.cam_xpos[0].copy()
base0 = np.asarray(sim0.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1)
# sample apparent area across many random tiny objects far away (background-like)
bg_areas = []
rng = np.random.default_rng(0)
for _ in range(60):
    d = rng.normal(size=3); d[2] = abs(d[2]) * 0.3
    pos = head0 + np.array([0.6 + rng.normal()*0.2, rng.normal()*0.2, rng.normal()*0.05])
    sim, _, _ = build_vision_sim(target_pos=list(pos), target_size=0.005, target_rgb=TARGET_RGB)
    lum = np.asarray(sim.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1)
    ev = np.clip(base0 - lum, 0.0, None)
    bg_areas.append(max(int((ev[e] > DARK_THRESH).sum()) for e in range(2)))
A_FLOOR = max(1.0, float(np.percentile(bg_areas, 99.5)))
print(f"A_floor (background apparent-area noise, p99.5 of tiny-object area) = {A_FLOOR:.4f}")
print(f"  background area sample: max={max(bg_areas)} mean={np.mean(bg_areas):.2f}")

# ------------------------------------------------------- run conditions
records = {}
print("\n== conditions (responding eye) ==")
print(f"{'condition':>16} {'eye':>5} | {'A(t)':>26} | {'exp_rate [s^-1]':>30} | peakR")
for label, kind, radii in CONDS:
    rec = {}
    for side, (eye_idx, axis) in SIDE.items():
        baseline = build_baseline(head0)
        if kind == "radii":
            lums = eye_areas(head0, axis, radii)
            areas = areas_from_lum(lums, baseline)
        else:  # abrupt: empty, empty, then static large
            lums = []
            for _ in range(2):
                s, _, _ = build_vision_sim(target_pos=None)
                lums.append(np.asarray(s.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1))
            for _ in range(4):
                pos = head0 + axis * 0.45
                s, _, _ = build_vision_sim(target_pos=list(pos), target_size=OBJ_R, target_rgb=TARGET_RGB)
                lums.append(np.asarray(s.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1))
            areas = areas_from_lum(lums, baseline)
        a_eye = [fr[eye_idx] for fr in areas]
        rates, rel = exp_rate_series(a_eye)
        loom = [float(np.clip((r - 0.0) / 1.0, 0, 1)) for r in rates]  # provisional, R0/R_hi set below
        rec[side] = {"areas": a_eye, "rates": rates, "rel": rel, "eye_idx": eye_idx}
        peak = max(rates) if rates else 0.0
        print(f"{label:>16} {side:>5} | {str(a_eye):>26} | "
              f"{str([round(x,2) for x in rates]):>30} | {peak:.3f}")
    records[label] = rec

# ------------------------------------------------------- R0 and R_hi
all_static_rates = [r for s in ("left","right") for r in records["static_large"][s]["rates"]]
all_rec_rates = [r for s in ("left","right") for r in records["receding"][s]["rates"]]
static_p995 = float(np.percentile(all_static_rates, 99.5)) if all_static_rates else 0.0
receding_pos = [max(0.0, r) for r in all_rec_rates]
receding_p995 = float(np.percentile(receding_pos, 99.5)) if receding_pos else 0.0
R0 = max(static_p995, receding_p995)

rapid_peaks = [max(records["rapid_loom"][s]["rates"]) for s in ("left","right")]
# also treat each rapid trial's peak as a sample; only 2 axes here, so median of the two
R_hi = float(np.median(rapid_peaks))

print(f"\nR0 (noise floor, max[p99.5 static, p99.5 receding+]) = {R0:.4f} s^-1")
print(f"   static p99.5={static_p995:.4f}  receding+ p99.5={receding_p995:.4f}")
print(f"R_hi (median rapid trial peak rate) = {R_hi:.4f} s^-1  (rapid peaks: {[round(x,3) for x in rapid_peaks]})")

# ------------------------------------------------------- final loom_strength / injection
def loom_strength(rate):
    x = (rate - R0) / (R_hi - R0)
    return float(np.clip(x, 0.0, 1.0))

print("\n== loom_strength / injection_v (per condition, peak over frames) ==")
print(f"{'condition':>16} {'eye':>5} | {'peakRate':>9} {'peakLoom':>9} {'inj_v':>7} | {'onset frames loom':>20}")
final = {}
for label, _, _ in CONDS:
    final[label] = {}
    for s in ("left","right"):
        rates = records[label][s]["rates"]
        looms = [loom_strength(r) for r in rates]
        peak_loom = max(looms) if looms else 0.0
        inj = INJ_CAP * peak_loom
        # onset control: count of frames with loom>0 (esp. leading frames)
        final[label][s] = {"rates": rates, "looms": looms,
                           "peak_rate": max(rates) if rates else 0.0,
                           "peak_loom": peak_loom, "injection_v": inj}
        print(f"{label:>16} {s:>5} | {max(rates) if rates else 0:>9.3f} {peak_loom:>9.3f} {inj:>7.3f} | "
              f"{str([round(x,2) for x in looms]):>20}")

payload = {"protocol": {"vision_dt_s": VISION_DT, "obj_radius": OBJ_R,
                        "dark_thresh": DARK_THRESH, "injection_cap": INJ_CAP,
                        "A_floor": A_FLOOR, "R0": R0, "R_hi": R_hi,
                        "transfer": "loom_strength=clip((exp_rate-R0)/(R_hi-R0),0,1); injection_v=0.8*loom_strength",
                        "note": "retinal-only; calibration seeds 1000-1002; onset control is characterization only"},
           "records": records, "final": final}
(OUT / "step6a2b1_expansion_transfer.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"\nsaved -> {OUT/'step6a2b1_expansion_transfer.json'}")
