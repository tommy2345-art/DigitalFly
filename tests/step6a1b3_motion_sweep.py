"""Step 6A1b-3 - motion sweep -> is the LC10a encoder motion-GATED or motion-ENHANCED?

Fixed: size=0.08, black, radius 0.45. Vary ONLY the target's motion, specified
in RETINAL-DOMAIN terms (arc displacement per 20 ms brain frame), not labels.

Motion conditions (target trajectory straight AHEAD-ward along its azimuth,
approximately along the eye view axis so retinal growth is visible):
  static      : target does not move (0 displacement)
  v_slow      : ~0.02 m/frame approach  (small retinal growth)
  v_med       : ~0.05 m/frame
  v_fast      : ~0.10 m/frame

For each, we measure per-eye motion_score and the full downstream chain, and
record retinal displacement (arc length moved between frames).

Key question (explicit): does the CURRENT formula
    target_score = contrast_score * small_object_gate * motion_score
force static targets to invisibility (motion_GATE), or merely enhance them?
This is characterization only - the formula is NOT changed here.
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
from vision.target_encoder import TargetEncoder
from step6a1b_harness import run_decoder, expected_sign, Q, summarise, make_extractor_encoder

OUT = config.LOGS_DIR / "step6a1"; OUT.mkdir(parents=True, exist_ok=True)
SIZE = 0.08
RGB = (0.0, 0.0, 0.0)
RADIUS = 0.45
ANGLES = [-40, -20, 0, 20, 40]
SEEDS = [1000, 1001, 1002]

# (label, approach displacement m per frame)
MOTIONS = [("static", 0.0), ("v_slow", 0.02), ("v_med", 0.05), ("v_fast", 0.10)]

ex, enc, head = make_extractor_encoder()


def encode_motion(az, disp):
    """Target moves AHEAD-ward (increasing x) along its azimuth, by disp/frame.
    disp=0 -> static single frame (motion_score must be ~0)."""
    a = np.deg2rad(az)
    # start at radius; each frame move closer by disp along the radial direction
    if disp == 0.0:
        steps = [RADIUS]
    else:
        n = 4
        steps = [RADIUS - disp * k for k in range(n)]
    feats = None; out = None
    arc = []
    prev = None
    for r in steps:
        pos = head + np.array([r * np.cos(a), r * np.sin(a), 0.0])
        if prev is not None:
            arc.append(float(np.linalg.norm(pos - prev)))
        prev = pos
        sim, _, _ = build_vision_sim(target_pos=list(pos), target_size=SIZE, target_rgb=RGB)
        feats = ex.step(np.asarray(sim.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1))
        out = enc.step(feats)
    out["motion_L"] = feats["eyes"][0].appearance_change_score
    out["motion_R"] = feats["eyes"][1].appearance_change_score
    out["world_disp_per_frame"] = disp
    out["mean_arc_per_frame"] = float(np.mean(arc)) if arc else 0.0
    return out


all_rows = []
print("Step 6A1b-3 motion sweep (size=0.08, black, radial approach)\n")
print(f"{'motion':>7} {'disp/frame':>10} | {'verdict':>28} | core_sign | medmargin | ctrTurn | motion_L/R @+20")
for label, disp in MOTIONS:
    rows = []
    for az in ANGLES:
        e = encode_motion(az, disp)
        for seed in SEEDS:
            m = {"azimuth_deg": az, "seed": seed}
            L, R = e["injection_v_L"], e["injection_v_R"]
            half = 0.5 * (L + R)
            rt = run_decoder(seed, L, R); db = run_decoder(seed, half, half)
            exp = expected_sign(az)
            m.update({
                "retinal_total_evidence": e["total_evidence"],
                "retinal_leftness": e["leftness"],
                "salience_L": e["salience_L"], "salience_R": e["salience_R"],
                "motion_L": e["motion_L"], "motion_R": e["motion_R"],
                "inj_L": L, "inj_R": R,
                "raw_delta_pop": rt["raw_delta_pop"],
                "no_stim_baseline_delta": rt["baseline_delta"],
                "delta_corr": rt["delta_corr"], "effective_delta": rt["effective_delta"],
                "turn_cmd": rt["turn_cmd"],
                "signed_margin_quanta": exp * rt["delta_corr"] / Q if exp != 0 else 0.0,
                "matched_ref_delta_pop": db["raw_delta_pop"],
                "lateral_component": rt["raw_delta_pop"] - db["raw_delta_pop"],
                "anchor_L": rt["anchor_L"], "anchor_R": rt["anchor_R"],
                "motion_label": label, "world_disp_per_frame": disp,
                "mean_arc_per_frame": e["mean_arc_per_frame"],
            })
            rows.append(m)
    s = summarise(rows, SEEDS)
    for r in rows:
        all_rows.append(r)
    e20 = next(r for r in rows if r["azimuth_deg"] == 20)
    print(f"{label:>7} {disp:>10.2f} | {s['verdict']:>28} | {str(s['core_sign_all_seeds']):>9} | "
          f"{s['median_margin_quanta']:>9.2f} | {s['centre_max_abs_turn']:>7.3f} | "
          f"{e20['motion_L']:.3f}/{e20['motion_R']:.3f}")

print("\nper-angle detail (mean over seeds):")
print(f"{'motion':>7} {'az':>4} | {'totEv':>6} {'left':>6} {'motL':>5} {'motR':>5} | "
      f"{'salL':>5} {'salR':>5} {'injL':>5} {'injR':>5} | {'raw':>6} {'marQ':>6} {'turn':>7}")
for label, disp in MOTIONS:
    for az in ANGLES:
        sub = [r for r in all_rows if r["motion_label"] == label and r["azimuth_deg"] == az]
        mm = lambda k: float(np.mean([r[k] for r in sub]))
        print(f"{label:>7} {az:>+4d} | {mm('retinal_total_evidence'):>6.2f} "
              f"{mm('retinal_leftness'):>+6.2f} {mm('motion_L'):>5.3f} {mm('motion_R'):>5.3f} | "
              f"{mm('salience_L'):>5.2f} {mm('salience_R'):>5.2f} {mm('inj_L'):>5.2f} {mm('inj_R'):>5.2f} | "
              f"{mm('raw_delta_pop'):>+6.2f} {mm('signed_margin_quanta'):>+6.2f} {mm('turn_cmd'):>+7.3f}")

payload = {"protocol": {"size": SIZE, "rgb": list(RGB), "radius": RADIUS,
                        "motions": [[l, d] for l, d in MOTIONS], "angles": ANGLES,
                        "seeds": SEEDS, "q": Q,
                        "note": "motion in radial displacement/frame; formula unchanged"},
           "rows": all_rows}
(OUT / "step6a1b3_motion_sweep.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"\nsaved -> {OUT/'step6a1b3_motion_sweep.json'}")
