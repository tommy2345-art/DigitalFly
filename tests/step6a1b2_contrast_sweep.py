"""Step 6A1b-2 - contrast downward sweep -> contrast detectability threshold.

Fixed: size=0.08 (nominal anchor), radius 0.45, same approach motion.
Vary ONLY the physical target intensity (target_rgb), which maps to the
rendered contrast_score. NOT an artificial "contrast multiplier": target_rgb is
the real material diffuse value fed to the renderer.

Levels (measured contrast_score at az=+20, size 0.08, from probe):
  C1.00 black (0,0,0)        -> contrast ~0.51  (nominal / max)
  C0.80 (0.2,0.2,0.2)        -> ~0.41
  C0.60 (0.4,0.4,0.4)        -> ~0.31
  C0.40 (0.6,0.6,0.6)        -> ~0.22
  C0.20 (0.8,0.8,0.8)        -> ~0.13
Angles -40 -20 0 +20 +40; seeds 1000/1001/1002.
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "src"))
import config
from step6a1b_harness import (make_extractor_encoder, encode_target, measure,
                              summarise)

OUT = config.LOGS_DIR / "step6a1"; OUT.mkdir(parents=True, exist_ok=True)
SIZE = 0.08
# (label, rgb) - physical material intensity, linear gray levels
LEVELS = [("C1.00", (0.0, 0.0, 0.0)),
          ("C0.80", (0.2, 0.2, 0.2)),
          ("C0.60", (0.4, 0.4, 0.4)),
          ("C0.40", (0.6, 0.6, 0.6)),
          ("C0.20", (0.8, 0.8, 0.8))]
ANGLES = [-40, -20, 0, 20, 40]
SEEDS = [1000, 1001, 1002]

ex, enc, head = make_extractor_encoder()

all_rows = []
print("Step 6A1b-2 contrast sweep (size=0.08, physical rgb levels)\n")
print(f"{'level':>6} {'rgb':>18} | {'verdict':>28} | core_sign | medmargin | minLEFT | ctrTurn")
for label, rgb in LEVELS:
    rows = []
    for az in ANGLES:
        e = encode_target(ex, enc, head, az, size=SIZE, rgb=rgb)
        for seed in SEEDS:
            rows.append(measure(seed, az, e))
    s = summarise(rows, SEEDS)
    for r in rows:
        r["contrast_level"] = label; r["rgb"] = list(rgb); r["size"] = SIZE
    all_rows.extend(rows)
    print(f"{label:>6} {str(rgb):>18} | {s['verdict']:>28} | {str(s['core_sign_all_seeds']):>9} | "
          f"{s['median_margin_quanta']:>9.2f} | {s['min_abs_leftness_core']:>7.2f} | "
          f"{s['centre_max_abs_turn']:>7.3f}")

print("\nper-angle detail (mean over seeds):")
print(f"{'level':>6} {'az':>4} | {'totEv':>6} {'left':>6} {'cL':>5} {'cR':>5} | "
      f"{'raw':>6} {'corr':>6} {'marQ':>6} {'turn':>7}")
for label, rgb in LEVELS:
    for az in ANGLES:
        sub = [r for r in all_rows if r["contrast_level"] == label and r["azimuth_deg"] == az]
        m = lambda k: float(np.mean([r[k] for r in sub]))
        print(f"{label:>6} {az:>+4d} | {m('retinal_total_evidence'):>6.2f} "
              f"{m('retinal_leftness'):>+6.2f} {m('contrast_L'):>5.2f} {m('contrast_R'):>5.2f} | "
              f"{m('raw_delta_pop'):>+6.2f} {m('delta_corr'):>+6.2f} "
              f"{m('signed_margin_quanta'):>+6.2f} {m('turn_cmd'):>+7.3f}")

payload = {"protocol": {"size": SIZE, "levels": [[l, list(r)] for l, r in LEVELS],
                        "angles": ANGLES, "seeds": SEEDS, "radius": 0.45,
                        "q": 1.0/(6*0.2),
                        "note": "physical material intensity; not a contrast multiplier",
                        "criteria": {"leftness_min": 0.8, "margin_min_q": 3.0}},
           "rows": all_rows}
(OUT / "step6a1b2_contrast_sweep.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"\nsaved -> {OUT/'step6a1b2_contrast_sweep.json'}")
