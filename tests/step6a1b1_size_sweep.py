"""Step 6A1b-1 - size sweep -> low-evidence / nominal / spillover regions.

Fixed: pure black, radius 0.45, same approach motion. Vary ONLY size.
Sizes: 0.05 0.06 0.07 0.08 0.09 0.10 0.11
Angles: -40 -20 0 +20 +40  (add +-60 only if spillover appears at 0.10/0.11)
Seeds: 1000 1001 1002 (diagnostic/calibration)

S1=0.08 is the provisional nominal calibration anchor.
No encoder/decoder/criterion changes.
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src"))
import config
from step6a1b_harness import (make_extractor_encoder, encode_target, measure,
                              summarise, K_CORE_ANGLES)

OUT = config.LOGS_DIR / "step6a1"; OUT.mkdir(parents=True, exist_ok=True)
SIZES = [0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11]
ANGLES = [-40, -20, 0, 20, 40]
SEEDS = [1000, 1001, 1002]

ex, enc, head = make_extractor_encoder()

all_rows = []
print("Step 6A1b-1 size sweep (black target, fixed radius/motion)\n")
print(f"{'size':>5} | {'verdict':>32} | core_sign | medmargin | minLEFT | ctrTurn")
for size in SIZES:
    rows = []
    for az in ANGLES:
        e = encode_target(ex, enc, head, az, size=size)
        for seed in SEEDS:
            rows.append(measure(seed, az, e))
    s = summarise(rows, SEEDS)
    for r in rows:
        r["size"] = size
    all_rows.extend(rows)
    print(f"{size:>5.2f} | {s['verdict']:>32} | {str(s['core_sign_all_seeds']):>9} | "
          f"{s['median_margin_quanta']:>9.2f} | {s['min_abs_leftness_core']:>7.2f} | "
          f"{s['centre_max_abs_turn']:>7.3f}")

# per-angle detail for the nominal anchor and boundaries
print("\nper-angle detail (mean over seeds):")
print(f"{'size':>5} {'az':>4} | {'totEv':>6} {'left':>6} {'injL':>5} {'injR':>5} | "
      f"{'raw':>6} {'corr':>6} {'marQ':>6} {'turn':>7}")
for size in SIZES:
    for az in ANGLES:
        sub = [r for r in all_rows if r["size"] == size and r["azimuth_deg"] == az]
        m = lambda k: float(np.mean([r[k] for r in sub]))
        print(f"{size:>5.2f} {az:>+4d} | {m('retinal_total_evidence'):>6.2f} "
              f"{m('retinal_leftness'):>+6.2f} {m('inj_L'):>5.2f} {m('inj_R'):>5.2f} | "
              f"{m('raw_delta_pop'):>+6.2f} {m('delta_corr'):>+6.2f} "
              f"{m('signed_margin_quanta'):>+6.2f} {m('turn_cmd'):>+7.3f}")

payload = {"protocol": {"sizes": SIZES, "angles": ANGLES, "seeds": SEEDS,
                        "radius": 0.45, "rgb": [0, 0, 0], "q": 1.0/(6*0.2),
                        "nominal_anchor": 0.08,
                        "criteria": {"leftness_min": 0.8, "margin_min_q": 3.0,
                                     "margin_pref_q": 4.0},
                        "note": "no param changes; S1=0.08 provisional anchor only"},
           "rows": all_rows}
(OUT / "step6a1b1_size_sweep.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"\nsaved -> {OUT/'step6a1b1_size_sweep.json'}")
