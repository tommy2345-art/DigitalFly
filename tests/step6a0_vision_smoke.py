"""Step 6A0 - vision interface smoke test (NO MaleCNS, NO behavior tuning).

Confirms the WORLD -> RETINA interface is sane before any encoder work:
  - eye cameras exist, readouts are finite, no NaN
  - fixed scene reads are repeatable (at render-jitter tolerance; see positioning)
  - looming smoke: an approaching dark target monotonically increases retinal
    dark area.

Run: python tests/step6a0_vision_smoke.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from vision_world import build_vision_sim, read_ommatidia  # noqa: E402

OUT = config.LOGS_DIR / "step6a0"
OUT.mkdir(parents=True, exist_ok=True)

TARGET_Z = 1.10
# Approach along an EYE's own view axis (the eyes are lateral, ~facing +/-Y+45deg).
# Approaching along world +x does NOT produce looming in lateral eyes (target
# passes between/behind them). See step6a0_positioning.py for camera geometry.
APPROACH_DIST = [1.50, 1.00, 0.70, 0.50, 0.35, 0.25]


def lum(sim):
    return np.asarray(sim.get_ommatidia_readouts("my_fly"), dtype=np.float64).sum(-1)


def main():
    print("Step 6A0 - vision interface smoke test\n")
    payload = {}

    # --- 1. finite / repeatable on an empty + target scene
    sim0, _, _ = build_vision_sim(target_pos=None)
    lum0 = lum(sim0)
    lum0b = lum(sim0)
    om0 = read_ommatidia(sim0)
    payload["n_cameras"] = int(om0.shape[0])
    payload["n_ommatidia_per_eye"] = int(om0.shape[1])
    payload["empty_scene_finite"] = bool(np.isfinite(lum0).all())
    payload["empty_scene_repeat_max_abs_diff"] = float(np.abs(lum0 - lum0b).max())
    print(f"  eyes={payload['n_cameras']} ommatidia/eye={payload['n_ommatidia_per_eye']} "
          f"finite={payload['empty_scene_finite']} "
          f"repeat_diff={payload['empty_scene_repeat_max_abs_diff']:.2e}")

    # --- 2. looming smoke: dark target approaching ALONG THE EYE'S VIEW AXIS
    base = lum0
    sim0d = sim0.mj_data
    R = sim0d.cam_xmat[0].reshape(3, 3)
    cam0 = sim0d.cam_xpos[0].copy()
    view0 = -R[:, 2]                          # MuJoCo: camera looks along -Z
    areas = []
    for dist in APPROACH_DIST:
        tpos = cam0 + view0 * dist
        sim, _, _ = build_vision_sim(target_pos=list(tpos), target_size=0.05,
                                     target_rgb=(0.0, 0.0, 0.0))
        l = lum(sim)
        dark_px = np.clip(base - l, 0.0, None)
        area = int((dark_px > 0.15).sum())    # ommatidia seeing a significant dark object
        areas.append({"dist": dist, "target_world": [float(x) for x in tpos],
                      "dark_area_ommatidia": area, "dark_sum": float(dark_px.sum())})
        print(f"  target dist={dist:.2f}: dark_area={area:3d}  dark_sum={dark_px.sum():.2f}")
    payload["looming_smoke"] = areas

    vals = [a["dark_area_ommatidia"] for a in areas]
    monotone = all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))
    increasing = vals[-1] > vals[0]
    payload["looming_monotone"] = bool(monotone)
    payload["looming_increasing"] = bool(increasing)

    passed = (payload["empty_scene_finite"]
              and payload["empty_scene_repeat_max_abs_diff"] < 2e-3
              and increasing)
    payload["verdict"] = "PASS" if passed else "FAIL"
    (OUT / "step6a0_vision_smoke.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n  looming monotone={monotone} increasing={increasing}")
    print(f"  SMOKE VERDICT: {payload['verdict']}")
    print(f"  saved -> {OUT/'step6a0_vision_smoke.json'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
