"""Step 6A1 prerequisite - OFFLINE OPTICAL CALIBRATION.

Determines, per eye:
  - the image column axis direction (does col increase = which visual direction?)
  - a sign factor s_L, s_R such that local_azimuth = s_eye * (col - col_center)

Crucially, we DO NOT assume eye0 and eye1 share a sign. The eyes are mirror
symmetric, so we measure each independently against KNOWN world targets.

This is an OFFLINE calibration step. The runtime encoder never reads world
coordinates; it only uses these frozen sign factors + the retinal readout.

Run: python tests/step6a1_optical_calibration.py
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

OUT = config.LOGS_DIR / "step6a1"
OUT.mkdir(parents=True, exist_ok=True)
CENTROIDS_FILE = config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy"


def lum(sim):
    return np.asarray(sim.get_ommatidia_readouts("my_fly"), dtype=np.float64).sum(-1)


def dark_centroid_col(eye_lum, base_lum):
    """Column-centroid of the dark-evidence blob for one eye (image col space)."""
    ev = np.clip(base_lum - eye_lum, 0.0, None)
    if ev.sum() <= 1e-9:
        return None, 0.0
    cent = np.load(CENTROIDS_FILE)
    col = cent[:, 1]
    return float((ev * col).sum() / ev.sum()), float(ev.sum())


def main():
    print("Step 6A1-pre - offline optical calibration\n")
    if not CENTROIDS_FILE.exists():
        raise SystemExit("run step6a0 first to produce ommatidia_centroids.npy")

    cent = np.load(CENTROIDS_FILE)
    col_center = float(cent[:, 1].mean())

    sim0, _, _ = build_vision_sim(target_pos=None)
    base = lum(sim0)
    d = sim0.mj_data
    view = []
    for i in range(sim0.mj_model.ncam):
        R = d.cam_xmat[i].reshape(3, 3)
        view.append(-R[:, 2])
    view = np.array(view)

    # world azimuth sweep: place dark targets at a fixed radius, varying angle
    # in the horizontal plane around the fly head, at eye height.
    head = d.cam_xpos[0].copy()
    head[2] = d.cam_xpos[0][2]
    radius = 0.45
    # azimuth measured from world +x (fly forward), positive = toward +y (fly left)
    azimuths = [-60, -40, -20, -10, 0, 10, 20, 40, 60]
    rows = []
    for az in azimuths:
        a = np.deg2rad(az)
        tpos = head + np.array([radius * np.cos(a), radius * np.sin(a), 0.0])
        sim, _, _ = build_vision_sim(target_pos=list(tpos), target_size=0.05,
                                     target_rgb=(0.0, 0.0, 0.0))
        l = lum(sim)
        c0, s0 = dark_centroid_col(l[0], base[0])
        c1, s1 = dark_centroid_col(l[1], base[1])
        rows.append({"azimuth_deg": az, "target_world": [float(x) for x in tpos],
                     "eye0_centroid_col": c0, "eye0_dark_sum": s0,
                     "eye1_centroid_col": c1, "eye1_dark_sum": s1})
        print(f"  az={az:+4d}: eye0 col={c0 if c0 is None else round(c0,1)} "
              f"sum={s0:.2f} | eye1 col={c1 if c1 is None else round(c1,1)} sum={s1:.2f}")

    # ---- derive per-eye sign: does col increase with world azimuth? ----
    def fit_sign(cols, azs):
        pairs = [(c, a) for c, a in zip(cols, azs) if c is not None]
        if len(pairs) < 3:
            return None
        c = np.array([p[0] for p in pairs]); a = np.array([p[1] for p in pairs])
        # positive slope => col increases with world azimuth
        slope = np.polyfit(a, c, 1)[0]
        return 1 if slope > 0 else -1, float(slope)

    s0_fit = fit_sign([r["eye0_centroid_col"] for r in rows], azimuths)
    s1_fit = fit_sign([r["eye1_centroid_col"] for r in rows], azimuths)

    payload = {"radius_m": radius, "col_center": col_center, "sweep": rows,
               "cam_view_dirs": [[float(x) for x in v] for v in view]}
    print()
    for name, fit in (("eye0", s0_fit), ("eye1", s1_fit)):
        if fit is None:
            print(f"  {name}: INSUFFICIENT DATA (target never entered this eye)")
        else:
            print(f"  {name}: sign s={fit[0]:+d} (col vs world-azimuth slope={fit[1]:+.3f})")

    # NOTE: the two eyes are mirror-symmetric, so we EXPECT s0 != s1.
    if s0_fit and s1_fit:
        payload["s_L"] = int(s0_fit[0])     # left eye = cam0
        payload["s_R"] = int(s1_fit[0])     # right eye = cam1
        print(f"\n  derived s_L(cam0)={payload['s_L']:+d}  s_R(cam1)={payload['s_R']:+d}")
        print(f"  mirror-symmetric as expected (s_L != s_R): {payload['s_L'] != payload['s_R']}")

    (OUT / "step6a1_optical_calibration.json").write_text(json.dumps(payload, indent=2),
                                                          encoding="utf-8")
    print(f"\nsaved -> {OUT/'step6a1_optical_calibration.json'}")
    return 0 if (s0_fit and s1_fit) else 1


if __name__ == "__main__":
    raise SystemExit(main())
