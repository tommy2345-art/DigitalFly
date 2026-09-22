"""Step 6A0 - positioning test: EMPIRICALLY establish eye identity & optics.

We do NOT trust "eye[0]=left, eye[1]=right" (even though FlyGym documents it)
and we do NOT trust image handedness. We place a dark target at a KNOWN world
position and observe which eye responds, then derive identity from data.

Key discovery (recorded here so future-us doesn't re-learn it):
  The NeuroMechFly eye cameras are LATERAL with a very wide FOV (~157 deg).
  - cam0 = my_fly/l_eye_cam_camera -> view direction ~ (+0.45, +0.89, -0.04)
       i.e. toward world +Y = the fly's LEFT.
  - cam1 = my_fly/r_eye_cam_camera -> view direction ~ (+0.45, -0.89, -0.04)
       i.e. toward world -Y = the fly's RIGHT.
  Each camera's view direction = -(3rd column of cam_xmat)  [MuJoCo: looks along -Z].
  Therefore "the target is in front of a given eye" must be computed by
  projecting the target onto THAT eye's own axes, not by world +x.

Run: python tests/step6a0_positioning.py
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

TARGET_DIST = 0.40
TARGET_SZ = 0.06
DARK = (0.0, 0.0, 0.0)


def lum(sim):
    return np.asarray(sim.get_ommatidia_readouts("my_fly"), dtype=np.float64).sum(-1)


def cam_geom(sim):
    d = sim.mj_data
    out = []
    for i in range(sim.mj_model.ncam):
        R = d.cam_xmat[i].reshape(3, 3)
        out.append({"cam_id": int(i), "xpos": d.cam_xpos[i].copy(),
                    "view_dir": (-R[:, 2]).copy()})   # MuJoCo looks along -Z
    return out


def main():
    print("Step 6A0 - positioning test (empirical eye identity/optics)\n")
    sim0, _, _ = build_vision_sim(target_pos=None)
    base = lum(sim0)
    cams = cam_geom(sim0)
    print("camera geometry:")
    for c in cams:
        print(f"  cam{c['cam_id']}: xpos={np.round(c['xpos'],3)} view_dir={np.round(c['view_dir'],3)}")
    # derive left/right from +Y (left) / -Y (right), from VIEW DIRECTION only
    left_cam = int(np.argmax([c["view_dir"][1] for c in cams]))
    right_cam = int(np.argmin([c["view_dir"][1] for c in cams]))
    print(f"  -> derived LEFT eye cam = {left_cam}, RIGHT eye cam = {right_cam}")

    results = {}
    # place target along each eye's own view axis (in FRONT of that eye)
    for label, cam_idx in (("left_eye_front", left_cam), ("right_eye_front", right_cam)):
        c = cams[cam_idx]
        tpos = c["xpos"] + c["view_dir"] * TARGET_DIST
        sim, _, _ = build_vision_sim(target_pos=list(tpos), target_size=TARGET_SZ,
                                     target_rgb=DARK)
        l = lum(sim); l2 = lum(sim)   # repeat read
        d = base - l                  # positive = darker than baseline
        # NOTE: eye rendering has a documented +/-1 LSB nondeterminism in the
        # raw MuJoCo frame, which propagates to ~1e-4 per-ommatidium after
        # averaging. Determinism is asserted at atol=2e-3, far below the
        # target dark-signal (~2.7) but above the render jitter.
        repeat_ok = bool(np.allclose(l, l2, atol=2e-3, rtol=0.0))
        results[label] = {
            "cam_placed": cam_idx, "target_world": [float(x) for x in tpos],
            "per_eye_dark_sum": [float(d[0].sum()), float(d[1].sum())],
            "per_eye_dark_peak": [float(d[0].max()), float(d[1].max())],
            "responder": int(np.argmax([d[0].sum(), d[1].sum()])),
            "repeat_max_abs_diff": float(np.abs(l - l2).max()),
            "repeat_ok": repeat_ok,
            "finite": bool(np.isfinite(l).all()),
        }
        r = results[label]
        print(f"  {label:16s} target {np.round(tpos,3)}: "
              f"eye0_dark={r['per_eye_dark_sum'][0]:+.2f} eye1_dark={r['per_eye_dark_sum'][1]:+.2f} "
              f"-> responder eye{r['responder']}  repeat={r['repeat_ok']}")

    # front (between the two lateral eyes): put it forward along body +X at eye height
    d0 = sim0.mj_data
    fwd_body = d0.xmat[1].reshape(3, 3)[:, 0]
    head_pos = d0.cam_xpos[left_cam]
    tpos = head_pos + fwd_body * TARGET_DIST
    sim, _, _ = build_vision_sim(target_pos=list(tpos), target_size=TARGET_SZ, target_rgb=DARK)
    d = base - lum(sim)
    results["front"] = {"target_world": [float(x) for x in tpos],
                        "per_eye_dark_sum": [float(d[0].sum()), float(d[1].sum())],
                        "responder": int(np.argmax([d[0].sum(), d[1].sum()]))}
    print(f"  {'front':16s} target {np.round(tpos,3)}: "
          f"eye0_dark={d[0].sum():+.2f} eye1_dark={d[1].sum():+.2f}")

    # ---- acceptance: target in front of L eye => stronger in eye0; R => eye1
    l_ok = results["left_eye_front"]["responder"] == left_cam
    r_ok = results["right_eye_front"]["responder"] == right_cam
    repeat_ok = all(v.get("repeat_ok", True) for v in results.values())
    finite_ok = all(v.get("finite", True) for v in results.values())

    payload = {"camera_geometry": [{"cam_id": c["cam_id"],
                                    "xpos": [float(x) for x in c["xpos"]],
                                    "view_dir": [float(x) for x in c["view_dir"]]} for c in cams],
               "derived_left_eye_cam": left_cam, "derived_right_eye_cam": right_cam,
               "baseline_per_eye_mean": [float(base[0].mean()), float(base[1].mean())],
               "target_dist": TARGET_DIST, "results": results,
               "checks": {"left_eye_responds_to_left_target": bool(l_ok),
                          "right_eye_responds_to_right_target": bool(r_ok),
                          "repeat_ok": bool(repeat_ok), "finite_ok": bool(finite_ok)}}
    (OUT / "step6a0_positioning.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    passed = l_ok and r_ok and repeat_ok and finite_ok
    print(f"\n  left_eye sees left target  : {l_ok}")
    print(f"  right_eye sees right target: {r_ok}")
    print(f"  repeatable / finite        : {repeat_ok} / {finite_ok}")
    print(f"\n  POSITIONING VERDICT: {'PASS' if passed else 'FAIL'}")
    print(f"  saved -> {OUT/'step6a0_positioning.json'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
