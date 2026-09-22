"""Step 6A1 prerequisite - measure retinal NOISE FLOOR for thresholds.

The motion_score needs a noise floor derived from data, not an arbitrary eps.
We measure, over repeated renders of a FIXED scene (and over small physics
advances), the distribution of per-ommatidium luminance change.

Run: python tests/step6a1_noise_floor.py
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


def lum(sim):
    return np.asarray(sim.get_ommatidia_readouts("my_fly"), dtype=np.float64).sum(-1)


def main():
    print("Step 6A1-pre - retinal noise floor\n")

    # (a) repeated read of a FIXED scene (no physics advance)
    sim, _, _ = build_vision_sim(target_pos=None)
    reads = [lum(sim) for _ in range(10)]
    stacked = np.stack(reads)                     # (10, 2, 721)
    per_ommat_std = stacked.std(axis=0)           # (2,721)
    fixed_scene = {
        "max_abs_dev_from_first": float(np.abs(stacked - stacked[0]).max()),
        "per_ommat_std_max": float(per_ommat_std.max()),
        "per_ommat_std_mean": float(per_ommat_std.mean()),
        "delta_max": float(np.abs(np.diff(stacked, axis=0)).max()),
    }
    print(f"  FIXED scene x10 reads: max_dev={fixed_scene['max_abs_dev_from_first']:.2e} "
          f"std_mean={fixed_scene['per_ommat_std_mean']:.2e} max={fixed_scene['per_ommat_std_max']:.2e}")

    # (b) small physics advances (fly settling) - the realistic 'no motion' baseline
    sim2, _, _ = build_vision_sim(target_pos=[0.45, 0.0, 1.10], target_size=0.05,
                                  target_rgb=(0, 0, 0))
    seq = []
    for _ in range(12):
        for _ in range(5):
            sim2.step()
        seq.append(lum(sim2))
    seq = np.stack(seq)
    d_adv = np.abs(np.diff(seq, axis=0))
    physics_advance = {
        "delta_max": float(d_adv.max()),
        "delta_mean": float(d_adv.mean()),
        "delta_p99": float(np.percentile(d_adv, 99)),
        "delta_p999": float(np.percentile(d_adv, 99.9)),
    }
    print(f"  physics-advance deltas: mean={physics_advance['delta_mean']:.2e} "
          f"p99={physics_advance['delta_p99']:.2e} max={physics_advance['delta_max']:.2e}")

    payload = {"fixed_scene": fixed_scene, "physics_advance": physics_advance,
               "recommended_motion_noise_floor": max(
                   fixed_scene["max_abs_dev_from_first"],
                   physics_advance["delta_p999"], 1e-3)}
    payload["recommended_motion_noise_floor"] = float(payload["recommended_motion_noise_floor"])
    (OUT / "step6a1_noise_floor.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n  recommended motion noise floor = {payload['recommended_motion_noise_floor']:.2e}")
    print(f"  saved -> {OUT/'step6a1_noise_floor.json'}")


if __name__ == "__main__":
    main()
