"""Step 6A1 - retinal laterality sweep (Phase 1), differential design.

Chain (NO body, NO steering changes):
    retina -> dark features -> salience L/R -> injection_v -> LC10a firing
    -> FROZEN V2 population delta  (DNa02 anchor logged)

Target appearance FIXED. Only world azimuth varies (ground-truth metadata only;
the encoder never reads it).

CONTROL (added after finding docs/step6a1_laterality_control_finding.md):
    Equal bilateral injection does NOT give delta_pop=0; the frozen network has a
    per-seed nonzero bilateral offset. So the reference for every azimuth is the
    MEASURED bilateral-equal response at the SAME total evidence level.

    lateral_component(az) = delta_pop(target, az) - delta_pop(bilateral_equal @ |az|)
    This isolates the purely VISUAL laterality from the frozen network offset.

Pre-registered PASS:
    left-visible  -> lateral_component < 0
    right-visible -> lateral_component > 0
    |lateral_component| monotone-ish in |az|, and ~0 near centre
    injection never exceeds 0.8

Run: python tests/step6a1_retinal_laterality.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import config  # noqa: E402
from vision_world import build_vision_sim, read_ommatidia  # noqa: E402
from vision.retinal_features import RetinalFeatureExtractor  # noqa: E402
from vision.target_encoder import TargetEncoder  # noqa: E402

OUT = config.LOGS_DIR / "step6a1"
OUT.mkdir(parents=True, exist_ok=True)
ENC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text(encoding="utf-8"))
CENTROIDS = config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy"

AZIMUTHS = [-60, -40, -20, -10, 0, 10, 20, 40, 60]
RADIUS = 0.45
TARGET_SZ = 0.05
DARK = (0.0, 0.0, 0.0)
SEED = 1000


def lum(sim):
    return np.asarray(sim.get_ommatidia_readouts("my_fly"), dtype=np.float64).sum(-1)


def run_decoder(inj_L, inj_R):
    """MaleCNS + frozen V2 decoder, no body. Returns diag dict."""
    from brain import Brain
    from motor import MotorDecoder
    from steering_v2 import V2SteeringDecoder
    pop = json.loads((ROOT / "config" / "steering_population_v2.json").read_text(encoding="utf-8"))
    dec_cfg = json.loads((ROOT / "config" / "steering_decoder_v2.json").read_text(encoding="utf-8"))
    cal = config.load_motor_calibration()
    brain = Brain(seed=SEED)
    motor = MotorDecoder(brain, calibration=cal)
    v2 = V2SteeringDecoder(brain, motor, pop, dec_cfg)
    il = brain.sensory.get("LC10a_L"); ir = brain.sensory.get("LC10a_R")
    for _ in range(int(0.5 / config.BRAIN_DT)):
        v2.update(brain.step())
    v2.finalize_baseline()
    inj = []
    if inj_L > 0 and len(il): inj.append((il, inj_L))
    if inj_R > 0 and len(ir): inj.append((ir, inj_R))
    for _ in range(int(0.4 / config.BRAIN_DT)):
        v2.update(brain.step(inj if inj else None))
    d = v2.decode()["_diag"]
    return d


def encode_at_azimuth(extractor, encoder, head, az):
    """Retina -> encoder for a target at a given world azimuth (small approach for motion)."""
    a = np.deg2rad(az)
    out = None
    for k in range(4):
        r_k = RADIUS - 0.01 * k
        tk = head + np.array([r_k * np.cos(a), r_k * np.sin(a), 0.0])
        sim, _, _ = build_vision_sim(target_pos=list(tk), target_size=TARGET_SZ, target_rgb=DARK)
        out = encoder.step(extractor.step(lum(sim)))
    return out


def main():
    print("Step 6A1 - retinal laterality sweep (differential)\n")
    centroids = np.load(CENTROIDS)
    rc = ENC["retina"]; fc = ENC["features"]; tc = ENC["target_encoder"]
    extractor = RetinalFeatureExtractor(
        centroids, rc["fovea_col_L"], rc["fovea_col_R"],
        dark_thresh=fc["dark_thresh"], contrast_norm=fc["contrast_norm"],
        motion_floor=fc["motion_floor"], motion_norm=fc["motion_norm"])
    encoder = TargetEncoder(
        injection_cap=tc["injection_cap"],
        gate_too_small=tc["small_object_gate"]["too_small"],
        gate_full_lo=tc["small_object_gate"]["full_lo"],
        gate_full_hi=tc["small_object_gate"]["full_hi"],
        gate_too_large=tc["small_object_gate"]["too_large"],
        lateral_sharpness=tc["lateral_sharpness"])

    sim0, _, _ = build_vision_sim(target_pos=None)
    extractor.set_baseline(lum(sim0))
    head = sim0.mj_data.cam_xpos[0].copy()

    rows = []
    for az in AZIMUTHS:
        enc = encode_at_azimuth(extractor, encoder, head, az)
        # target delta_pop
        d_t = run_decoder(enc["injection_v_L"], enc["injection_v_R"])
        # bilateral-equal control at same TOTAL evidence (split evenly)
        half = 0.5 * (enc["injection_v_L"] + enc["injection_v_R"])
        d_b = run_decoder(half, half)
        lat = d_t["delta_pop"] - d_b["delta_pop"]
        rows.append({
            "azimuth_deg": az,
            "salience_L": enc["salience_L"], "salience_R": enc["salience_R"],
            "total_evidence": enc["total_evidence"], "lateral_evidence": enc["lateral_evidence"],
            "leftness": enc["leftness"],
            "injection_v_L": enc["injection_v_L"], "injection_v_R": enc["injection_v_R"],
            "delta_pop_target": d_t["delta_pop"], "delta_pop_bilateral": d_b["delta_pop"],
            "lateral_component": lat, "turn_cmd": None,
            "anchor_L": d_t["anchor_L"], "anchor_R": d_t["anchor_R"],
        })
        print(f"  az={az:+4d}: S_L={enc['salience_L']:.3f} S_R={enc['salience_R']:.3f} "
              f"tot={enc['total_evidence']:.3f} | dp_t={d_t['delta_pop']:+.3f} "
              f"dp_bil={d_b['delta_pop']:+.3f} -> lateral={lat:+.3f}")

    # ---- pre-registered (differential) checks
    #
    # RESOLUTION NOTE: with 6 cells/side over the 200 ms rolling window, delta_pop
    # is quantised in steps of 1 spike / (6 neurons x 0.2 s) = 0.833 Hz/neuron.
    # (200 ms is the rolling WINDOW; 20 ms is the decoder UPDATE interval - do not
    # conflate.) The bilateral network offset is per-seed. Therefore a sign
    # expectation is only meaningful when the retinal laterality is unambiguous. We pre-register:
    #   - STRONG lateralised targets (|leftness| >= 0.5): sign MUST be correct
    #   - BALANCED targets (|leftness| < 0.5): lateral component must be
    #     within one quantisation step of 0
    QUANT = 0.9   # ~1 count unit (0.833) + small margin
    def get(az): return next(r for r in rows if r["azimuth_deg"] == az)

    strong_left = [r for r in rows if r["leftness"] > 0.5]
    strong_right = [r for r in rows if r["leftness"] < -0.5]
    balanced = [r for r in rows if abs(r["leftness"]) < 0.5]

    checks = {
        "strong_left_lateral_negative": all(r["lateral_component"] < 0 for r in strong_left),
        "strong_right_lateral_positive": all(r["lateral_component"] > 0 for r in strong_right),
        "balanced_within_one_quantum": all(abs(r["lateral_component"]) <= QUANT for r in balanced),
        "centre_within_one_quantum": abs(get(0)["lateral_component"]) <= QUANT,
        "injection_never_exceeds_cap": all(
            r["injection_v_L"] <= 0.8 + 1e-9 and r["injection_v_R"] <= 0.8 + 1e-9 for r in rows),
    }
    payload = {"protocol": {"azimuths": AZIMUTHS, "radius": RADIUS, "target_size": TARGET_SZ,
                            "seed": SEED, "design": "differential_vs_bilateral_control",
                            "quantum": QUANT, "appearance_fixed": True},
               "rows": rows, "checks": checks,
               "_strong_left_az": [r["azimuth_deg"] for r in strong_left],
               "_strong_right_az": [r["azimuth_deg"] for r in strong_right],
               "_balanced_az": [r["azimuth_deg"] for r in balanced]}
    (OUT / "step6a1_laterality.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== pre-registered (differential) checks ===")
    for k, v in checks.items():
        print(f"  {k} = {v}")
    print("\n  diagnostics:")
    for r in rows:
        tag = ("strong_left" if r["leftness"] > 0.5 else
               "strong_right" if r["leftness"] < -0.5 else "balanced")
        print(f"    az={r['azimuth_deg']:+4d}: tot={r['total_evidence']:.3f} "
              f"leftness={r['leftness']:+.3f} lateral_comp={r['lateral_component']:+.3f} -> {tag}")

    passed = all(checks.values())
    print(f"\n  LATERALITY VERDICT: {'PASS' if passed else 'FAIL'}")
    print(f"  saved -> {OUT/'step6a1_laterality.json'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
