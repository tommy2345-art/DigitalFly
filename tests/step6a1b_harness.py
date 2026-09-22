"""Step 6A1b shared harness - retinal operating-envelope characterization.

NO body. NO frozen steering changes. NO encoder parameter changes.
Reused by 6A1b-1 (size), 6A1b-2 (contrast), 6A1b-3 (motion).

Core measurement per (condition, azimuth, seed):
  retinal-domain : total_evidence, leftness, salience_L/R, area_L/R
  injection      : inj_L, inj_R
  runtime chain A: raw delta_pop, no-stim baseline_delta, delta_corr,
                   effective_delta, turn_cmd
  margin         : signed_margin_quanta = sign(expected) * delta_corr / q
  chain B (2nd)  : matched bilateral ref, lateral_component
  anchor         : DNa02 anchor_L/R

Envelope classification (calibration criterion, NOT biological):
  low-evidence boundary : core sign unstable across seeds, margin < 3q
  nominal region        : core sign 3/3, median margin >= 3q (>=4q preferred),
                          centre |turn| quiet, |leftness| >= 0.8
  spillover boundary    : |leftness| drops below 0.8, lateral specificity degrades
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
import config
from vision_world import build_vision_sim
from vision.retinal_features import RetinalFeatureExtractor
from vision.target_encoder import TargetEncoder
from brain import Brain
from motor import MotorDecoder
from steering_v2 import V2SteeringDecoder

ENC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text())
CENT = np.load(config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy")
POP = json.loads((ROOT / "config" / "steering_population_v2.json").read_text())
DEC = json.loads((ROOT / "config" / "steering_decoder_v2.json").read_text())
CAL = config.load_motor_calibration()
Q = 1.0 / (6 * 0.2)     # 0.8333 Hz/neuron (200 ms window)

# nominal envelope criteria (calibration only)
LEFTNESS_MIN = 0.8
MARGIN_MIN_Q = 3.0
MARGIN_PREF_Q = 4.0
K_CORE_ANGLES = (20, 40, -20, -40)


def make_extractor_encoder():
    rc = ENC["retina"]; fc = ENC["features"]; tc = ENC["target_encoder"]
    ex = RetinalFeatureExtractor(CENT, rc["fovea_col_L"], rc["fovea_col_R"],
        dark_thresh=fc["dark_thresh"], contrast_norm=fc["contrast_norm"],
        motion_floor=fc["motion_floor"], motion_norm=fc["motion_norm"])
    enc = TargetEncoder(injection_cap=tc["injection_cap"],
        gate_too_small=tc["small_object_gate"]["too_small"],
        gate_full_lo=tc["small_object_gate"]["full_lo"],
        gate_full_hi=tc["small_object_gate"]["full_hi"],
        gate_too_large=tc["small_object_gate"]["too_large"],
        lateral_sharpness=tc["lateral_sharpness"])
    sim0, _, _ = build_vision_sim(target_pos=None)
    ex.set_baseline(np.asarray(sim0.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1))
    head = sim0.mj_data.cam_xpos[0].copy()
    return ex, enc, head


def encode_target(ex, enc, head, az_deg, size=0.05, rgb=(0.0, 0.0, 0.0),
                  radius=0.45, approach_steps=4, approach_delta=0.01):
    """Move target along [az] at fixed altitude, stepping slightly closer so the
    motion_score sees a temporal change (same protocol as 6A1a)."""
    a = np.deg2rad(az_deg)
    out = None; feats = None
    for k in range(approach_steps):
        r = radius - approach_delta * k
        pos = head + np.array([r * np.cos(a), r * np.sin(a), 0.0])
        sim, _, _ = build_vision_sim(target_pos=list(pos), target_size=size, target_rgb=rgb)
        feats = ex.step(np.asarray(sim.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1))
        out = enc.step(feats)
    out["area_L"] = feats["eyes"][0].object_area
    out["area_R"] = feats["eyes"][1].object_area
    out["contrast_L"] = feats["eyes"][0].contrast_score
    out["contrast_R"] = feats["eyes"][1].contrast_score
    out["motion_L"] = feats["eyes"][0].appearance_change_score
    out["motion_R"] = feats["eyes"][1].appearance_change_score
    return out


def run_decoder(seed, injL, injR):
    b = Brain(seed=seed); m = MotorDecoder(b, calibration=CAL)
    v2 = V2SteeringDecoder(b, m, POP, DEC)
    il = b.sensory.get("LC10a_L"); ir = b.sensory.get("LC10a_R")
    for _ in range(int(0.5 / config.BRAIN_DT)): v2.update(b.step())
    v2.finalize_baseline()
    inj = []
    if injL > 0 and len(il): inj.append((il, injL))
    if injR > 0 and len(ir): inj.append((ir, injR))
    for _ in range(int(0.4 / config.BRAIN_DT)): v2.update(b.step(inj if inj else None))
    base = v2.decode(); d = base["_diag"]
    return {"raw_delta_pop": float(d["delta_pop"]), "baseline_delta": float(d["baseline"]),
            "delta_corr": float(d["delta_corr"]), "effective_delta": float(d["effective"]),
            "turn_cmd": float(base["turn"]),
            "anchor_L": float(d["anchor_L"]), "anchor_R": float(d["anchor_R"])}


def expected_sign(az):
    if az > 0: return -1.0
    if az < 0: return +1.0
    return 0.0


def measure(seed, az, enc_out):
    """Full measurement record for one (condition, az, seed)."""
    L, R = enc_out["injection_v_L"], enc_out["injection_v_R"]
    half = 0.5 * (L + R)
    rt = run_decoder(seed, L, R)
    db = run_decoder(seed, half, half)
    exp = expected_sign(az)
    return {
        "azimuth_deg": az, "seed": seed,
        "retinal_total_evidence": enc_out["total_evidence"],
        "retinal_leftness": enc_out["leftness"],
        "salience_L": enc_out["salience_L"], "salience_R": enc_out["salience_R"],
        "area_L": enc_out["area_L"], "area_R": enc_out["area_R"],
        "contrast_L": enc_out["contrast_L"], "contrast_R": enc_out["contrast_R"],
        "motion_L": enc_out["motion_L"], "motion_R": enc_out["motion_R"],
        "inj_L": L, "inj_R": R,
        "raw_delta_pop": rt["raw_delta_pop"],
        "no_stim_baseline_delta": rt["baseline_delta"],
        "delta_corr": rt["delta_corr"], "effective_delta": rt["effective_delta"],
        "turn_cmd": rt["turn_cmd"],
        "signed_margin_quanta": exp * rt["delta_corr"] / Q if exp != 0 else 0.0,
        "matched_ref_delta_pop": db["raw_delta_pop"],
        "lateral_component": rt["raw_delta_pop"] - db["raw_delta_pop"],   # secondary
        "anchor_L": rt["anchor_L"], "anchor_R": rt["anchor_R"],
    }


def summarise(rows, seeds, core_angles=K_CORE_ANGLES):
    """Classify operating region from a set of rows."""
    def by(az): return [r for r in rows if r["azimuth_deg"] == az]
    core = [r for r in rows if r["azimuth_deg"] in core_angles]
    core_sign_by_seed = {}
    for s in seeds:
        core_sign_by_seed[s] = all(
            (r["raw_delta_pop"] < 0 if r["retinal_leftness"] > 0.5 else
             r["raw_delta_pop"] > 0 if r["retinal_leftness"] < -0.5 else
             abs(r["raw_delta_pop"]) <= Q)
            for r in core if r["seed"] == s)
    core_ok = all(core_sign_by_seed.values())
    margins = [r["signed_margin_quanta"] for r in core if r["azimuth_deg"] != 0]
    med_margin = float(np.median(margins)) if margins else 0.0
    min_leftness = float(min(abs(r["retinal_leftness"]) for r in core if r["azimuth_deg"] != 0))
    centre = by(0)
    centre_max_turn = float(max(abs(r["turn_cmd"]) for r in centre)) if centre else 0.0
    nominal = (core_ok and med_margin >= MARGIN_MIN_Q and min_leftness >= LEFTNESS_MIN)
    if not core_ok or med_margin < MARGIN_MIN_Q:
        verdict = "below_low_evidence_boundary"
    elif min_leftness < LEFTNESS_MIN:
        verdict = "beyond_spillover_boundary"
    elif nominal:
        verdict = "nominal"
    else:
        verdict = "marginal"
    return {"core_sign_all_seeds": core_ok, "core_sign_by_seed": core_sign_by_seed,
            "median_margin_quanta": med_margin, "min_abs_leftness_core": min_leftness,
            "centre_max_abs_turn": centre_max_turn, "verdict": verdict}
