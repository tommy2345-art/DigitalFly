"""Step 6A1a.2 - evidence-threshold diagnostic.

NOT a hold-out. NOT a parameter fit. No body. No frozen steering changes.

Question: is the 6A1a low-evidence failure (a) an evidence/detectability limit,
or (b) an intrinsic lateralization instability of the frozen MaleCNS->V2 readout?

Design:
  - vary ONLY the physical target SIZE (contrast has NO headroom: current target
    is already pure black = max renderable contrast; verified).
  - size levels (locked from scripts/archive/_probe_size_sweep.py):
      S0 = 0.05  current (low evidence, unilateral)
      S1 = 0.08  max evidence while STILL cleanly unilateral
      S2 = 0.10  max evidence, beginning contralateral spill (still < gate full_hi)
    NOTE: >0.10 the target spills into the other eye and destroys laterality at
    core angles, so this is a laterality-preserving evidence sweep.
  - azimuths: -60 -40 -20 0 +20 +40 +60 (metadata only)
  - seeds: 1000/1001/1002 (diagnostic; to be marked diagnostic in seed_registry)

Metric convention (locked):
  left target  -> expected raw delta_pop < 0
  right target -> expected raw delta_pop > 0
  q = 0.833 Hz/neuron
  signed_margin_quanta = sign(expected) * delta_corr / q

Two analysis chains kept BOTH, and distinct:
  A) runtime-relevant: retina -> injection -> raw delta_pop -> baseline-corrected
     delta (delta_corr) -> effective delta -> predicted frozen turn_cmd
  B) scientific diagnostic (SECONDARY only): target raw delta_pop - matched-total
     bilateral delta_pop = lateral_component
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

OUT = config.LOGS_DIR / "step6a1"; OUT.mkdir(parents=True, exist_ok=True)
ENC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text())
CENT = np.load(config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy")
POP = json.loads((ROOT / "config" / "steering_population_v2.json").read_text())
DEC = json.loads((ROOT / "config" / "steering_decoder_v2.json").read_text())
CAL = config.load_motor_calibration()

AZ = [-60, -40, -20, 0, 20, 40, 60]
SEEDS = [1000, 1001, 1002]
SIZES = {"S0": 0.05, "S1": 0.08, "S2": 0.10}
RAD = 0.45
Q = 1.0 / (6 * 0.2)   # 0.8333 Hz/neuron  (6 cells x 200ms window)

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


def encode(az, size):
    a = np.deg2rad(az); out = None
    for k in range(4):
        r = RAD - 0.01 * k
        sim, _, _ = build_vision_sim(target_pos=list(head + np.array([r*np.cos(a), r*np.sin(a), 0])),
                                     target_size=size, target_rgb=(0, 0, 0))
        feats = ex.step(np.asarray(sim.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1))
        out = enc.step(feats)
    eL = feats["eyes"][0]; eR = feats["eyes"][1]
    out["area_L"] = eL.object_area; out["area_R"] = eR.object_area
    out["contrast_L"] = eL.contrast_score; out["contrast_R"] = eR.contrast_score
    return out


def decoder(seed, injL, injR):
    b = Brain(seed=seed); m = MotorDecoder(b, calibration=CAL)
    v2 = V2SteeringDecoder(b, m, POP, DEC)
    il = b.sensory.get("LC10a_L"); ir = b.sensory.get("LC10a_R")
    for _ in range(int(0.5 / config.BRAIN_DT)): v2.update(b.step())
    v2.finalize_baseline()
    inj = []
    if injL > 0 and len(il): inj.append((il, injL))
    if injR > 0 and len(ir): inj.append((ir, injR))
    for _ in range(int(0.4 / config.BRAIN_DT)): v2.update(b.step(inj if inj else None))
    base = v2.decode()
    d = base["_diag"]
    return {"raw_delta_pop": float(d["delta_pop"]), "baseline_delta": float(d["baseline"]),
            "delta_corr": float(d["delta_corr"]), "effective_delta": float(d["effective"]),
            "turn_cmd": float(base["turn"]), "anchor_L": float(d["anchor_L"]),
            "anchor_R": float(d["anchor_R"])}


def expected_sign(az):
    if az > 0: return -1.0
    if az < 0: return +1.0
    return 0.0


rows = []
for lvl, size in SIZES.items():
    for az in AZ:
        e = encode(az, size)
        L, R = e["injection_v_L"], e["injection_v_R"]
        half = 0.5 * (L + R)
        for seed in SEEDS:
            rt = decoder(seed, L, R)
            db = decoder(seed, half, half)
            exp = expected_sign(az)
            rows.append({
                "size_level": lvl, "target_size": size, "azimuth_deg": az, "seed": seed,
                "physical_contrast": "max(black 0,0,0)",
                "retinal_total_evidence": e["total_evidence"],
                "retinal_leftness": e["leftness"],
                "area_L": e["area_L"], "area_R": e["area_R"],
                "contrast_L": e["contrast_L"], "contrast_R": e["contrast_R"],
                "salience_L": e["salience_L"], "salience_R": e["salience_R"],
                "inj_L": L, "inj_R": R,
                "raw_delta_pop": rt["raw_delta_pop"],
                "no_stim_baseline_delta": rt["baseline_delta"],
                "delta_corr": rt["delta_corr"],
                "effective_delta": rt["effective_delta"],
                "predicted_turn_cmd": rt["turn_cmd"],
                "signed_margin_quanta": exp * rt["delta_corr"] / Q if exp != 0 else 0.0,
                "matched_ref_delta_pop": db["raw_delta_pop"],
                "lateral_component": rt["raw_delta_pop"] - db["raw_delta_pop"],
                "anchor_L": rt["anchor_L"], "anchor_R": rt["anchor_R"],
            })

# ---- report
print("Step 6A1a.2 evidence-threshold diagnostic (size sweep, params frozen)\n")
for lvl in SIZES:
    print(f"== {lvl} size={SIZES[lvl]} ==  (control: NO stim baseline_delta per seed below)")
    for az in AZ:
        sub = [r for r in rows if r["size_level"] == lvl and r["azimuth_deg"] == az]
        s0 = sub[0]
        raw = [r["raw_delta_pop"] for r in sub]
        corr = [r["delta_corr"] for r in sub]
        mar = [r["signed_margin_quanta"] for r in sub]
        turn = [r["predicted_turn_cmd"] for r in sub]
        print(f"  az={az:+4d} left={s0['retinal_leftness']:+.2f} tot={s0['retinal_total_evidence']:.2f} "
              f"injL={s0['inj_L']:.2f} injR={s0['inj_R']:.2f} | "
              f"raw={['%+.2f'%x for x in raw]} corr={['%+.2f'%x for x in corr]} "
              f"margin_q={['%+.2f'%x for x in mar]} turn={['%+.3f'%x for x in turn]}")
    print()

# ---- locked diagnostic rules
def sign_ok_raw(r):
    if r["retinal_leftness"] > 0.5:  return r["raw_delta_pop"] < 0
    if r["retinal_leftness"] < -0.5: return r["raw_delta_pop"] > 0
    return abs(r["raw_delta_pop"]) <= Q

summary = {}
for lvl in SIZES:
    core = [r for r in rows if r["size_level"] == lvl and abs(r["azimuth_deg"]) in (20, 40)]
    core_ok = all(sign_ok_raw(r) for r in core)
    core_by_seed = {s: all(sign_ok_raw(r) for r in core if r["seed"] == s) for s in SEEDS}
    # signed margin trend (core angles), average over seeds
    mar_by_angle = {}
    for az in (20, 40, -20, -40):
        vals = [r["signed_margin_quanta"] for r in core if r["azimuth_deg"] == az]
        mar_by_angle[az] = float(np.mean(vals))
    # centre neutrality
    c = [r for r in rows if r["size_level"] == lvl and r["azimuth_deg"] == 0]
    centre_turn = [r["predicted_turn_cmd"] for r in c]
    summary[lvl] = {"core_all_seeds_sign_correct_raw": core_ok,
                    "core_by_seed": core_by_seed,
                    "core_mean_margin_quanta": mar_by_angle,
                    "centre_turn_cmd": centre_turn,
                    "centre_max_abs_turn": float(np.max(np.abs(centre_turn)))}

print("=== locked diagnostic summary ===")
for lvl, s in summary.items():
    print(f"{lvl}: core_raw_sign_all_seeds={s['core_all_seeds_sign_correct_raw']} "
          f"by_seed={s['core_by_seed']}")
    print(f"     core_mean_margin_quanta={ {k: round(v,2) for k,v in s['core_mean_margin_quanta'].items()} }"
          f"  centre_turn={['%+.3f'%t for t in s['centre_turn_cmd']]}")

payload = {"protocol": {"sizes": SIZES, "azimuths": AZ, "seeds": SEEDS, "radius": RAD,
                        "q": Q, "contrast": "max(black)",
                        "reference": "matched_total_bilateral_equal",
                        "encoder_params_frozen": True, "purpose": "evidence diagnostic"},
           "rows": rows, "summary": summary}
(OUT / "step6a1a2_evidence_diagnostic.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"\nsaved -> {OUT/'step6a1a2_evidence_diagnostic.json'}")
