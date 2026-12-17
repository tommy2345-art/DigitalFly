import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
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

AZ = [-60, -40, -20, 0, 20, 40, 60]
SEEDS = [1000, 1001, 1002]
RAD = 0.45
TSZ = 0.05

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


def lum(s):
    return np.asarray(s.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1)


def encode(az):
    a = np.deg2rad(az); out = None
    for k in range(4):
        r = RAD - 0.01 * k
        sim, _, _ = build_vision_sim(target_pos=list(head + np.array([r*np.cos(a), r*np.sin(a), 0])),
                                     target_size=TSZ, target_rgb=(0, 0, 0))
        out = enc.step(ex.step(lum(sim)))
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
    d = v2.decode()["_diag"]
    d.pop("effective", None)
    return {k: float(v) for k, v in d.items()}


rows = []
for az in AZ:
    e = encode(az)
    L, R = e["injection_v_L"], e["injection_v_R"]
    half = 0.5 * (L + R)   # MATCHED total evidence, split evenly
    for seed in SEEDS:
        dt = decoder(seed, L, R)
        db = decoder(seed, half, half)
        rows.append({
            "azimuth_deg": az, "seed": seed,
            "retinal_total_evidence": e["total_evidence"],
            "retinal_leftness": e["leftness"],
            "inj_L": L, "inj_R": R,
            "bilateral_ref_inj": half,
            "raw_delta_pop": dt["delta_pop"],
            "reference_delta_pop": db["delta_pop"],
            "lateral_component": dt["delta_pop"] - db["delta_pop"],
            "anchor_L": dt["anchor_L"], "anchor_R": dt["anchor_R"],
        })
    (ROOT / "logs" / "step6a1").mkdir(parents=True, exist_ok=True)

# ---- diagnostics
print("6A1a.1 multi-seed laterality replication  (matched-total bilateral reference)\n")
print(f"{'az':>5} {'leftness':>9} {'tot':>6} | lateral_component by seed (1000/1001/1002)")
for az in AZ:
    sub = [r for r in rows if r["azimuth_deg"] == az]
    lc = [r["lateral_component"] for r in sub]
    print(f"{az:>+5d} {sub[0]['retinal_leftness']:>+9.3f} {sub[0]['retinal_total_evidence']:>6.3f} | "
          f"{lc[0]:>+8.3f} {lc[1]:>+8.3f} {lc[2]:>+8.3f}")

QUANT = 0.833
core = [r for r in rows if abs(r["azimuth_deg"]) in (20, 40)]
edge = [r for r in rows if abs(r["azimuth_deg"]) == 60]

def sign_ok(r):
    if r["retinal_leftness"] > 0.5:  return r["lateral_component"] < 0
    if r["retinal_leftness"] < -0.5: return r["lateral_component"] > 0
    return abs(r["lateral_component"]) <= QUANT

core_all_ok = all(sign_ok(r) for r in core)
core_by_seed = {}
for s in SEEDS:
    core_by_seed[s] = all(sign_ok(r) for r in core if r["seed"] == s)

print("\n--- diagnostics (NOT a new primary gate) ---")
print(f"core angles (+-20/+-40) all seeds sign-correct : {core_all_ok}")
for s in SEEDS:
    print(f"   seed {s}: core sign-correct = {core_by_seed[s]}")

for edge_az in (-60, 60):
    sub = [r for r in edge if r["azimuth_deg"] == edge_az]
    lc = [r["lateral_component"] for r in sub]
    med = float(np.median(lc))
    nz = sum(1 for x in lc if abs(x) > 1e-9)
    corr = sum(1 for r in sub if sign_ok(r))
    weak = all(abs(x) < QUANT for x in lc)
    print(f"edge az={edge_az:+d}: lateral={lc} median={med:+.3f} nonzero_seeds={nz}/3 "
          f"sign_correct_seeds={corr}/3 within_quantum={weak}")

# retinal consistency of edge laterality across seeds (retina itself is seed-independent,
# but we record it explicitly for the verdict logic)
print("\nretinal laterality at edges (seed-independent):")
for edge_az in (-60, 60):
    s0 = next(r for r in edge if r["azimuth_deg"] == edge_az)
    print(f"   az={edge_az:+d} leftness={s0['retinal_leftness']:+.3f} "
          f"tot={s0['retinal_total_evidence']:.3f} injL={s0['inj_L']:.3f} injR={s0['inj_R']:.3f}")

out = {"protocol": {"azimuths": AZ, "seeds": SEEDS, "radius": RAD, "target_size": TSZ,
                    "quantum": QUANT, "reference": "matched_total_bilateral_equal",
                    "encoder_params_frozen": True, "note": "diagnostic replication, no param changes"},
       "rows": rows,
       "diagnostics": {"core_all_seeds_sign_correct": core_all_ok,
                       "core_by_seed": core_by_seed}}
(ROOT / "logs" / "step6a1" / "step6a1a1_replication.json").write_text(
    json.dumps(out, indent=2), encoding="utf-8")
print("\nsaved -> logs/step6a1/step6a1a1_replication.json")
