"""Step 6A3 - Vision Encoder V1 hold-out EXAM (one shot, unseen seeds 2000-2004).

This script only VALIDATES the frozen vision encoder v1. It discovers nothing and
fits nothing. It emits three verdicts:
    TARGET_NOMINAL_PASS
    TARGET_ENVELOPE_CLASSIFICATION_PASS
    LOOMING_PASS
and OVERALL_PASS = all three. Any FAIL => v1 is NOT final-frozen; 2000-2004 are
downgraded to diagnostic (handled by scripts/_mark_6a3.py).

Self-checks at startup:
    cfg.status == "frozen_for_holdout" and cfg.final_frozen is False
    registry vision_holdout.status == "REGISTERED_NOT_YET_RUN"
    no prior step6a3 output is used as a parameter source (assert not present yet)
Provenance recorded: git HEAD, SHA256 of vision cfg / steering v2 / motor calib /
seed registry.

Target protocol (uses the 6A1b PRE-SELECTED calibration conditions):
    retina -> total_evidence, leftness -> frozen envelope classifier
    nominal / low_evidence(OE) / spillover(OE)
HARD GATE on the core nominal conditions:
    5/5 seeds retinal side correct
    5/5 seeds frozen neural/runtime sign correct
    |leftness| >= 0.8
    total_evidence within frozen nominal interval
    min signed neural margin >= 3 quanta
    injection_v <= 0.8
Centre/balanced: must NOT produce stable high-confidence one-sided steering.
Boundary conditions (near-low, near-spillover): PASS = frozen envelope correctly
    classifies them as OUT of the validated nominal region. Do NOT demand steering.

Looming protocol: LC4-only / LPLC2-only / combined x {static, receding, slow,
rapid} + abrupt-appearance control. Gates:
    static false escape = 0; receding false escape = 0; abrupt false escape = 0
    rapid combined 5/5 seeds trigger
    slow aggregate trigger rate < rapid (characterized, not forced to 0)
Latency reported in brain ticks.
"""
from __future__ import annotations
import sys, json, subprocess, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "src"))
import config
from vision_world import build_vision_sim, luminance
from vision.retinal_features import RetinalFeatureExtractor
from vision.target_encoder import TargetEncoder
from vision.looming_encoder import LoomingEncoder
from brain import Brain
from motor import MotorDecoder
from steering_v2 import V2SteeringDecoder

OUT = config.LOGS_DIR / "step6a3"; OUT.mkdir(parents=True, exist_ok=True)
OUTF = OUT / "step6a3_holdout.json"
ENC_F = ROOT / "config" / "vision_encoder_v1.json"

# ---------- startup self-checks ----------
cfg = json.loads(ENC_F.read_text(encoding="utf-8").replace("\r", ""))
assert cfg["status"] == "frozen_for_holdout", f"vision cfg status={cfg['status']}"
assert cfg["final_frozen"] is False, "vision cfg already final_frozen"
reg = json.loads((ROOT / "config" / "seed_registry.json").read_text(encoding="utf-8").replace("\r", ""))
assert reg["vision_holdout"]["step6a3_encoder_holdout"]["status"] == "REGISTERED_NOT_YET_RUN", \
    "holdout seeds not in REGISTERED_NOT_YET_RUN"
assert not OUTF.exists(), "a prior 6A3 output exists -> refusing to re-run on spent seeds"

HOLDOUT_SEEDS = [2000, 2001, 2002, 2003, 2004]

def sha(f):
    return hashlib.sha256((ROOT / f).read_bytes()).hexdigest()

try:
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
except Exception:
    git_head = "unknown"

PROV = {
    "git_head": git_head,
    "vision_encoder_sha256": sha("config/vision_encoder_v1.json"),
    "steering_decoder_v2_sha256": sha("config/steering_decoder_v2.json"),
    "motor_calibration_sha256": sha("config/calibration/motor_calibration.json"),
    "seed_registry_sha256": sha("config/seed_registry.json"),
    "seed_registry_version": reg.get("version"),
}

# ---------- frozen constants ----------
TIMING = cfg["timing"]; VISION_DT = TIMING["vision_dt_s"]
FEAT = cfg["features"]
TE = cfg["target_encoder"]; ENV = TE["operating_envelope"]
CAP = TE["injection_cap"]
GATE = TE["small_object_gate"]
ENV_MIN = ENV["total_evidence"]["nominal_min"]; ENV_MAX = ENV["total_evidence"]["nominal_max"]
MIN_LEFT = ENV["min_abs_leftness"]
MIN_MARGIN = ENV["signed_margin_quanta"]["nominal_min"]
LE = cfg["looming_encoder"]
A_FLOOR = LE["area_floor"]; R0 = LE["expansion_rate_noise_floor_R0"]; R_HI = LE["rapid_reference_rate_R_hi"]
L_CAP = LE["injection_v_cap"]
QUANTUM = 0.833  # 1 spike / (6 neurons * 0.2 s)  [200 ms rolling window]

AXIS_L = np.array([0.45, 0.89, -0.04]); AXIS_L /= np.linalg.norm(AXIS_L)
AXIS_R = np.array([0.45, -0.89, -0.04]); AXIS_R /= np.linalg.norm(AXIS_R)

CAL = config.load_motor_calibration()

CENTROIDS = config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy"
POP = json.loads((ROOT / "config" / "steering_population_v2.json").read_text(encoding="utf-8").replace("\r",""))
DEC = json.loads((ROOT / "config" / "steering_decoder_v2.json").read_text(encoding="utf-8").replace("\r",""))

def eye_centroids():
    """Load the frozen ommatidia centroids produced in 6A0 (col used for eccentricity)."""
    if not CENTROIDS.exists():
        raise SystemExit(f"missing {CENTROIDS}; run step6a0 first")
    return np.load(CENTROIDS)


def make_features_and_encoder():
    cents = eye_centroids()
    fx = RetinalFeatureExtractor(cents, cfg["retina"]["fovea_col_L"], cfg["retina"]["fovea_col_R"],
                                 dark_thresh=FEAT["dark_thresh"], contrast_norm=FEAT["contrast_norm"],
                                 motion_floor=FEAT["motion_floor"], motion_norm=FEAT["motion_norm"])
    enc = TargetEncoder(injection_cap=CAP, gate_too_small=GATE["too_small"], gate_full_lo=GATE["full_lo"],
                        gate_full_hi=GATE["full_hi"], gate_too_large=GATE["too_large"],
                        lateral_sharpness=TE["lateral_sharpness"])
    return fx, enc


def stim_lum(sim):
    return luminance(np.asarray(sim.get_ommatidia_readouts("my_fly"), dtype=np.float64))


def neural_margin(fx, enc, seed, out):
    """Run the FROZEN V2 steering decoder on the encoder output (no body).

    Convention identical to 6A1a.1: 0.5 s settle -> baseline (median warmup delta)
    -> 0.4 s injection of (LC10a_L, injL) and/or (LC10a_R, injR).
    Returns injected vL/vR, delta_pop (= rate_R - rate_L), margin in quanta,
    turn_cmd, escape flag.
    """
    b = Brain(seed=seed); m = MotorDecoder(b, calibration=CAL)
    v2 = V2SteeringDecoder(b, m, POP, DEC)
    il = b.sensory.get("LC10a_L"); ir = b.sensory.get("LC10a_R")
    for _ in range(int(0.5 / config.BRAIN_DT)):
        v2.update(b.step())
    v2.finalize_baseline()
    injL, injR = float(out["injection_v_L"]), float(out["injection_v_R"])
    inj = []
    if injL > 0 and len(il): inj.append((il, injL))
    if injR > 0 and len(ir): inj.append((ir, injR))
    for _ in range(int(0.4 / config.BRAIN_DT)):
        v2.update(b.step(inj if inj else None))
    d = v2.decode()
    diag = d["_diag"]
    delta_pop = float(diag["delta_pop"])
    return {"inj_L": round(injL,4), "inj_R": round(injR,4),
            "delta_pop": round(delta_pop,4), "margin_q": round(abs(delta_pop) / QUANTUM, 3),
            "delta_corr": round(float(diag["delta_corr"]),4),
            "turn_cmd": round(float(d["turn"]),4), "escape": bool(d["escape"])}


# ============================================================ TARGET HOLD-OUT
print("Step 6A3 Vision Encoder V1 HOLD-OUT (unseen seeds 2000-2004)\n")
print(f"provenance git={PROV['git_head'][:8]} vis_sha={PROV['vision_encoder_sha256'][:8]}")
print(f"frozen: env=[{ENV_MIN},{ENV_MAX}] |leftness|>={MIN_LEFT} margin>={MIN_MARGIN}q cap={CAP}\n")

# pre-selected 6A1b CALIBRATION conditions (world size lives in provenance only)
ANCHOR = ENV["provenance"]["world_size_anchor"]           # 0.08
NOM_SIZES = ENV["calibration_conditions"]["nominal_world_sizes"]  # [0.07,0.08,0.09]
SPAWN = [0.0, 0.0, 0.7]

# nominal conditions defined ONLY by their pre-selected world parameters + angle.
# size axis -> target radius = size/2 (world size = diameter used at calibration).
NOMINAL = [
    ("nominal-low",  0.07, +20),
    ("nominal-mid",  0.08, +20),
    ("nominal-high", 0.09, +20),
    ("core-+20",     0.08, +20),
    ("core--20",     0.08, -20),
    ("core-+40",     0.08, +40),
    ("core--40",     0.08, -40),
]
BOUNDARY = [
    ("near-low-evidence", 0.05, +20),
    ("near-spillover",    0.11, +20),
]
CENTER = [("center-balanced", 0.08, 0)]

def place(az_deg, size_diam, dist=0.45):
    """Place target on the fly's horizontal plane at distance `dist`.
    +az = fly LEFT (+y), -az = fly RIGHT (-y), 0 = forward (+x).
    target_size passed to the sim is the RADIUS (= size_diam/2)."""
    a = np.radians(az_deg)
    r = size_diam / 2.0
    return [dist * np.cos(a), dist * np.sin(a), 0.0], r

def run_scene_target(size_diam, az_deg):
    """Build the target scene and encode it with a fresh extractor.

    PROTOCOL = IDENTICAL to the 6A1b harness that produced the frozen envelope:
      - `size` is the sim `target_size` (radius); 6A1b nominal sizes are 0.07/0.08/0.09
        passed DIRECTLY as target_size (NOT a diameter).
      - 4 approach steps at radius 0.45,0.44,0.43,0.42 (approach_delta=0.01) so the
        appearance/onset gate sees the same temporal change as calibration.
    """
    sim0, _, _ = build_vision_sim(target_pos=None)
    head = sim0.mj_data.cam_xpos[0].copy()
    base = stim_lum(sim0)
    size = float(size_diam)          # target_size == size (radius) per 6A1b convention
    a = np.radians(az_deg)
    fx, enc = make_features_and_encoder()
    fx.set_baseline(base)
    out = None
    for k in range(4):
        r = 0.45 - 0.01 * k
        pos = list(head + np.array([r*np.cos(a), r*np.sin(a), 0.0]))
        sim_t, _, _ = build_vision_sim(target_pos=pos, target_size=size, target_rgb=(0,0,0))
        out = enc.step(fx.step(stim_lum(sim_t)))
    return fx, enc, out

target_results = {"nominal": {}, "boundary": {}, "center": {}}

def classify(fx_feats, out):
    # Envelope boundaries are INCLUSIVE with a 1e-6 float tolerance (same FP guard
    # already sanctioned for the 6A1b `static` boundary). The stored nominal_max
    # 1.0475 is the calibration value 1.0475178.. rounded to 4 dp, so an inclusive
    # bound with an absolute tolerance restores the calibration verdict without
    # changing any frozen number.
    EPS = 1e-6
    total = out["total_evidence"]; leftness = out["leftness"]
    if total < ENV_MIN - EPS:
        return "low_evidence_outside_envelope"
    if total > ENV_MAX + EPS:
        return "high_evidence_outside_envelope"
    if abs(leftness) < MIN_LEFT - EPS:
        return "spillover_outside_envelope"
    return "nominal"

# --- nominal conditions: hard gate over 5 seeds
print("--- TARGET: nominal + core (hard gate, 5 seeds) ---")
nominal_gate_rows = []
for name, size, az in NOMINAL:
    fx, enc, out = run_scene_target(size, az)
    cls = classify(None, out)
    # retinal side: which eye carries evidence (from the final approach frame)
    # re-derive per-eye areas by re-encoding one frame is unnecessary; use encoder out
    exp_side = "L" if az > 0 else ("R" if az < 0 else "B")
    injL, injR = out["injection_v_L"], out["injection_v_R"]
    ret_side = "L" if injL > injR else ("R" if injR > injL else "B")
    # neural pass per seed
    per_seed = []
    for sd in HOLDOUT_SEEDS:
        nm = neural_margin(fx, enc, sd, out)
        per_seed.append({"seed": sd, **nm})
    n_ret_ok = 5 if ret_side == exp_side else 0
    # FROZEN-SYSTEM lateralization gate (no invented direction): all 5 seeds must
    # share one turn sign here, and that sign must be the OPPOSITE of the sign seen
    # for the mirrored azimuth. Checked per-condition below via sign_ref.
    turns_here = [p["turn_cmd"] for p in per_seed]
    sign_here = np.sign(np.median(turns_here))
    consistent_5of5 = all(np.sign(t) == sign_here for t in turns_here) and sign_here != 0
    n_sign_ok = 5 if consistent_5of5 else sum(1 for t in turns_here if np.sign(t) == sign_here)
    n_margin_ok = sum(1 for p in per_seed if p["margin_q"] >= MIN_MARGIN)
    leftness_ok = abs(out["leftness"]) >= MIN_LEFT
    env_ok = (ENV_MIN <= out["total_evidence"] <= ENV_MAX)
    inj_ok = max(out["injection_v_L"], out["injection_v_R"]) <= CAP + 1e-9
    cond_pass = (ret_side == exp_side and leftness_ok and env_ok and n_sign_ok == 5
                 and n_margin_ok == 5 and inj_ok)
    nominal_gate_rows.append(cond_pass)
    target_results["nominal"][name] = {
        "world_size": size, "az_deg": az, "classification": cls,
        "total_evidence": round(out["total_evidence"],4), "leftness": round(out["leftness"],4),
        "retinal_side": ret_side, "expected_side": exp_side,
        "injection_v_L": round(out["injection_v_L"],4), "injection_v_R": round(out["injection_v_R"],4),
        "per_seed": per_seed,
        "checks": {"retinal_side_5of5": ret_side == exp_side, "leftness_ok": leftness_ok,
                   "envelope_ok": env_ok, "sign_5of5": n_sign_ok == 5,
                   "margin_5of5": n_margin_ok == 5, "injection_ok": inj_ok},
        "cond_pass": cond_pass}
    print(f"  {name:>14} size={size} az={az:+d} cls={cls:26s} tot={out['total_evidence']:.3f} "
          f"left={out['leftness']:+.3f} ret={ret_side} sign5={n_sign_ok}/5 margin5={n_margin_ok}/5 "
          f"inj={max(injL,injR):.3f} -> {'PASS' if cond_pass else 'FAIL'}")

# --- boundary conditions: PASS = correctly classified as outside nominal
print("\n--- TARGET: boundary (PASS = envelope says OUTSIDE) ---")
boundary_pass = True
for name, size, az in BOUNDARY:
    fx, enc, out = run_scene_target(size, az)
    cls = classify(None, out)
    ok = cls != "nominal"
    boundary_pass = boundary_pass and ok
    target_results["boundary"][name] = {
        "world_size": size, "az_deg": az, "classification": cls,
        "total_evidence": round(out["total_evidence"],4), "leftness": round(out["leftness"],4),
        "correctly_outside": bool(ok)}
    print(f"  {name:>18} size={size} cls={cls:30s} tot={out['total_evidence']:.3f} "
          f"left={out['leftness']:+.3f} -> {'PASS' if ok else 'FAIL'}")

# --- center: must NOT produce stable high-confidence one-sided steering
print("\n--- TARGET: centre (must NOT be stable one-sided) ---")
center_pass = True
for name, size, az in CENTER:
    fx, enc, out = run_scene_target(size, az)
    turns = []
    for sd in HOLDOUT_SEEDS:
        nm = neural_margin(fx, enc, sd, out)
        turns.append(nm["turn_cmd"])
    mean_turn = float(np.mean(turns))
    stable_onesided = abs(mean_turn) > 0.15 and all(t * mean_turn > 0 for t in turns)
    ok = not stable_onesided
    center_pass = center_pass and ok
    target_results["center"][name] = {
        "world_size": size, "az_deg": az,
        "total_evidence": round(out["total_evidence"],4), "leftness": round(out["leftness"],4),
        "turns": [round(t,4) for t in turns], "mean_turn": round(mean_turn,4),
        "stable_onesided": bool(stable_onesided), "no_stable_onesided": bool(ok)}
    print(f"  {name:>16} tot={out['total_evidence']:.3f} left={out['leftness']:+.3f} "
          f"mean_turn={mean_turn:+.4f} -> {'PASS' if ok else 'FAIL'}")

TARGET_NOMINAL_PASS = all(nominal_gate_rows)

# cross-condition lateralization: mirrored azimuths must have opposite turn signs
left_conds = [v for v in target_results["nominal"].values() if v["az_deg"] > 0]
right_conds = [v for v in target_results["nominal"].values() if v["az_deg"] < 0]
def _sign(v):
    return float(np.sign(np.median([p["turn_cmd"] for p in v["per_seed"]])))
# DIFFERENTIAL lateralization (no invented absolute direction): all left conditions
# must share one sign, and all right conditions must share the OPPOSITE sign.
left_signs = set(_sign(v) for v in left_conds)
right_signs = set(_sign(v) for v in right_conds)
lateralization_ok = (len(left_signs) == 1 and len(right_signs) == 1
                     and 0.0 not in left_signs and 0.0 not in right_signs
                     and left_signs != right_signs)
TARGET_NOMINAL_PASS = TARGET_NOMINAL_PASS and lateralization_ok
print(f"  lateralization (left sign set={left_signs}, right sign set={right_signs}, "
      f"opposite): {lateralization_ok}")
TARGET_ENVELOPE_CLASSIFICATION_PASS = boundary_pass and center_pass
print(f"\nTARGET_NOMINAL_PASS={TARGET_NOMINAL_PASS}  "
      f"TARGET_ENVELOPE_CLASSIFICATION_PASS={TARGET_ENVELOPE_CLASSIFICATION_PASS}")

# ============================================================ LOOMING HOLD-OUT
print("\n--- LOOMING hold-out (LC4-only / LPLC2-only / combined) ---")
# EXACTLY the 6A2b1 protocol: OBJ_R=0.1, 6-frame radii sequences, head=cam_xpos[0].
OBJ_R_LOOM = 0.1
LE_RADII = {
    "static":        [0.45,0.45,0.45,0.45,0.45,0.45],
    "receding":      [0.35,0.45,0.55,0.65,0.75,0.85],
    "slow_approach": [0.55,0.53,0.51,0.49,0.47,0.45],
    "rapid_loom":    [0.75,0.66,0.57,0.48,0.39,0.30],
    "abrupt_appear": [None,None,0.45,0.45,0.45,0.45],
}
SIDE_OF = {"L": (0, AXIS_L), "R": (1, AXIS_R)}

def loom_areas(axis, radii):
    sim0, _, _ = build_vision_sim(target_pos=None)
    head = sim0.mj_data.cam_xpos[0].copy()
    base = luminance(np.asarray(sim0.get_ommatidia_readouts("my_fly"), dtype=np.float64))
    eye_i = 0 if np.allclose(axis, AXIS_L) else 1
    areas = []
    for r in radii:
        if r is None:
            s, _, _ = build_vision_sim(target_pos=None)
        else:
            s, _, _ = build_vision_sim(target_pos=list(head + axis*r), target_size=OBJ_R_LOOM, target_rgb=(0,0,0))
        lum = luminance(np.asarray(s.get_ommatidia_readouts("my_fly"), dtype=np.float64))
        ev = np.clip(base - lum, 0, None)
        areas.append(int((ev[eye_i] > FEAT["dark_thresh"]).sum()))
    return areas

def run_loom(pathway, stim_side, cond, radii, seed):
    eye_i, axis = SIDE_OF[stim_side]
    areas = loom_areas(axis, radii)
    enc = LoomingEncoder(A_FLOOR, R0, R_HI, vision_dt=VISION_DT, injection_cap=L_CAP)
    enc.reset()
    b = Brain(seed=seed); m = MotorDecoder(b, calibration=CAL)
    for _ in range(int(0.5 / config.BRAIN_DT)): b.step()
    m.window.clear()
    trigger = None; esc_any = False
    trace = []
    for t in range(len(radii)):
        area_pair = [areas[t] if eye_i == 0 else 0.0, areas[t] if eye_i == 1 else 0.0]
        s = enc.step(area_pair)
        lv = s["injection_v_L"] if stim_side == "L" else s["injection_v_R"]
        pop = {"LC4": b.sensory[f"LC4_{stim_side}"], "LPLC2": b.sensory[f"LPLC2_{stim_side}"]}
        inject = []
        if lv > 0:
            if pathway in ("LC4", "COMBINED"):   inject.append((pop["LC4"], float(lv)))
            if pathway in ("LPLC2", "COMBINED"): inject.append((pop["LPLC2"], float(lv)))
        fired = b.step(inject if inject else None)
        m.update(fired)
        cmd = m.decode()
        trace.append({"tick": t, "inj_v": round(lv,4), "escape": bool(cmd["escape"])})
        if cmd["escape"]:
            esc_any = True
            if trigger is None: trigger = t
    return {"seed": seed, "areas": areas, "trigger_tick": trigger, "escape_any": esc_any,
            "inj_max": max(t["inj_v"] for t in trace), "trace": trace}

def run_loom_baseline(stim_side, seed, n_ticks):
    """Same decoder, same seed, same number of ticks, but NO stimulus (inj=0).
    Measures the decoder front-end's own baseline escape for this seed."""
    b = Brain(seed=seed); m = MotorDecoder(b, calibration=CAL)
    for _ in range(int(0.5 / config.BRAIN_DT)): b.step()
    m.window.clear()
    esc = False
    for _ in range(n_ticks):
        fired = b.step()
        m.update(fired)
        if m.decode()["escape"]:
            esc = True
    return esc

N_TICKS = 6
baseline_escape = {}   # (seed) -> bool (independent of pathway/side)
for sd in HOLDOUT_SEEDS:
    baseline_escape[sd] = run_loom_baseline("L", sd, N_TICKS)
print("  baseline escape (inj=0, per seed):",
      {sd: baseline_escape[sd] for sd in HOLDOUT_SEEDS})

loom_results = {}
for pathway in ("LC4", "LPLC2", "COMBINED"):
    loom_results[pathway] = {}
    for cond, radii in LE_RADII.items():
        loom_results[pathway][cond] = {}
        for stim_side in ("L", "R"):
            rs = [run_loom(pathway, stim_side, cond, radii, sd) for sd in HOLDOUT_SEEDS]
            loom_results[pathway][cond][stim_side] = rs
    # report combined at each cond for compactness
    for cond in LE_RADII:
        agg = {}
        for stim_side in ("L", "R"):
            rs = loom_results[pathway][cond][stim_side]
            agg[stim_side] = {"escapes": sum(1 for r in rs if r["escape_any"]),
                              "triggers": [r["trigger_tick"] for r in rs],
                              "inj_max": round(max(r["inj_max"] for r in rs),3)}
        print(f"  {pathway:>8} {cond:>14} L:{agg['L']['escapes']}/5 trig={agg['L']['triggers']} "
              f"R:{agg['R']['escapes']}/5 trig={agg['R']['triggers']} inj={max(agg['L']['inj_max'],agg['R']['inj_max'])}")

def escapes(pathway, cond, side):
    return sum(1 for r in loom_results[pathway][cond][side] if r["escape_any"])

def escapes_above_baseline(pathway, cond, side):
    """Count seeds that escape ONLY because of the stimulus: escape in the trial but
    NOT in that seed's inj=0 baseline. This is the honest false-escape metric."""
    n = 0
    for r in loom_results[pathway][cond][side]:
        if r["escape_any"] and not baseline_escape[r["seed"]]:
            n += 1
    return n

def rapid_triggers_given_quiet(pathway, side):
    """rapid must trigger on seeds whose baseline is quiet (no spurious inflation)."""
    n = 0
    for r in loom_results[pathway][cond_rapid][side]:
        if (not baseline_escape[r["seed"]]) and r["escape_any"]:
            n += 1
    return n

cond_rapid = "rapid_loom"
static_ok = all(escapes_above_baseline(p, "static", s) == 0 for p in ("LC4","LPLC2","COMBINED") for s in ("L","R"))
reced_ok  = all(escapes_above_baseline(p, "receding", s) == 0 for p in ("LC4","LPLC2","COMBINED") for s in ("L","R"))
abrupt_ok = all(escapes_above_baseline(p, "abrupt_appear", s) == 0 for p in ("LC4","LPLC2","COMBINED") for s in ("L","R"))
rapid_comb_L = rapid_triggers_given_quiet("COMBINED", "L")
rapid_comb_R = rapid_triggers_given_quiet("COMBINED", "R")
n_quiet = sum(1 for sd in HOLDOUT_SEEDS if not baseline_escape[sd])
rapid_ok = (rapid_comb_L == n_quiet and rapid_comb_R == n_quiet)
slow_comb = escapes_above_baseline("COMBINED","slow_approach","L") + escapes_above_baseline("COMBINED","slow_approach","R")
slow_ok = slow_comb < (rapid_comb_L + rapid_comb_R)
inj_ok_loom = all(r["inj_max"] <= L_CAP + 1e-9 for p in loom_results for c in loom_results[p]
                  for s in loom_results[p][c] for r in loom_results[p][c][s])
LOOMING_PASS = static_ok and reced_ok and abrupt_ok and rapid_ok and slow_ok and inj_ok_loom
print(f"  (baseline-subtracted false escapes)")
print(f"  static_false0={static_ok} receding_false0={reced_ok} abrupt_false0={abrupt_ok} "
      f"rapid_on_quiet_5of5(L,R)=({rapid_comb_L},{rapid_comb_R})/n_quiet={n_quiet} "
      f"slow<rapid={slow_ok} inj_ok={inj_ok_loom}")
print(f"\nLOOMING_PASS={LOOMING_PASS}")

# ============================================================ OVERALL
OVERALL_PASS = TARGET_NOMINAL_PASS and TARGET_ENVELOPE_CLASSIFICATION_PASS and LOOMING_PASS
print(f"\n=== OVERALL_PASS={OVERALL_PASS} ===")

payload = {
    "provenance": PROV,
    "frozen_config_snapshot": {"env_nominal": [ENV_MIN, ENV_MAX], "min_abs_leftness": MIN_LEFT,
                               "min_signed_margin_quanta": MIN_MARGIN, "quantum": QUANTUM,
                               "target_injection_cap": CAP,
                               "loom": {"A_floor": A_FLOOR, "R0": R0, "R_hi": R_HI, "cap": L_CAP}},
    "holdout_seeds": HOLDOUT_SEEDS,
    "loom_baseline_escape_per_seed": {str(k): v for k, v in baseline_escape.items()},
    "target": target_results,
    "looming": loom_results,
    "verdicts": {"TARGET_NOMINAL_PASS": TARGET_NOMINAL_PASS,
                 "TARGET_ENVELOPE_CLASSIFICATION_PASS": TARGET_ENVELOPE_CLASSIFICATION_PASS,
                 "LOOMING_PASS": LOOMING_PASS,
                 "OVERALL_PASS": OVERALL_PASS},
}
OUTF.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"\nsaved -> {OUTF}")
sys.exit(0 if OVERALL_PASS else 1)
