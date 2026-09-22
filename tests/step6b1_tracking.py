"""Step 6B1 - first true closed loop: target tracking.

Question: when the target is inside the V1-validated visual workspace, does the fly's own
turning make the RETINAL LATERAL ERROR decrease (rather than diverge or oscillate)?

Five preregistered scenarios A-E (config/scenarios_6b1.json). Seeds 1000-1002.
Production runtime semantics: NEURAL_SETTLE 5s -> BASELINE_CALIBRATION (target absent) ->
ACTIVE baseline -> target appears/moves -> closed-loop behavior. NO neural window clear,
NO MaleCNS reset at any boundary. Frozen components only.

World position = ground-truth/eval ONLY; never read by the control chain.
"""
from __future__ import annotations
import sys, json, time, subprocess, hashlib, math
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\DigitalFly")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
import config
from flygym import Simulation
from flygym.compose import FlatGroundWorld
from flygym.anatomy import ContactBodiesPreset, BodySegment
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import (
    HybridTurningController, PreprogrammedSteps,
    apply_locomotion_action, HybridControllerObservation, make_locomotion_fly)
import mujoco

from brain import Brain
from motor import MotorDecoder
from steering_v2 import V2SteeringDecoder
from behavior_runtime import BehaviorRuntime, load_runtime_config
from vision.retinal_features import RetinalFeatureExtractor
from vision.target_encoder import TargetEncoder
from vision.looming_encoder import LoomingEncoder
from body_multirate import MultiRateBody

FLY = "my_fly"
OUT = ROOT / "logs" / "step6b1"; OUT.mkdir(parents=True, exist_ok=True)

VEC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text(encoding="utf-8"))
assert VEC["status"] == "final_frozen" and VEC["final_frozen"] is True
RT_CFG = load_runtime_config(); assert RT_CFG["final_frozen"] is True
SC = json.loads((ROOT / "config" / "scenarios" / "step6b1_targets.json").read_text(encoding="utf-8"))
assert SC["scenario_status"] == "locked_for_step6b1"
DUR = SC["trial_duration_s"]
POP = json.loads((ROOT / "config" / "steering_population_v2.json").read_text(encoding="utf-8"))
DEC = json.loads((ROOT / "config" / "steering_decoder_v2.json").read_text(encoding="utf-8").replace("\r", ""))
CAL = config.load_motor_calibration()
FEAT = VEC["features"]; GATE = VEC["target_encoder"]["small_object_gate"]; TE = VEC["target_encoder"]
ENV = TE["operating_envelope"]
ENV_MIN = float(ENV["total_evidence"]["nominal_min"]); ENV_MAX = float(ENV["total_evidence"]["nominal_max"])
MIN_LEFT = float(ENV["min_abs_leftness"])
CENTROIDS = config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy"
# frozen looming constants (vision_encoder_v1.json -> looming_encoder)
LE = VEC["looming_encoder"]
LE_A_FLOOR = float(LE["area_floor"]); LE_R0 = float(LE["expansion_rate_noise_floor_R0"])
LE_R_HI = float(LE["rapid_reference_rate_R_hi"]); LE_CAP = float(LE["injection_v_cap"])

BRAIN_DT = config.BRAIN_DT
DECIM = int(DEC["decimation"]); PHYS_PER_TICK = int(round(BRAIN_DT / config.PHYSICS_DT))
FALL_Z = 0.2
SEEDS = [1000, 1001, 1002]
TARGET_R = SC["environment"]["target_radius"]
P_L = np.array(SC["placements"]["left_target"]["pos"], dtype=np.float64)
P_R = np.array(SC["placements"]["right_target"]["pos"], dtype=np.float64)
EYE_MID = np.array(SC["environment"]["eye_mid_after_settle"], dtype=np.float64)

# timing budget (per scenario) - from locked config
SETTLE_S = float(DUR["settle"])
BASELINE_S = float(DUR["baseline_calibration"])
ACTIVE_PRE_S = float(DUR["active_pre_target"])
SCEN_STATIC_S = float(DUR["static_evaluation"])
SCEN_MOVE_S = float(DUR["moving_evaluation"])

PROV = {
    "git": subprocess.run(["git","rev-parse","--short","HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
    "vision_sha": hashlib.sha256((ROOT/"config/vision_encoder_v1.json").read_bytes()).hexdigest()[:16],
    "steering_sha": hashlib.sha256((ROOT/"config/steering_decoder_v2.json").read_bytes()).hexdigest()[:16],
    "runtime_sha": hashlib.sha256((ROOT/"config/behavior_runtime_v1.1.json").read_bytes()).hexdigest()[:16],
    "scenarios_sha": hashlib.sha256((ROOT/"config/scenarios_6b1.json").read_bytes()).hexdigest()[:16],
}
print("Step 6B1 closed-loop target tracking")
print(f"provenance git={PROV['git']} vis={PROV['vision_sha']} steer={PROV['steering_sha']} rt={PROV['runtime_sha']}")


def build_world(target_pos=None):
    fly = make_locomotion_fly(name=FLY, add_adhesion=True, colorize=True)
    fly.add_vision()
    world = FlatGroundWorld()
    world.add_fly(fly, [0,0,0.8], Rotation3D("quat",[1,0,0,0]),
                  bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
                  add_ground_contact_sensors=False)
    geom_id = None
    g = world.mjcf_root.worldbody.add_geom(
        name="target", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[TARGET_R],
        pos=[0.0, 0.0, -10.0], rgba=[0,0,0,1], group=0, contype=0, conaffinity=0)
    geom_id = "target"
    sim = Simulation(world, timestep=config.PHYSICS_DT); sim.reset(); sim.warmup()
    dof_order = fly.get_actuated_jointdofs_order("position")
    ctrl = HybridTurningController(timestep=config.PHYSICS_DT,
                                   preprogrammed_steps=PreprogrammedSteps(), output_dof_order=dof_order)
    return sim, ctrl, fly


def make_fx_enc():
    cents = np.load(CENTROIDS)
    fx = RetinalFeatureExtractor(cents, VEC["retina"]["fovea_col_L"], VEC["retina"]["fovea_col_R"],
                                 dark_thresh=FEAT["dark_thresh"], contrast_norm=FEAT["contrast_norm"],
                                 motion_floor=FEAT["motion_floor"], motion_norm=FEAT["motion_norm"])
    enc = TargetEncoder(injection_cap=TE["injection_cap"], gate_too_small=GATE["too_small"],
                        gate_full_lo=GATE["full_lo"], gate_full_hi=GATE["full_hi"],
                        gate_too_large=GATE["too_large"], lateral_sharpness=TE["lateral_sharpness"])
    return fx, enc


def lum(sim):
    return np.asarray(sim.get_ommatidia_readouts(FLY), dtype=np.float64).sum(axis=-1)


def envelopify(te, lf):
    """Classify total_evidence(leftness) against the frozen envelope."""
    if te < ENV_MIN:
        return "low_evidence"
    if te > ENV_MAX:
        return "spillover"
    return "nominal"


def yaw_deg(sim, thorax_idx):
    """Heading (deg) from the thorax body quaternion. Eval only.
    get_body_rotations -> (n_bodies, 4) quaternions (w, x, y, z)."""
    try:
        q = np.asarray(sim.get_body_rotations(FLY)[thorax_idx], dtype=np.float64)
    except Exception:
        return float("nan")
    w, x, y, z = q
    # forward (+x body) axis in world: rotate [1,0,0] by q
    fwd = np.array([
        1 - 2*(y*y + z*z),
        2*(x*y + w*z),
        2*(x*z - w*y),
    ])
    return float(np.degrees(np.arctan2(fwd[1], fwd[0])))


def run_trial(scenario, seed):
    """Full production-semantics trial. Returns (trace, summary)."""
    is_move = scenario in ("C", "D")
    is_disappear = scenario == "E"
    # --- build sim. For A/B we can attach the target up-front; for E/C/D the target is
    #     toggled/positioned via qpos so we can keep ONE sim (no rebuild mid-trial).
    sim, ctrl, fly = build_world(target_pos=None)
    brain = Brain(seed=seed); motor = MotorDecoder(brain, calibration=CAL)
    dec = V2SteeringDecoder(brain, motor, POP, DEC)
    rt = BehaviorRuntime(RT_CFG)
    fx, enc = make_fx_enc()
    fx.set_baseline(lum(sim))
    loom_enc = LoomingEncoder(a_floor=LE_A_FLOOR, r0=LE_R0, r_hi=LE_R_HI,
                              vision_dt=BRAIN_DT, injection_cap=LE_CAP)

    # add the target geom up-front at a FAR/absent position (behind the fly), then move it
    sim.mj_model.geom_pos  # ensure model present
    import mujoco as _mj
    gid = _mj.mj_name2id(sim.mj_model, _mj.mjtObj.mjOBJ_GEOM, "target")
    if gid < 0:
        raise RuntimeError("target geom missing")
    ABSENT = np.array([0.0, 0.0, -10.0])   # below ground -> not visible

    def set_target(p):
        sim.mj_model.geom_pos[gid] = p
        sim.mj_data.geom_xpos[gid] = p

    thorax_idx = list(fly.get_bodysegs_order()).index(BodySegment("c_thorax"))

    def thorax():
        bp = np.asarray(sim.get_body_positions(FLY)); return bp[thorax_idx]

    neutral = {"forward": 0.0, "reverse": 0.0, "turn": 0.0, "escape": False}
    neutral_desc = MultiRateBody._command_to_descending(neutral)
    act = None

    def physics_step(desc):
        nonlocal act
        for ps_i in range(PHYS_PER_TICK):
            if ps_i % DECIM == 0:
                obs = HybridControllerObservation.from_sim(sim, FLY)
                act = ctrl.step(desc, obs)
            apply_locomotion_action(sim, FLY, act)
            sim.step()

    trace = []
    nan_count = 0; fall_count = 0; false_escape_ticks = []

    set_target(ABSENT)
    total_ticks = 0

    # ---- 1. NEURAL_SETTLE (5s) ----
    for _ in range(int(SETTLE_S / BRAIN_DT)):
        fired = brain.step()
        dec.update(fired); rt.apply(dec.decode())
        physics_step(neutral_desc); rt.step(); total_ticks += 1
    assert rt.armed, "runtime not armed after settle"

    # ---- 2. STEERING BASELINE CALIBRATION (target absent) ----
    for _ in range(int(BASELINE_S / BRAIN_DT)):
        fired = brain.step(); dec.update(fired)
        cmd = dec.decode()
        physics_step(MultiRateBody._command_to_descending(rt.apply(cmd))); rt.step(); total_ticks += 1

    # ---- 3. ACTIVE baseline (target absent) ----
    onset_tick = None; disappear_tick = None
    # trajectory definition in eye_mid frame (pre-defined world path; no fly feedback)
    ARC_R = 0.75                      # mm; same as locked placement distance -> constant range
    C_D_ANG0, C_D_ANG1 = 30.0, -30.0  # C: +30 (left) -> -30 (right); D mirror. crosses frontal gap
    E_VISIBLE_S = 1.2                  # E: visible for 1.2 s of the 2.0 s window, then removed (decay tail)
    def target_pos_at(tt):
        """tt seconds since ACTIVE baseline start. Returns world pos or None (absent)."""
        # ACTIVE_PRE window: absent
        if tt < ACTIVE_PRE_S:
            return None
        u = tt - ACTIVE_PRE_S
        if scenario == "A":
            return P_L
        if scenario == "B":
            return P_R
        if scenario in ("C", "D"):
            # large-radius lateral arc at constant range across the frontal field (no radial approach)
            a0, a1 = (C_D_ANG0, C_D_ANG1) if scenario == "C" else (C_D_ANG1, C_D_ANG0)
            frac = min(u / SCEN_MOVE_S, 1.0)
            ang = math.radians(a0 + (a1 - a0) * frac)
            return np.array([EYE_MID[0] + ARC_R*math.cos(ang),
                             EYE_MID[1] + ARC_R*math.sin(ang), EYE_MID[2]])
        if scenario == "E":
            return P_L if u < E_VISIBLE_S else None    # visible then disappear
        return None

    dur_s = SCEN_STATIC_S if scenario in ("A", "B", "E") else SCEN_MOVE_S
    n_active = int(dur_s / BRAIN_DT) + int(ACTIVE_PRE_S / BRAIN_DT)
    prev_yaw = None
    for k in range(n_active):
        tt = k * BRAIN_DT
        tp = target_pos_at(tt)
        set_target(ABSENT if tp is None else tp)
        if onset_tick is None and tp is not None:
            onset_tick = total_ticks
        if is_disappear and disappear_tick is None and tt >= ACTIVE_PRE_S + E_VISIBLE_S:
            disappear_tick = total_ticks

        l = lum(sim)
        feats = fx.step(l); out = enc.step(feats)
        # looming channel (LC4/LPLC2) runs on the full stack; monitored, not tested here
        areas = [float(feats["eyes"][0].object_area), float(feats["eyes"][1].object_area)]
        lo = loom_enc.step(areas)
        il = brain.sensory.get("LC10a_L"); ir = brain.sensory.get("LC10a_R")
        packs = []
        if out["injection_v_L"] > 0 and len(il): packs.append((il, float(out["injection_v_L"])))
        if out["injection_v_R"] > 0 and len(ir): packs.append((ir, float(out["injection_v_R"])))
        # looming injection into LC4 / LPLC2 (same value per pathway)
        lc4L = brain.sensory.get("LC4_L"); lc4R = brain.sensory.get("LC4_R")
        lpL = brain.sensory.get("LPLC2_L"); lpR = brain.sensory.get("LPLC2_R")
        if lo["injection_v_L"] > 0:
            for grp in (lc4L, lpL):
                if len(grp): packs.append((grp, float(lo["injection_v_L"])))
        if lo["injection_v_R"] > 0:
            for grp in (lc4R, lpR):
                if len(grp): packs.append((grp, float(lo["injection_v_R"])))
        fired = brain.step(packs or None)
        dec.update(fired); cmd = dec.decode()
        gated = rt.apply(cmd)
        physics_step(MultiRateBody._command_to_descending(gated)); rt.step(); total_ticks += 1

        bp = np.asarray(sim.get_body_positions(FLY))
        if not np.isfinite(bp).all(): nan_count += 1
        tz = float(thorax()[2])
        if tz < FALL_Z: fall_count += 1
        yaw = yaw_deg(sim, thorax_idx)
        yaw_rate = 0.0 if prev_yaw is None else (yaw - prev_yaw) / BRAIN_DT
        prev_yaw = yaw
        te = float(out["total_evidence"]); lf = float(out["leftness"])
        envstat = envelopify(te, lf)
        d = dec.decode()
        diag = d.get("_diag", {})
        if bool(d["escape"]): false_escape_ticks.append(total_ticks)

        trace.append({
            "sim_time": float(sim.time), "brain_tick": total_ticks, "phase": "active",
            "target_world": None if tp is None else [float(v) for v in tp],
            "fly_pos": [float(v) for v in bp[thorax_idx]],
            "yaw_deg": yaw, "yaw_rate": yaw_rate,
            "total_evidence": te, "leftness": lf, "envelope_status": envstat,
            "inj_L": float(out["injection_v_L"]), "inj_R": float(out["injection_v_R"]),
            "delta_pop": round(float(diag.get("delta_pop", 0.0)), 4),
            "delta_corr": round(float(diag.get("delta_corr", 0.0)), 4),
            "turn_cmd": round(float(d["turn"]), 4), "escape": bool(d["escape"]),
            "retinal_error": lf,           # signed lateral error proxy (leftness)
            "loom_strength": max(lo["loom_strength_L"], lo["loom_strength_R"]),
            "LC4_inj": max(float(lo["injection_v_L"]), float(lo["injection_v_R"])),
            "LPLC2_inj": max(float(lo["injection_v_L"]), float(lo["injection_v_R"])),
            "thorax_z": tz})
        del d

    summary = {
        "scenario": scenario, "seed": seed, "onset_tick": onset_tick,
        "disappear_tick": disappear_tick, "nan_count": nan_count, "fall_count": fall_count,
        "false_escape_ticks": false_escape_ticks,
        "n_active_ticks": len(trace),
    }
    del sim, ctrl
    return trace, summary


def analyze(trace, summary, scenario):
    """Boolean verdicts from the retinal trace only."""
    a = [r for r in trace if r["target_world"] is not None]
    res = {"scenario": scenario, "seed": summary["seed"]}
    if not a:
        res.update({"present": False}); return res
    errs = np.array([r["retinal_error"] for r in a])
    turns = np.array([r["turn_cmd"] for r in a])
    e0 = errs[:3].mean()                          # signed lateral error near onset
    res["err_onset"] = float(e0)
    res["err_final"] = float(errs[-3:].mean())
    res["abs_err_onset"] = float(abs(e0))
    res["abs_err_final"] = float(abs(errs[-3:].mean()))
    res["abs_err_min"] = float(np.abs(errs).min())
    # corrective sign: target left (leftness>0) -> need turn toward left.
    # CONVENTION: signed retinal error = leftness (left>0). A corrective response turns
    # toward the side of positive leftness; check correlation of turn_cmd with leftness.
    if abs(e0) > 1e-6:
        res["corrective_sign_ok"] = bool(np.sign(turns[np.argmax(np.abs(errs))]) == np.sign(e0))
    else:
        res["corrective_sign_ok"] = None
    res["err_reduced"] = bool(res["abs_err_final"] < res["abs_err_onset"] - 1e-6)
    # oscillation diagnostics: zero crossings & sign reversals
    s = np.sign(errs); s = s[s != 0]
    res["error_zero_crossings"] = int(np.sum(np.abs(np.diff(s)) > 0))
    ts = np.sign(turns); ts = ts[ts != 0]
    res["turn_sign_reversals"] = int(np.sum(np.abs(np.diff(ts)) > 0))
    # peak envelope (amplitude decay check)
    from scipy.signal import find_peaks
    pk, _ = find_peaks(np.abs(errs))
    res["n_error_peaks"] = int(len(pk))
    if len(pk) >= 2:
        amps = np.abs(errs)[pk]
        res["peak_amps"] = [round(float(x), 4) for x in amps[-5:]]
        res["peak_decay"] = bool(amps[-1] < amps[0] + 1e-6)
    return res


# ============================================================ RUN
SMOKE = bool(int(__import__("os").environ.get("STEP6B1_SMOKE", "0")))
ONLY = __import__("os").environ.get("STEP6B1_ONLY", "")   # e.g. "AB" or "CDE"
if ONLY:
    _scen = tuple(ONLY)
elif SMOKE:
    _scen = ("A",)
else:
    _scen = ("A", "B", "C", "D", "E")
_seeds = SEEDS[:1] if SMOKE else SEEDS
print(f"seeds={_seeds} scenarios={_scen} | target r={TARGET_R} | env=[{ENV_MIN:.4f},{ENV_MAX:.4f}]")
all_trace = {}; all_sum = {}; verdicts = {"A": [], "B": [], "C": [], "D": [], "E": []}
for scenario in _scen:
    for seed in _seeds:
        t0 = time.perf_counter()
        trace, summary = run_trial(scenario, seed)
        res = analyze(trace, summary, scenario)
        res["false_escape"] = len(summary["false_escape_ticks"]) > 0
        res["fall"] = summary["fall_count"] > 0
        res["nan"] = summary["nan_count"] > 0
        res["wall_s"] = round(time.perf_counter() - t0, 2)
        verdicts[scenario].append(res)
        all_trace[f"{scenario}_{seed}"] = trace
        all_sum[f"{scenario}_{seed}"] = summary
        print(f"  {scenario} seed={seed}: err {res.get('abs_err_onset')} -> {res.get('abs_err_final')} "
              f"sign={res.get('corrective_sign_ok')} reduced={res.get('err_reduced')} "
              f"xc={res.get('error_zero_crossings')} rev={res.get('turn_sign_reversals')} "
              f"esc={res['false_escape']} fall={res['fall']} nan={res['nan']} ({res['wall_s']}s)")

# ---- aggregate verdicts (robust to partial runs) ----
def ran(scen):
    return len(verdicts.get(scen, [])) > 0
def allseed(scen, key):
    return ran(scen) and all(r.get(key) for r in verdicts[scen])
A = allseed("A","corrective_sign_ok") and allseed("A","err_reduced")
B = allseed("B","corrective_sign_ok") and allseed("B","err_reduced")
C = allseed("C","corrective_sign_ok") and allseed("C","err_reduced")
D = allseed("D","corrective_sign_ok") and allseed("D","err_reduced")
E = ran("E") and all(not r.get("false_escape") for r in verdicts["E"])
no_false_escape = all(not r.get("false_escape") for scen in verdicts for r in verdicts[scen])
no_fall = all(not r.get("fall") for scen in verdicts for r in verdicts[scen])
no_nan = all(not r.get("nan") for scen in verdicts for r in verdicts[scen])
sustained = False
for scen in ("A","B","C","D"):
    for r in verdicts[scen]:
        if r.get("n_error_peaks",0) >= 3 and r.get("peak_decay") is False:
            sustained = True

print("\n================ 6B1 VERDICTS ================")
print(f"  (ran scenarios: {sorted(s for s in verdicts if ran(s))})")
print(f"  A_LEFT_STATIC_PASS  = {A}")
print(f"  B_RIGHT_STATIC_PASS = {B}")
print(f"  C_L2R_TRACK_PASS    = {C}")
print(f"  D_R2L_TRACK_PASS    = {D}")
print(f"  E_DISAPPEAR_PASS    = {E}")
print(f"  NO_FALSE_ESCAPE     = {no_false_escape}")
print(f"  NO_FALL             = {no_fall}")
print(f"  NO_NAN              = {no_nan}")
print(f"  SUSTAINED_OSCILLATION = {sustained}")
OVERALL = bool(A and B and C and D and E and no_false_escape and no_fall and no_nan and not sustained)
print(f"\n  STEP6B1_PASS = {OVERALL}")

(OUT / "step6b1_trace.json").write_text(json.dumps({
    "provenance": PROV, "seeds": SEEDS, "scenarios_run": sorted(s for s in verdicts if ran(s)),
    "verdicts": verdicts, "A": A, "B": B, "C": C, "D": D, "E": E,
    "no_false_escape": no_false_escape, "no_fall": no_fall, "no_nan": no_nan,
    "sustained_oscillation": sustained, "STEP6B1_PASS": OVERALL}, indent=2), encoding="utf-8")
(OUT / "step6b1_summary.json").write_text(json.dumps(all_sum, indent=2), encoding="utf-8")
# full per-tick trace (one file per run, tagged with scenarios/seeds)
tag = f"{''.join(_scen)}_{len(_seeds)}seeds"
(OUT / f"step6b1_full_trace_{tag}.jsonl").write_text(
    "".join(json.dumps({**r, "trial": key}) + "\n" for key, tr in all_trace.items() for r in tr),
    encoding="utf-8")
print(f"saved -> {OUT}")
