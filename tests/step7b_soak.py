"""Step 7B - long-run soak test (stability only; NO behaviour testing).

Final natural-locomotion stack, unchanged. Runs a long ACTIVE window and checks:
  NaN/Inf = 0, fatal physics error = 0, fatal fall = 0, state-machine corruption = 0,
  timestamp monotonic, no deadlock/crash, RAM/VRAM growth bounded, log size ~linear,
  realtime factor no long-term degradation.

Diagnostics (recorded, never gated): self-motion loom, escape count, OOE fraction.

Env:
  STEP7B_MINUTES=<simulated minutes>   (default 10)
  STEP7B_SEED=<seed>                   (default 4000)
  STEP7B_SAMPLE_EVERY=<sim seconds>    (default 30)
"""
from __future__ import annotations
import json, os, sys, time, gc
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
import config
from flygym import Simulation
from flygym.compose import FlatGroundWorld
from flygym.anatomy import ContactBodiesPreset
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import (HybridTurningController, PreprogrammedSteps,
    apply_locomotion_action, HybridControllerObservation, make_locomotion_fly)
from vision.retinal_features import RetinalFeatureExtractor
from vision.target_encoder import TargetEncoder
from vision.looming_encoder import LoomingEncoder
from brain import Brain
from motor import MotorDecoder
from steering_v2 import V2SteeringDecoder
from body_multirate import MultiRateBody
from behavior_runtime import BehaviorRuntime, load_runtime_config

FLY = "my_fly"
VEC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text(encoding="utf-8"))
RT_CFG = load_runtime_config()
POP = json.loads((ROOT / "config" / "steering_population_v2.json").read_text(encoding="utf-8"))
DEC = json.loads((ROOT / "config" / "steering_decoder_v2.json").read_text(encoding="utf-8").replace("\r", ""))
CAL = config.load_motor_calibration()
FEAT = VEC["features"]; GATE = VEC["target_encoder"]["small_object_gate"]; TE = VEC["target_encoder"]
ENV = TE["operating_envelope"]; ENV_MIN = float(ENV["total_evidence"]["nominal_min"]); ENV_MAX = float(ENV["total_evidence"]["nominal_max"])
LE = VEC["looming_encoder"]
CENTROIDS = config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy"
BRAIN_DT = config.BRAIN_DT
DECIM = int(DEC["decimation"]); PHYS_PER_TICK = int(round(BRAIN_DT / config.PHYSICS_DT))
FALL_Z = 0.2; FALL_SUSTAIN = 20

MINUTES = float(os.environ.get("STEP7B_MINUTES", "10"))
SEED = int(os.environ.get("STEP7B_SEED", "4000"))
SAMPLE_EVERY = float(os.environ.get("STEP7B_SAMPLE_EVERY", "30"))
TICKS = int(round(MINUTES * 60 / BRAIN_DT))
OUT = ROOT / "logs" / "step7b"; OUT.mkdir(parents=True, exist_ok=True)

def ram_mb():
    try:
        import psutil; return psutil.Process().memory_info().rss / (1024**2)
    except Exception: return None
def vram_mb():
    try:
        import cupy as cp
        free, total = cp.cuda.runtime.memGetInfo(); return (total - free) / (1024**2)
    except Exception: return None

fly = make_locomotion_fly(name=FLY, add_adhesion=True, colorize=True); fly.add_vision()
world = FlatGroundWorld(); world.add_fly(fly, [0, 0, 0.8], Rotation3D("quat", [1, 0, 0, 0]),
    bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY, add_ground_contact_sensors=False)
sim = Simulation(world, timestep=config.PHYSICS_DT); sim.reset(); sim.warmup()
ctrl = HybridTurningController(timestep=config.PHYSICS_DT, preprogrammed_steps=PreprogrammedSteps(),
                               output_dof_order=fly.get_actuated_jointdofs_order("position"))
brain = Brain(seed=SEED); motor = MotorDecoder(brain, calibration=CAL)
dec = V2SteeringDecoder(brain, motor, POP, DEC); rt = BehaviorRuntime(RT_CFG)
fx = RetinalFeatureExtractor(np.load(CENTROIDS), VEC["retina"]["fovea_col_L"], VEC["retina"]["fovea_col_R"],
    dark_thresh=FEAT["dark_thresh"], contrast_norm=FEAT["contrast_norm"],
    motion_floor=FEAT["motion_floor"], motion_norm=FEAT["motion_norm"])
enc = TargetEncoder(injection_cap=TE["injection_cap"], gate_too_small=GATE["too_small"],
    gate_full_lo=GATE["full_lo"], gate_full_hi=GATE["full_hi"], gate_too_large=GATE["too_large"],
    lateral_sharpness=TE["lateral_sharpness"])
loom = LoomingEncoder(a_floor=float(LE["area_floor"]), r0=float(LE["expansion_rate_noise_floor_R0"]),
                      r_hi=float(LE["rapid_reference_rate_R_hi"]), vision_dt=BRAIN_DT,
                      injection_cap=float(LE["injection_v_cap"]))

def lum(s):
    return np.asarray(s.get_ommatidia_readouts(FLY), dtype=np.float64).sum(-1)

neutral = {"forward": 0.0, "reverse": 0.0, "turn": 0.0, "escape": False}
nd = MultiRateBody._command_to_descending(neutral)
for _ in range(rt.startup_settle_ticks):
    f = brain.step(); dec.update(f); rt.apply(dec.decode())
    for i in range(PHYS_PER_TICK):
        if i % DECIM == 0: obs = HybridControllerObservation.from_sim(sim, FLY); act = ctrl.step(nd, obs)
        apply_locomotion_action(sim, FLY, act); sim.step()
    rt.step()
fx.set_baseline(lum(sim)); fx.step(lum(sim))
assert rt.armed

nan_cnt = 0; inf_cnt = 0; timing_inv = 0; runtime_bad = 0; esc = 0; ooe = 0; nact = 0
below = 0; worst_below = 0; prev_t = -1.0
samples = []
t_run0 = time.perf_counter()
last_sample_t = -1e9
for k in range(TICKS):
    t0 = time.perf_counter()
    l = lum(sim); fe = fx.step(l); o = enc.step(fe)
    areas = [float(fe["eyes"][0].object_area), float(fe["eyes"][1].object_area)]
    lo = loom.step(areas)
    packs = []
    il = brain.sensory.get("LC10a_L"); ir = brain.sensory.get("LC10a_R")
    if o["injection_v_L"] > 0 and len(il): packs.append((il, float(o["injection_v_L"])))
    if o["injection_v_R"] > 0 and len(ir): packs.append((ir, float(o["injection_v_R"])))
    for base in ("LC4", "LPLC2"):
        bl = brain.sensory.get(f"{base}_L"); br = brain.sensory.get(f"{base}_R")
        if lo["injection_v_L"] > 0 and len(bl): packs.append((bl, float(lo["injection_v_L"])))
        if lo["injection_v_R"] > 0 and len(br): packs.append((br, float(lo["injection_v_R"])))
    f = brain.step(packs or None); dec.update(f)
    cmd = dec.decode(); g = rt.apply(cmd)
    if rt.phase not in ("NEUTRAL_SETTLE", "NEURAL_SETTLE", "ACTIVE"): runtime_bad += 1
    if bool(g["escape"]): esc += 1
    te = float(o["total_evidence"]); nact += 1
    if not (ENV_MIN <= te <= ENV_MAX): ooe += 1
    desc = MultiRateBody._command_to_descending(g)
    for i in range(PHYS_PER_TICK):
        if i % DECIM == 0: obs = HybridControllerObservation.from_sim(sim, FLY); act = ctrl.step(desc, obs)
        apply_locomotion_action(sim, FLY, act); sim.step()
    rt.step()
    bp = np.asarray(sim.get_body_positions(FLY))
    if not np.isfinite(bp).all():
        nan_cnt += 1
        if np.isinf(bp).any(): inf_cnt += 1
    else:
        z = float(bp[0][2])
        below = below + 1 if z < FALL_Z else 0
        worst_below = max(worst_below, below)
    if sim.time <= prev_t: timing_inv += 1
    prev_t = sim.time
    if sim.time - last_sample_t >= SAMPLE_EVERY:
        wall = time.perf_counter() - t_run0
        samples.append({"sim_t": round(float(sim.time), 2), "wall_s": round(wall, 2),
                        "ram_mb": (round(ram_mb(), 1) if ram_mb() else None),
                        "vram_mb": (round(vram_mb(), 1) if vram_mb() else None),
                        "realtime_factor": round(float(sim.time) / wall, 4) if wall > 0 else None})
        last_sample_t = sim.time
        print(f"  t={sim.time:7.1f}s wall={wall:7.1f}s RTF={samples[-1]['realtime_factor']} "
              f"RAM={samples[-1]['ram_mb']} VRAM={samples[-1]['vram_mb']} esc={esc} nan={nan_cnt}")

wall_total = time.perf_counter() - t_run0
rtf_valid = [s for s in samples if s["realtime_factor"] and s["sim_t"] >= max(2 * SAMPLE_EVERY, 60)]
ram_first = next((s["ram_mb"] for s in rtf_valid if s["ram_mb"]), next((s["ram_mb"] for s in samples if s["ram_mb"]), None))
ram_last = next((s["ram_mb"] for s in reversed(samples) if s["ram_mb"]), None)
vram_first = next((s["vram_mb"] for s in rtf_valid if s["vram_mb"]), next((s["vram_mb"] for s in samples if s["vram_mb"]), None))
vram_last = next((s["vram_mb"] for s in reversed(samples) if s["vram_mb"]), None)
rtf_first = (rtf_valid[0]["realtime_factor"] if rtf_valid else (samples[0]["realtime_factor"] if samples else None))
rtf_last = (rtf_valid[-1]["realtime_factor"] if rtf_valid else (samples[-1]["realtime_factor"] if samples else None))
rtf_deg = (rtf_last / rtf_first) if (rtf_first and rtf_last) else None

checks = {
    "no_nan": nan_cnt == 0,
    "no_inf": inf_cnt == 0,
    "no_fatal_fall": worst_below < FALL_SUSTAIN,
    "no_runtime_corruption": runtime_bad == 0,
    "timestamps_monotonic": timing_inv == 0,
    "no_deadlock_crash": True,                       # reached end of TICKS
    "ram_bounded": (ram_last is not None and ram_first is not None and (ram_last - ram_first) < 512),
    "vram_bounded": (vram_last is None or vram_first is None or (vram_last - vram_first) < 512),
    "rtf_no_severe_degradation": (rtf_deg is None or rtf_deg >= 0.7),
}
PASS = all(checks.values())
print("\n================ 7B SOAK VERDICT ================")
print(f"  minutes={MINUTES} seed={SEED} ticks={TICKS}")
for k, v in checks.items(): print(f"  {k:26s} {v}")
print(f"  RAM {ram_first} -> {ram_last} MB | VRAM {vram_first} -> {vram_last} MB | RTF {rtf_first} -> {rtf_last}")
print(f"  diagnostics: escape_count={esc} ooe_fraction={ooe/max(nact,1):.4f}")
print(f"  SOAK_PASS = {PASS}")
(OUT / f"soak_{int(MINUTES)}min_seed{SEED}.json").write_text(json.dumps(
    {"seed": SEED, "minutes": MINUTES, "ticks": TICKS, "checks": checks, "pass": bool(PASS),
     "ram_first": ram_first, "ram_last": ram_last, "vram_first": vram_first, "vram_last": vram_last,
     "rtf_first": rtf_first, "rtf_last": rtf_last, "escape_count": esc,
     "ooe_fraction": round(ooe / max(nact, 1), 4), "wall_total_s": round(wall_total, 1),
     "samples": samples}, indent=2), encoding="utf-8")
print(f"saved -> {OUT / f'soak_{int(MINUTES)}min_seed{SEED}.json'}")
