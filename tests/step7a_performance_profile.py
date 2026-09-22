"""Step 7A - full-system performance profile (deployment timing only).

Final stack, unchanged:
  Retina render/readout -> retinal features -> Vision Encoder V1 -> MaleCNS
  -> frozen decoders -> Behavior Runtime V1.1 -> controller 1 kHz
  -> MuJoCo physics 10 kHz -> logging

Deployment seeds 4000-4002 (timing only; NOT statistical validation).
Frozen components NOT modified. Self-motion escape etc. left as-is.

CUDA timing: brain (CuPy/GPU) timing is bracketed by explicit CUDA stream synchronisation,
so we measure GPU completion, not just kernel launch. Controller + physics are accumulated
over the 20 ms brain tick (cumulative per-tick cost), not per single call.

Reports: per-stage mean/median/p95/p99 per 20 ms brain tick, sim seconds, wall seconds,
realtime_factor, RAM peak, VRAM peak. Startup (init + 5 s settle + baseline) timed separately.
"""
from __future__ import annotations

import json, os, sys, time, gc, tracemalloc, statistics
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
import config
from flygym import Simulation
from flygym.compose import FlatGroundWorld
from flygym.anatomy import ContactBodiesPreset
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import (
    HybridTurningController, PreprogrammedSteps,
    apply_locomotion_action, HybridControllerObservation, make_locomotion_fly)
from vision.retinal_features import RetinalFeatureExtractor
from vision.target_encoder import TargetEncoder
from vision.looming_encoder import LoomingEncoder
from brain import Brain
from motor import MotorDecoder
from steering_v2 import V2SteeringDecoder
from body_multirate import MultiRateBody
from behavior_runtime import BehaviorRuntime, load_runtime_config

try:
    import cupy as cp
    _HAS_GPU = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    cp = None; _HAS_GPU = False

FLY = "my_fly"
VEC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text(encoding="utf-8"))
RT_CFG = load_runtime_config()
POP = json.loads((ROOT / "config" / "steering_population_v2.json").read_text(encoding="utf-8"))
DEC = json.loads((ROOT / "config" / "steering_decoder_v2.json").read_text(encoding="utf-8").replace("\r", ""))
CAL = config.load_motor_calibration()
FEAT = VEC["features"]; GATE = VEC["target_encoder"]["small_object_gate"]; TE = VEC["target_encoder"]
LE = VEC["looming_encoder"]
CENTROIDS = config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy"
BRAIN_DT = config.BRAIN_DT
DECIM = int(DEC["decimation"]); PHYS_PER_TICK = int(round(BRAIN_DT / config.PHYSICS_DT))

SEEDS = [4000, 4001, 4002]
ACTIVE_S = float(os.environ.get("STEP7A_SECONDS", "10"))
ACTIVE_TICKS = int(round(ACTIVE_S / BRAIN_DT))
OUT = ROOT / "logs" / "step7a"; OUT.mkdir(parents=True, exist_ok=True)


def cuda_sync():
    if _HAS_GPU:
        cp.cuda.Stream.null.synchronize()


def vram_mb():
    if not _HAS_GPU:
        return None
    free, total = cp.cuda.runtime.memGetInfo()
    return (total - free) / (1024 ** 2)


def ram_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 ** 2)
    except Exception:
        return None


def make_fx_enc():
    fx = RetinalFeatureExtractor(np.load(CENTROIDS), VEC["retina"]["fovea_col_L"], VEC["retina"]["fovea_col_R"],
        dark_thresh=FEAT["dark_thresh"], contrast_norm=FEAT["contrast_norm"],
        motion_floor=FEAT["motion_floor"], motion_norm=FEAT["motion_norm"])
    enc = TargetEncoder(injection_cap=TE["injection_cap"], gate_too_small=GATE["too_small"],
        gate_full_lo=GATE["full_lo"], gate_full_hi=GATE["full_hi"], gate_too_large=GATE["too_large"],
        lateral_sharpness=TE["lateral_sharpness"])
    return fx, enc


def lum(sim):
    return np.asarray(sim.get_ommatidia_readouts(FLY), dtype=np.float64).sum(axis=-1)


def build_world():
    fly = make_locomotion_fly(name=FLY, add_adhesion=True, colorize=True)
    fly.add_vision()
    world = FlatGroundWorld()
    world.add_fly(fly, [0, 0, 0.8], Rotation3D("quat", [1, 0, 0, 0]),
                  bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
                  add_ground_contact_sensors=False)
    sim = Simulation(world, timestep=config.PHYSICS_DT); sim.reset(); sim.warmup()
    ctrl = HybridTurningController(timestep=config.PHYSICS_DT, preprogrammed_steps=PreprogrammedSteps(),
                                   output_dof_order=fly.get_actuated_jointdofs_order("position"))
    return sim, ctrl, fly


def profile_seed(seed):
    gc.collect(); tracemalloc.start()
    t_init0 = time.perf_counter()
    sim, ctrl, fly = build_world()
    brain = Brain(seed=seed); motor = MotorDecoder(brain, calibration=CAL)
    dec = V2SteeringDecoder(brain, motor, POP, DEC)
    rt = BehaviorRuntime(RT_CFG)
    fx, enc = make_fx_enc()
    loom = LoomingEncoder(a_floor=float(LE["area_floor"]), r0=float(LE["expansion_rate_noise_floor_R0"]),
                          r_hi=float(LE["rapid_reference_rate_R_hi"]),
                          vision_dt=BRAIN_DT, injection_cap=float(LE["injection_v_cap"]))
    cuda_sync()
    t_init = time.perf_counter() - t_init0

    neutral = {"forward": 0.0, "reverse": 0.0, "turn": 0.0, "escape": False}
    neutral_desc = MultiRateBody._command_to_descending(neutral)

    # ---- startup: settle + baseline calibration (timed separately) ----
    t_su0 = time.perf_counter()
    for _ in range(rt.startup_settle_ticks):
        fired = brain.step(); dec.update(fired); rt.apply(dec.decode())
        for ps_i in range(PHYS_PER_TICK):
            if ps_i % DECIM == 0:
                obs = HybridControllerObservation.from_sim(sim, FLY); act = ctrl.step(neutral_desc, obs)
            apply_locomotion_action(sim, FLY, act); sim.step()
        rt.step()
    fx.set_baseline(lum(sim)); fx.step(lum(sim))
    cuda_sync()
    t_startup = time.perf_counter() - t_su0
    assert rt.armed

    STAGES = ["vision_render", "vision_features", "malecns", "decoder_runtime",
              "controller", "physics", "logging"]
    acc = {s: [] for s in STAGES}
    unc = []
    tick_wall = []
    ram_hi = 0.0; vram_hi = 0.0
    log_rows = []
    prev_sim_t = -1.0; timing_inv = 0; nan_cnt = 0
    esc = 0

    for k in range(ACTIVE_TICKS):
        tick0 = time.perf_counter()
        # vision render/readout
        t = time.perf_counter(); l = lum(sim); t = time.perf_counter() - t; acc["vision_render"].append(t)
        # retinal features + Vision Encoder V1
        t = time.perf_counter(); feats = fx.step(l); out = enc.step(feats)
        areas = [float(feats["eyes"][0].object_area), float(feats["eyes"][1].object_area)]
        lo = loom.step(areas)
        t = time.perf_counter() - t; acc["vision_features"].append(t)
        # MaleCNS (GPU) - bracketed by CUDA stream sync
        packs = []
        il = brain.sensory.get("LC10a_L"); ir = brain.sensory.get("LC10a_R")
        if out["injection_v_L"] > 0 and len(il): packs.append((il, float(out["injection_v_L"])))
        if out["injection_v_R"] > 0 and len(ir): packs.append((ir, float(out["injection_v_R"])))
        for base in ("LC4", "LPLC2"):
            bl = brain.sensory.get(f"{base}_L"); br = brain.sensory.get(f"{base}_R")
            if lo["injection_v_L"] > 0 and len(bl): packs.append((bl, float(lo["injection_v_L"])))
            if lo["injection_v_R"] > 0 and len(br): packs.append((br, float(lo["injection_v_R"])))
        cuda_sync(); t = time.perf_counter()
        fired = brain.step(packs or None)
        cuda_sync(); t = time.perf_counter() - t; acc["malecns"].append(t)
        # decoder + runtime (fired is host-resident after brain.step)
        t = time.perf_counter()
        dec.update(fired); cmd = dec.decode(); gated = rt.apply(cmd)
        t = time.perf_counter() - t; acc["decoder_runtime"].append(t)
        # controller + physics (cumulative over the 20 ms tick)
        desc = MultiRateBody._command_to_descending(gated)
        t = time.perf_counter()
        ctrl_t = 0.0
        for ps_i in range(PHYS_PER_TICK):
            if ps_i % DECIM == 0:
                tc = time.perf_counter()
                obs = HybridControllerObservation.from_sim(sim, FLY); act = ctrl.step(desc, obs)
                ctrl_t += time.perf_counter() - tc
            apply_locomotion_action(sim, FLY, act); sim.step()
        phys_total = time.perf_counter() - t
        acc["controller"].append(ctrl_t)
        acc["physics"].append(phys_total - ctrl_t)   # physics-only (excludes controller)
        # logging
        t = time.perf_counter()
        bp = np.asarray(sim.get_body_positions(FLY))
        if not np.isfinite(bp).all(): nan_cnt += 1
        if bool(gated["escape"]): esc += 1
        row = (k, float(sim.time), float(bp[0][2]))
        t = time.perf_counter() - t; acc["logging"].append(t)
        if sim.time <= prev_sim_t: timing_inv += 1
        prev_sim_t = sim.time
        rt.step()
        tick_total = time.perf_counter() - tick0
        tick_wall.append(tick_total)
        accounted = (acc["vision_render"][-1] + acc["vision_features"][-1]
                    + acc["malecns"][-1] + acc["decoder_runtime"][-1]
                    + acc["controller"][-1] + acc["physics"][-1] + acc["logging"][-1])
        unc.append(tick_total - accounted)
        r = ram_mb(); v = vram_mb()
        if r: ram_hi = max(ram_hi, r)
        if v: vram_hi = max(vram_hi, v)
        log_rows.append(row)

    gc.collect()
    cur, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    sim_s = float(sim.time) - (ACTIVE_TICKS * 0)  # sim seconds elapsed this ACTIVE run
    wall_s = sum(tick_wall)
    def stats(xs):
        a = np.asarray(xs, dtype=np.float64)
        if a.size == 0:
            return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "sum_ms": 0.0}
        return {"mean_ms": 1000*float(a.mean()), "median_ms": 1000*float(np.median(a)),
                "p95_ms": 1000*float(np.percentile(a, 95)), "p99_ms": 1000*float(np.percentile(a, 99)),
                "sum_ms": 1000*float(a.sum())}
    stage_stats = {s: stats(acc[s]) for s in STAGES}
    stage_stats["orchestration_unaccounted"] = stats(unc)
    stage_stats["TOTAL_tick"] = stats(tick_wall)
    sim_span = ACTIVE_S
    return {
        "seed": seed,
        "init_wall_s": round(t_init, 3),
        "startup_wall_s": round(t_startup, 3),
        "active_sim_s": sim_span,
        "active_wall_s": round(wall_s, 3),
        "realtime_factor": round(sim_span / wall_s, 4) if wall_s > 0 else None,
        "mean_tick_ms": 1000*float(np.mean(tick_wall)),
        "stages_per_tick": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in stage_stats.items()},
        "ram_peak_mb": round(ram_hi, 1),
        "vram_peak_mb": (round(vram_hi, 1) if vram_hi else None),
        "tracemalloc_peak_mb": round(peak / (1024**2), 1),
        "timing_inversions": timing_inv,
        "nan_count": nan_cnt,
        "escape_count": esc,
        "gpu": bool(_HAS_GPU),
    }


print("Step 7A - full-system performance profile")
print(f"seeds={SEEDS} ACTIVE={ACTIVE_S}s ({ACTIVE_TICKS} ticks) gpu={_HAS_GPU}")
results = []
for seed in SEEDS:
    r = profile_seed(seed)
    results.append(r)
    print(f"\nseed={seed}: init={r['init_wall_s']}s startup={r['startup_wall_s']}s "
          f"active={r['active_wall_s']}s sim={r['active_sim_s']}s "
          f"RTF={r['realtime_factor']} mean_tick={r['mean_tick_ms']:.2f}ms "
          f"RAM_peak={r['ram_peak_mb']}MB VRAM_peak={r['vram_peak_mb']}MB")
    print("  per-20ms-tick stage means (ms):")
    for s, v in r["stages_per_tick"].items():
        print(f"    {s:26s} mean={v['mean_ms']:.3f} p95={v['p95_ms']:.3f} p99={v['p99_ms']:.3f}")

# aggregate RTF
rtfs = [r["realtime_factor"] for r in results if r["realtime_factor"]]
agg = {"mean_rtf": round(float(np.mean(rtfs)), 4) if rtfs else None,
       "mean_tick_ms": round(float(np.mean([r["mean_tick_ms"] for r in results])), 3),
       "ram_peak_mb": max(r["ram_peak_mb"] for r in results),
       "vram_peak_mb": max((r["vram_peak_mb"] or 0) for r in results)}
print("\n================ 7A SUMMARY ================")
print(f"  mean realtime_factor = {agg['mean_rtf']}  (target >=1.0x ; >=0.8x ok ; <0.8x = limitation)")
print(f"  mean tick = {agg['mean_tick_ms']:.2f} ms / 20 ms")
print(f"  RAM peak = {agg['ram_peak_mb']} MB   VRAM peak = {agg['vram_peak_mb']} MB")
(OUT / "step7a_profile.json").write_text(json.dumps(
    {"provenance": {"git": __import__("subprocess").run(["git","rev-parse","--short","HEAD"],cwd=ROOT,capture_output=True,text=True).stdout.strip()},
     "seeds": SEEDS, "active_s": ACTIVE_S, "aggregate": agg, "results": results}, indent=2), encoding="utf-8")
print(f"saved -> {OUT / 'step7a_profile.json'}")
