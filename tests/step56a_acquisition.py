"""Step 5.6A - Steering decoder ACQUISITION (no fitting).

Collects the three-layer signals needed to later fit the steering decoder:
    MaleCNS  : steer_L, steer_R, baseline-corrected neural differential
    Decoder  : raw delta, dead-zone'd delta, turn command, saturation flag
    Body     : yaw, yaw_rate, speed, curvature, x/y, thorax height, fall/nan

NO parameter fitting happens here. We only record. 5.6B will fit; 5.6C will
validate on hold-out seeds.

Protocol (per trial):  2 s baseline | 2 s stimulus | 3 s recovery  (7 s)
Primary analysis window: 0.5-2.0 s after stimulus onset
Also kept: 0-0.5 s initial transient.

Conditions:
  LC10a drive  in {0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0}, side L and R
  bilateral (L=R) drive in {1.0, 2.0}
Seeds: 0,1,2 (calibration set).

NOTE: during steering acquisition we keep LC4/LPLC2 drive = 0, so the escape
pathway is not exercised -> escape cannot contaminate the yaw-rate fit.

Run:  python tests/step56a_acquisition.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from brain import Brain
from sensors import SensorEncoder
from body_multirate import MultiRateBody
from motor import MotorDecoder

OUT = config.LOGS_DIR / "step56a"
OUT.mkdir(parents=True, exist_ok=True)

DT = config.PHYSICS_DT
DECIMATION = 10                     # control_dt = 1.0 ms / 1000 Hz  (frozen)
CONTROL_DT = DECIMATION * DT
BRAIN_DT = config.BRAIN_DT          # 0.020 s
PHYS_PER_BRAIN = int(round(BRAIN_DT / DT))          # 200
PHYS_PER_CTRL = DECIMATION                          # 10
DIAG_EVERY = 10                     # record every 1 ms
PRE_S, STIM_S, POST_S = 2.0, 2.0, 3.0
SEEDS = [0, 1, 2]
DRIVES = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
BILATERAL_DRIVES = [1.0, 2.0]
FALL_Z = 0.2


def conditions():
    conds = []
    for d in DRIVES:
        if d == 0.0:
            conds.append((f"baseline", "none", 0.0))
        else:
            conds.append((f"L_{d:g}", "L", d))
            conds.append((f"R_{d:g}", "R", d))
    for d in BILATERAL_DRIVES:
        conds.append((f"BOTH_{d:g}", "BOTH", d))
    return conds


def stim_injections(enc, side, drive):
    """LC10a drive -> sensory injection list for one brain step."""
    if side == "none" or drive <= 0:
        return []
    inj = []
    if side in ("L", "BOTH"):
        j = enc.visual_injection("LC10a", "L", drive)
        if j: inj.append(j)
    if side in ("R", "BOTH"):
        j = enc.visual_injection("LC10a", "R", drive)
        if j: inj.append(j)
    return inj


def run_trial(brain, enc, body, decoder, side, drive, seed):
    """One 7 s trial. Returns a dict of time series + summary."""
    brain.reset(seed=seed)
    body.reset(seed=seed)
    decoder.window.clear()

    n_phys = int(round((PRE_S + STIM_S + POST_S) / DT))
    n_phys_stim_on = int(round(PRE_S / DT))
    n_phys_stim_off = int(round((PRE_S + STIM_S) / DT))
    n_diag = n_phys // DIAG_EVERY + 1

    # diagnostic-rate recorders (t in sim seconds)
    t = np.zeros(n_diag)
    steer_L = np.zeros(n_diag); steer_R = np.zeros(n_diag)
    delta = np.zeros(n_diag); turn_cmd = np.zeros(n_diag); sat = np.zeros(n_diag, dtype=bool)
    fwd_cmd = np.zeros(n_diag); esc_flag = np.zeros(n_diag, dtype=bool)
    x = np.zeros(n_diag); y = np.zeros(n_diag); z = np.zeros(n_diag)
    yaw = np.zeros(n_diag); yaw_rate = np.zeros(n_diag)
    speed = np.zeros(n_diag); curv = np.zeros(n_diag)
    desc_L = np.zeros(n_diag); desc_R = np.zeros(n_diag)
    nan_count = 0; fall_count = 0
    di = 0; prev_yaw = None; prev_p = None

    t0 = time.perf_counter()
    for k in range(n_phys):
        # ---- brain tick (every 200 physics steps) + command update
        if k % PHYS_PER_BRAIN == 0:
            stim = stim_injections(enc, side, drive) if n_phys_stim_on <= k < n_phys_stim_off else []
            fired = brain.step(stim)
            decoder.update(fired)
            cmd = decoder.decode()
            current_desc = body._command_to_descending(
                {"forward": cmd["forward"], "reverse": cmd["reverse"],
                 "turn": cmd["turn"], "escape": cmd["escape"]})
        # ---- record at diagnostic rate
        if k % DIAG_EVERY == 0 and di < n_diag:
            p = body.get_thorax()
            if not np.all(np.isfinite(p)):
                nan_count += 1
            if p[2] < FALL_Z and k * DT > 0.1:   # ignore spawn-drop transient (first 0.1 s)
                fall_count += 1
            t[di] = k * DT
            steer_L[di] = decoder._rate("steer_L")
            steer_R[di] = decoder._rate("steer_R")
            sd = steer_R[di] - steer_L[di]
            delta[di] = sd
            turn_cmd[di] = cmd["turn"]
            sat[di] = abs(cmd["turn"]) >= 0.999
            fwd_cmd[di] = cmd["forward"]
            esc_flag[di] = cmd["escape"]
            x[di], y[di], z[di] = p
            yaw[di] = body.read_yaw()
            if prev_yaw is not None:
                dyaw = (yaw[di] - prev_yaw + np.pi) % (2*np.pi) - np.pi
                yaw_rate[di] = dyaw / (DIAG_EVERY * DT)
            prev_yaw = yaw[di]
            if prev_p is not None:
                vx = (p[0]-prev_p[0])/(DIAG_EVERY*DT); vy = (p[1]-prev_p[1])/(DIAG_EVERY*DT)
                speed[di] = float(np.hypot(vx, vy))
            prev_p = p.copy()
            desc_L[di] = current_desc[0]; desc_R[di] = current_desc[1]
            di += 1
        # ---- physics / control step (multi-rate, ZOH)
        body.step_with_descending(current_desc)
    wall = time.perf_counter() - t0

    # ---- trim to filled length
    sl = slice(0, di)
    out = {k: v[sl] for k, v in dict(
        t=t, steer_L=steer_L, steer_R=steer_R, delta=delta, turn_cmd=turn_cmd,
        sat=sat, fwd_cmd=fwd_cmd, esc_flag=esc_flag, x=x, y=y, z=z, yaw=yaw,
        yaw_rate=yaw_rate, speed=speed, desc_L=desc_L, desc_R=desc_R).items()}

    # ---- curvature from yaw_rate / speed (1/m), guarded
    with np.errstate(divide="ignore", invalid="ignore"):
        cur = np.where(out["speed"] > 1e-6, out["yaw_rate"] / out["speed"], 0.0)
    out["curv"] = cur

    # ---- windowed summaries (relative to stimulus onset at t = PRE_S)
    def win(mask):
        return mask & (out["t"] >= 0)
    base_m = (out["t"] >= 0.5) & (out["t"] < PRE_S)                      # pre-stim steady
    early_m = (out["t"] >= PRE_S) & (out["t"] < PRE_S + 0.5)             # 0-0.5 s transient
    main_m = (out["t"] >= PRE_S + 0.5) & (out["t"] < PRE_S + STIM_S)     # 0.5-2.0 s

    def mean(mask, key):
        v = out[key][mask]
        return float(v.mean()) if v.size else 0.0

    summary = {
        "side": side, "drive": drive, "seed": seed,
        "neural_delta_base": mean(base_m, "delta"),
        "neural_delta_main": mean(main_m, "delta"),
        "turn_cmd_base": mean(base_m, "turn_cmd"),
        "turn_cmd_main": mean(main_m, "turn_cmd"),
        "turn_cmd_early": mean(early_m, "turn_cmd"),
        "yaw_rate_base": mean(base_m, "yaw_rate"),
        "yaw_rate_early": mean(early_m, "yaw_rate"),
        "yaw_rate_main": mean(main_m, "yaw_rate"),
        "curv_main": mean(main_m, "curv"),
        "speed_main": mean(main_m, "speed"),
        "z_mean_main": mean(main_m, "z"),
        "sat_frac_main": float(out["sat"][main_m].mean()) if main_m.any() else 0.0,
        "esc_frac_trial": float(out["esc_flag"].mean()),
        "esc_any": bool(out["esc_flag"].any()),
        "nan_count": int(nan_count), "fall_count": int(fall_count),
        "wall_s": float(wall), "sim_s": PRE_S + STIM_S + POST_S,
    }
    return out, summary


def main():
    brain = Brain(seed=SEEDS[0])
    enc = SensorEncoder(brain)
    body = MultiRateBody(decimation=DECIMATION)
    decoder = MotorDecoder(brain)   # FROZEN calibrated decoder (no fitting here)

    print(f"Step 5.6A acquisition  physics_dt={DT*1000:.2f}ms  "
          f"control_dt={CONTROL_DT*1000:.2f}ms ({1/CONTROL_DT:.0f} Hz)  "
          f"decimation={DECIMATION}")
    print(f"protocol: {PRE_S}s baseline + {STIM_S}s stim + {POST_S}s recovery; "
          f"seeds={SEEDS}; main window 0.5-2.0 s")
    print(f"LC10a groups: L={len(brain.sensory.get('LC10a_L', []))} "
          f"R={len(brain.sensory.get('LC10a_R', []))} neurons")

    conds = conditions()
    table = []
    raw_store = {}
    for cname, side, drv in conds:
        for seed in SEEDS:
            out, s = run_trial(brain, enc, body, decoder, side, drv, seed)
            raw_store[f"{cname}_s{seed}"] = {
                "t": out["t"], "delta": out["delta"], "turn_cmd": out["turn_cmd"],
                "yaw_rate": out["yaw_rate"], "speed": out["speed"], "x": out["x"],
                "y": out["y"], "z": out["z"], "curv": out["curv"],
                "steer_L": out["steer_L"], "steer_R": out["steer_R"],
                "esc_flag": out["esc_flag"], "sat": out["sat"]}
            s["cond"] = cname
            table.append(s)
            print(f"  {cname:>8} seed={seed}  "
                  f"nD {s['neural_delta_main']:+7.3f}  turn {s['turn_cmd_main']:+6.3f}  "
                  f"yawrate {s['yaw_rate_main']:+8.3f}  curv {s['curv_main']:+7.3f}  "
                  f"esc {s['esc_any']}  nan {s['nan_count']} fall {s['fall_count']}")

    # ---- persist: .npz (raw), .json (summary), .csv (human table)
    np.savez_compressed(OUT / "step56a_raw.npz", **raw_store)
    (OUT / "step56a_summary.json").write_text(
        json.dumps({"protocol": {"pre_s": PRE_S, "stim_s": STIM_S, "post_s": POST_S,
                                 "seeds": SEEDS, "drives": DRIVES,
                                 "bilateral_drives": BILATERAL_DRIVES,
                                 "decimation": DECIMATION, "control_dt_ms": CONTROL_DT*1000,
                                 "control_hz": 1/CONTROL_DT, "physics_dt_ms": DT*1000,
                                 "main_window": "0.5-2.0 s post-onset",
                                 "escape_pathway": "kept at 0 drive during steering acquisition"},
                    "trials": table}, indent=2), encoding="utf-8")

    # human-readable table
    cols = ["cond", "side", "drive", "seed", "neural_delta_base", "neural_delta_main",
            "turn_cmd_base", "turn_cmd_main", "turn_cmd_early", "yaw_rate_base",
            "yaw_rate_early", "yaw_rate_main", "curv_main", "speed_main",
            "z_mean_main", "sat_frac_main", "esc_any", "nan_count", "fall_count"]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for s in table:
        lines.append("| " + " | ".join(
            (f"{s[c]:.4g}" if isinstance(s[c], float) else str(s[c])) for c in cols) + " |")
    (OUT / "step56a_table.csv").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nsaved -> {OUT}  (raw .npz + summary .json + table .csv)")
    print("5.6A ACQUISITION COMPLETE. No fitting performed.")


if __name__ == "__main__":
    main()
