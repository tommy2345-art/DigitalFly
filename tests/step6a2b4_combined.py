"""Step 6A2b-4 - combined (LC4 + LPLC2) looming neural chain. NO body.

Chain: retina -> loom_strength -> injection_v -> LC4 only -> MaleCNS
       -> DNp01 / frozen escape readout.
Frozen: A_floor, R0, R_hi, transfer, injection_v cap 0.8, escape decoder,
        brain parameters. NO smoothing, NO 2-tick confirmation, NO gains.

Conditions (both eyes' optical axes):
    static, receding, slow_approach, rapid_loom, abrupt_appearance
Records per tick: expansion_rate, loom_strength, injection_v, LC4 L/R activity,
DNp01 L/R activity, escape_L/R, escape trigger tick, latency (brain ticks).

Side convention (verified once, from 6A0): eye0/left(+Y) -> MaleCNS "L";
eye1/right(-Y) -> MaleCNS "R".
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "src"))
import config
from vision_world import build_vision_sim
from brain import Brain
from motor import MotorDecoder

OUT = config.LOGS_DIR / "step6a2"; OUT.mkdir(parents=True, exist_ok=True)
ENC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text())
T2 = json.loads((Path(OUT) / "step6a2b1_expansion_transfer.json").read_text())["protocol"]
VISION_DT = ENC["timing"]["vision_dt_s"]
DARK_THRESH = ENC["features"]["dark_thresh"]
A_FLOOR = T2["A_floor"]; R0 = T2["R0"]; R_hi = T2["R_hi"]; INJ_CAP = T2["injection_cap"]
OBJ_R = T2["obj_radius"]
TARGET_RGB = (0.0, 0.0, 0.0)

AXIS_L = np.array([0.45, 0.89, -0.04]); AXIS_L /= np.linalg.norm(AXIS_L)
AXIS_R = np.array([0.45, -0.89, -0.04]); AXIS_R /= np.linalg.norm(AXIS_R)
# eye index on that axis -> MaleCNS side
SIDE = {"L": (0, AXIS_L), "R": (1, AXIS_R)}

CAL = config.load_motor_calibration()
N_SETTLE = int(0.5 / config.BRAIN_DT)     # baseline settle
N_POST   = int(0.8 / config.BRAIN_DT)     # observe after stimulus

RADII = {
    "static":         [0.45]*8,
    "receding":       [0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.05],
    "slow_approach":  [0.55, 0.53, 0.51, 0.49, 0.47, 0.45, 0.43, 0.41],
    "rapid_loom":     [0.75, 0.66, 0.57, 0.48, 0.39, 0.30, 0.22, 0.16],
    "abrupt_appear":  [None, None, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45],
}


def lum_for(head, axis, r):
    if r is None:
        sim, _, _ = build_vision_sim(target_pos=None)
    else:
        sim, _, _ = build_vision_sim(target_pos=list(head + axis*r), target_size=OBJ_R, target_rgb=TARGET_RGB)
    return np.asarray(sim.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1)


def loom_from_areas(areas):
    """areas: list A(t) for the responding eye -> loom_strength(t) >= 0 per frame index t (t>=1)."""
    out = [0.0]  # frame 0 has no previous
    for t in range(1, len(areas)):
        d = max(0, areas[t] - areas[t-1])
        rate = (d / max(areas[t-1], A_FLOOR)) / VISION_DT
        out.append(float(np.clip((rate - R0) / (R_hi - R0), 0.0, 1.0)))
    return out


def run_trial(ctrl_pop, eye_idx, axis, radii, seed):
    """Run one neural trial. ctrl_pop: dict {side: idx_array} for the stimulated pathway."""
    b = Brain(seed=seed); m = MotorDecoder(b, calibration=CAL)
    esc_idx = b.group_index("escape_L")
    # baseline
    for _ in range(N_SETTLE):
        b.step()
    m.window.clear() if hasattr(m.window, "clear") else None
    # baseline escape rate
    base_esc = np.mean([int(np.isin(b.step(), esc_idx, assume_unique=False).sum()) for _ in range(20)])

    sim0, _, _ = build_vision_sim(target_pos=None)
    head = sim0.mj_data.cam_xpos[0].copy()
    base_lum = np.asarray(sim0.get_ommatidia_readouts("my_fly"), dtype=float).sum(-1)

    lums = [lum_for(head, axis, r) for r in radii]
    areas = []
    for lum in lums:
        ev = np.clip(base_lum - lum, 0.0, None)
        areas.append(int((ev[eye_idx] > DARK_THRESH).sum()))
    looms = loom_from_areas(areas)

    fired_counts = []          # per tick: dict of activities
    esc_series = []
    trigger_tick = None
    for t, lv in enumerate(looms):
        inj = INJ_CAP * lv
        # COMBINED: LC4 AND LPLC2 on the stimulated side BOTH receive injection_v.
        # equal per-pathway encoder output, NOT a fixed-total 0.4+0.4 split.
        s = ctrl["inject_side"]
        inject = [(ctrl[f"LC4_{s}"], inj), (ctrl[f"LPLC2_{s}"], inj)] if inj > 0 else None
        fired = b.step(inject)
        fired = np.asarray(fired, dtype=np.int64)
        lc4_L = int(np.isin(fired, b.sensory["LC4_L"], assume_unique=False).sum())
        lc4_R = int(np.isin(fired, b.sensory["LC4_R"], assume_unique=False).sum())
        lplc2_L = int(np.isin(fired, b.sensory["LPLC2_L"], assume_unique=False).sum())
        lplc2_R = int(np.isin(fired, b.sensory["LPLC2_R"], assume_unique=False).sum())
        dnL = int(np.isin(fired, b.group_index("escape_L"), assume_unique=False).sum())
        dnR = int(np.isin(fired, b.group_index("escape_R"), assume_unique=False).sum())
        m.update(fired)
        cmd = m.decode()
        fired_counts.append({"tick": t, "loom": round(lv, 4), "inj_v": round(inj, 4),
                             "lc4_L": lc4_L, "lc4_R": lc4_R,
                             "lplc2_L": lplc2_L, "lplc2_R": lplc2_R,
                             "escape_L": dnL, "escape_R": dnR,
                             "escape_flag": bool(cmd["escape"])})
        esc_series.append(int(cmd["escape"]))
        if cmd["escape"] and trigger_tick is None:
            trigger_tick = t
    return {"seed": seed, "areas": areas, "looms": [round(x,4) for x in looms],
            "base_escape_rate": float(base_esc), "ticks": fired_counts,
            "escape_trigger_tick": trigger_tick,
            "escape_any": bool(any(esc_series))}


results = {}
print("Step 6A2b-4 combined (LC4 + LPLC2) looming neural chain (no body)\n")
print(f"frozen: A_floor={A_FLOOR:.3f} R0={R0:.4f} R_hi={R_hi:.3f} cap={INJ_CAP}\n")
for cond, radii in RADII.items():
    results[cond] = {}
    for stim_side in ("L", "R"):
        eye_idx, axis = SIDE[stim_side]
        for seed in (1000, 1001, 1002):
            ctrl = {"inject_side": stim_side}
            # COMBINED: both LC4 and LPLC2 on the stimulated side receive injection_v
            b0 = Brain(seed=seed)
            ctrl[f"LC4_{stim_side}"] = b0.sensory[f"LC4_{stim_side}"]
            ctrl[f"LPLC2_{stim_side}"] = b0.sensory[f"LPLC2_{stim_side}"]
            r = run_trial(ctrl, eye_idx, axis, radii, seed)
            results[cond].setdefault(stim_side, []).append(r)
    # summarise
    for stim_side in ("L", "R"):
        rs = results[cond][stim_side]
        trig = [x["escape_trigger_tick"] for x in rs]
        anyesc = [x["escape_any"] for x in rs]
        lc4_peak = max(max(t["lc4_L"] + t["lc4_R"] for t in x["ticks"]) for x in rs)
        lplc2_peak = max(max(t["lplc2_L"] + t["lplc2_R"] for t in x["ticks"]) for x in rs)
        print(f"{cond:>15} stim={stim_side} | escape {sum(anyesc)}/3 | triggers={trig} | "
              f"peak LC4/tick={lc4_peak} LPLC2/tick={lplc2_peak} | "
              f"loom_peak={max(max(x['looms']) for x in rs):.3f}")

payload = {"protocol": {"frozen": {"A_floor": A_FLOOR, "R0": R0, "R_hi": R_hi, "injection_cap": INJ_CAP},
                        "n_settle": N_SETTLE, "n_post": N_POST,
                        "populations": {"LC4_L": len(Brain(seed=1).sensory["LC4_L"]),
                                        "LC4_R": len(Brain(seed=1).sensory["LC4_R"]),
                                        "LPLC2_L": len(Brain(seed=1).sensory["LPLC2_L"]),
                                        "LPLC2_R": len(Brain(seed=1).sensory["LPLC2_R"])},
                        "combined_definition": "LC4 receives injection_v AND LPLC2 receives injection_v (equal per-pathway encoder output, NOT fixed-total 0.4+0.4 sharing)",
                        "note": "combined; calibration seeds 1000-1002; escape decoder unchanged"},
           "results": results}
(OUT / "step6a2b4_combined.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"\nsaved -> {OUT/'step6a2b4_combined.json'}")

