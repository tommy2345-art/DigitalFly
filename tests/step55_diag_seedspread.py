"""Diagnostic: how much does the REFERENCE (decimation=1) itself vary across
seeds? If the reference's own seed-to-seed yaw spread exceeds the 15% tolerance,
then the sweep's yaw test is measuring intrinsic chaos, not decimation error.

Runs decimation=1 on seeds 0,1,2 (turn conditions + escape only -> shorter).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from body_multirate import MultiRateBody

DT = config.PHYSICS_DT
DIAG_EVERY = 10
OUT = config.LOGS_DIR / "ref55_seedspread"
OUT.mkdir(parents=True, exist_ok=True)
CONDS = [("turn_left_15s", {"forward": 0.5, "turn": -0.8}, 15.0),
         ("turn_right_15s", {"forward": 0.5, "turn": +0.8}, 15.0),
         ("escape_10s", {"forward": 0.6, "escape": True}, 10.0)]


def run(body, command, seconds, seed):
    body.reset(seed=seed)
    n = int(round(seconds / DT)); nd = n // DIAG_EVERY + 1
    x = np.zeros(nd); y = np.zeros(nd); z = np.zeros(nd); sp = np.zeros(nd); ph = np.zeros(nd)
    desc = body._command_to_descending(command); prev = None; di = 0; peak = 0.0
    for i in range(n):
        body.step_with_descending(desc)
        p = body.get_thorax()
        if i % DIAG_EVERY == 0 and di < nd:
            if prev is not None:
                sp[di] = float(np.hypot((p[0]-prev[0])/(DIAG_EVERY*DT), (p[1]-prev[1])/(DIAG_EVERY*DT)))
                peak = max(peak, sp[di])
            prev = p.copy(); x[di], y[di], z[di] = p
            ph[di] = body.cpg_diagnostics()["phase_LF"]; di += 1
    x, y, ph = x[:di], y[:di], ph[:di]
    d = np.stack([np.diff(x), np.diff(y)], 1); g = np.linalg.norm(d, axis=1) > 1e-9
    head = float(np.degrees(np.arctan2(d[g,1].mean(), d[g,0].mean()))) if g.sum() else 0.0
    span = np.arange(ph.size) * (DIAG_EVERY*DT)
    gait = float(abs(np.polyfit(span, np.unwrap(ph), 1)[0]) / (2*np.pi))
    return {"heading_deg": head, "speed_peak": peak, "gait_freq_Hz": gait,
            "dx": float(x[-1]-x[0]), "dy": float(y[-1]-y[0])}


body = MultiRateBody(decimation=1)
res = {}
for seed in [0, 1, 2]:
    res[f"seed{seed}"] = {}
    print(f"\n=== REFERENCE dec=1, seed {seed} ===")
    for name, cmd, secs in CONDS:
        r = run(body, cmd, secs, seed)
        res[f"seed{seed}"][name] = r
        print(f"  {name:14s} heading {r['heading_deg']:+7.1f}  peak {r['speed_peak']:6.2f}  gait {r['gait_freq_Hz']:.2f}")

# spread across seeds
print("\n=== reference seed-to-seed spread ===")
for name, _, _ in CONDS:
    heads = [res[f"seed{s}"][name]["heading_deg"] for s in [0,1,2]]
    peaks = [res[f"seed{s}"][name]["speed_peak"] for s in [0,1,2]]
    base = abs(heads[0]) if abs(heads[0]) > 1e-9 else 1e-9
    yaw_spread = (max(heads) - min(heads)) / base
    peak_spread = (max(peaks) - min(peaks)) / (sum(peaks)/3)
    print(f"  {name:14s} headings {['%+.1f'%h for h in heads]} yaw_spread {yaw_spread*100:.1f}%  peak_spread {peak_spread*100:.1f}%")
(OUT / "_seedspread.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("\nsaved ->", OUT)
