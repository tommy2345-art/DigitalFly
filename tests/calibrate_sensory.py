"""Step 3A - Sensory -> descending-neuron calibration.

No body motion. We inject a stimulus into a named visual population and record
how the descending groups respond. This establishes the stimulus->brain
transfer function BEFORE any motor decoding, so a failure is unambiguously a
neural problem.

Design (per condition):
    pre   2 s   (100 steps)   no stimulus
    stim  0.5 s ( 25 steps)   stimulus on
    post  3 s   (150 steps)   no stimulus
    repeat x N trials (default 20)

Conditions:
    A  baseline (no stim)
    B  LC4-L,  C  LC4-R
    D  bilateral LC4
    E  LC10a-L, F  LC10a-R
    (plus LPLC2-L/R for loom-slow)

Measured per condition:
    delta mean firing (stim - pre), effect size (Cohen's d), latency to first
    significant response, left/right selectivity, trial-to-trial variance.

Run:  python tests/calibrate_sensory.py [--trials 20] [--amount 2.0]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from brain import Brain

PRE, STIM, POST = 100, 25, 150          # steps at dt=0.020s -> 2s / 0.5s / 3s
GROUPS = [f"{b}_{s}" for b in config.DESCENDING_GROUPS for s in ("L", "R")]


def group_counts(fired, brain):
    return {g: (0 if fired is None or fired.size == 0 else
                int(np.isin(fired, brain.group_index(g)).sum())) for g in GROUPS}


def run_trial(brain, cond, amount, seed):
    """Return per-step group counts across pre/stim/post."""
    brain.reset(seed=seed)
    # settle
    for _ in range(50):
        brain.step()

    prefix, side = cond  # e.g. ('LC4','L') or ('BASE',None)
    trace = {g: np.zeros(PRE + STIM + POST) for g in GROUPS}
    total = PRE + STIM + POST
    for i in range(total):
        inj = []
        if STIM_BEGIN <= i < STIM_END and side:
            for s in (("L", "R") if side == "BOTH" else (side,)):
                idx = brain.sensory.get(f"{prefix}_{s}")
                if idx is not None and idx.size:
                    inj.append((idx, amount))
        fired = brain.step(inj if inj else None)
        c = group_counts(fired, brain)
        for g in GROUPS:
            trace[g][i] = c[g]
    return trace


STIM_BEGIN, STIM_END = PRE, PRE + STIM


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size == 0 or b.size == 0:
        return 0.0
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if a.size > 1 and b.size > 1 else 0.0
    return float((a.mean() - b.mean()) / sd) if sd > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--amount", type=float, default=2.0)
    ap.add_argument("--seed0", type=int, default=1000)
    args = ap.parse_args()

    conditions = [
        ("BASE", None),
        ("LC4", "L"), ("LC4", "R"), ("LC4", "BOTH"),
        ("LC10a", "L"), ("LC10a", "R"),
        ("LPLC2", "L"), ("LPLC2", "R"),
    ]

    results = {}
    for cond in conditions:
        key = f"{cond[0]}_{cond[1]}" if cond[1] else "BASE"
        stim_resp = {g: [] for g in GROUPS}
        pre_resp = {g: [] for g in GROUPS}
        latencies = {g: [] for g in GROUPS}
        for t in range(args.trials):
            trace = run_trial(Brain(seed=args.seed0 + t), cond, args.amount,
                              args.seed0 + t)
            for g in GROUPS:
                pre = trace[g][:STIM_BEGIN].mean()
                stim = trace[g][STIM_BEGIN:STIM_END].mean()
                pre_resp[g].append(pre)
                stim_resp[g].append(stim)
                # latency: first step after stim onset exceeding pre mean + 2 std
                pstd = trace[g][:STIM_BEGIN].std()
                thr = pre + 2 * pstd
                lat = np.nan
                for i in range(STIM_BEGIN, STIM_END):
                    if trace[g][i] > thr:
                        lat = (i - STIM_BEGIN) * config.BRAIN_DT
                        break
                if not np.isnan(lat):
                    latencies[g].append(lat)
        out = {}
        for g in GROUPS:
            d = cohens_d(stim_resp[g], pre_resp[g])
            out[g] = {
                "pre_mean": float(np.mean(pre_resp[g])),
                "stim_mean": float(np.mean(stim_resp[g])),
                "delta": float(np.mean(stim_resp[g]) - np.mean(pre_resp[g])),
                "cohens_d": d,
                "trial_var": float(np.var(stim_resp[g])),
                "latency_s": float(np.mean(latencies[g])) if latencies[g] else None,
                "n_latency": len(latencies[g]),
            }
        results[key] = out
        # print the strongest responders
        ranked = sorted(out.items(), key=lambda kv: abs(kv[1]["cohens_d"]), reverse=True)
        print(f"\n=== {key} (amount {args.amount}, {args.trials} trials) ===")
        for g, v in ranked[:6]:
            if abs(v["delta"]) > 1e-6 or abs(v["cohens_d"]) > 0.05:
                print(f"  {g:12s} pre {v['pre_mean']:6.3f} stim {v['stim_mean']:6.3f} "
                      f"d {v['cohens_d']:+.3f} lat {v['latency_s']}")

    config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    p = config.STATE_DIR / "sensory_calibration.json"
    p.write_text(json.dumps({"amount": args.amount, "trials": args.trials,
                             "results": results}, indent=2), encoding="utf-8")
    print(f"\nsaved -> {p}")


if __name__ == "__main__":
    main()
