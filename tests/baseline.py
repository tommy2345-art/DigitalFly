"""Step 2.5 - Baseline & repeatability.

No stimulation. Measure what a "quiet" MaleCNS brain does on its own:

  - per descending-group firing statistics (mean / std / median / p95 / p99)
  - left/right asymmetry
  - autocorrelation of the aggregate firing rate
  - total spikes
  - tick timing percentiles (p50 / p95 / p99 / max)

Repeated over N seeds so a decoder threshold has a rigorous zero point.

Run:  python tests\baseline.py --minutes 10 --seeds 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from brain import Brain

GROUPS = [f"{b}_{s}" for b in config.DESCENDING_GROUPS for s in ("L", "R")]


def autocorr(x, lag=1):
    x = np.asarray(x, dtype=float)
    if x.size <= lag or x.std() == 0:
        return 0.0
    x = x - x.mean()
    return float(np.dot(x[:-lag], x[lag:]) / (np.dot(x, x) + 1e-12))


def run_one_seed(seed: int, n_steps: int, warmup: int = 200):
    brain = Brain(seed=seed)
    for _ in range(warmup):
        brain.step()

    # per-step counts per group
    series = {g: np.zeros(n_steps, dtype=np.float32) for g in GROUPS}
    tick_ms = np.zeros(n_steps, dtype=np.float64)
    total_spikes = 0

    t_run = time.perf_counter()
    for i in range(n_steps):
        t0 = time.perf_counter()
        fired = brain.step()
        tick_ms[i] = (time.perf_counter() - t0) * 1000.0
        if fired is not None and fired.size:
            total_spikes += int(fired.size)
            for g in GROUPS:
                series[g][i] = MotorDecoder_count(fired, brain.group_index(g))
    run_s = time.perf_counter() - t_run
    return series, tick_ms, total_spikes, run_s


def MotorDecoder_count(fired, idx):
    if idx is None or idx.size == 0:
        return 0
    return int(np.isin(fired, idx).sum())


def summarise(series):
    out = {}
    for g, s in series.items():
        out[g] = {
            "mean": float(s.mean()),
            "std": float(s.std()),
            "median": float(np.median(s)),
            "p95": float(np.percentile(s, 95)),
            "p99": float(np.percentile(s, 99)),
            "max": float(s.max()),
            "autocorr_lag1": autocorr(s, 1),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10.0, help="simulated minutes per seed")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=200)
    args = ap.parse_args()

    n_steps = int(args.minutes * 60 / config.BRAIN_DT)
    print(f"Step 2.5 baseline: {args.minutes} sim-min/seed = {n_steps} steps, "
          f"{args.seeds} seeds, warmup {args.warmup}")

    all_summaries = []
    all_tick = []
    for k in range(args.seeds):
        seed = 1000 + k
        series, tick_ms, spikes, run_s = run_one_seed(seed, n_steps, args.warmup)
        summ = summarise(series)
        all_summaries.append(summ)
        all_tick.append(tick_ms)
        rtf = (n_steps * config.BRAIN_DT) / run_s
        print(f"\n--- seed {seed} ---")
        print(f"  total spikes: {spikes}  ({spikes/n_steps:.1f}/step)")
        print(f"  tick ms: mean {tick_ms.mean():.3f} | p50 {np.percentile(tick_ms,50):.3f} "
              f"| p95 {np.percentile(tick_ms,95):.3f} | p99 {np.percentile(tick_ms,99):.3f} "
              f"| max {tick_ms.max():.3f}")
        print(f"  realtime factor: {rtf:.2f}x")
        for g in GROUPS:
            s = summ[g]
            if s["mean"] > 0 or s["max"] > 0:
                print(f"    {g:12s} mean {s['mean']:7.4f} p95 {s['p95']:6.1f} "
                      f"p99 {s['p99']:6.1f} max {s['max']:6.1f} ac1 {s['autocorr_lag1']:+.3f}")

    # aggregate across seeds
    print("\n=== aggregate across seeds ===")
    agg = {}
    for g in GROUPS:
        means = [s[g]["mean"] for s in all_summaries]
        p99s = [s[g]["p99"] for s in all_summaries]
        agg[g] = {
            "mean_of_means": float(np.mean(means)),
            "std_of_means": float(np.std(means)),
            "max_p99": float(np.max(p99s)),
        }
        if agg[g]["mean_of_means"] > 0 or agg[g]["max_p99"] > 0:
            print(f"  {g:12s} mean {agg[g]['mean_of_means']:7.4f} "
                  f"(+-{agg[g]['std_of_means']:.4f})  max_p99 {agg[g]['max_p99']:.1f}")

    # left/right asymmetry
    print("\n=== left/right asymmetry (mean firing) ===")
    for base in config.DESCENDING_GROUPS:
        l = agg[f"{base}_L"]["mean_of_means"]
        r = agg[f"{base}_R"]["mean_of_means"]
        denom = l + r + 1e-12
        print(f"  {base:10s} L {l:7.4f}  R {r:7.4f}  asym {(l-r)/denom:+.3f}")

    tick_all = np.concatenate(all_tick)
    perf = {
        "mean": float(tick_all.mean()),
        "median": float(np.median(tick_all)),
        "p95": float(np.percentile(tick_all, 95)),
        "p99": float(np.percentile(tick_all, 99)),
        "max": float(tick_all.max()),
    }
    print("\n=== brain tick timing (all seeds, ms) ===")
    print(json.dumps(perf, indent=2))

    # save
    out = {
        "meta": {"minutes": args.minutes, "seeds": args.seeds, "steps": n_steps,
                 "warmup": args.warmup, "brain_dt": config.BRAIN_DT},
        "per_seed": all_summaries,
        "aggregate": agg,
        "brain_tick_ms": perf,
    }
    config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    p = config.STATE_DIR / "baseline.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsaved -> {p}")


if __name__ == "__main__":
    main()
