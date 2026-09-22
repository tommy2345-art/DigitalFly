"""Step 5.6B1a - population baseline characterisation (de-quantization proof).

8 seeds x 30 s NO-stimulus baseline. Records raw spike trains (per brain tick)
for the frozen 6-cell steering population (per side) + the DNa02 anchor.
Offline: for windows in {100, 200, 300} ms compute
  * DNa02 legacy delta stats  (zero-fraction, #levels, p95/p99, MAD, IQR, bias)
  * population delta stats    (same)
  * inter-neuron spike-count correlation (6x6 per side)
  * readout autocorrelation
NO decoder change, NO body. Answers:
  Q1 does population delta stop being {-q,0,+q}? Q2 is baseline fine enough for a
  dead-zone? Q3 does 100 ms already satisfy Q1/Q2 (=> keep 100 ms for low latency)?

Run: python tests/step56b1a_baseline.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from brain import Brain

OUT = config.LOGS_DIR / "step56b1a"
OUT.mkdir(parents=True, exist_ok=True)
CFG = Path(__file__).resolve().parent.parent / "config"

BRAIN_DT = config.BRAIN_DT          # 0.020 s
SEEDS = list(range(8))
RUN_S = 30.0
N = int(RUN_S / BRAIN_DT)
WINDOWS_TICKS = [5, 10, 15]         # 100 / 200 / 300 ms


def load_population():
    d = json.load(open(CFG / "steering_population_v2.json", encoding="utf-8"))
    return (np.array(d["left_cells"], dtype=np.int64),
            np.array(d["right_cells"], dtype=np.int64),
            np.array(d["anchor_steer_L"], dtype=np.int64),
            np.array(d["anchor_steer_R"], dtype=np.int64),
            d["cell_types"])


def roll_sum(a, w):
    c = np.convolve(a.astype(np.float64), np.ones(w), "valid")
    return c                                  # length N-w+1
def ramp_mean(a, w):
    """causal mean over trailing w ticks (length N)."""
    c = np.cumsum(a.astype(np.float64))
    out = c / w
    out[w-1:] = (c[w-1:] - np.concatenate([[0.0], c[:-w]])) / w
    return out


def stats(delta, label, per_side_scale):
    """delta in spikes-per-window-per-neuron units already."""
    d = np.asarray(delta, float)
    q = np.round(d, 6)
    uniq = np.unique(q)
    # granularity: smallest non-zero spacing
    nz = np.diff(np.sort(uniq))
    nz = nz[nz > 1e-9]
    gran = float(nz.min()) if nz.size else 0.0
    zfrac = float((np.abs(d) < 1e-9).mean())
    return {
        "label": label,
        "scale": per_side_scale,
        "n": int(d.size),
        "mean": float(d.mean()),
        "median": float(np.median(d)),
        "sd": float(d.std()),
        "mad": float(np.median(np.abs(d - np.median(d)))),
        "iqr": float(np.percentile(d, 75) - np.percentile(d, 25)),
        "p95": float(np.percentile(np.abs(d), 95)),
        "p99": float(np.percentile(np.abs(d), 99)),
        "p995": float(np.percentile(np.abs(d), 99.5)),
        "zero_frac": zfrac,
        "n_levels": int(uniq.size),
        "granularity": gran,
        "unique_sample": [float(x) for x in uniq[:9]],
    }


def autocorr(x, lag):
    x = x - x.mean()
    if x.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x[:-lag], x[lag:])[0, 1])


def main():
    brain = Brain(seed=SEEDS[0])
    fb = brain.brain
    Lpop, Rpop, anchL, anchR, types = load_population()
    print("Step 5.6B1a population baseline")
    print(f"  population: {len(Lpop)} L / {len(Rpop)} R cells; types={[t['cell_type'] for t in types]}")

    all_L = np.zeros((len(SEEDS), N))   # spikes per tick, summed over L pop
    all_R = np.zeros((len(SEEDS), N))
    all_Lmat = np.zeros((len(SEEDS), N, len(Lpop)))  # per-neuron
    all_Rmat = np.zeros((len(SEEDS), N, len(Rpop)))
    all_aL = np.zeros((len(SEEDS), N))
    all_aR = np.zeros((len(SEEDS), N))

    for si, seed in enumerate(SEEDS):
        brain.reset(seed=seed)
        for k in range(N):
            fired = brain.step(injections=[])
            if len(fired):
                sl = np.isin(fired, Lpop); sr = np.isin(fired, Rpop)
                if sl.any():
                    all_Lmat[si, k] = np.bincount(np.searchsorted(Lpop, fired[sl]), minlength=len(Lpop))
                if sr.any():
                    all_Rmat[si, k] = np.bincount(np.searchsorted(Rpop, fired[sr]), minlength=len(Rpop))
                if np.isin(fired, anchL).any(): all_aL[si, k] = 1
                if np.isin(fired, anchR).any(): all_aR[si, k] = 1
        all_L[si] = all_Lmat[si].sum(1)
        all_R[si] = all_Rmat[si].sum(1)
        print(f"  seed {seed}: Lpop spikes={int(all_L[si].sum())} Rpop spikes={int(all_R[si].sum())} "
              f"anchor L={int(all_aL[si].sum())} R={int(all_aR[si].sum())}")

    result = {"protocol": {"seeds": SEEDS, "run_s": RUN_S, "brain_dt": BRAIN_DT,
                           "windows_ms": [w * 20 for w in WINDOWS_TICKS],
                           "population_types": [t["cell_type"] for t in types],
                           "n_L": len(Lpop), "n_R": len(Rpop)},
              "windows": {}}

    for w in WINDOWS_TICKS:
        ms = w * 20
        nL = len(Lpop); nR = len(Rpop)
        # population delta = mean firing rate (Hz/neuron) R - L = (spikes_R/(nR*T) - spikes_L/(nL*T))
        T = w * BRAIN_DT
        popL = ramp_mean(all_L, w) / (nL * T)
        popR = ramp_mean(all_R, w) / (nR * T)
        pop_delta = popR - popL
        # per-seed
        seed_med = [float(np.median(pop_delta[si])) for si in range(len(SEEDS))]
        # DNa02 legacy: spikes-per-window (single cell) both sides
        legL = ramp_mean(all_aL, w); legR = ramp_mean(all_aR, w)
        leg_delta = legR - legL
        seed_med_leg = [float(np.median(leg_delta[si])) for si in range(len(SEEDS))]

        s_pop = stats(pop_delta.ravel(), f"population_delta_{ms}ms", "Hz/neuron")
        s_leg = stats(leg_delta.ravel(), f"dna02_legacy_{ms}ms", "spikes/window")
        s_pop_bias = float(pop_delta.mean())

        # correlation between the two readouts?
        cc = float(np.corrcoef(pop_delta.ravel(), leg_delta.ravel())[0, 1])

        result["windows"][f"{ms}ms"] = {
            "population": s_pop,
            "dna02_legacy": s_leg,
            "pop_mean_bias": s_pop_bias,
            "seed_median_population": seed_med,
            "seed_median_dna02": seed_med_leg,
            "corr_pop_vs_dna02": cc,
            "autocorr_lag1_pop": autocorr(pop_delta.ravel(), 1),
            "autocorr_lag5_pop": autocorr(pop_delta.ravel(), 5),
        }
        print(f"\n  == window {ms} ms ==")
        print(f"   population: zero_frac={s_pop['zero_frac']:.3f} n_levels={s_pop['n_levels']} "
              f"gran={s_pop['granularity']:.4f} p99={s_pop['p99']:.4f} sd={s_pop['sd']:.4f}")
        print(f"   dna02 legacy: zero_frac={s_leg['zero_frac']:.3f} n_levels={s_leg['n_levels']} "
              f"gran={s_leg['granularity']:.4f} p99={s_leg['p99']:.4f} sd={s_leg['sd']:.4f}")

    # ---- inter-neuron correlation (pooled across seeds), 200 ms counts per cell
    for wname, w in [("100ms", 5), ("200ms", 10), ("300ms", 15)]:
        for side, mat in [("L", all_Lmat), ("R", all_Rmat)]:
            if mat.shape[2] < 2:
                continue
            cnt = np.stack([roll_sum(mat[si, :, j], w) for si in range(len(SEEDS))
                            for j in range(mat.shape[2])], 1) if False else None
            # build (samples, neurons) of windowed counts
            cols = []
            for j in range(mat.shape[2]):
                cols.append(np.concatenate([roll_sum(mat[si, :, j], w) for si in range(len(SEEDS))]))
            M = np.stack(cols, 1)   # (samples, n_neurons)
            if M.shape[1] >= 2:
                corr = np.corrcoef(M, rowvar=False)
                off = corr[np.triu_indices_from(corr, 1)]
                result.setdefault("inter_neuron_corr", {})[f"{side}_{wname}"] = {
                    "matrix": [[round(float(x), 3) for x in row] for row in corr],
                    "mean_off": float(np.nanmean(off)),
                    "median_off": float(np.nanmedian(off)),
                    "max_off": float(np.nanmax(off)),
                    "min_off": float(np.nanmin(off)),
                }
                print(f"\n  inter-neuron corr {side} {wname}: mean={np.nanmean(off):.3f} "
                      f"median={np.nanmedian(off):.3f} max={np.nanmax(off):.3f}")

    (OUT / "step56b1a_population.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(OUT / "step56b1a_trains.npz",
                        Lmat=all_Lmat, Rmat=all_Rmat,
                        aL=all_aL, aR=all_aR,
                        left_cells=Lpop, right_cells=Rpop)
    print(f"\nsaved -> {OUT/'step56b1a_population.json'}")
    print("5.6B1a COMPLETE.")


if __name__ == "__main__":
    main()

