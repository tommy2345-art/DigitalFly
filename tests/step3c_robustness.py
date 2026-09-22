"""Step 3C - Decoder robustness & statistical hygiene.

Four checks requested before moving to the body:

  1. SEED INDEPENDENCE - are different seeds actually producing different
     spike trains? Compare step-by-step spike-count correlation and a hash of
     the binarized spike raster across seeds. If identical -> deterministic
     replay, NOT cross-seed robustness.

  2. RATE RATIO + 95% CI + ROC-AUC - Cohen's d is huge because baseline
     variance ~0. Report ratio, bootstrap CI, AUC, sensitivity/specificity.

  3. DOSE-RESPONSE - sweep stimulus intensity; confirm output rises smoothly
     and does not saturate at weak drive. Also bilateral-equal -> turn ~ 0.

  4. TIME RESOLUTION - document that latency resolution is 20 ms (1 brain tick).

Run:  python tests/step3c_robustness.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from brain import Brain
from motor import MotorDecoder

CAL = json.loads(config.MOTOR_CALIBRATION_FILE.read_text(encoding="utf-8"))
GROUPS = [f"{b}_{s}" for b in config.DESCENDING_GROUPS for s in ("L", "R")]


# ------------------------------------------------------------------ helpers
def spike_step_counts(brain, seeds, steps=400, warmup=100):
    """Return {seed: np.array of total spikes per step}."""
    out = {}
    for s in seeds:
        brain.reset(seed=s)
        for _ in range(warmup):
            brain.step()
        counts = np.zeros(steps, dtype=np.int64)
        hashes = []
        for i in range(steps):
            fired = brain.step()
            counts[i] = 0 if fired is None else int(fired.size)
            # hash of the sorted fired-neuron set for this step
            if fired is not None and fired.size:
                hashes.append(hashlib.md5(np.sort(fired).tobytes()).hexdigest())
            else:
                hashes.append("EMPTY")
        out[s] = (counts, hashes)
    return out


def run_closed(brain, dec, stim, steps=200, warmup=50, seed=1234):
    brain.reset(seed=seed)
    dec.window.clear()
    for _ in range(warmup):
        dec.update(brain.step())
    cmds = []
    for _ in range(steps):
        inj = []
        for ct, side, amt in stim:
            idx = brain.sensory.get(f"{ct}_{side}")
            if idx is not None and idx.size and amt > 0:
                inj.append((idx, amt))
        dec.update(brain.step(inj if inj else None))
        cmds.append(dec.decode())
    return cmds


def auc(scores_pos, scores_neg):
    """ROC-AUC via Mann-Whitney U."""
    pos, neg = np.asarray(scores_pos), np.asarray(scores_neg)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1
    rpos = ranks[:pos.size].sum()
    return float((rpos - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def boot_ci(x, n=2000, alpha=0.05):
    x = np.asarray(x, float)
    if x.size < 2:
        return (float(x.mean()), float(x.mean()))
    rng = np.random.default_rng(0)
    means = [rng.choice(x, size=x.size, replace=True).mean() for _ in range(n)]
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


# ------------------------------------------------------------------ 1. seeds
def check_seed_independence():
    print("=" * 60)
    print("1. SEED INDEPENDENCE")
    seeds = [1, 2, 3, 4, 5]
    data = spike_step_counts(Brain(seed=1), seeds, steps=400, warmup=100)
    counts = {s: data[s][0] for s in seeds}
    hashes = {s: data[s][1] for s in seeds}

    # correlation matrix of per-step spike counts
    print("  step-count correlation matrix:")
    arr = np.vstack([counts[s] for s in seeds]).astype(float)
    corr = np.corrcoef(arr)
    print("      ", "  ".join(f"s{s}" for s in seeds))
    for i, s in enumerate(seeds):
        print(f"   s{s}: " + "  ".join(f"{corr[i,j]:+.3f}" for j in range(len(seeds))))

    identical = all(hashes[s] == hashes[seeds[0]] for s in seeds[1:])
    n_same = sum(1 for s in seeds[1:] if hashes[s] == hashes[seeds[0]])
    print(f"  raster identical to seed 1: {n_same}/{len(seeds)-1} seeds")
    print(f"  -> verdict: {'DETERMINISTIC REPLAY (seeds do not change dynamics!)' if identical else 'INDEPENDENT (seeds change the spike train)'}")
    return {"identical_raster": identical, "corr": corr.tolist()}


# ------------------------------------------------------------------ 2. stats
def check_statistics():
    print("=" * 60)
    print("2. RATE RATIO + 95% CI + ROC-AUC")
    brain = Brain(seed=1234)
    dec = MotorDecoder(brain, calibration=CAL)

    # collect per-step escape_L counts at baseline and under LC4-L
    def esc_series(stim):
        brain.reset(seed=1234)
        for _ in range(50):
            brain.step()
        idx = brain.group_index("escape_L")
        out = np.zeros(300)
        for i in range(300):
            inj = None
            if stim:
                inj = [(brain.sensory["LC4_L"], stim)]
            fired = brain.step(inj)
            out[i] = 0 if fired is None else np.isin(fired, idx).sum()
        return out

    b = esc_series(0.0)
    s = esc_series(2.0)
    ratio = (s.mean() + 1e-9) / (b.mean() + 1e-9)
    lo, hi = boot_ci(s)
    a = auc(s > 0, b > 0) if (s > 0).any() or (b > 0).any() else float("nan")
    # sensitivity / specificity using decoder threshold
    thr = CAL["escape_thresh"]
    sens = float(np.mean(s > thr))
    spec = float(np.mean(b <= thr))
    print(f"  baseline rate = {b.mean():.4f}/step, stim rate = {s.mean():.4f}/step")
    print(f"  rate ratio (stim/baseline) = {ratio:.1f}")
    print(f"  95% CI of stim mean = [{lo:.4f}, {hi:.4f}]")
    print(f"  ROC-AUC (spike>0)  = {a:.3f}")
    print(f"  sensitivity (>{thr:.3f}) = {sens:.3f}, specificity = {spec:.3f}")
    return {"rate_ratio": ratio, "ci": [lo, hi], "auc": a,
            "sensitivity": sens, "specificity": spec}


# ------------------------------------------------------------------ 3. dose
def check_dose_response():
    print("=" * 60)
    print("3. DOSE-RESPONSE")
    brain = Brain(seed=1234)
    dec = MotorDecoder(brain, calibration=CAL)

    doses = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    print("  LC4-L drive -> escape fraction (and escape-group rate)")
    esc = []
    for d in doses:
        cmds = run_closed(brain, dec, [("LC4", "L", d)])
        frac = float(np.mean([c["escape"] for c in cmds]))
        esc.append(frac)
        print(f"    drive {d:5.2f} -> escape_frac {frac:.3f}")
    print("  LC10a-R drive -> mean turn")
    turns = []
    for d in doses:
        cmds = run_closed(brain, dec, [("LC10a", "R", d)])
        t = float(np.mean([c["turn"] for c in cmds]))
        turns.append(t)
        print(f"    drive {d:5.2f} -> turn {t:+.4f}")

    print("  bilateral-equal LC10a (L and R same drive) -> should be ~0")
    bil = []
    for d in [0.5, 2.0, 4.0]:
        cmds = run_closed(brain, dec, [("LC10a", "L", d), ("LC10a", "R", d)])
        t = float(np.mean([c["turn"] for c in cmds]))
        bil.append(t)
        print(f"    drive {d:5.2f} both -> turn {t:+.4f}")

    sat_note = "SATURATES EARLY" if esc[2] > 0.95 else "smooth"
    print(f"  escape dose curve: {[round(x,2) for x in esc]}  -> {sat_note}")
    return {"escape_dose": esc, "turn_dose": turns, "bilateral_turn": bil}


# ------------------------------------------------------------------ 4. timing
def check_time_resolution():
    print("=" * 60)
    print("4. TIME RESOLUTION")
    print(f"  brain dt = {config.BRAIN_DT}s ({config.BRAIN_HZ:.0f} Hz)")
    print("  -> any '20 ms latency' == 'response in the first observable tick'.")
    print("  -> 59/88 ms means 3/4-5 ticks; NOT high-precision physiology.")
    return {"dt": config.BRAIN_DT, "resolution_s": config.BRAIN_DT}


def main():
    out = {
        "seed_independence": check_seed_independence(),
        "statistics": check_statistics(),
        "dose_response": check_dose_response(),
        "time_resolution": check_time_resolution(),
    }
    p = config.STATE_DIR / "step3c_robustness.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsaved -> {p}")

    print("\n" + "=" * 60)
    print("VERDICT")
    print("  seed independence:", "PASS" if not out["seed_independence"]["identical_raster"] else "FAIL")
    esc = out["dose_response"]["escape_dose"]
    print("  no early saturation:", "PASS" if esc[2] <= 0.95 else "CHECK")
    bil = out["dose_response"]["bilateral_turn"]
    print("  bilateral balance (|turn|<0.15):",
          "PASS" if all(abs(t) < 0.15 for t in bil) else "CHECK", [round(t, 3) for t in bil])
    print("  statistics recorded:", "PASS")


if __name__ == "__main__":
    main()
