"""Step 5.6B0.5 - Steering population discovery (A*).

Builds a pre-screened, L/R-matched, equal-weight LC10a-responsive descending
'steering' population, using an INDEPENDENT stimulation dataset (not 5.6C).

Rationale: the curated `steer` group is a SINGLE neuron per side (DNa02), whose
spike rate is ternary/quantised and unsuitable as a continuous proportional
control signal. We keep DNa02 as a biological anchor but drive the motor decoder
from a POPULATION rate.

Selection rules (frozen before looking at hold-out):
  1. LC10a-responsive: ROC-AUC(stimulated vs baseline) >= 0.75, and mean stim
     rate > baseline rate.
  2. Stable lateralisation: L cell responds when LC10a-L is stimulated; mirrored
     cell type on R responds when LC10a-R is stimulated. Keep L/R-MATCHED cell types.
  3. Exclude dedicated motor primitives: DNp01 (escape), MDN (backward),
     DNg100 (forward), DNg11 (punch).
  4. LC10a-selective: LC10a response should exceed LC4/LPLC2 response (prefer
     steering-selective cells so looming does not leak into steering).

Output: config/steering_population_v2.json (frozen=True).

Run:  python tests/step56b05_population_discovery.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from brain import Brain
from sensors import SensorEncoder

OUT = config.LOGS_DIR / "step56b05"
OUT.mkdir(parents=True, exist_ok=True)
CFG_DIR = Path(__file__).resolve().parent.parent / "config"
CFG_DIR.mkdir(parents=True, exist_ok=True)

BRAIN_DT = config.BRAIN_DT
SEEDS = [0, 1, 2]
TRIALS = 20                      # trials per (stim, seed) for ROC
STIM_V = 1.0                     # injection voltage for discovery (well above noise, sub-ceiling)
STIM_ON = 5                      # steps stim onset
STIM_LEN = 10                    # steps stim duration (200 ms)
WIN_LEN = 10                     # rate window after onset = 200 ms
TOTAL = 40                       # steps per trial (0.8 s)
EXCLUDE_TYPES = ["DNp01", "MDN", "DNg100", "DNg11", "pIP10"]
EXCLUDE_GROUPS = ["escape", "backward", "forward", "punch", "kick"]
ROC_MIN = 0.75


def dn_population(brain):
    fb = brain.brain
    masks = []
    for pat in ("descending_neuron", "sensory_descending", "efferent_descending"):
        masks.append(np.char.find(fb.superclass.astype(str), pat) >= 0)
    dn = np.logical_or.reduce(masks)
    return np.flatnonzero(dn)


def collect(brain, enc, stim_ct, stim_side, dn_idx, seed):
    """Return (n_trials, n_dn) spike-count matrix over STIM_ON..STIM_ON+window,
    for stimulated trials and baseline trials."""
    idx = enc.idx.get(f"{stim_ct}_{stim_side}") if stim_side else None
    n_dn = len(dn_idx)
    stim_counts = np.zeros((TRIALS, n_dn))
    base_counts = np.zeros((TRIALS, n_dn))
    for tr in range(TRIALS):
        brain.reset(seed=seed * 1000 + tr)
        for k in range(TOTAL):
            inj = [(idx, STIM_V)] if (idx is not None and STIM_ON <= k < STIM_ON + STIM_LEN) else []
            fired = brain.step(injections=inj)
            if STIM_ON <= k < STIM_ON + WIN_LEN:
                hit = np.isin(fired, dn_idx)
                if hit.any():
                    stim_counts[tr] += np.bincount(
                        np.searchsorted(dn_idx, fired[hit]), minlength=n_dn)
        # baseline trial: same seed, no stim
        brain.reset(seed=seed * 1000 + tr)
        for k in range(TOTAL):
            fired = brain.step(injections=[])
            if STIM_ON <= k < STIM_ON + WIN_LEN:
                hit = np.isin(fired, dn_idx)
                if hit.any():
                    base_counts[tr] += np.bincount(
                        np.searchsorted(dn_idx, fired[hit]), minlength=n_dn)
    return stim_counts, base_counts


def roc_auc(pos, neg):
    """AUC that pos > neg, via rank statistic. pos/neg are 1-D arrays."""
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    if pos.size == 0 or neg.size == 0 or (pos.max() == 0 and neg.max() == 0):
        return 0.5
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty_like(order, float)
    ranks[order] = np.arange(1, allv.size + 1)
    # handle ties by averaging ranks
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sum_ranks = np.zeros(cnt.size); np.add.at(sum_ranks, inv, ranks)
    avg = (sum_ranks / cnt)[inv]
    r_pos = avg[:pos.size].sum()
    return float((r_pos - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def main():
    brain = Brain(seed=SEEDS[0])
    enc = SensorEncoder(brain)
    dn_idx = dn_population(brain)
    fb = brain.brain
    cts = fb.cell_type[dn_idx]; sides = fb.side[dn_idx]
    print(f"Step 5.6B0.5 steering population discovery (A*)")
    print(f"  DN population: {len(dn_idx)} neurons (L={np.sum(sides=='L')} R={np.sum(sides=='R')})")

    # ---- collect stim responses for each stim family
    families = [("LC10a", "L"), ("LC10a", "R"), ("LC4", "L"), ("LC4", "R"),
                ("LPLC2", "L"), ("LPLC2", "R")]
    auc = {}
    stim_rate = {}
    base_rate = {}
    for fam, s in families:
        S = np.zeros((len(SEEDS), len(dn_idx)))
        B = np.zeros((len(SEEDS), len(dn_idx)))
        auc_acc = np.zeros((len(SEEDS), len(dn_idx)))
        for si, seed in enumerate(SEEDS):
            sc, bc = collect(brain, enc, fam, s, dn_idx, seed)
            S[si] = sc.mean(0); B[si] = bc.mean(0)
            for j in range(len(dn_idx)):
                auc_acc[si, j] = roc_auc(sc[:, j], bc[:, j])
        key = f"{fam}_{s}"
        auc[key] = auc_acc.mean(0)
        stim_rate[key] = S.mean(0)
        base_rate[key] = B.mean(0)
        print(f"  collected {key}: stim mean rate={S.mean():.3f}  #AUC>=0.75: {(auc_acc.mean(0)>=ROC_MIN).sum()}")

    # ---- rule 1: LC10a-responsive (either side)
    resp_L = auc["LC10a_L"] >= ROC_MIN
    resp_R = auc["LC10a_R"] >= ROC_MIN
    responsive = resp_L | resp_R

    # ---- rule 2: lateralisation + L/R-matched cell types
    # For each cell_type present on both sides, keep if the L cell is resp to LC10a_L
    # and the R cell resp to LC10a_R.
    def side_mask(s):
        return sides == s
    # map type -> L idx, R idx
    from collections import defaultdict
    Lmap = defaultdict(list); Rmap = defaultdict(list)
    for j, (t, s) in enumerate(zip(cts.tolist(), sides.tolist())):
        if s == "L": Lmap[t].append(j)
        elif s == "R": Rmap[t].append(j)
    matched_types = [t for t in Lmap if t in Rmap]
    print(f"\n  distinct DN cell_types present on BOTH sides: {len(matched_types)}")

    def lateral_ok(t):
        Ls = Lmap[t]; Rs = Rmap[t]
        # representative = mean AUC across that side's cells of the type
        la = np.mean([auc["LC10a_L"][j] for j in Ls])
        ra = np.mean([auc["LC10a_R"][j] for j in Rs])
        return la >= ROC_MIN and ra >= ROC_MIN, la, ra

    lateral_types = []
    for t in matched_types:
        ok, la, ra = lateral_ok(t)
        if ok:
            lateral_types.append((t, la, ra))
    print(f"  L/R-matched types responsive to ipsilateral LC10a: {len(lateral_types)}")

    # ---- rule 3: exclusion (EXACT match; avoid substring bug DNg11 vs DNg111)
    def excluded(t):
        return t in EXCLUDE_TYPES
    lateral_types = [(t, la, ra) for (t, la, ra) in lateral_types if not excluded(t)]
    print(f"  after excluding {EXCLUDE_TYPES}: {len(lateral_types)}")

    # ---- rule 4: LC10a-selective (LC10a AUC >= max(LC4, LPLC2) AUC, with margin)
    sel_types = []
    for t, la, ra in lateral_types:
        Ls = Lmap[t]; Rs = Rmap[t]
        lc10a = np.mean([auc["LC10a_L"][j] for j in Ls] + [auc["LC10a_R"][j] for j in Rs])
        lc4 = np.mean([auc["LC4_L"][j] for j in Ls] + [auc["LC4_R"][j] for j in Rs])
        lplc2 = np.mean([auc["LPLC2_L"][j] for j in Ls] + [auc["LPLC2_R"][j] for j in Rs])
        if lc10a >= max(lc4, lplc2):
            sel_types.append((t, lc10a, lc4, lplc2))
    print(f"  after LC10a-selectivity filter: {len(sel_types)}")

    # ---- build matched L/R index lists
    left_idx, right_idx = [], []
    kept = []
    for t, lc10a, lc4, lplc2 in sel_types:
        for j in Lmap[t]: left_idx.append(int(dn_idx[j]))
        for j in Rmap[t]: right_idx.append(int(dn_idx[j]))
        kept.append({"cell_type": t, "lc10a_auc": float(lc10a),
                     "lc4_auc": float(lc4), "lplc2_auc": float(lplc2),
                     "n_L": len(Lmap[t]), "n_R": len(Rmap[t])})
    left_idx = sorted(set(left_idx)); right_idx = sorted(set(right_idx))

    # ensure DNa02 anchor recorded separately (it is 1 cell/side; include anchor ids)
    anchor_L = [int(x) for x in brain.group_index("steer_L")]
    anchor_R = [int(x) for x in brain.group_index("steer_R")]

    print(f"\n  FINAL population: L={len(left_idx)} R={len(right_idx)} matched={len(left_idx)==len(right_idx)}")
    print(f"  cell types kept: {len(kept)};  sample: {[k['cell_type'] for k in kept[:12]]}")
    print(f"  DNa02 anchor: L={anchor_L} R={anchor_R} (recorded separately)")

    out = {
        "version": "steering-pop-v2",
        "selection_dataset": "step56b05_discovery (independent of 5.6C hold-out)",
        "stim_v": STIM_V, "seeds": SEEDS, "trials": TRIALS,
        "roc_min": ROC_MIN,
        "excluded_motor_types": EXCLUDE_TYPES,
        "excluded_motor_groups": EXCLUDE_GROUPS,
        "rules": ["LC10a ROC-AUC>=0.75", "L/R-matched cell types, ipsilateral response",
                  "exclude DNp01/MDN/DNg100/DNg11", "LC10a-selective (>= LC4 & LPLC2 AUC)"],
        "windows": "stim 200 ms (10 ticks); rate window = 200 ms (10 brain ticks) after onset",
        "left_cells": left_idx,
        "right_cells": right_idx,
        "n_left": len(left_idx), "n_right": len(right_idx),
        "matched": len(left_idx) == len(right_idx),
        "cell_types": kept,
        "anchor_steer_L": anchor_L,
        "anchor_steer_R": anchor_R,
        "frozen": True,
    }
    (OUT / "steering_population_v2.discovery.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    (CFG_DIR / "steering_population_v2.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsaved -> {CFG_DIR / 'steering_population_v2.json'} (frozen)")
    print("5.6B0.5 COMPLETE.")


if __name__ == "__main__":
    main()
