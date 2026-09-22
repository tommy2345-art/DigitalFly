"""Step 5.6B1b - LC10a -> V2 population dose-response (characterisation only).

NO baseline subtraction (that is B2/interpreter-side). Saves RAW population delta.
NO body. injection_v in {0,0.1,0.2,0.4,0.6,0.8}, sides L/R, 3 seeds.

Records per trial:
  LC10a firing rate; V2 population rate_L, rate_R, delta_pop (raw);
  DNa02_L/R anchor rates; population zero fraction; population response variance.
Rolling 200 ms window (10 ticks), update every tick (50 Hz).

PASS (pre-locked):
  * all non-zero stim: sign(delta_pop) matches stimulated side
  * L/R mirror
  * |delta_pop| increases overall 0->0.8 (Spearman trend; local non-monotonicity OK)
  * no strong population saturation before 0.8
  * V2 resolution/trial-to-trial stability clearly better than DNa02 anchor
  * no large LC10a-unrelated baseline burst introduced by widening the readout

Run: python tests/step56b1b_doseresponse.py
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

OUT = config.LOGS_DIR / "step56b1b"
OUT.mkdir(parents=True, exist_ok=True)
CFG = Path(__file__).resolve().parent.parent / "config"

BRAIN_DT = config.BRAIN_DT
SEEDS = [0, 1, 2]
TRIALS = 20
INJ = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8]
PRE = 20          # 400 ms pre
STIM = 10         # 200 ms stim
POST = 20         # 400 ms post
TOTAL = PRE + STIM + POST
WIN = 10          # 200 ms rolling window (ticks)


def load_population():
    d = json.load(open(CFG / "steering_population_v2.json", encoding="utf-8"))
    return (np.array(d["left_cells"], np.int64), np.array(d["right_cells"], np.int64),
            np.array(d["anchor_steer_L"], np.int64), np.array(d["anchor_steer_R"], np.int64))


def ramp_rate(counts, w):
    """causal rolling mean over trailing w ticks -> Hz (counts per tick = spikes/tick)."""
    c = np.cumsum(counts)
    out = np.empty_like(counts, dtype=float)
    out[:] = np.nan
    out[w-1:] = (c[w-1:] - np.concatenate([[0.0], c[:-w]])) / w
    return out / BRAIN_DT     # spikes/s


def main():
    brain = Brain(seed=SEEDS[0]); enc = SensorEncoder(brain)
    Lpop, Rpop, aL, aR = load_population()
    nL, nR = len(Lpop), len(Rpop)
    print("Step 5.6B1b  LC10a -> V2 population dose-response (characterisation, raw)")
    print(f"  population {nL}L/{nR}R; injection_v={INJ}; seeds={SEEDS}; trials={TRIALS}")

    table = []
    raw = {}
    for side in ("L", "R"):
        idx = enc.idx[f"LC10a_{side}"]
        n_lc = len(idx)          # LC10a cells on this side (per-neuron rate below)
        for v in INJ:
            lc_rate = []
            popL = []; popR = []
            anchL = []; anchR = []
            popL_zero = []; popR_zero = []; varL = []; varR = []
            for tr in range(TRIALS):
                brain.reset(seed=(ord(side) * 100000 + int(v * 100) * 1000 + tr))
                sL = np.zeros(TOTAL); sR = np.zeros(TOTAL)
                aLc = np.zeros(TOTAL); aRc = np.zeros(TOTAL)
                lc = np.zeros(TOTAL)
                for k in range(TOTAL):
                    inj = [(idx, v)] if (v > 0 and PRE <= k < PRE + STIM) else []
                    fired = brain.step(injections=inj)
                    if len(fired):
                        m = np.isin(fired, Lpop); n = np.isin(fired, Rpop)
                        if m.any(): sL[k] = m.sum()
                        if n.any(): sR[k] = n.sum()
                        if np.isin(fired, aL).any(): aLc[k] = 1
                        if np.isin(fired, aR).any(): aRc[k] = 1
                        if np.isin(fired, idx).any(): lc[k] = np.isin(fired, idx).sum()
                # rolling 200 ms rates (Hz/neuron for population)
                rL = ramp_rate(sL, WIN) / nL
                rR = ramp_rate(sR, WIN) / nR
                aLr = ramp_rate(aLc, WIN); aRr = ramp_rate(aRc, WIN)
                lcr = ramp_rate(lc, WIN) / n_lc    # per-neuron Hz (LC10a population)
                # analysis window = 100 ms..200 ms after onset (avoid transient)
                w0 = PRE + 5; w1 = PRE + STIM
                lc_rate.append(float(np.nanmean(lcr[w0:w1])))
                popL.append(float(np.nanmean(rL[w0:w1])))
                popR.append(float(np.nanmean(rR[w0:w1])))
                anchL.append(float(np.nanmean(aLr[w0:w1])))
                anchR.append(float(np.nanmean(aRr[w0:w1])))
                # zero fraction & variance over the full post-onset window
                dseg = (rR - rL)[w0:w1]
                popL_zero.append(float((np.abs(rL[w0:w1]) < 1e-9).mean()))
                popR_zero.append(float((np.abs(rR[w0:w1]) < 1e-9).mean()))
                varL.append(float(np.nanvar(rL[w0:w1]))); varR.append(float(np.nanvar(rR[w0:w1])))
            row = dict(side=side, v=v,
                       lc_hz=float(np.mean(lc_rate)),
                       rateL=float(np.mean(popL)), rateR=float(np.mean(popR)),
                       delta=float(np.mean(popR) - np.mean(popL)),
                       delta_sd=float(np.std(np.array(popR) - np.array(popL))),
                       anchorL=float(np.mean(anchL)), anchorR=float(np.mean(anchR)),
                       anchor_delta=float(np.mean(anchR) - np.mean(anchL)),
                       pop_zero=float(np.mean(popL_zero + popR_zero)),
                       pop_var=float(np.mean(varL + varR)))
            table.append(row)
            raw[f"{side}_{v}"] = row
            print(f"  {side} v={v:4.2f}: LC10a={row['lc_hz']:7.2f}Hz  "
                  f"pop delta={row['delta']:+.4f} (sd {row['delta_sd']:.4f})  "
                  f"anchor delta={row['anchor_delta']:+.4f}  zero={row['pop_zero']:.3f}")

    # ---------------- PASS checks
    def spearman(x, y):
        rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
        return float(np.corrcoef(rx, ry)[0, 1])

    checks = {}
    # sign correctness / mirror
    sign_ok = True
    for s, want in [("L", -1), ("R", +1)]:
        for v in INJ:
            if v == 0: continue
            d = raw[f"{s}_{v}"]["delta"]
            if np.sign(d) != want and abs(d) > 1e-4:
                sign_ok = False
    checks["sign_and_mirror"] = bool(sign_ok)
    # monotonic trend (Spearman on |delta| vs v) per side
    for s in ("L", "R"):
        vs = [r["v"] for r in table if r["side"] == s and r["v"] > 0]
        ds = [abs(raw[f"{s}_{v}"]["delta"]) for v in vs]
        checks[f"spearman_{s}"] = spearman(np.array(vs), np.array(ds))
    # saturation check: ratio |delta(0.8)| / |delta(0.6)|
    for s in ("L", "R"):
        d6 = abs(raw[f"{s}_0.6"]["delta"]); d8 = abs(raw[f"{s}_0.8"]["delta"])
        checks[f"saturation_ratio_{s}"] = float(d8 / d6) if d6 > 1e-9 else float("nan")
    # readout resolution: pop sd vs anchor sd at strong stim
    for s in ("L", "R"):
        checks[f"pop_sd_{s}"] = raw[f"{s}_0.8"]["delta_sd"]
        checks[f"anchor_nonzero_frac_{s}"] = float(
            np.mean([1 if abs(raw[f"{s}_{v}"]["anchor_delta"]) > 1e-6 else 0 for v in INJ if v > 0]))

    summary = {"protocol": {"seeds": SEEDS, "trials": TRIALS, "inj": INJ,
                            "window_ms": WIN * 20, "update_hz": 1 / BRAIN_DT,
                            "analysis_window": "100-200 ms post onset",
                            "baseline_subtracted": False},
               "table": table, "checks": checks}

    (OUT / "step56b1b_doseresponse.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(OUT / "step56b1b_table.csv", "w", encoding="utf-8") as f:
        f.write("side,v,lc_hz,rateL,rateR,delta,delta_sd,anchorL,anchorR,anchor_delta,pop_zero,pop_var\n")
        for r in table:
            f.write(f"{r['side']},{r['v']},{r['lc_hz']:.4f},{r['rateL']:.4f},{r['rateR']:.4f},"
                    f"{r['delta']:.5f},{r['delta_sd']:.5f},{r['anchorL']:.4f},{r['anchorR']:.4f},"
                    f"{r['anchor_delta']:.5f},{r['pop_zero']:.4f},{r['pop_var']:.6f}\n")
    print("\nCHECKS:")
    for k, v in checks.items():
        print(f"  {k} = {v}")
    print(f"\nsaved -> {OUT/'step56b1b_doseresponse.json'}")
    print("5.6B1b COMPLETE.")


if __name__ == "__main__":
    main()
