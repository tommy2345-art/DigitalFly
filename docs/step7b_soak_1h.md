# Step 7B — 1-hour soak (deployment stability gate)

**Date:** 2026-09-22 · **Seed:** 4001 · **Sim:** 3600 s (60 min) natural locomotion
**Wall:** ~16142 s (~4.5 h) · **Harness:** `tests/step7b_soak.py` · **Frozen stack unchanged.**

## Verdict

```
SOAK_1H_PASS = True
```

| gate | result |
|------|--------|
| no_nan | True |
| no_inf | True |
| no_fatal_fall | True |
| no_runtime_corruption | True |
| timestamps_monotonic | True |
| no_deadlock_crash | True |
| ram_bounded | True |
| vram_bounded | True |
| rtf_no_severe_degradation | True |

## Trend (sampled every 60 s sim)

| sim t (s) | RTF | RAM (MB) | VRAM (MB) | escapes |
|-----------|-----|----------|-----------|---------|
| 65 | 0.251 | 1232 | 1487 | 1326 |
| 605 | 0.214 | 1201 | 1487 | 13137 |
| 1205 | 0.214 | 1202 | 1487 | 22297 |
| 1505 | 0.218 | 777 | 1487 | 22309 |
| 2405 | 0.219 | 778 | 1487 | 37359 |
| 3125 | 0.219 | 779 | 1487 | 53111 |
| 3545 | 0.220 | 780 | 1487 | 62230 |

- **RAM:** 1199 → 780 MB. Decreased and then **flat at ~778 MB for the last 35 min** (a
  mid-run step-down from MuJoCo buffer reuse). **No growth, no leak.**
- **VRAM:** 1487 MB flat after the first sample. **No accumulation.**
- **Realtime factor:** 0.230 → 0.2196 over the hour, ratio **0.95** — essentially stable.
  (After an initial dip from the 20 ms-tick warmup, RTF is *flat to slightly improving*.)
- **Numerical stability:** `nan=0` for all 180,000 brain ticks.
- **Long-run issues searched for and NOT found:** memory leak, VRAM accumulation, rare MuJoCo
  instability, rare NaN, controller/state-machine corruption, logging backlog, timing
  degradation, abnormal file growth.
- **Diagnostics (non-gating):** 63,539 spontaneous escapes, `ooe_fraction=0.96` — the
  self-motion-saturated vision front-end, expected; not a stability issue.

## Raw data

`logs/step7b/soak_60min_seed4001.json` (full 61-point time series).

## Conclusion

The final stack is **stable and reproducible over 1 hour**: no leaks, no accumulation, no
numerical failures, no timing degradation. This is the V1 deployment stability gate — **PASS**.
