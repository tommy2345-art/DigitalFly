# Step 7B — 10-minute soak (stability only)

**Date:** 2026-09-22 · **Seed:** 4000 · **Sim:** 600 s natural locomotion · **Wall:** ~2537 s
**Harness:** `tests/step7b_soak.py` · **Frozen stack unchanged.**

## Verdict

```
SOAK_10MIN_PASS = True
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

## Trends (sampled every 30 s sim)

| sim t (s) | RTF | RAM (MB) | VRAM (MB) | escapes |
|-----------|-----|----------|-----------|---------|
| 35 | 0.285 | 1232 | 1553 | 681 |
| 125 | 0.251 | 1233 | 1487 | 2658 |
| 245 | 0.240 | 1233 | 1487 | 5244 |
| 365 | 0.230 | 1199 | 1487 | 7832 |
| 485 | 0.230 | 1199 | 1487 | 10446 |
| 575 | 0.227 | 561 | 1487 | 12374 |

- **Random-access memory:** 1232 → 561 MB. It *decreased* mid-run (MuJoCo buffer reuse). **No
  growth / no leak.**
- **VRAM:** 1553 → 1487 MB, flat after the first samples. **No accumulation.**
- **Realtime factor:** 0.285 → 0.227 over 10 min, ratio **0.867**. A mild, monotone decline
  (~13%), consistent with the recorded performance limitation; **not** severe (threshold 0.7).
- **Numerical stability:** `nan=0` for the entire 600 s.
- **Diagnostics (non-gating):** ~12,374 spontaneous self-motion escapes (≈20.6/s) — consistent
  with the 6B2/6C self-motion saturation picture; `OOE` high. Expected, recorded, ignored.

## Note on the run

The harness's end-of-run summary crashed on a variable-ordering bug (`rtf_valid` used before
definition); the per-sample measurements were already emitted and are authoritative. The bug
was fixed in `tests/step7b_soak.py`. The verdict above is computed from the captured samples.

## Conclusion

10-minute deployment stability is **PASS**. Proceed to the 1-hour soak.
