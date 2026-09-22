# Step 6B2 — decisive result: capability boundary

**Date:** 2026-09-22
**Commits:** prereg+harness `dec3b34`; result = this commit
**Branch:** `exp/step6b-closed-loop`
**Run:** ONE 6B2 batch, sides {L,R} × seeds {1000,1001,1002} = 6 trials, locked harness,
no tuning. Frozen components unchanged (`vis sha256_16=0826c75e0b5d9f6c`).

## Result

```
6B2_CLASS = EMBODIED_LOOMING_NOT_VALIDLY_TESTABLE_IN_V1
```

| trial | PRE_CLEAN | STIM_DISTINCT | pre_loom | post_loom | escape | latency | recovery | fall | nan |
|-------|-----------|---------------|----------|-----------|--------|---------|----------|------|-----|
| L 1000 | False | False | 1.000 | 0.259 | yes | 9 | 10 | no | no |
| L 1001 | False | False | 0.278 | 0.504 | yes | 1 | 10 | no | no |
| L 1002 | **True** | **True** | 0.144 | 1.000 | yes | 9 | 2 | no | no |
| R 1000 | False | False | 1.000 | 0.259 | yes | 9 | 2 | no | no |
| R 1001 | **True** | **True** | 0.144 | 1.000 | yes | 5 | 2 | no | no |
| R 1002 | False | False | 0.613 | 0.104 | yes | 0 | 10 | no | no |

- **2/6 trials interpretable** (L 1002, R 1001): `PRE_CLEAN`, `STIM_DISTINCT`, escape after
  onset, recovery, no fall/NaN.
- **4/6 trials** failed identifiability: the loom channel was **already saturated
  (pre_loom ≈ 1.0)** from **self-motion / self-view**, and in several trials the fly was
  **already escaping during the 1 s pre-stimulus natural-locomotion window** with no external
  object.
- **0 control fails.** The escape chain itself demonstrably works where the stimulus had
  headroom: in both clean trials, stimulus onset raised `loom → 1.0` and escape fired a few
  ticks later, then recovered.

## Interpretation (per prereg §4 Result 2)

NOT an escape-decoder FAIL. Conclusion:

> The frozen looming representation lacks sufficient **self-motion invariance** under natural
> locomotion to reliably separate external rapid looming from egocentric visual expansion. Only
> 2 of 6 trials had enough dynamic headroom for causal attribution.

The stimulus-identifiability gate (frozen quantities only: loom cap=1, inj cap=0.8, escape
rate window=5 ticks) worked exactly as designed: it correctly refused to attribute escape to
the external object where the channel was pre-saturated.

## Decision

- **STOP.** Do NOT open looming v2 / self-motion suppression / optic-flow subtraction / body
  masking (→ V2 backlog).
- V1 capability narrows to:
```
✓ looming retinal/neural chain validated under controlled retinal conditions (6A2)
✓ LC4/LPLC2 -> DNp01/escape verified
✗ no claim of robust external-loom discrimination during natural locomotion
```
- **Step 6B is now COMPLETE** (both branches closed):
```
6B1 CONTINUOUS TRACKING: CLOSED_WITH_CAPABILITY_BOUNDARY
6B2 EMBODIED EXTERNAL LOOMING UNDER LOCOMOTION: CLOSED_WITH_CAPABILITY_BOUNDARY
```
- Vision model is NOT touched again. 6C will test only the **declared** V1 capabilities.

## 6C scope (given 6B2 boundary)

3000–3004 final unseen hold-out tests:
```
startup lifecycle (NEURAL_SETTLE -> ACTIVE)
natural locomotion stability
directional onset sanity (world->retina->brain->body causal operation)
NO robust embodied external-loom claim; NO continuous target tracking claim
NaN = 0, fall = 0
```
Controlled looming-chain evidence remains in 6A2 (LC4/LPLC2 → DNp01/escape verified under
controlled retinal conditions).
