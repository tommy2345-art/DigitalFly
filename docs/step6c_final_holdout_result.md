# Step 6C — final unseen system-integrity hold-out: RESULT

**Date:** 2026-09-22
**Prereg:** `7142428` (committed BEFORE the run)
**Result commit:** this commit
**Run:** ONE formal run, seeds 3000–3004, 30 s ACTIVE each. Locked harness, no tuning.
**Frozen components unchanged** (vis `0826c75e0b5d9f6c`, steer `ccf56fac1798fa8b`,
rt `60ebbecfeab23b04`, cal `87623ce2a7e70132`).

## Verdict

```
STEP6C_PASS = True
```

| gate | result |
|------|--------|
| G1 FROZEN_ASSET_INTEGRITY | **True** |
| G2 STARTUP_LIFECYCLE | **True** |
| G3 NATURAL_LOCOMOTION_STABILITY | **True** |
| G4 PIPELINE_CAUSAL_INTEGRITY | **True** |
| G5 NO_NAN | **True** |
| G6 NO_FATAL_FALL | **True** |

## Per-seed

| seed | G2 | G3 | G4 | nan | fatal_fall | disp (mm) | wall (s) |
|------|----|----|----|-----|-----------|-----------|----------|
| 3000 | T | T | T | 0 | False | 26.31 | 140.4 |
| 3001 | T | T | T | 0 | False | 26.38 | 137.8 |
| 3002 | T | T | T | 0 | False | 26.75 | 139.0 |
| 3003 | T | T | T | 0 | False | 26.83 | 136.4 |
| 3004 | T | T | T | 0 | False | 26.82 | 138.9 |

All seeds: timing monotonic, runtime state machine always valid, no duplicated/stale vision
frame, no stage-level finite violation, body advances.

## Non-blocking diagnostics (recorded, never gated)

| seed | spontaneous_escape_count | self_motion_loom_max | retinal_ooe_fraction |
|------|--------------------------|----------------------|----------------------|
| 3000 | 472 | 1.0 | 0.4613 |
| 3001 | 476 | 1.0 | 0.4633 |
| 3002 | 490 | 1.0 | 0.4633 |
| 3003 | 493 | 1.0 | 0.4667 |
| 3004 | 491 | 1.0 | 0.4633 |

Interpretation: consistent with 6B2 — under free walking the frozen V1 loom channel saturates
(`loom_max=1.0`) and the fly self-generates escape from self-motion/self-view, and ~46% of
ACTIVE ticks fall outside the frozen nominal retinal envelope (OOE). **This is expected and is
NOT a 6C failure**; the 6C hard gates are integrity gates, not behavioural capability gates.

## Declaration

`6C PASS` + prior boundaries:
```
6A2  Controlled retinal looming:                    PASS
6B1  Continuous target tracking:                    CLOSED_WITH_CAPABILITY_BOUNDARY
6B2  Natural-locomotion external looming:           CLOSED_WITH_CAPABILITY_BOUNDARY
6C   Final unseen system-integrity hold-out:        PASS  (seeds 3000-3004, BURNED/SEALED)
```

Seeds **3000–3004 are now burned and sealed.** V1 behaviour work ends. Remaining is deployment
acceptance only: full-system performance profile -> 10 min run -> 1 h run -> restart/state
recovery -> **DigitalFly V1.0 FREEZE.**

### V1 positioning (evidence-honest)
> **MaleCNS-connectome-constrained embodied sensorimotor simulation platform with validated
> controlled visual pathways and explicit natural-locomotion visual limitations.**

中文：
> 一个已经真正闭合 world→retina→MaleCNS→motor→body→world 回路的果蝇具身神经仿真平台；
> 小目标方向性和 looming 神经链在受控条件下得到验证，但 V1 的视觉前端尚不能可靠消除自然
> 行走产生的 self-motion / self-view。

**Vision V2 topics** (explicitly deferred): ego-motion compensation, self-body masking /
segmentation, optic-flow-aware background suppression, persistent target representation.
