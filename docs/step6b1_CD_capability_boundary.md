# Step 6B1 — C/D decisive run: capability boundary

**Date:** 2026-09-22
**Commit of record:** `f0eadd5` (pre-run) + this commit (post-run)
**Branch:** `exp/step6b-closed-loop`
**Run:** ONE C/D development batch, seeds 1000–1002, arc LOCKED (R=0.75 mm, +30°→−30°,
constant range), frozen params unchanged, no per-seed tuning.

## Result

```
CD_CLASS = TRACKING_NOT_VALIDLY_TESTABLE_IN_V1
CD_DECIDABLE = False
```

Per-seed (all 6 trials):

| trial | loom_max | longest clean interval | decidable |
|-------|----------|------------------------|-----------|
| C 1000 | 1.0 | 0 ms | no |
| C 1001 | 1.0 | 20 ms | no |
| C 1002 | 1.0 | 20 ms | no |
| D 1000 | 1.0 | 20 ms | no |
| D 1001 | 1.0 | 20 ms | no |
| D 1002 | 1.0 | 20 ms | no |

Decidability floor (frozen Steering V2 rolling window) = **200 ms = 10 clean ticks**.
No trial produced a single spillover-free, rapid-loom-free interval of 200 ms. Therefore,
by the pre-registered rule, **no control conclusion may be drawn** — this is NOT a steering
FAIL.

## Mechanism (identified from the per-tick trace)

The absence of any clean interval is caused **before the target even appears**:

```
t=6.07  (first ACTIVE tick, target OFF)  te=1.81  spillover  loom=0.00
t=6.19  target OFF                       te=1.53  spillover  loom=0.00
t=6.27  target OFF                       te=1.28  spillover  loom=1.00
t=6.31  target OFF                       te=1.00  nominal    loom=1.00
```

With the target **ABSENT** the frozen channels already read `total_evidence` = 1.0–2.0
(spillover / ceiling) and the **loom channel spuriously reaches 1.0**. Cause: the walking
fly's own body/legs/world fill the retina; the retinal reference (appearance-change baseline,
one-shot, target-absent) captures the *pre-ACTIVE* view, but the **loom channel has no such
reference** and fires on the fly's own apparent expansion. So the "spillover / rapid-loom"
contamination in C/D is **self-motion / self-view**, not target motion.

This is the same root cause family as the A/B finding: the frozen V1 retinal channels were
calibrated in stationary-pose conditions; under embodied locomotion the fly's own scene
dominates.

## Classification (pre-registered three-way rule)

**`TRACKING_NOT_VALIDLY_TESTABLE_IN_V1`** — the current V1 target-sensory representation is
incompatible with embodied continuous-tracking geometry, so the continuous-tracking question
cannot be asked of V1. Not a steering-model failure.

## Decision (user-directed)

- Do **not** open Vision/Sensory V1.1.
- Adopt scope reduction **A**. DigitalFly V1 claims:

```
DigitalFly V1 supports:
  / directional small-target onset responses
  / connectome-constrained steering responses
  / retinal looming detection
  / LC4/LPLC2 -> escape
  / embodied locomotion
  / true world -> retina -> brain -> body feedback

DigitalFly V1 does NOT claim:
  x robust continuous small-target tracking during natural locomotion
```

- 6B1 continuous tracking recorded as:

```
6B1 CONTINUOUS TRACKING:
CLOSED_WITH_CAPABILITY_BOUNDARY
```

- E is **not** forced (no validated sustained target drive to decay).
- Target-tracking line ENDS here. No arc v2 / distance v3 / size v4 / ego-motion v5.
- Next: **6B2** (natural locomotion → rapid looming → ESCAPE → RECOVERY → normal).
- 6C will test the **actually-declared** capabilities only, not continuous target tracking.

## Frozen components

Unchanged. Vision Encoder V1 numerics untouched (`sha256_16=0826c75e0b5d9f6c`).
Sensory reference lifecycle recorded as 6B/6C runtime semantics:
one-shot pre-stimulus initialization, ACTIVE refresh FORBIDDEN.
