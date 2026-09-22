# Step 6A1b-2 — contrast downward sweep: contrast detectability threshold

**Status: COMPLETE. No encoder/decoder/criterion changes. No body.**

## Design
- Fixed size=0.08 (nominal anchor), radius 0.45, same approach motion.
- Varied ONLY the physical material intensity `target_rgb` (real renderer
  diffuse value, NOT an artificial contrast multiplier).
- Levels: black(0,0,0) / (0.2) / (0.4) / (0.6) / (0.8); angles -40 -20 0 +20 +40;
  seeds 1000/1001/1002.

## Result

| level | rgb | verdict | core sign 3/3 | median margin (q) | min leftness (core) |
|-------|-----|---------|---------------|-------------------|---------------------|
| C1.00 | (0.0,0.0,0.0) | nominal | YES | 5.0 | 1.00 |
| C0.80 | (0.2,0.2,0.2) | nominal | YES | 5.0 | 1.00 |
| C0.60 | (0.4,0.4,0.4) | below_low_evidence_boundary | NO | 4.5 | 1.00 |
| C0.40 | (0.6,0.6,0.6) | below_low_evidence_boundary | NO | 3.5 | 1.00 |
| C0.20 | (0.8,0.8,0.8) | below_low_evidence_boundary | NO | 1.5 | 1.00 |

## Detectability threshold
The contrast detectability threshold lies **between C0.80 and C0.60**
(rgb ~0.2-0.4). Below it, core-angle sign becomes seed-unstable.

## Mechanism differs from the size sweep
`leftness` stays at **1.00 for ALL contrast levels** — lowering contrast does
NOT cause contralateral spillover (it darkens the whole target, it does not make
it bigger). The failure is purely **evidence falling toward the quantisation
floor**. This is a DIFFERENT failure mechanism from the size sweep's spillover,
confirming that contrast and size break the channel for different reasons.

## Criterion refinement (characterization definition, not a PASS move)
The MEDIAN margin is misleading: at C0.60 it reads 4.5q (nominal-looking) even
though the core sign is already unstable, because the mid angles are strong
while the EDGE angles (+-40) collapse first (C0.60: az=-40 margin 4.67, az=+40
margin 2.67). The binding constraint is the **minimum margin over core angles**,
not the median. Nominal criterion should use
`min_margin_quanta_over_core >= threshold` (and/or require the edge angles).
Recorded; not retro-applied to 6A1b-1.

## Artifacts
- `tests/step6a1b2_contrast_sweep.py`, `logs/step6a1/step6a1b2_contrast_sweep.json`
