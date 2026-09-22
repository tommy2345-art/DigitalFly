# Step 6A1b-3 — motion sweep: current motion term is appearance-driven (design fact)

**Status: COMPLETE. Formula NOT changed (characterization only). No body.**

## Design
- Fixed size=0.08, black, radius 0.45.
- Varied ONLY target motion, in radial displacement/frame:
  static 0.0 / v_slow 0.02 / v_med 0.05 / v_fast 0.10 m/frame.
- Angles -40 -20 0 +20 +40; seeds 1000/1001/1002.

## Result

| motion | disp/frame | verdict | core sign 3/3 | median margin (q) | centre turn |
|--------|------------|---------|---------------|-------------------|-------------|
| static | 0.00 | nominal | YES | 4.5 | 0.028 |
| v_slow | 0.02 | nominal | YES | 5.0 | 0.028 |
| v_med  | 0.05 | below_low_evidence_boundary | NO | 4.0 | 0.028 |
| v_fast | 0.10 | below_low_evidence_boundary | NO | 1.5 | 0.167 |

## Answer to the explicit question: motion is NOT a hard gate
A static target is **NOT** multiplied to zero. At `static`, the visible eye has
`motion_score = 1.000`, salience normal, inj = 0.80, core sign 3/3, margin 4.5q
=> static is classified NOMINAL.

## But the reason reveals a design fact
At `static`, `motion_score` is **1.000**, not 0. `motion_score` is the temporal
increase in dark evidence vs the (empty-scene) baseline; the FIRST frame in which
the target appears is itself a large one-shot increase, clipped to 1. So in any
steady or single-frame scene the motion term saturates at 1.

=> The current expression `target_score = contrast * gate * motion` behaves, in
nominal conditions, as `contrast * gate * 1`. **The motion term is effectively a
nominal identity factor: the present implementation is APPEARANCE-DRIVEN, not a
true motion detector.** Recorded as a model-design fact (to be decided at the end
of 6A1b, NOT patched here).

## Second finding: high motion breaks laterality (spillover, same family as size)
At v_med / v_fast BOTH eyes light up (e.g. v_med @ -20: sal_L=0.53, sal_R=1.00;
v_fast shows bilateral response everywhere), collapsing leftness (v_med @-20
=> -0.31; v_fast @+20 => -0.37). Mechanism: fast radial approach sweeps the
target across the retina so it falls into BOTH eyes' fields within the window
=> binocular => channel interpretation degrades. So motion ALSO has an upper
boundary, and it shares the "cross-eye spillover" mechanism with size.

Note: v_fast also degrades the centre (turn 0.167) and the -40/+40 edges.

## Envelope implication
The usable region is bounded on BOTH sides for size AND motion, and on the low
side for contrast:
  low-evidence boundary : size 0.05; contrast < rgb 0.2-0.4; (too-weak)
  nominal region        : size 0.06-0.09; contrast 1.00-0.80; motion 0.0-0.02
  spillover boundary    : size >= 0.10; motion >= 0.05 (cross-eye sweep)

## Artifacts
- `tests/step6a1b3_motion_sweep.py`, `logs/step6a1/step6a1b3_motion_sweep.json`
