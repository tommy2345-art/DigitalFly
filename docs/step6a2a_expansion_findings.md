# Step 6A2a — retinal expansion (looming) characterization

**Status: COMPLETE. NO MaleCNS, NO body. Transfer formula NOT fixed.**

## Method
Target moves along EACH eye's own optical axis (6A0: eyes lateral ~157 deg, no
forward fovea).
  axis_L ~ (+0.45, +0.89, -0.04), axis_R ~ (+0.45, -0.89, -0.04).
Black object radius 0.10, dark_thresh 0.15. Per frame, per eye:
  dark_area, dark_sum, contrast, expansion_abs = max(0, A(t)-A(t-1)),
  expansion_rel = max(0, (A(t)-A(t-1))/max(A(t-1),eps)).

## Expansion noise floor (data-derived)
Fixed-scene repeated renders: jitter |dArea| = **0.000** (deterministic render),
|dSum| = 0.0000. Adopted expansion floor = **1 ommatidium** (smallest resolvable
area unit), from the measured distribution, not a hand epsilon.

## Result (four pre-registered controls)

| condition | eye | A(t) series | dA | max rel | max relA |
|-----------|-----|-------------|----|---------|----------|
| static_large  | L | [14,14,14,14,14,14] | [0,0,0,0,0] | 0.000 | 0.000 |
| static_large  | R | [15,15,15,15,15,15] | [0,0,0,0,0] | 0.000 | 0.000 |
| receding      | L | [25,15,10,8,5,4]    | [0,0,0,0,0] | 0.000 | 0.000 |
| receding      | R | [24,15,11,7,6,4]    | [0,0,0,0,0] | 0.000 | 0.000 |
| slow_approach | L | [9,9,10,12,14,14]   | [0,1,2,2,0] | 0.200 | 0.200 |
| slow_approach | R | [10,10,11,12,13,15] | [0,1,1,1,2] | 0.154 | 0.154 |
| rapid_loom    | L | [4,5,8,14,18,32]    | [1,3,6,4,14]| 0.778 | 0.778 |
| rapid_loom    | R | [4,6,8,12,17,30]    | [2,2,4,5,13]| 0.765 | 0.765 |

All four pre-registered expectations hit:
```
static large  -> expansion ~ noise floor        OK
receding      -> positive-expansion channel = 0  OK  (shrink is negative, clipped)
slow approach -> small positive expansion         OK
rapid looming -> large positive expansion         OK
```

## Key structural facts
1. **Looming is an "area is GROWING" detector, fully separate from the 6A1
   appearance detector.** `receding` carries a HUGE dark area (25 -> 4, contrast
   = 1.0 throughout) yet expansion = 0. Object SIZE alone does not trigger the
   looming channel; only `dA > 0` does. This is the LC4/LPLC2 property.
2. **Absolute dA favours large objects** (rapid_loom last frame dA=14 because the
   object has become large). **Relative expansion (relA = dA/A_prev) is
   scale-invariant** (static is 0 regardless of object size). So relA is the
   likely candidate for `loom_strength` — to be decided in 6A2b, NOT here.
3. **Left/right symmetry**: A(t) series on each axis are near-identical, so running
   along each eye's own axis is symmetric.

## Not done here
- No `loom_strength` transfer, no `injection_v`, no smoothing/normalisation window.
- No LC4/LPLC2 stimulation, no DNp01, no escape trigger.

## Artifacts
- `tests/step6a2a_expansion_characterization.py`
- `logs/step6a2/step6a2a_expansion_characterization.json`
