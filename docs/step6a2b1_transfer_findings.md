# Step 6A2b-1 — relative retinal expansion transfer (retinal-only)

**Status: COMPLETE. NO MaleCNS, NO body. Calibration seeds 1000-1002.**
onset control is characterization only (no PASS/FAIL, formula NOT modified).

## Unit-cleared expansion variable
```
A(t)                = responding-eye retinal dark area (ommatidia > dark_thresh)
A_floor             = calibrated background apparent-area noise = 2.115   (p99.5)
relative_growth(t)  = max(0, A(t)-A(t-1)) / max(A(t-1), A_floor)
expansion_rate(t)   = relative_growth(t) / vision_dt          [s^-1]      (vision_dt=0.020)
```
Units are `s^-1`, so the encoder's physical meaning survives a future vision-rate change.

## Calibrated scales
```
R0   = max( p99.5(static exp_rate), p99.5(receding positive exp_rate) ) = 0.0000 s^-1
       (render is deterministic -> both residuals are exactly 0)
R_hi = median over rapid trials of peak expansion_rate                  = 38.56 s^-1
       (rapid peaks: 38.889 / 38.235)
```

## Transfer (two data-calibrated constants, no slope/weights)
```
loom_strength = clip( (expansion_rate - R0) / (R_hi - R0), 0, 1 )
injection_v   = 0.8 * loom_strength
```

## Result

| condition | eye | A(t) | peak exp_rate | peakLoom | injection_v |
|-----------|-----|------|---------------|----------|-------------|
| static_large  | L/R | [14..14] / [15..15] | 0.000 | 0.000 | 0.000 |
| receding      | L/R | [25..4] / [24..4]  | 0.000 | 0.000 | 0.000 |
| slow_approach | L/R | [9..14] / [10..15] | 10.0 / 7.69 | 0.259 / 0.199 | 0.207 / 0.160 |
| rapid_loom    | L/R | [4..32] / [4..30]  | 38.9 / 38.2 | 1.000 / 0.992 | 0.800 / 0.793 |
| abrupt_appear | L/R | [0,0,14,14,14,14]  | 330.97 / 354.61 | 1.000 | 0.800 (single tick) |

Pre-registered verdicts all hit:
```
static      -> loom_strength ~ 0       OK
receding    -> loom_strength ~ 0       OK
slow        -> positive, below rapid   OK
rapid       -> strong positive         OK
left/right  -> comparable              OK
injection_v -> never > 0.8             OK
```

## Onset control finding (important)
`abrupt_appearance_then_static` gives
```
loom sequence = [0.0, 1.0, 0.0, 0.0, 0.0]
```
i.e. a SINGLE high tick on the appearance frame, then immediately zero. The
enlargement channel is transiently sensitive to an abrupt appearance onset
(A_prev=0 -> huge dA), but does NOT hold. Per the plan the formula is NOT changed
here. Whether this causes a false escape depends on the FROZEN escape decoder and
is measured in 6A2b-2 (LC4-only). Only if a false trigger actually appears do we
consider `>=2 consecutive positive ticks` or a short temporal accumulator — as a
v1.1 change, not in V1.

## Artifacts
- `tests/step6a2b1_expansion_transfer.py`
- `logs/step6a2/step6a2b1_expansion_transfer.json`
