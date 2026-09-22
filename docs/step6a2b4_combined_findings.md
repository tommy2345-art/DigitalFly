# Step 6A2b-4 — combined (LC4 + LPLC2): FINAL escape reliability gate

**Status: COMPLETE. NO body. Calibration seeds 1000-1002.**
Combined definition: **LC4 receives injection_v AND LPLC2 receives injection_v**
(equal per-pathway encoder output, NOT a fixed-total 0.4+0.4 split). Same
loom_strength / same injection_v transfer; NO gains.

## Result

| condition | stim | escape | trigger ticks | LC4 peak | LPLC2 peak | loom_peak |
|-----------|------|--------|---------------|----------|------------|-----------|
| static        | L/R | 0/3 | none | 2 | 5 | 0.000 |
| receding      | L/R | 0/3 | none | 2 | 5 | 0.000 |
| slow_approach | L/R | 0/3 | none | 63 / 40 | 82 / 58 | 0.259 / 0.200 |
| rapid_loom    | L   | 3/3 | [2,2,2] | 71 | 96 | 1.000 |
| rapid_loom    | R   | 3/3 | [2,2,2] | 56 | 94 | 1.000 |
| abrupt_appear | L/R | 0/3 | none | 72 / 56 | 97 / 91 | 1.000 |

## FINAL gate verdict (pre-registered hard requirements)
```
static false escape        = 0        OK
receding false escape      = 0        OK
rapid looming escape       = 3/3 = 100%  >= 95%   OK
injection_v                <= 0.8     OK
NaN                        = 0        OK
slow approach              characterized: 0%  <  rapid 100%   OK
abrupt onset false escape  = 0/3      OK (no false trigger even in combined)
```
slow approach is correctly CHARACTERIZED (0% < rapid 100%), not forced to 0 or 1.

## Observation (network, no tuning)
In the combined case, rapid_loom latency becomes 2 ticks on BOTH sides
(LC4-only alone showed L = 6 ticks, R = 2). Adding LPLC2 equalises the slow side:
this is the natural convergence of the two pathways onto DNp01 in the frozen
network, not something we tuned. This is the intended "difference arises from the
frozen network" form.

## 6A2 overall PASS
6A2a (characterization) + 6A2b-1 (transfer) + 6A2b-2/3/4 (LC4-only, LPLC2-only,
combined) all pass. The looming encoder is now characterised and its neural chain
validated end-to-end to the frozen escape readout, without body.

## Artifacts
- `tests/step6a2b4_combined.py`, `logs/step6a2/step6a2b4_combined.json`
