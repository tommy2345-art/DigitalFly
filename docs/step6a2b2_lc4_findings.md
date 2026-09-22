# Step 6A2b-2 — LC4-only looming neural chain

**Status: COMPLETE. NO body. Calibration seeds 1000-1002.**
Frozen: A_floor, R0, R_hi, transfer, injection_v cap 0.8, escape decoder, brain params.
No smoothing / no 2-tick confirmation / no gains introduced.

## Interface (verified once)
`brain.cells([type], side=...)` via `brain.sensory[...]` (config.SENSORY_CELL_TYPES
already lists LC4/LPLC2/LC10a). Populations:
  LC4_L=71, LC4_R=55 ; LPLC2_L=94, LPLC2_R=91 ; LC10a_L=135, LC10a_R=140.
L/R and LC4/LPLC2 index sets fully disjoint (asserted). No subsetting.
Escape readout = frozen `group["escape_L"]`/`group["escape_R"]` (1 neuron each),
decoded as a rate-threshold event (MotorDecoder, calibration unchanged).

## Chain per trial
retina (along the eye's own optical axis) -> A(t) -> loom_strength -> injection_v
-> **LC4 only (stimulated side)** -> MaleCNS -> escape_L/R -> escape flag.
Side convention (from 6A0, verified once): eye0/left(+Y) -> "L"; eye1/right(-Y) -> "R".

## Result

| condition | stim | escape | trigger ticks | peak LC4 fired/tick | loom_peak |
|-----------|------|--------|---------------|---------------------|-----------|
| static        | L/R | 0/3 | none | 2 | 0.000 |
| receding      | L/R | 0/3 | none | 2 | 0.000 |
| slow_approach | L/R | 0/3 | none | 63 / 41 | 0.259 / 0.200 |
| rapid_loom    | L   | 3/3 | [6,6,6] | 71 | 1.000 |
| rapid_loom    | R   | 3/3 | [2,2,2] | 56 | 1.000 |
| abrupt_appear | L/R | 0/3 | none | 72 / 56 | 1.000 |

## Verdicts
- `rapid >> slow >> static/receding` holds: rapid 3/3 escape, slow 0, static/receding 0.
- **Abrupt onset does NOT trigger a false escape (0/3)** despite producing an LC4
  spike (72/56 fired at the onset tick). => No new mechanism needed: no 2-tick
  confirmation, no temporal accumulator. V1's transient onset sensitivity is
  benign w.r.t. the frozen escape readout.
- Side convention correct both sides, no recalibration.
- static/receding show only ~2 fired/tick LC4 leakage, no escape.

## Recorded asymmetry (network, not a bug)
rapid_loom escape latency differs by side (L = 6 ticks, R = 2 ticks). This comes
from the different LC4_L (71) vs LC4_R (55) population sizes and the frozen
connectome wiring. Per the rule, NO side-specific gain is applied — this is the
intended "difference arises from the frozen neural network".

## Artifacts
- `tests/step6a2b2_probe_cells.py` (interface probe), `tests/step6a2b2_lc4_only.py`
- `logs/step6a2/step6a2b2_lc4_only.json`
