# Step 6A2b-3 — LPLC2-only looming neural chain

**Status: COMPLETE. NO body. Calibration seeds 1000-1002.**
Identical protocol to 6A2b-2; ONLY the injected population changes to LPLC2.
Same loom_strength, same injection_v transfer, NO gain difference between
pathways (so any difference reflects the frozen network).

## Result

| condition | stim | escape | trigger ticks | peak LPLC2 fired/tick | loom_peak |
|-----------|------|--------|---------------|-----------------------|-----------|
| static        | L/R | 0/3 | none | 5 | 0.000 |
| receding      | L/R | 0/3 | none | 5 | 0.000 |
| slow_approach | L/R | 0/3 | none | 82 / 58 | 0.259 / 0.200 |
| rapid_loom    | L   | 3/3 | [7,6,7] | 96 | 1.000 |
| rapid_loom    | R   | 3/3 | [2,2,2] | 94 | 1.000 |
| abrupt_appear | L/R | 0/3 | none | 97 / 91 | 1.000 |

## Verdicts (mirror LC4-only)
- `rapid >> slow >> static/receding` holds: rapid 3/3 escape; slow 0; static/receding 0.
- **Abrupt onset does NOT false-trigger escape (0/3)** despite an onset spike of
  97/91 fired. => confirms again: no 2-tick confirmation / accumulator needed.
- LPLC2 populations are larger (94/91) than LC4 (71/55), so raw fired counts are
  higher at matched loom_strength; escape outcomes are the same.
- Same side latency pattern (rapid L ~6-7 ticks, R 2 ticks) from population size
  + frozen wiring; NO side-specific gain.

## Artifacts
- `tests/step6a2b3_lplc2_only.py`, `logs/step6a2/step6a2b3_lplc2_only.json`
