# Step 6A1b — V1 target-encoder retinal operating envelope (consolidated)

**Status: 6A1b-1/2/3 COMPLETE. No encoder/decoder/criterion/formula changes. No body.**
This document CHARACTERIZES the usable region. It does NOT yet freeze anything.

## Method
Three one-variable-at-a-time sweeps at the nominal anchor (size 0.08, black, radius
0.45, radial approach), angles -40 -20 0 +20 +40, seeds 1000/1001/1002.

Binding metrics (core angles +-20/+-40):
- `min_margin_quanta` over core  <- BINDING (median hides edge collapse)
- `min_abs_leftness` over core
- `core sign stable 3/3 seeds`
- centre `|turn_cmd|` quiet

## Retinal-domain envelope (core angles)

| condition | evidence [min,max] | min|leftness| | min margin (q) | med margin (q) |
|-----------|--------------------|--------------|----------------|----------------|
| size 0.05 | 0.431 - 0.584 | 1.000 | **-1.0** | 3.0 |
| size 0.06 | 0.625 - 0.837 | 1.000 | 2.0 | 4.0 |
| size 0.07 | 0.853 - 1.000 | 1.000 | 3.0 | 5.0 |
| **size 0.08** | **1.000 - 1.000** | **1.000** | **4.0** | **5.0** |
| size 0.09 | 1.000 - 1.048 | 0.909 | 3.0 | 5.0 |
| size 0.10 | 1.000 - 1.221 | **0.639** | 2.0 | 4.0 |
| size 0.11 | 1.000 - 1.582 | **0.264** | -0.0 | 3.5 |
| C1.00 (black) | 1.000 - 1.000 | 1.000 | 4.0 | 5.0 |
| C0.80 (rgb .2) | 0.776 - 1.000 | 1.000 | 3.0 | 5.0 |
| C0.60 (rgb .4) | 0.554 - 0.777 | 1.000 | **-0.0** | 4.5 |
| C0.40 (rgb .6) | 0.360 - 0.536 | 1.000 | **-0.0** | 3.5 |
| C0.20 (rgb .8) | 0.108 - 0.326 | 1.000 | -1.0 | 1.5 |
| static | 0.972 - 1.000 | 1.000 | 3.0 | 4.5 |
| v_slow (0.02/f) | 1.000 - 1.000 | 1.000 | 4.0 | 5.0 |
| v_med (0.05/f) | 1.000 - 1.638 | **0.221** | -2.0 | 4.0 |
| v_fast (0.10/f) | 0.652 - 1.256 | **0.363** | -5.0 | 1.5 |

## Three boundaries (all confirmed empirically)

```
LOW-EVIDENCE BOUNDARY
  size 0.05              (evidence ~0.43-0.58)
  contrast < rgb ~0.2-0.4 (evidence < ~0.78)
  -> core sign seed-unstable, margin near/below 0, centre turn drifts (0.12)
  -> frozen neural readout cannot keep lateral sign above its quantisation floor

NOMINAL OPERATING REGION  (calibration criterion: core sign 3/3, min margin >=3q,
                           |leftness| >= 0.8, centre quiet)
  size  0.06 - 0.09        (evidence ~0.63 - 1.05)
  contrast rgb 0.0 - 0.2   (evidence >= ~0.78)
  motion  0.00 - 0.02 /frame
  anchor: size 0.08 -> evidence 1.00, min margin 4q, med 5q, leftness 1.00

HIGH-EVIDENCE / SPILLOVER BOUNDARY
  size >= 0.10  (evidence >= ~1.0 with leftness falling to 0.64 then 0.26)
  motion >= 0.05/frame (cross-eye sweep; leftness falls to 0.22)
  -> target spills into the contralateral eye, leftness collapses,
     lateral specificity degrades (same mechanism family)
```

## Key structural facts recorded
1. **The usable region is BAND-PASS in size and in motion, and bounded below in
   contrast.** More evidence is NOT monotonically better.
2. **`leftness` is the cleanest boundary indicator.** It stays 1.00 through the
   nominal region and in the whole contrast sweep, and only falls at spillover
   (size >= 0.10, motion >= 0.05). The `|leftness| >= 0.8` calibration split
   separates nominal from spillover cleanly.
3. **The binding margin metric is the MINIMUM over core angles**, not the median
   (the median masks the +-40 edge collapse; e.g. contrast C0.60 median 4.5q but
   core sign already unstable).
4. **The current motion term is appearance-driven, not a motion detector.**
   `motion_score` saturates at 1 for a static target (the first appearance is a
   one-shot increase vs the empty baseline), so `target_score = contrast*gate*motion`
   behaves as `contrast*gate*1` in nominal conditions. Static targets are NOT
   invisible. This is a model-DESIGN question to settle at the end of 6A1b.

## Envelope must be expressed in RETINAL terms (not world size)
World size 0.08 is only the calibration CONDITION. The frozen envelope should be
stated as retinal ranges (evidence, leftness/monocular dominance, margin), because
world size at fixed distance != same apparent retinal area when distance changes
(relevant for Step 6B closed loop).

## Provisional retinal envelope (candidate, NOT frozen)
```
accept nominal when (core angles +-20/+-40):
  retinal total_evidence per visible eye >= ~0.8   (single-eye evidence at anchor = 1.0)
  min |leftness| over core angles      >= 0.8
  min signed_margin_quanta over core   >= 3   (prefer >= 4)
  centre |turn_cmd| within baseline-quiet range
and NOT in spillover:
  min |leftness| must not fall below 0.8 (i.e. no contralateral eye response)
```

## Artifacts
- Harness: `tests/step6a1b_harness.py`
- `tests/step6a1b1_size_sweep.py`, `tests/step6a1b2_contrast_sweep.py`,
  `tests/step6a1b3_motion_sweep.py`
- `logs/step6a1/step6a1b1_size_sweep.json`, `..._contrast_sweep.json`,
  `..._motion_sweep.json`
- Findings: `docs/step6a1b1_size_findings.md`, `docs/step6a1b2_contrast_findings.md`,
  `docs/step6a1b3_motion_findings.md`

## NOT done here (pending decision)
- Whether to change the `target_score` structure (motion term) so a static target
  is detected AND motion genuinely enhances (rather than an appearance-driven
  nominal identity). This is an ENCODER-STRUCTURE decision for the end of 6A1b.
- Freezing `config/vision_encoder_v1.json` (Step 6A3).
