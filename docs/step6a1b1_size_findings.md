# Step 6A1b-1 — size sweep: the retinal operating region is BAND-PASS

**Status: COMPLETE. No encoder/decoder/criterion changes. No body.**

## Design
- Fixed: pure black (max contrast), radius 0.45, identical approach motion.
- Varied: size ONLY.
- Sizes 0.05 0.06 0.07 0.08 0.09 0.10 0.11 ; angles -40 -20 0 +20 +40 ;
  seeds 1000/1001/1002 (diagnostic/calibration).
- S1 = 0.08 = provisional nominal calibration anchor.

## Result

| size | verdict | core sign 3/3 | median margin (q) | min abs leftness (core) | centre max turn |
|------|---------|---------------|-------------------|-------------------------|-----------------|
| 0.05 | below_low_evidence_boundary | NO  | 3.0 | 1.00 | 0.120 (NOT quiet) |
| 0.06 | nominal                     | YES | 4.0 | 1.00 | 0.028 |
| 0.07 | nominal                     | YES | 5.0 | 1.00 | 0.028 |
| **0.08** | **nominal**              | YES | **5.0** | 1.00 | 0.028 |
| 0.09 | nominal                     | YES | 5.0 | 0.91 | 0.028 |
| 0.10 | beyond_spillover_boundary   | YES | 4.0 | 0.64 | 0.028 |
| 0.11 | beyond_spillover_boundary   | NO  | 3.5 | 0.26 | 0.028 |

## Interpretation — three regions (exactly the predicted band-pass)

1. **LOW-EVIDENCE BOUNDARY (size = 0.05)**: core sign unstable across seeds,
   margin only ~3q, and centre turn = 0.120 (a real steering bias at the
   balanced condition). Target too weak for the frozen readout.
2. **NOMINAL OPERATING REGION (size 0.06 - 0.09)**: core sign 3/3 seeds,
   margin 4-5q (peak at 0.07-0.09), leftness 1.00 (drops to 0.91 only at 0.09),
   centre quiet (-0.009).
3. **SPILLOVER BOUNDARY (size >= 0.10)**: leftness collapses 1.00 -> 0.64 (0.10)
   -> 0.26 (0.11); the near eye saturates at inj=0.80 and extra evidence spills
   into the contralateral eye, destroying lateral specificity. At 0.11 the core
   sign also breaks.

Mechanism confirmed in per-eye detail: near-eye salience saturates quickly
(inj -> 0.80) while the far eye begins to respond once the target grows into its
field. So more evidence is NOT monotonically better.

## Boundary criterion validated
The proposed `|leftness| >= 0.8` split cleanly separates the nominal region
(0.06-0.09, leftness 1.00/0.91) from spillover (0.10+, leftness 0.64/0.26).
It is a CALIBRATION criterion, not a biological threshold.

## Anchor validation
S1 = 0.08 sits in the middle of the nominal region and AT the margin peak (5q).
The provisional nominal anchor choice is corroborated.

## Envelope must ultimately be expressed in RETINAL terms
World size = 0.08 is only the calibration CONDITION. The frozen encoder envelope
must be stated as retinal ranges (total_evidence, leftness/monocular dominance,
margin), because world size at a fixed distance is not the same apparent retinal
area when distance changes (relevant for Step 6B).

## Artifacts
- `tests/step6a1b_harness.py` (shared), `tests/step6a1b1_size_sweep.py`
- `logs/step6a1/step6a1b1_size_sweep.json`
