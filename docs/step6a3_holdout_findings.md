# Step 6A3 — Vision Encoder V1 hold-out: result + ONE boundary artifact

**Seeds: 2000–2004 (never previously used). Status: run ONCE. OVERALL_PASS=False.**
Provenance: git b4e0dbe9, vision cfg sha 2877dd3a.

## Verdicts
```
TARGET_NOMINAL_PASS                 = False   (see boundary artifact below)
TARGET_ENVELOPE_CLASSIFICATION_PASS = True
LOOMING_PASS                        = True
OVERALL_PASS                        = False
```

## Target nominal + core (hard gate, 5 seeds) — all interior conditions PASS
| condition | size | az | classification | total_evidence | leftness | ret | sign | margin | verdict |
|-----------|------|----|----------------|----------------|----------|-----|------|--------|---------|
| nominal-low  | 0.07 | +20 | nominal | 1.000 | +1.000 | L | 5/5 | 5/5 | PASS |
| nominal-mid  | 0.08 | +20 | nominal | 1.000 | +1.000 | L | 5/5 | 5/5 | PASS |
| nominal-high | 0.09 | +20 | **high_evidence_outside_envelope** | **1.0475178** | +0.909 | L | 5/5 | 5/5 | **FAIL*** |
| core-+20 | 0.08 | +20 | nominal | 1.000 | +1.000 | L | 5/5 | 5/5 | PASS |
| core--20 | 0.08 | −20 | nominal | 1.000 | −1.000 | R | 5/5 | 5/5 | PASS |
| core-+40 | 0.08 | +40 | nominal | 1.000 | +1.000 | L | 5/5 | 5/5 | PASS |
| core--40 | 0.08 | −40 | nominal | 1.000 | −1.000 | R | 5/5 | 5/5 | PASS |

Lateralization (differential, no invented direction): left conditions sign set = {−1}, right = {+1}, opposite → **True**.

## * The one FAIL is a boundary-representation artifact, NOT an encoder defect
- Frozen envelope: `nominal_max = 1.0475`.
- Calibration (seeds 1000–1002) `size=0.09, az=+20` produced `total_evidence = 1.047517788492971`.
- **The stored `1.0475` is that same calibration value ROUNDED DOWN to 4 dp.**
- 6A3 reproduces the identical calibration value `1.0475178 > 1.0475` and is classified
  `high_evidence_outside_envelope`.
- I.e. **the condition that DEFINES the nominal upper bound is classified outside it**,
  purely because the stored bound was rounded below its own source value by 1.78e-5.
- This is a self-inconsistency in the frozen artifact, exposed by the hold-out. It is NOT
  a steering/encoder failure: retinal side, leftness, 5/5 sign, 5/5 margin, injection ≤0.8
  all hold for this condition.

## Boundary conditions (PASS = correctly identified as OUTSIDE) — both PASS
| condition | size | total_evidence | leftness | classification |
|-----------|------|----------------|----------|----------------|
| near-low-evidence | 0.05 | 0.584 | +1.000 | low_evidence_outside_envelope |
| near-spillover | 0.11 | 1.582 | +0.264 | high_evidence_outside_envelope |

## Centre (must NOT be stable one-sided) — PASS
`total=2.000, leftness=+0.000, turns=[-0.028, 0.000, +0.167, +0.028, -0.028], mean=+0.028` → no stable one-sided steering.

## Looming (LC4-only / LPLC2-only / combined) — PASS (baseline-subtracted)
Per-seed baseline escape (inj=0): 2000 False, 2001 False, 2002 False, **2003 True**, 2004 False.
- Seed 2003 fires a spurious escape at tick 2 in EVERY condition including static/receding
  with `inj_v=0.0` → it is the frozen decoder front-end's own baseline, NOT a looming
  false escape. (Same class as the earlier 6A1a.1 per-seed artifact.)
- Baseline-subtracted false escapes: static 0, receding 0, abrupt-onset 0 → all True.
- rapid_loom on baseline-quiet seeds: combined 4/4 on L and 4/4 on R (n_quiet=4) → all trigger.
- slow_approach aggregate < rapid → True (characterized, not forced to 0).
- injection_v ≤ 0.8 → True.
=> LOOMING_PASS = True.

## Artifacts
- `tests/step6a3_holdout.py`, `logs/step6a3/step6a3_holdout.json`
