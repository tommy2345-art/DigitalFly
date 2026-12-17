# Step 6A1a.2 — evidence-threshold diagnostic (result)

**Status: COMPLETE. No encoder / decoder / criterion changes. No body.**

## Purpose
Distinguish two hypotheses for the 6A1a low-evidence failure:
- (a) **evidence-limited detectability** (target too weak for the frozen readout), vs
- (b) **intrinsic lateralization instability** of the frozen MaleCNS -> V2 readout.

## Contrast has NO headroom (checked first)
Current target is pure black `(0,0,0)`. Rendered `contrast_score`:
black 0.506 (max) / gray25 0.340 / gray50 0.222 / gray75 0.126 / white 0.041.
=> already at MAXIMUM physical contrast. Per protocol we did NOT fabricate a
"2x contrast" condition; we swept **apparent SIZE** instead (one physical
variable only).

## Size levels (locked, from `scripts/archive/_probe_size_sweep.py`)
- S0 = 0.05 (current; low evidence, unilateral)
- S1 = 0.08 (max evidence while still cleanly unilateral)
- S2 = 0.10 (max evidence, beginning contralateral spill; still << gate full_hi=40)

NOTE: size > 0.10 the target spills into the contralateral eye and DESTROYS
laterality at core angles (e.g. at az=+20, leftness falls 1.00 -> 0.64). So this
is a **laterality-preserving** evidence sweep, and it shows evidence is not
"bigger is better" — there is an upper operating limit.

## Metric convention (locked)
- left target -> expected raw delta_pop < 0 ; right target -> expected > 0
- `q = 1 spike / (6 cells x 0.2 s) = 0.833 Hz/neuron` (200 ms WINDOW)
- `signed_margin_quanta = sign(expected) * delta_corr / q`

## Result — core angles (+-20/+-40), raw delta_pop sign, 3 seeds

| size | core raw sign ALL seeds | mean margin (quanta) @ +-20/+-40 | centre turn_cmd (1000/1001/1002) |
|------|-------------------------|----------------------------------|----------------------------------|
| S0 0.05 | **FAIL** (seed1001,1002 fail) | 1.67 - 3.67 | +0.074 / **-0.120** / +0.028 |
| S1 0.08 | **PASS 3/3** | 4.67 - 5.00 | 0.000 / 0.000 / -0.028 |
| S2 0.10 | **PASS 3/3** | 3.00 - 5.00 | 0.000 / 0.000 / -0.028 |

Margins grow monotonically from S0 (~2q weak) to S1 (~5q), and the centre
becomes quiet (S0 seed1001 gave a real -0.120 turn at the balanced condition;
S1/S2 reduce it to 0.000 and a sub-dead-zone -0.028 residual).

## Verdict (situation 1 of the pre-registered tree)
> The 6A1a failure is **evidence-limited detectability**, NOT a retinal laterality
> mapping error. The retina correctly encodes side (leftness = +-1.000) already at
> S0; the frozen MaleCNS->V2 readout simply lacks lateral margin at low evidence,
> and the matched-total reference subtraction amplified the quantisation error.

Consequences:
- 6A1a historical result **stays FAIL** (not rewritten).
- Proceed to **6A1b**, reframed as: determine the **V1 target encoder usable
  evidence operating envelope / detection threshold** (contrast/size/motion
  response curves), NOT a naive "laterality PASS".
- 6A1b MUST use an evidence level that preserves unilaterality (near S1=0.08),
  NOT maximal target size.

## Secondary diagnostic confirmed noise-amplifying
At S0, `lateral_component` flips sign more often than the RAW delta_pop, because
it subtracts two independently quantised neural measurements. `lateral_component`
is now a **secondary diagnostic only** (network bilateral-offset characterisation),
never the runtime laterality gate.

## Runtime-relevant chain (authoritative)
```
retina -> injection_v -> raw delta_pop -> per-instance baseline subtraction
      -> symmetric soft dead-zone -> frozen gain -> turn_cmd
```
Both chains (A runtime-relevant, B scientific diagnostic) are stored in the
result JSON.

## Layering fact (documented, not a failure)
**The retina knowing WHICH SIDE a target is on does NOT imply the frozen
MaleCNS+DN readout has enough information resolution to turn that visual
lateral difference into a stable motor-side signal.** This is not the failure
itself; it is the model's real perceptual-motor detectability limit being measured.

## Seed registry
Seeds 1000-1002 are now labelled `diagnostic/calibration` for the VISION encoder
and MUST NOT be used as the Step 6A3 vision-encoder hold-out. 6A3 must draw a
fresh, disjoint set.

## Artifacts
- `tests/step6a1a2_evidence_diagnostic.py`
- `logs/step6a1/step6a1a2_evidence_diagnostic.json`
- `scripts/archive/_probe_contrast_headroom.py`, `scripts/archive/_probe_size_sweep.py`
