# Step 6A1a.1 — multi-seed laterality replication (diagnostic)

**Status: run complete, no encoder/decoder/criterion changes.**

## Provenance corrections (locked)
- The `0.833` quantum is `1 spike / (6 neurons x 0.2 s) = 0.833 Hz/neuron`.
  **0.2 s (200 ms) is the rolling WINDOW** (`window_ms=200`, `window_ticks=10`).
  **20 ms is the decoder UPDATE interval** (`update_ms=20`). Do NOT conflate them.
- The `bilateral_equal` reference in the main sweep was already MATCHED-TOTAL:
  `ref = 0.5 * (inj_L + inj_R)` (verified in `tests/step6a1_retinal_laterality.py` L120).
  It was never a fixed `v=0.5`. The earlier `v=0.5` 3-seed table is retained separately
  as a network bilateral-offset characterisation only.

## Design
- seeds 1000/1001/1002; azimuths −60 −40 −20 0 +20 +40 +60 (no ±10).
- Per (seed, az): retinal total_evidence, leftness, inj_L/inj_R,
  matched-total bilateral reference, raw delta_pop, reference delta_pop,
  lateral_component, DNa02 anchor.
- Encoder params, criterion, frozen decoder: UNCHANGED.

## Result — lateral_component by seed

```
 az  leftness    tot |   seed1000  seed1001  seed1002
-60    -1.000  0.387 |    +0.000    -0.833    +5.833
-40    -1.000  0.431 |    +3.333    -2.500    +4.167
-20    -1.000  0.578 |    +2.500    +0.000    +1.667
 +0    +0.002  1.795 |    -0.833    +0.833    +0.833
+20    +1.000  0.584 |    -7.500    -4.167    -4.167
+40    +1.000  0.431 |    -4.167    -4.167    +0.833
+60    +1.000  0.243 |    -4.167    -2.500    -2.500
```

## Result — RAW delta_pop by seed (no reference subtraction)

```
 az  expected      raw delta_pop (1000/1001/1002)     all seeds correct
-60  right(>0)     +1.667 +1.667 +4.167                YES (3/3)
-40  right(>0)     +3.333 +1.667 +2.500                YES (3/3)
-20  right(>0)     +3.333 +4.167 +2.500                YES (3/3)
 +0  centre(~0)    +1.667 -1.667 +0.833                NO  (seed1001 -1.667)
+20  left(<0)      -4.167 -0.833 -2.500                YES (3/3)
+40  left(<0)      -4.167 +0.000 +0.833                NO  (seed1001 0, seed1002 +1q)
+60  left(<0)      -1.667 +0.000 -1.667                NO  (seed1001 exactly 0)
```

## Diagnosis (three-way split, per pre-registered decision tree)

1. **Retina front-end is correct.** For every strong-lateral target the retinal
   `leftness` is exactly ±1.000 (seed-independent), total_evidence positive,
   injections well-formed and <= cap. The front end is NOT the failing layer.
2. **RAW population delta is signed correctly for the RIGHT side across all seeds
   (3/3 at −20/−40/−60) and for the LEFT side at +20 (3/3).** So the frozen
   network *does* preserve lateral sign at moderate evidence.
3. **The failure is at low-evidence / near-quantum operating points and is
   seed-dependent:**
   - left +40/+60: seed1001 collapses to exactly 0.000, seed1002 sits at +0.833
     (one quantum, wrong side).
   - centre az=0: seed1001 gives −1.667 (not quiet).
   - right −60 on seed1000 was 0.000 (now shown to be a seed-1000 artifact; the
     other seeds are correct there).

   The computed `lateral_component` additionally carries the reference's own
   quantum noise: the matched-total bilateral reference is itself often within
   one quantum of zero (e.g. seed1002 az=-40 ref_dp=-1.667), so subtracting it
   can flip a clean raw sign (+1.7) to a wrong-signed difference.

## Gate verdict (strict, per pre-registration)

Pre-registered rule: **if ±20/±40 show cross-seed sign failure, it is NOT an edge
case and 6A1a cannot pass.**

- ±20: left +20 passes (3/3), right −20 fails on seed1001 (lateral 0.000).
- ±40: right −40 fails on seed1001 (lateral −2.5); left +40 fails on seed1002 (lateral +0.833).

=> **6A1a does NOT pass the strict gate.** The failure is not confined to the
outermost edge (±60); it reaches the core angles (±40, ±20) on at least one seed.

## Interpretation (honest, no goalpost move)

This is **case 2** of the pre-registered decision tree, with a stronger caveat:

> The visual front-end detects the target correctly (retinal leftness ±1.000 at
> all strong angles, raw population sign correct on the right side 3/3 and on
> +20 3/3). BUT at the current V1 target strength the **frozen MaleCNS ->
> population readout does not reliably preserve lateral sign above its
> quantisation floor** at low-evidence operating points, and the failure is
> **seed-dependent**, so it is not confined to a single peripheral edge.

Implication: the periphery/low-evidence region is at the **V1 detectability
boundary**. Two consequences:
- The strength sweep (6A1b) MUST test this region explicitly (contrast/size
  sweeps at ±40/±60), rather than declaring "full-field laterality passed".
- We must NOT fix this by tweaking encoder params or the criterion. If a fix is
  warranted, the candidate layers are: (a) target strength / evidence level
  (a sweep parameter, not an encoder constant), or (b) accepting that the frozen
  population readout has a documented lateral-detection floor.

## Artifacts
- `tests/step6a1a1_replication.py`
- `logs/step6a1/step6a1a1_replication.json`
