# Step 6A1 — retinal laterality: control design & a key finding

## Key finding (recorded before adjusting anything)

**Equal bilateral LC10a injection does NOT produce `delta_pop = 0`.**

Measured (deterministic, per seed; repeat at fixed seed is bit-identical):

| seed | v=0.5 bilateral-equal `delta_pop` |
|---|---|
| 1000 | +1.6667 |
| 1001 |  0.0000 |
| 1002 | +4.1667 |

The LC10a-L/R → V2 population pathway in the frozen network has a **per-seed
nonzero bilateral offset**. It is:
- **deterministic** (fixed seed → identical result across repeats and across
  process ordering; ruled out RNG pollution),
- **seed-specific** (0 / 1.67 / 4.17),
- **drive-level dependent** (the offset changes with injection magnitude; at
  0.80 both sides saturate and the offset collapses).

### Consequence for acceptance criteria

`delta_pop = 0` is **NOT** a valid reference for "bilaterally balanced". The
valid reference is the **measured bilateral-equal control at the same drive
level** (same discipline as the body-only zero-command control in Step 5.6C:
measure the neutral reference, don't assume it is zero).

The laterality PASS must therefore be expressed **differentially**:

```
left target:   delta_pop(target)  <  delta_pop(bilateral-equal @ same total evidence)
right target:  delta_pop(target)  >  delta_pop(bilateral-equal @ same total evidence)
```

i.e. the *lateral component* `L = delta_pop(target) - delta_pop(bilateral control)`
must be negative for left, positive for right.

### What we will NOT do

- We will NOT subtract a constant to force zero (that would hide a real network
  property and would be an unvalidated calibration on the wrong side of the
  frozen boundary).
- We will NOT change the frozen V2 decoder or the population readout.
- We will NOT add world-coordinate compensation in the encoder.

If this offset turns out to matter behaviourally, it belongs to a Step 6B/6.5
investigation of the network's bilateral symmetry — not to the visual encoder.

## Why this is a good outcome for 6A1

6A1's job is to prove the *visual front-end* carries the correct left/right
information into LC10a. The right way to test that is the differential above,
which is immune to the (frozen, pre-existing, non-visual) bilateral offset.
