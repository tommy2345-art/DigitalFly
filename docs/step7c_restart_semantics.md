# Step 7C — restart / state recovery semantics (preregistered)

**Definition (V1 commitment):**

> **Recoverable restart.** Restore the mechanical/world configuration, then re-initialise the
> neural runtime and run the standard `NEURAL_SETTLE -> BASELINE_CALIBRATION -> ACTIVE`
> lifecycle safely.

V1 explicitly **does NOT** promise **bit-exact continuation** — i.e. saving all 166k membrane
states, spike/rate windows, decoder rolling windows, CPG phases, controller state, MuJoCo
state, RNG state and vision temporal state, then resuming spike-for-spike. That is out of scope.

## Saved state (minimum)

```
world/body configuration      (fly pose, joint qpos/qvel, ground/contact config)
qpos / qvel
environment state             (scenario geometry, any world objects)
relevant scenario state       (which phase, target/scenario config if any)
config/version hashes         (vision, steering, runtime, motor calibration)
seed / provenance
```

## Restore sequence

```
load saved state
  -> reconstruct world/body from it
  -> initialise MaleCNS / runtime fresh (new Brain(seed=...))
  -> 5 s NEURAL_SETTLE (outputs suppressed)
  -> baseline calibration + one-shot sensory reference initialization
  -> ACTIVE (natural locomotion)
```

This is the SAME frozen lifecycle used by 6B0/6C. No neural model, encoder, threshold or
decoder is changed.

## PASS criteria (no trajectory-equality requirement)

```
load succeeds
no NaN / Inf
no fatal fall
lifecycle correct  (disabled -> armed at the configured tick)
pipeline resumes   (retina -> encoder -> MaleCNS -> decoder -> runtime -> controller -> physics)
body/world continue operating  (positive displacement over the post-restore ACTIVE window)
```

**Explicitly NOT required:** identical pre- vs post-restart trajectory.

## Planned test

```
1. run ACTIVE for N s (natural locomotion) on deployment seed 4000
2. save state at a checkpoint (qpos/qvel + config hashes + seed + provenance)
3. tear down
4. reload + fresh runtime + lifecycle
5. run ACTIVE for M s
6. check PASS criteria above
```
