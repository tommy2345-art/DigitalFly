# Step 6C — final unseen system-integrity hold-out (preregistered)

**Status:** PREREGISTERED (written + committed BEFORE any 3000–3004 data).
**Branch:** `exp/step6b-closed-loop`
**Seeds:** `3000, 3001, 3002, 3003, 3004` — reserved untouched since Steps 56x. **Burned once.**
**Nature:** final unseen **system-integrity** hold-out — NOT a new behavioural capability assay.

---

## 0. What 6C is, and what it deliberately is NOT

6C is the last unseen test that the frozen V1 stack is a **correct, causal, numerically stable
embodied system**, on five seeds that have never influenced any decision.

6C is **not** another behaviour exploration. The evidence structure is now FROZEN:

```
Controlled retinal looming:            6A2  PASS
Natural-locomotion external looming:   6B2  CLOSED_WITH_CAPABILITY_BOUNDARY
Continuous target tracking:            6B1  CLOSED_WITH_CAPABILITY_BOUNDARY (NOT_VALIDLY_TESTABLE_IN_V1)
```

Therefore 6C does **NOT** test:
- continuous target tracking,
- external looming discrimination,
- self-motion saturation / identifiability,
- anything that would require the fly's vision to be ego-motion-invariant.

**A "directional onset" assay is NOT promoted to a hard gate.** A/B already concluded:
`STATIC-WORLD TRACKING: OUTSIDE V1 VALIDATED CLOSED-LOOP OPERATING CONDITIONS`. Designing a
brand-new embodied directional-onset hard assay for the first time ON the hold-out would mean
first-validating a new protocol on unseen seeds — unclean. It is kept as a **non-blocking
diagnostic** only.

Also **NOT** a fail condition: **spontaneous escape during natural locomotion.** 6B2 proved the
frozen V1 can self-generate looming/escape from self-motion/self-view while walking. Requiring
`escape_count == 0` in 6C would test a capability we already know V1 lacks. So escape count is
**recorded**, never gated.

---

## 1. Scenario (per seed)

```
START
  -> NEURAL_SETTLE (5 s; outputs suppressed)
  -> BASELINE_CALIBRATION
  -> ACTIVE
  -> 30 s natural locomotion, NO external object, NO injected stimulus
```

30 s is the 6C hold-out length. Longer (10 min / 1 h) is deployment stability, later — not 6C.
Single system-level lifecycle only; **no per-pathway startup hot-fix**.

Fixed cadence (locked): `physics_dt=0.1 ms`, `controller_dt=1.0 ms` (decimation 10),
`brain_dt=20 ms`, vision/steering 20 ms.

---

## 2. HARD GATES (all must be True; `STEP6C_PASS = AND of all`)

No composite score. Boolean AND only.

### G1. FROZEN_ASSET_INTEGRITY (checked BEFORE running any seed)
Automatically hash-compared against the frozen values; any mismatch -> **abort, do not run**:

```
vision_encoder_v1.json      sha256_16 == 0826c75e0b5d9f6c
steering_decoder_v2.json    sha256_16 == ccf56fac1798fa8b
behavior_runtime_v1.1.json  sha256_16 == 60ebbecfeab23b04
motor_calibration.json      sha256_16 == (frozen; captured at prereg)
scenario/runtime config     locked (status final_frozen / locked)
registry: seeds 3000-3004   status RESERVED_NOT_YET_RUN
```

### G2. STARTUP_LIFECYCLE (per seed)
```
behavior_armed is False for every tick < startup_settle_ticks
behavior_armed becomes True exactly at the configured transition tick
MaleCNS: NOT reset at the settle boundary        (no brain.reset after settle)
decoder rolling window: NOT manually cleared      (no window.clear)
one-shot sensory reference initialization: executed exactly once, pre-stimulus (target absent)
ACTIVE continuous refresh count == 0
```
This is the production semantics already frozen and validated fresh in 6B0; 6C re-validates it
on 5 unseen seeds.

### G3. NATURAL_LOCOMOTION_STABILITY (per seed, over 30 s ACTIVE)
```
NaN count == 0  AND  Inf count == 0
physics fatal error count == 0
catastrophic fall count == 0                 (thorax_z never < FALL_Z = 0.2 for a sustained interval)
simulation time strictly monotonic           (no timing inversion)
runtime state machine always in {NEURAL_SETTLE, ACTIVE}, valid
body/world actually advance                   (thorax displacement over the run > 0)
```
`escape_count > 0` is **allowed** and only recorded.

### G4. PIPELINE_CAUSAL_INTEGRITY (per seed)
Every stage of every brain tick is **finite and causal**:
```
retina -> Vision Encoder -> MaleCNS -> decoder -> runtime -> controller -> physics
```
- all intermediate arrays finite (no NaN/Inf anywhere),
- vision frame timestamps strictly causal (no future/same-time read),
- no duplicated or stale vision frame beyond the designed cadence,
- no illegal state (decoder/runtime outputs within declared ranges).

Leak-check with a per-stage finite scan.

### G5. NO_NAN   (global; subsumed by G3/G4 but declared explicitly)
### G6. NO_FATAL_FALL  (global; subsumed by G3 but declared explicitly)

---

## 3. NON-BLOCKING DIAGNOSTICS (recorded, never gate)

```
spontaneous_escape_count          (and the list of escape ticks)
self_motion_loom_activity         (loom_strength distribution while walking, object absent)
directional_onset_causal_sign     (see below)
retinal_ooe_fraction              (fraction of ACTIVE ticks outside the frozen nominal envelope)
```

### Directional onset causal diagnostic (diagnostic ONLY)
If run at all, record the EARLIEST interpretable causal chain and report — do not gate:
```
world target appears
  -> retina side
  -> LC10a injection side
  -> steering population sign
  -> turn_cmd sign
  -> (optional) initial yaw impulse
```
Report shape:
```
interpretable k/5 ; correct sign among interpretable k/k ; (5-k)/5 OOE -> unscored
```
NO requirement of 300 ms nominal persistence, no retinal-error reduction, no continuous body
tracking, and **no placement tuning because a seed is OOE**.

---

## 4. FORBIDDEN

```
no new behaviour gating on the hold-out
no placement/trajectory/onset tuning
no using 3000-3004 for any selection, ever
no modifying frozen components
no composite score
no re-labelling burned seeds as hold-out
```

---

## 5. Declaration if 6C PASSES

If `STEP6C_PASS`:
- seeds 3000–3004 are **burned / sealed**, V1 behaviour work ends.
- proceed to deployment acceptance: full-system performance profile -> 10 min run -> 1 h run
  -> restart/state recovery -> **DigitalFly V1.0 FREEZE.**

### V1 naming (evidence-honest)
V1 is NOT "a DigitalFly that does visual target tracking and natural looming avoidance."
Correct positioning:

> **MaleCNS-connectome-constrained embodied sensorimotor simulation platform with validated
> controlled visual pathways and explicit natural-locomotion visual limitations.**

中文：
> 一个已经真正闭合 world→retina→MaleCNS→motor→body→world 回路的果蝇具身神经仿真平台；
> 小目标方向性和 looming 神经链在受控条件下得到验证，但 V1 的视觉前端尚不能可靠消除自然
> 行走产生的 self-motion / self-view。

Has:
```
[ok] 166k+ MaleCNS network runtime
[ok] GPU brain simulation
[ok] FlyGym/MuJoCo embodied body
[ok] real compound-eye observations
[ok] real world->retina feedback
[ok] connectome-constrained visual->DN propagation
[ok] frozen steering decoder
[ok] validated LC10a directional pathway
[ok] validated LC4/LPLC2 looming pathway
[ok] validated escape state machine
[ok] natural locomotion
[ok] deterministic startup lifecycle
[ok] explicit operating-envelope telemetry
```
Missing (these define **Vision V2**, not done now):
```
[ ] ego-motion-invariant visual perception
[ ] robust continuous target tracking
[ ] robust external looming discrimination while freely walking
```
