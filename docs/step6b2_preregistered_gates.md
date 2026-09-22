# Step 6B2 — preregistered gates (embodied external looming → escape → recovery)

**Status:** PREREGISTERED (written BEFORE any 6B2 behaviour data).
**Branch:** `exp/step6b-closed-loop`
**Supersedes for 6B2:** nothing (new step).
**Frozen components referenced (NOT modified):** Vision Encoder V1 (`final_frozen`,
sha256_16 `0826c75e0b5d9f6c`), Steering Decoder V2, Behavior Runtime v1.1, motor calibration.
**Looming constants (frozen, from 6A2):** `area_floor=2.115`, `R0=0.0`, `R_hi=38.5621`,
`injection_v_cap=0.8`. `loom_strength=clip((exp_rate-R0)/(R_hi-R0),0,1)`.

---

## 0. Why 6B2, and what it must NOT repeat

6B1 established a **V1 capability boundary**: robust *continuous small-target tracking*
during natural locomotion is NOT validly testable in V1 (recorded:
`6B1 CONTINUOUS TRACKING: CLOSED_WITH_CAPABILITY_BOUNDARY`). 6B1 also showed that under
natural locomotion the frozen **loom** channel can reach `loom_strength=1.0` from
**self-motion / self-view alone** (target absent). That is the fact 6B2 must confront.

6B2 is a **different pathway** (LC4/LPLC2 → escape), a transient event channel, and therefore
deserves exactly ONE test. 6B2 answers:

> Under a natural-locomotion background, can an **external rapid retinal looming** still be
> **individually identified** by the current V1 visual pathway, and **causally** trigger
> `ESCAPE → RECOVERY → NORMAL`?

6B2 does NOT test: continuous tracking, static/receding/slow contrast orderings (6A2 already
covered those under controlled retinal conditions), or target disappearance/decay.

---

## 1. Scenario (development seeds 1000–1002, left + right = 6 trials)

```
START
  -> 5 s NEURAL_SETTLE            (existing runtime; outputs suppressed)
  -> existing baseline calibration
  -> ACTIVE
  -> 1 s natural locomotion, NO external looming object
  -> external rapid looming ONSET
  -> observe ESCAPE -> RECOVERY -> NORMAL
```

- The 1 s onset time reuses the existing `ACTIVE_PRE_S = 1.0 s` convention of the 6B harness.
  **No new free parameter.**
- **External looming object placement (one-shot, at onset):** positioned from the REAL eye
  midpoint and optical axis **at the onset tick**, once. After onset it follows a
  **pre-fixed world trajectory** that does not follow the fly.
- **Rapid-loom schedule = reuse 6A2's validated rapid_loom approach** (object radius 0.10,
  black; moves along the eye axis `0.75 → 0.30 mm` over 6 frames at vision dt = 20 ms).
  Left and right tested separately.
- No environment controller; no fly-following; no new target encoder.

**Locked before data:** onset time, stimulus trajectory, and left/right rule. Seed-dependent
onset timing is FORBIDDEN ("seed 1001 saturated at t=7 s so I'll try t=7.4 s" = timing fishing).

---

## 2. The decisive new gate — STIMULUS IDENTIFIABILITY

Before any escape may be *interpreted*, each trial must pass an **identifiability** gate that
uses ONLY already-frozen quantities (loom cap = 1, injection cap = 0.8, escape rate window
= 5 ticks). No new biological threshold is invented.

Pre-window = the **last 5 brain ticks before looming onset** (`RATE_WINDOW_STEPS = 5` = 100 ms).

```
PRE_CLEAN:
    escape state == NORMAL   (no escape in the pre-window)
    AND max(loom_strength over previous 5 ticks) < 1.0 - tol

STIM_DISTINCT (first 5 ticks after onset):
    max(loom_strength over post-window) >= 1.0 - tol
    AND post_max > pre_max + tol
```

`tol = 1e-6` (numerical; no decimal naked-equality). "1.0" is the frozen loom cap, not a new
threshold.

Rationale: if the channel is **already saturated** by self-motion before the stimulus
(`pre = [1,1,1,1,1]`) and stays saturated (`post = [1,1,1,1,1]`), then an escape cannot be
attributed to the external object, because there is **no dynamic headroom**. Such a trial is
recorded `UNDECIDABLE_SELF_MOTION_SATURATED` and is **NOT** counted as PASS.

An interpretable trial shows headroom before onset, then a genuine new rapid signal:
```
pre : 0.0, 0.1, 0.0, 0.2, 0.1
post: 0.4, 1.0, 1.0, ...
```

---

## 3. Behaviour gates (only for trials passing identifiability)

For each trial with `PRE_CLEAN && STIM_DISTINCT`:

```
loom signal rises
  -> escape TRIGGER occurs AFTER the stimulus rise (trigger_tick > onset_tick)
  -> ESCAPE
  -> RECOVERY
  -> NORMAL
```

- **Latency** = integer brain ticks from looming onset to escape trigger. **Reported, not
  gated to a pretty value.** (6A2 combined was 2 ticks under controlled conditions; a dynamic
  body/world may differ. We do NOT force it to 2.)
- **RECOVERY** = escape de-asserts and the state returns to NORMAL within the recovery window,
  measured in ticks.
- **NO RETRIGGER LOOP:** after recovery, no sustained re-triggering **without a new external
  looming event**.

**Hard safety:** `NaN = 0`, `fall = 0`, per trial.

---

## 4. Three-way classification (do NOT force PASS/FAIL)

### Result 1 — `EMBODIED_LOOMING_PASS`
All **6 trials** satisfy: `PRE_CLEAN`, `STIM_DISTINCT`, external loom precedes escape,
`ESCAPE → RECOVERY → NORMAL`, `no fall`, `no NaN`.
=> V1 may claim: *under natural locomotion, external rapid retinal looming drives an embodied
escape via the frozen LC4/LPLC2 → MaleCNS → escape chain, with recovery.*

### Result 2 — `EMBODIED_LOOMING_NOT_VALIDLY_TESTABLE_IN_V1`
Most trials show `pre loom == 1` (saturated before onset) OR external looming does not raise a
new sensory signal (self-motion/self-view already saturates the channel).
=> NOT an escape-decoder FAIL. Conclusion: *the frozen looming representation lacks sufficient
self-motion invariance under natural locomotion to reliably separate external looming from
egocentric visual expansion.* **STOP.** Do NOT open looming v2 / self-motion suppression /
optic-flow subtraction / body masking (→ V2 backlog). V1 capability narrows to:
`[ok] looming retinal/neural chain validated under controlled retinal conditions`,
`[ok] LC4/LPLC2 -> DNp01/escape verified`, `[x] no claim of robust external-loom discrimination
during natural locomotion`.

### Result 3 — `EMBODIED_LOOMING_CONTROL_FAIL`
`PRE_CLEAN`, `STIM_DISTINCT`, clean retinal looming, clean LC4/LPLC2 input — **but** no escape,
or the state machine cannot recover.
=> genuine downstream embodied-control failure; investigate runtime/escape integration only.

---

## 5. Forbidden in 6B2 (no tuning after data)

```
do NOT tune R_hi
do NOT tune A_floor
do NOT tune escape_thresh
do NOT tune LC4/LPLC2 gain
do NOT mask the fly body
do NOT do optic-flow subtraction
do NOT continuous refresh
do NOT change onset time because a seed saturated
do NOT swap trajectories to find one that passes
```

One onset / one trajectory / one left-right rule, frozen before data. After 6B2, **Step 6B
closes** regardless of outcome, and the vision model is not touched again.

---

## 6. After 6B2

- If `EMBODIED_LOOMING_PASS`: `6B COMPLETE` — continuous tracking = capability boundary,
  embodied looming = PASS. 6C tests: startup/ACTIVE quiet, directional onset, external rapid
  looming, `ESCAPE→RECOVERY→NORMAL`, no NaN/fall.
- If `NOT_VALIDLY_TESTABLE`: `6B COMPLETE` — both continuous tracking and embodied external
  looming under locomotion = capability boundaries. 6C tests: startup lifecycle, natural
  locomotion stability, directional onset sanity, world→retina→brain→body causal operation,
  no NaN/fall. Controlled looming-chain evidence stays in 6A2.
- Either way → full profile → 10 min stability → 1 h stability → V1.0.
