# Step 6B — closed-loop integration: PREREGISTERED gates

Registered BEFORE running any 6B scenario. Frozen stack under test (no re-tuning allowed):
```
Vision Encoder V1        FINAL FROZEN
Steering Decoder V2      FINAL FROZEN
Behavior Runtime V1.1    FINAL FROZEN
Escape Decoder           FROZEN (unchanged)
MaleCNS dynamics         FROZEN
Body / controller stack  FROZEN
```
**Rule:** no change to vision encoder / steering gain / dead-zone / population / looming
transfer / escape threshold. If the loop fails, first locate integration / timing /
environment-mapping issues. Only open a new version if a frozen component provably
violates its validated assumptions in the new context.

**World position is ground truth / evaluation / plotting ONLY. The control chain must not
read `target_world_position`.** Otherwise it is not a retina-driven loop.

## Production cadence (fixed)
```
physics_dt     = 0.1 ms
controller_dt  = 1.0 ms   (decimation = 10)
brain_dt       = 20 ms
vision update  = 20 ms
steering update= 20 ms
```
Per brain-tick order (fixed):
```
1  read retina from CURRENT world/body state
2  Vision Encoder V1 -> sensory injection
3  injection -> MaleCNS
4  MaleCNS step
5  update steering / escape readout
6  Behavior Runtime checks armed/state
7  produce THIS brain tick's motor target
8  over the next 20 ms: controller (1 kHz) + physics (10 kHz)
9  world/body reaches next brain tick
10 repeat
```
Causality that MUST hold: `body moves -> NEXT retinal observation changes -> NEXT brain
tick responds`. Forbidden: same-tick future retina (implicit zero-delay feedback).

---

## 6B0 — closed-loop harness / timing sanity
Goal: timing alignment, NOT behavior. Run a few seconds.
Log timestamps: `sim_time, brain_tick, vision_frame_id, retina_ts, brain_in_ts,
brain_out_ts, motor_cmd_ts, physics_state_ts`.

**PASS (all must hold):**
- no timestamp inversion
- no duplicated vision frame
- no skipped brain tick
- no stale motor command beyond intended ZOH
- `behavior_armed` transition correct (250 ticks: False -> True)
- fall = 0
- NaN = 0

Also: confirm the encoder still reports a sane classification under the REAL body
geometry (the locomotion body settles at a different thorax height than the 6A vision
kinematic sim). Record `retinal_total_evidence` / `leftness` for a target inside the
calibrated nominal envelope. If the operating envelope is violated *purely due to body
height/geometry*, that is an integration finding (report; do NOT retune the encoder).

---

## 6B1 — target tracking closed loop
Environment: flat arena, one fly, one visual target, no obstacles/food/other channels.
Target kept as much as possible inside the validated retinal nominal envelope.
Five scenarios only:
```
A target initially LEFT
B target initially RIGHT
C target slowly moves LEFT -> RIGHT
D target slowly moves RIGHT -> LEFT
E target disappears
```
NOTE: the LC10a encoder is appearance-driven, not a continuous motion detector. Do NOT
preregister "static target -> sustained strong tracking". Focus on: target appears ->
retina detection -> correct INITIAL steering. Sustained tracking is tested with slowly
moving targets.

**Primary metrics (NOT final heading):**
1. retinal_error = retinal lateral evidence (leftness-derived).
2. corrective yaw sign vs retinal side.
3. error reduction: `|retinal_error|` shortly after onset vs 0.5-2.0 s later; median decreases.
4. stability: count zero-crossings of retinal_error and yaw sign reversals; avoid
   high-frequency oscillation / limit cycle.
5. per-tick operating-envelope status (nominal / low_evidence / spillover).

**PASS (locked):**
```
1 left/right initial target: corrective yaw sign 100% correct
2 moving target: retinal lateral error decreases overall
3 target crossing centre: steering sign follows retinal side; no sustained wrong direction
4 centre/balanced: turn command returns to baseline range
5 target disappearance: no sustained high-confidence steering
6 no fall
7 no NaN
```
NOT required: perfectly centred target or tracking error below a tiny angle (that would
force re-tuning frozen gains). V1 must show a NEGATIVE-FEEDBACK TENDENCY, not divergence.

**Biggest new risk = closed-loop oscillation** (200 ms rolling steering window = inherent
lag). If it occurs: quantify (period, amplitude, phase lag) BEFORE touching anything.
Mild overshoot = acceptable. Sustained limit cycle = 6B1 FAIL. Prefer fixing target
speed / environment dynamics / visual-update semantics over touching the frozen decoder.
Only if the frozen 200 ms window is provably unusable in closed loop -> open Steering V2.1.

---

## 6B2 — looming -> escape -> recovery closed loop
Only after 6B1 PASS. Add a looming object approaching along one eye's optical axis while
a target is tracked. Use the **combined** production path (LC4 + LPLC2). Do NOT re-test
LC4-only / LPLC2-only (done in 6A2). Test: can the EVENT pathway preempt continuous
steering while the body is really moving.

**Preregistered gates:**
```
before loom onset: normal steering operates
after rapid loom onset: escape triggers reliably
during escape: state = ESCAPE; steering cannot override the escape primitive
after escape: ESCAPE -> RECOVERY -> NORMAL (not stuck, not retriggered repeatedly)
after recovery: if target still present & in visual workspace, normal steering resumes
```
This is the first test that the state machine and the continuous controller coexist.

---

## After 6B PASS
Freeze closed-loop orchestration -> "DigitalFly V1 closed-loop prototype exists".
Then 6C on unseen seeds 3000-3004 (moving target / looming interruption / no-stim
baseline). 3000-3004 must remain untouched until then.


---

## 6B1 AMENDMENT #1  (appended 2026-09-22; original preregistration above is preserved, NOT overwritten)

Reason:
  Persistent static targets do not provide sustained input under the frozen
  appearance-change encoder. `appearance_change_score` responds to POSITIVE
  retinal-evidence increments (onset/appearance change); a held, unchanging
  retinal image does not produce sustained drive. This was falsified in the 6B1
  closed loop (held static target -> te=0.956 frame 1, te=0.000 frames 2-4).

Frozen model parameters changed:
  NONE.  (vision_encoder_v1, steering_decoder_v2, behavior_runtime_v1.1,
         motor_calibration all unchanged; config/vision_encoder_v1.json only
         gained a provenance note `semantic_correction_6b1`, numerical_change=NONE.)

Stage:
  6B1 is integration/development, NOT the 6C hold-out. Correcting WHAT the test
  measures, after the first smoke and BEFORE any formal A-E data, is allowed.
  It is written down here before the formal A-E run.

A/B interpretation (AMENDED):
  A / B are SHORT TARGET-ONSET CORRECTIVE-RESPONSE assays, not continuous tracking.
  Observe ~the first 0.5-1 s after target onset:
    target left  -> first meaningful turn command / yaw correction is LEFT
    target right -> first meaningful correction is RIGHT
    early retinal error decreases
    no spillover, no rapid-loom contamination, no false escape, no fall / NaN
  A/B do NOT require a static target to sustain steering for seconds.

C/D interpretation (unchanged in intent, CONFIRMED as the core closed-loop tracking):
  C/D (moving target, large-radius lateral arc at ~constant range; pre-set world
  trajectory; runtime still fully retina-driven) are the ONLY scenarios that test
  continuous closed-loop target tracking. SUSTAINED_OSCILLATION is judged ONLY here,
  and only when input is nominal AND sustained target evidence exists.

E interpretation (AMENDED):
  E = ACTIVE MOVING target (reuse the C/D arc) that then disappears.
  active steering -> target removed -> retinal evidence disappears -> turn command decays.
  (Do NOT use "static onset -> wait -> disappearance"; a static target's drive has
   already decayed, so there is little command left to test.)

Scenario placement:
  P1/P2 complete. Use the locked A/B placement (d=0.75 mm, bearing 30 deg,
  config/scenarios/step6b1_targets.json). Use the built C/D arc trajectory.
  Do ONE frozen-encoder preflight on the C/D arc (main tracking segment inside the
  nominal corridor, no high-evidence spillover, no rapid-loam) then LOCK it.
  No further placement optimization; no adjustment from behaviour results.

Formal PASS structure (boolean AND, no composite score):
  A_ONSET_LEFT_PASS
  B_ONSET_RIGHT_PASS
  C_L2R_TRACK_PASS
  D_R2L_TRACK_PASS
  E_DISAPPEAR_DECAY_PASS
  NO_FALSE_ESCAPE
  NO_FALL
  NO_NAN
  NO_SUSTAINED_OSCILLATION
  STEP6B1_PASS = A AND B AND C AND D AND E AND safety gates.

Note: the earlier static-smoke +/-1 leftness flip is NOT a 200 ms steering-loop
oscillation (the appearance-change gate was toggling the input itself). Real
oscillation must appear under valid/nominal retinal input with sustained evidence (C/D).

3000-3004 remain untouched (reserved for 6C).


---

## 6B1 AMENDMENT #2  (appended 2026-09-22; Amendments and original above preserved)

Reason:
  Natural forward locomotion (frozen MotorDecoder -> spontaneous forward drive)
  converts a persistent WORLD-STATIC target into an approach/looming stimulus
  after onset. Measured: fly advances ~0.75-1.1 mm/s (~0.02 mm/tick); ~0.88 mm
  drift in the first second. A world-static target therefore cannot be a
  sustained-input tracking stimulus.

A/B scope (AMENDED):
  300 ms (15 brain ticks at 20 ms) ONSET-RESPONSE integration assay.
  Target initialized ONCE at onset relative to the fly's REAL eye-midpoint +
  current heading (trial initialization, NOT runtime feedback control); world
  position then FIXED. Target removed at +0.30 s.
  Rationale from FROZEN time-scales, not from smoke results: vision/brain 20 ms;
  steering rolling window 200 ms; ~100 ms for the body to produce a measurable
  response.

A/B hard gates (AMENDED; no "must reduce error by X"):
  - initial retinal condition valid (nominal, correct side, |leftness|>=0.8)
  - first meaningful turn_cmd sign correct
  - integrated yaw over the first 300 ms has the correct sign
  - no high-evidence spillover during the scoring window
  - no rapid-loom contamination / no escape
  - no fall / NaN
  retinal_error is REPORTED for A/B but is NOT a hard threshold.

Continuous tracking / error-reduction / reacquisition / oscillation gates:
  C/D ONLY. (The A/B sign-flip seen in smoke may NOT be used to judge oscillation.)

Frozen component changes:
  NONE.

Placement policy (final): finite preregistered grid, size fixed 0.08, translation-aware
  300 ms corridor. If the ENTIRE finite grid has no valid point:
    record "static-world onset target has no valid 300 ms corridor under natural
    forward locomotion", demote A/B to a short directional-integration sanity check,
    and do NOT block C/D. Do not add coordinates / change size / tune radius to pass.

No option 3: forward drive / hold-station is NOT used (would change production behaviour stack).

---

## 6B1 AMENDMENT #2 ADDENDUM (baseline-refresh audit + one-shot reference semantics)

**Reason.** The A/B smoke showed the appearance-change baseline captured once early becomes stale as the walking fly's retinal scene drifts, so 'no target' reads te ~= 1.0. An audit was required to decide whether refreshing the baseline changes the REAL neural input or is diagnostic-only.

**Audit result.** In `src/vision/retinal_features.py`, `set_baseline()` sets `self.baseline`, which is used directly in `evidence = clip(baseline - luminance)`. It therefore DOES change the real neural input (`total_evidence`, `leftness`, `injection_v_L/R`). It is NOT diagnostic-only. Refreshing the baseline is therefore a **sensory episode initialization**, not a logging fix.

**Adopted runtime semantics (one-shot pre-stimulus reference).**

```
no target -> capture current retinal background/reference ONCE -> target assay -> target on
-> ACTIVE proceeds with NO further refresh.
```

- The single capture happens one tick before ACTIVE onset, with the target ABSENT.
- `refresh_during_active` is **FORBIDDEN**. Continuous background compensation (re-capturing the reference to follow the body during ACTIVE) would be a new adaptive vision algorithm and requires a future Vision/Sensory Runtime V2.
- Encoder **numerics unchanged**; this is a runtime initialization SEMANTIC only. The same one-shot semantic MUST be used by Step 6C.
- Config of record: `config/scenarios/step6b1_targets.json` -> `runtime_semantics` block.

**A/B final accounting (not a FAIL, not a PASS).**

```
A/B STATIC-WORLD TRACKING:
  NOT SUPPORTED / OUTSIDE V1 VALIDATED CLOSED-LOOP OPERATING CONDITIONS

A/B DIRECTIONAL ONSET SANITY:
  available as a non-blocking diagnostic
```

Reason: the frozen appearance-change target channel was calibrated under stationary-pose conditions; under natural forward locomotion a fixed world target does not remain within a robust nominal retinal corridor. This is an **identified capability boundary**. No frozen component was modified to compensate. A/B placement optimization STOPS here.

**C/D scope unchanged and now decisive.** Only C/D (target-only world-fixed arc; trajectory parameters frozen at onset from the real fly/eye pose; never re-planned from real-time fly position) may judge continuous tracking and `NO_SUSTAINED_OSCILLATION`. E keeps the active moving target then removal. Frozen changes: NONE. No option 3.
