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
