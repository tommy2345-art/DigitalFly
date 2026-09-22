# Step 6B0 — Behavior Runtime V1.1 (startup lifecycle) hold-out

**Fresh unseen seeds 2100–2104. Result: `RUNTIME_V1.1 OVERALL_PASS = True`.**

## Ruling executed (user)
Do NOT retrofit the 6A3 harness with ad-hoc warm-up semantics. Open a **minimal,
system-level runtime v1.1** with a unified startup settle/arming phase, validate on
fresh seeds. Named `behavior_runtime_v1.1` (NOT `vision_encoder_v1.1`) because the
vision encoder did not change — the unresolved item was a downstream runtime lifecycle.

## Component freeze (vision separated from downstream runtime policy)
- `config/vision_encoder_v1.json`: **status=final_frozen, final_frozen=true.**
  - Target: nominal/laterality/envelope/centre/boundary PASS (the single nominal-high
    miss was a pre-holdout 4-dp serialization truncation of nominal_min/max, restored
    to full precision; holdout_data_used_to_select_new_value=false).
  - Looming: retinal transfer + neural causality PASS; the sole false-escape was
    proven at inj=0 to be a frozen-neural startup transient, not the encoder.

## New artifact: `behavior_runtime_v1.1`
One concept only:
```
START -> NEURAL_SETTLE (5 s) -> BASELINE_CALIBRATION (existing steering V2 warm-up) -> ACTIVE
```
- Single boolean `behavior_armed = (brain_tick >= 250)`, applied uniformly at the
  output stage to ALL motor outputs (escape, steering, forward, reverse).
- During settle: MaleCNS runs, decoders compute, events are logged; outputs NOT applied.
- MaleCNS / decoders NOT reset at the boundary (network settles naturally).
- Deliberately NOT added: LC4/LPLC2/DNp01-specific warm-ups, seed exceptions, onset
  filters, per-decoder warm-ups.
- 5 s chosen as a conservative default (existing stack already uses 5 s brain warm-up),
  NOT fitted to seed 2003's ~140 ms transient.
- Frozen deps unchanged: MaleCNS, escape_thresh(=0.2725), RATE_WINDOW_STEPS(=5),
  DNp01, LC4, LPLC2, vision_encoder_v1, steering_decoder_v2.

## Hold-out result (2100–2104)
```
STARTUP: 5 s settle -> 30 s zero-injection ACTIVE
  post-arm false escapes = 0 on 5/5 seeds        => PASS
LOOMING (combined production path, post-arm, latency from STIMULUS ONSET)
  static    L 0/5  R 0/5
  receding  L 0/5  R 0/5
  abrupt    L 0/5  R 0/5
  slow      L 0/5  R 0/5
  rapid     L 5/5  R 5/5   latency = 2 ticks (both sides)
  slow < rapid                                   => PASS
  inj <= 0.8                                     => PASS
  NaN = 0                                        => PASS
=> LOOMING_PRODUCTION_PATH_PASS = True
```
=> **behavior_runtime_v1.1 final_frozen (tag `step6b0-runtime-v1.1-frozen`).**

## Regression fixture
`tests/test_startup_settle_seed2003.py`: seed 2003 is no longer a hold-out but is a
permanent guard. Startup escape MAY occur during settle and is logged; post-arm 30 s
false escapes = 0. Removing the settle re-surfaces the problem in CI.
(Diagnostic note: under the natural runtime the 5-tick rate window is never cleared,
so the startup burst is diluted and already benign; the 6A3 looming harness's
`window.clear()` is what exposed the tick-2 escape.)

## Registry
- `vision_holdout.step6a3_encoder_holdout`: per-component accounting of 2000–2004 —
  target_encoder_v1 PASS, vision_envelope_v1 PASS, looming_encoder_v1 PASS,
  behavior_runtime_v1 FAIL_STARTUP_GATE, behavior_runtime_v1.1 INELIGIBLE.
- `behavior_runtime_holdout.step6b0_runtime_startup_holdout`: 2100–2104 CONSUMED_PASS.
- `closed_loop_holdout` 3000–3004: untouched (reserved for Step 6C).

## Step 6A COMPLETE
```
Vision Encoder V1              FINAL FROZEN
Steering Decoder V2            FINAL FROZEN
Behavior Runtime V1.1          FINAL FROZEN
Escape Decoder                 unchanged (frozen)
```
Next: **Step 6B — first true closed loop
(WORLD -> RETINA -> Vision Encoder V1 -> MaleCNS -> Steering V2 / Escape ->
Behavior Runtime V1.1 -> BODY -> WORLD).**
