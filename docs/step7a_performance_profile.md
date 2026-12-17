# Step 7A — full-system performance profile

**Date:** 2026-09-22 · **Seeds:** 4000–4002 (deployment/timing only) · **Frozen stack unchanged.**

## Verdict

```
realtime_factor ≈ 0.25×  (clean attribution)
classification: PERFORMANCE LIMITATION (< 0.8× 原定 V1 target)
```

This does **NOT** block V1. No single unnecessary stage dominates; the cost is the mandated
frozen cadence itself. No model-semantic change is proposed (brain dt / vision cadence /
physics dt / controller frequency all stay frozen).

## Method note (timing discipline)

Two measurements were made:

1. **`tests/step7a_performance_profile.py`** — 8 per-stage timers per tick, CUDA-synced around
   `brain.step`. Reported RTF ≈ **0.12×**. This fragments measured regions (8 timer boundaries
   per 20 ms tick) so work overlaps across boundaries and stages get mis-attributed
   (`decoder_runtime` inflated to ~45 ms, `controller` to ~62 ms).
2. **`scripts/archive/_bench_stages.py`** — a single flat per-tick pass with coarse stage timers
   (authoritative). Reported RTF ≈ **0.25×**; stable across repeats.

The clean measurement is authoritative: **`decoder` is 5.6 ms, not 45 ms**
(`dec.update`+`decode`+`rt.apply` is pure host numpy; a standalone microbench = 0.057 ms).
The profiler's inflation is a measurement artifact, **not** a stack cost.

## Authoritative per-20 ms brain-tick breakdown (clean, N≈60, seed 4000)

| stage | ms / tick | share |
|-------|-----------|-------|
| vision_render (retina readout, `get_ommatidia_readouts`) | 7.1 | 8.8% |
| vision_features (RetinalFeatureExtractor + TargetEncoder) | 0.2 | 0.2% |
| MaleCNS (`brain.step`, GPU, CUDA-synced) | 15.1 | 18.8% |
| decoder_runtime (MotorDecoder + SteeringV2 + Runtime) | 5.6 | 7.0% |
| controller_read (`HybridControllerObservation.from_sim`) | 6.1 | 7.5% |
| controller_step (`HybridTurningController.step`, ×10/tick) | 15.9 | 19.7% |
| apply_locomotion (×200/tick) | 1.7 | 2.1% |
| **physics (`sim.step()`, ×200/tick)** | **28.9** | **35.9%** |
| logging | 0.01 | 0.0% |
| **TOTAL** | **80.6** | **100%** |

`TOTAL / BRAIN_DT = 80.6 / 20 → realtime_factor ≈ 0.248`.

## Resource peaks

| | value |
|---|---|
| RAM peak | ~1.28 GB |
| VRAM peak | ~1.55 GB |
| init wall | ~1.5 s |
| startup (settle 5 s + baseline) wall | ~30–38 s (≈0.15× realtime) |

## Interpretation

- **Physics** (`sim.step()` × 200 per tick @ 10 kHz) is the single largest cost (~36%).
- **Controller** (`HybridTurningController.step` × 10 per tick @ 1 kHz) + its sim readout ≈ 27%.
- **MaleCNS** GPU brain ≈ 19%.
- Vision (render + features) ≈ 9%.
- Decoder/runtime ≈ 7%.

Every one of these is a **frozen cadence** (10 kHz physics, 1 kHz controller, 20 ms brain,
20 ms vision). There is **no clearly-redundant stage** to remove. `>= 0.8×` is not reached and
`>= 1.0×` is far off, but this is a resource-budget reality, not a defect.

**Action:** record as a documented performance limitation. No model-semantic change. A future
optimization (physics/C-controller batching, GPU physics) is out of scope for V1 freeze and
would not change the recorded model semantics.

## Judgement (per directive)

```
>= 1.0x realtime             -> not achieved
>= 0.8x V1 performance target -> not achieved
<  0.8x                      -> PERFORMANCE LIMITATION (recorded)
```
Not auto-blocking. Proceed to 10 min soak.
