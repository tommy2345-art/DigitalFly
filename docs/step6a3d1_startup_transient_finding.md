# 6A3-D1 — no-stimulation escape-baseline diagnostic (seed 2003)

**No parameter changed. No vision, no injection. 30 s (1500 brain ticks) per seed.**

## Result
| seed | baseline escapes (30 s, inj=0) | ticks |
|------|-------------------------------|-------|
| 2000 | 0 | — |
| 2001 | 0 | — |
| 2002 | 0 | — |
| 2003 | **1** | tick 2 (of the post-settle window) |
| 2004 | 0 | — |

**Classification = CASE I: deterministic STARTUP transient.**
- Single escape, then **silent for the remaining 1498 ticks (29.8 s)**.
- Bit-identical on repeat → deterministic, not random.

## Mechanism (pinned down exactly)
- `config.RATE_WINDOW_STEPS = 5`; escape rate = spike_count / 5.
- `calibration escape_thresh = 0.272484432325419`.
- On seed 2003 the frozen escape population emits a burst at startup: post-settle tick 2
  window contains 2 escape-neuron spikes → rate 0.3333 ≥ thresh → escape; next tick 1 spike
  → 0.2 < thresh → silent; recovers within ~7 ticks.

## Relation to production conventions (pre-existing, NOT invented now)
- `src/steering_v2.py`: frozen `warmup_ticks = 10 s` (baseline estimation window).
- `tests/step56b23_e2e.py`: **5 s brain-only warm-up** to set per-instance baseline.
- `tests/step56b1_baseline.py`: documented startup-calibration philosophy, `WARMUP_OPTIONS=[5,10,20] s`.
- 6A2b2/3/4 looming tests: `N_SETTLE = 0.5 s` only — and they ran on seeds **1000–1002**,
  which have **no startup burst**. So the short 0.5 s settle was never exercised against a
  seed with a startup transient until 6A3 seed 2003.

## Binding facts
1. The seed-2003 escape is **NOT** caused by the vision/looming encoder (inj=0).
2. It is **NOT** persistent spontaneous escape (Case II ruled out).
3. It is a **deterministic startup transient** of the frozen escape front-end on this seed.
4. A **5 s warm-up discard fully removes it** (verified: 0 escapes over the following 30 s).

## Consequence for the preregistered 6A3 looming gate
- Under the **preregistered absolute gate** (`static/receding/abrupt false escape = 0`,
  `rapid combined 5/5`), seed 2003's static/receding absolute false escape = **1 ≠ 0**.
- → **LOOMING_ABSOLUTE_FALSE_ESCAPE_GATE = UNRESOLVED / FAIL_UNDER_PREREGISTERED_GATE.**
- This is a prompt to resolve the **runtime warm-up semantics**, NOT to baseline-subtract it away.
