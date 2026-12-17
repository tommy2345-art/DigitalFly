# DigitalFly V1.0

> **Archived.** This is the V1.0 README, retained for history. The current project
> overview is [`../../README.md`](../../README.md), and the full release record is
> under [`../release/`](../release/).

**MaleCNS-connectome-constrained embodied sensorimotor simulation platform with validated
controlled visual pathways and explicit natural-locomotion visual limitations.**

> 一个已经真正闭合 world→retina→MaleCNS→motor→body→world 回路的果蝇具身神经仿真平台；
> 小目标方向性和 looming 神经链在受控条件下得到验证，但 V1 的视觉前端尚不能可靠消除自然
> 行走产生的 self-motion / self-view。

## What V1 proves

```
world -> retina -> Vision Encoder V1 -> MaleCNS (166k+ neurons, GPU)
      -> frozen Steering Decoder V2 / escape -> Behavior Runtime v1.1
      -> 1 kHz controller -> 10 kHz MuJoCo physics -> body -> world   (closed loop)
```

Validated:
- deterministic startup lifecycle (`NEURAL_SETTLE -> ACTIVE`), one-shot pre-stimulus reference
- real compound-eye observations + real world→retina feedback
- connectome-constrained visual→DN propagation (LC10a directional; LC4/LPLC2 looming)
- validated escape state machine; natural locomotion
- final unseen system-integrity hold-out: **6C PASS** (seeds 3000–3004)
- 1-hour stability: no leak / no NaN / no degradation

## What V1 does NOT claim (see `docs/KNOWN_LIMITATIONS.md`)

- no robust continuous target tracking under natural locomotion
- no robust external-loom discrimination while freely walking
- not a biological digital twin / consciousness emulation

## Evidence chain

```
6A2  controlled retinal looming            PASS
6B1  continuous target tracking            CLOSED_WITH_CAPABILITY_BOUNDARY
6B2  natural-locomotion external looming   CLOSED_WITH_CAPABILITY_BOUNDARY
6C   final unseen system-integrity         PASS  (seeds 3000-3004 burned/sealed)
7A   performance profile                   PERFORMANCE LIMITATION (~0.25x realtime)
7B   10 min soak                           PASS
7B   1 hour soak                           PASS
7C   restart / state recovery              PASS  (recoverable restart)
```

## Frozen components (sha256_16)

```
vision_encoder_v1.json       0826c75e0b5d9f6c
steering_decoder_v2.json     ccf56fac1798fa8b
behavior_runtime_v1.1.json   60ebbecfeab23b04
motor_calibration.json       87623ce2a7e70132
```

## Docs

- `docs/KNOWN_LIMITATIONS.md`
- `docs/release/V1_RELEASE_FREEZE.md`
- `docs/release/env.lock.md`
- `docs/step6b_preregistered_gates.md`, `docs/step6b1_CD_capability_boundary.md`,
  `docs/step6b2_preregistered_gates.md`, `docs/step6b2_capability_boundary.md`
- `docs/step6c_final_holdout_preregistered.md`, `docs/step6c_final_holdout_result.md`
- `docs/step7a_performance_profile.md`, `docs/step7b_soak_10min.md`, `docs/step7b_soak_1h.md`,
  `docs/step7c_restart_semantics.md`

## Reproduction

See `docs/release/V1_RELEASE_FREEZE.md` (commands) and `docs/release/env.lock.md` (versions).
