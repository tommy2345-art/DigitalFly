# DigitalFly V1 — KNOWN LIMITATIONS

_Defines what V1 does and does not claim. Read alongside the release tag._

## 1. Target channel is appearance-change driven
The frozen Vision Encoder V1 target channel responds to **onsets / appearance changes** of a
small high-contrast object. **Robust continuous target tracking under natural locomotion is
not validated.** Static or slowly-varying target geometry fails to sustain reliable directional
drive; continuous tracking was classified `TRACKING_NOT_VALIDLY_TESTABLE_IN_V1`
(= `CLOSED_WITH_CAPABILITY_BOUNDARY`). This is a capability boundary of the frozen V1 visual
front-end, not a steering/decoder failure.

## 2. Looming channel lacks self-motion / self-view invariance
The frozen LC4/LPLC2 looming channel is validated under **controlled retinal conditions** (6A2).
Under **free walking**, self-motion / self-view saturates the channel
(`loom_max = 1.0`, ~472–493 spontaneous escapes per 30 s, retinal OOE ≈ 46%).
**Robust external-loom discrimination during natural locomotion is not validated**
(`EMBODIED_LOOMING_NOT_VALIDLY_TESTABLE_IN_V1`, `CLOSED_WITH_CAPABILITY_BOUNDARY`).
Not an escape-decoder failure: where the stimulus had headroom (2/6 trials), onset raised the
loom signal and escape fired causally, then recovered.

## 3. Modeling assumptions
MaleCNS dynamics, sensory encoding and motor decoding are **modeling assumptions**. This is
**not** a full biological digital twin and **not** a consciousness emulation. It is a
connectome-constrained embodied sensorimotor simulation platform.

---

## Positioning

> **V1 = MaleCNS-connectome-constrained embodied sensorimotor simulation platform with validated
> controlled visual pathways and explicit natural-locomotion visual limitations.**

中文：
> 一个已经真正闭合 world→retina→MaleCNS→motor→body→world 回路的果蝇具身神经仿真平台；
> 小目标方向性和 looming 神经链在受控条件下得到验证，但 V1 的视觉前端尚不能可靠消除自然
> 行走产生的 self-motion / self-view。

### What V1 does claim (validated)
```
[ok] 166k+ MaleCNS network runtime
[ok] GPU brain simulation
[ok] FlyGym/MuJoCo embodied body
[ok] real compound-eye observations
[ok] real world->retina feedback
[ok] connectome-constrained visual->DN propagation
[ok] frozen steering decoder
[ok] validated LC10a directional (onset) pathway
[ok] validated LC4/LPLC2 looming pathway (controlled retinal conditions)
[ok] validated escape state machine
[ok] natural locomotion
[ok] deterministic startup lifecycle (NEURAL_SETTLE -> ACTIVE)
[ok] explicit operating-envelope telemetry
[ok] final unseen system-integrity hold-out (6C PASS, seeds 3000-3004)
```

### What V1 does NOT claim  ->  Vision V2 topics
```
[ ] ego-motion-invariant visual perception
[ ] robust continuous target tracking
[ ] robust external looming discrimination while freely walking
```
