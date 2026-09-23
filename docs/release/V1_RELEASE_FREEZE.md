# DigitalFly V1.0 — release freeze

_Status: scaffolding prepared; frozen only after 1 h soak PASS._

## Frozen release contents

```
Git release commit        (this freeze)
Git tag                   digitalfly-v1.0
environment/package       Python + flygym/flybrain/mujoco/cupy/numpy versions (see env.lock)
frozen config hashes      vision_encoder_v1 / steering_decoder_v2 / behavior_runtime_v1.1 / motor_calibration
seed registry             config/seed_registry.json (hold-outs consumed/sealed)
runtime semantics         one-shot pre-stimulus reference; single NEURAL_SETTLE -> ACTIVE
performance report        docs/step7a_performance_profile.md
10 min report             docs/step7b_soak_10min.md
1 h report                docs/step7b_soak_1h.md
restart report            logs/step7c/step7c_restart.json (+ docs/step7c_restart_semantics.md)
known limitations         docs/KNOWN_LIMITATIONS.md
reproduction command      see below
```

## Frozen component hashes (sha256_16)

```
vision_encoder_v1.json       0826c75e0b5d9f6c
steering_decoder_v2.json     ccf56fac1798fa8b
behavior_runtime_v1.1.json   60ebbecfeab23b04
motor_calibration.json       87623ce2a7e70132
```

## Reproduction commands

```powershell
$env:FLY_DATA="D:\DigitalFly\data\flybrain"

# system-integrity hold-out (seeds 3000-3004; already consumed) — reproduce only
.\.venv\Scripts\python.exe tests\step6c_final_holdout.py

# performance profile
.\.venv\Scripts\python.exe tests\step7a_performance_profile.py

# soak (10 min / 60 min)
$env:STEP7B_MINUTES="10"; .\.venv\Scripts\python.exe tests\step7b_soak.py

# restart/recovery
.\.venv\Scripts\python.exe tests\step7c_restart.py
```

## Evidence chain (all frozen)

```
6A2  Controlled retinal looming:                      PASS
6B1  Continuous target tracking:                      CLOSED_WITH_CAPABILITY_BOUNDARY
6B2  Natural-locomotion external looming:             CLOSED_WITH_CAPABILITY_BOUNDARY
6C   Final unseen system-integrity hold-out:          PASS (seeds 3000-3004 burned/sealed)
7A   Full-system performance profile:                 PERFORMANCE LIMITATION (~0.25x)
7B   10 min soak:                                      PASS
7B   1 h soak:                                         PASS
7C   Restart / state recovery:                         PASS
```

## Deployment acceptance (all PASS)

```
7A performance profile    PERFORMANCE LIMITATION (~0.25x realtime; documented, non-blocking)
7B 10-min soak            PASS (nan=0; RAM/VRAM bounded; RTF ratio 0.867)
7B 1-hour soak            PASS (nan=0; RAM/VRAM flat; RTF ratio 0.95; no leak/accumulation)
7C restart/recovery       PASS (recoverable restart; not bit-exact continuation)
```

## Positioning (see KNOWN_LIMITATIONS.md)

> MaleCNS-connectome-constrained embodied sensorimotor simulation platform with validated
> controlled visual pathways and explicit natural-locomotion visual limitations.
> Not a completed digital-fly behaviour model; not a biological digital twin.
