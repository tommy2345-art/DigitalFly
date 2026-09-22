# DigitalFly V1.0 environment lock

_OS: Windows 10.0.26200 (x64) · Python 3.12.10 · GPU: CUDA (1 device) via CuPy 14.2.0_

## Package versions

```
python          3.12.10
numpy           2.5.3
scipy           1.18.1
mujoco          3.9.0
cupy-cuda12x    14.2.0
flygym          2.1.0
flybrain        0.1.0
```

## Frozen cadence

```
physics_dt          0.1 ms    (10 kHz)
controller_dt       1.0 ms    (1 kHz; decimation 10)
brain_dt            20 ms
vision / steering   20 ms
control_frequency_hz 1000
```

## Frozen component hashes (sha256_16)

```
vision_encoder_v1.json       0826c75e0b5d9f6c
steering_decoder_v2.json     ccf56fac1798fa8b
behavior_runtime_v1.1.json   60ebbecfeab23b04
motor_calibration.json       87623ce2a7e70132
```

## Environment variable

```
FLY_DATA = D:\DigitalFly\data\flybrain
```
