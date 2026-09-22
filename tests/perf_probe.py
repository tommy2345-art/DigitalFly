"""Perf probe: separate physics cost from controller glue cost.

The Step 4 run showed ~756 us/physics-step, vs 108 us in the bare body test.
This isolates which part dominates.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from body import Body
from flygym_demo.complex_terrain import HybridControllerObservation, apply_locomotion_action

b = Body()
desc = np.array([1.0, 1.0])
for _ in range(100):
    b.step_with_descending(desc)  # warm

# full path
t0 = time.perf_counter()
for _ in range(2000):
    b.step_with_descending(desc)
full = (time.perf_counter() - t0) / 2000 * 1e6

# split: observation building
t0 = time.perf_counter()
for _ in range(2000):
    obs = HybridControllerObservation.from_sim(b.sim, b.name)
obs_us = (time.perf_counter() - t0) / 2000 * 1e6

# split: controller.step
obs = HybridControllerObservation.from_sim(b.sim, b.name)
t0 = time.perf_counter()
for _ in range(2000):
    action = b.controller.step(desc, obs)
ctrl_us = (time.perf_counter() - t0) / 2000 * 1e6

# split: apply + sim.step
t0 = time.perf_counter()
for _ in range(2000):
    apply_locomotion_action(b.sim, b.name, action)
    b.sim.step()
step_us = (time.perf_counter() - t0) / 2000 * 1e6

print(f"full step_with_descending : {full:8.1f} us")
print(f"  observation.from_sim    : {obs_us:8.1f} us")
print(f"  controller.step         : {ctrl_us:8.1f} us")
print(f"  apply + sim.step        : {step_us:8.1f} us")
print(f"200 physics steps (=1 brain tick): {full*200/1000:.1f} ms")
