"""Measure realtime factor at the CHOSEN decimation (10 -> 1 ms / 1000 Hz),
with the component breakdown, for the 5.5C freeze record.
"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, r"D:\DigitalFly\src")
import numpy as np
import config
from body_multirate import MultiRateBody

DEC = 10
body = MultiRateBody(decimation=DEC)
desc = body._command_to_descending({"forward": 0.6})

# warmup
for _ in range(300):
    body.step_with_descending(desc)

# full-path timing over 1 brain tick worth = 200 physics steps
NT = 20
timing = {"controller": [], "observation": [], "apply_physics": []}
body.reset(0)
t0 = time.perf_counter()
for _ in range(200 * NT):
    body.step_with_descending(desc, timing=timing)
wall = time.perf_counter() - t0
sim = 200 * NT * config.PHYSICS_DT
print(f"decimation={DEC} control_dt={body.control_dt*1000:.2f} ms ({1/body.control_dt:.0f} Hz)")
print(f"sim {sim:.2f}s wall {wall:.2f}s -> realtime {sim/wall:.3f}x")
per_tick = wall / NT * 1000
print(f"per-brain-tick ({NT} ticks averaged): {per_tick:.2f} ms")
for k, v in timing.items():
    a = np.asarray(v)
    print(f"  {k:14s} mean {a.mean():7.1f}us p95 {np.percentile(a,95):7.1f}us "
          f"p99 {np.percentile(a,99):7.1f}us  n={a.size}")
# brain tick of the brain itself
sys.path.insert(0, r"D:\DigitalFly\src")
out = {
    "decimation": DEC, "control_dt_ms": body.control_dt*1000, "control_hz": 1/body.control_dt,
    "realtime": sim/wall, "ms_per_brain_tick": per_tick,
    "component_us": {k: {"mean": float(np.asarray(v).mean()),
                         "p95": float(np.percentile(v,95)),
                         "p99": float(np.percentile(v,99))} for k,v in timing.items()},
}
Path(r"D:\DigitalFly\logs\perf55_chosen.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("saved -> D:\\DigitalFly\\logs\\perf55_chosen.json")
