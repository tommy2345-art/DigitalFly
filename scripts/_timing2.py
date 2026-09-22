import time, sys
from pathlib import Path
sys.path.insert(0, r"D:\DigitalFly\src")
import config
from body_multirate import MultiRateBody
cmd={"forward":0.5,"reverse":0.0,"turn":0.0,"escape":False}
for dec in (10,):
    b=MultiRateBody(decimation=dec); b.reset(seed=0)
    N=600
    t0=time.perf_counter()
    for _ in range(N):
        b.step_with_descending(b._command_to_descending(cmd))
    dt=time.perf_counter()-t0
    sim_s=N*config.PHYSICS_DT
    print(f"dec={dec}: {N} steps in {dt:.1f}s -> {sim_s/dt:.4f}x realtime; 1s sim = {dt/sim_s:.1f}s wall")
