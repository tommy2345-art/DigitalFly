import time, sys
from pathlib import Path
sys.path.insert(0, r"D:\DigitalFly\src")
import config
from body import Body
t0=time.perf_counter(); b=Body(); print("Body() init:", round(time.perf_counter()-t0,2),"s")
b.reset(seed=0)
cmd={"forward":0.5,"reverse":0.0,"turn":0.0,"escape":False}
t0=time.perf_counter()
for _ in range(500):  # 500 physics steps = 1 brain tick? check PHYSICS_STEPS_PER_BRAIN
    b.step_command(cmd)
dt=time.perf_counter()-t0
print("500 physics steps:", round(dt,3),"s  steps/sim-s:", round(500*config.PHYSICS_DT/dt,3),"x")
print("PHYSICS_STEPS_PER_BRAIN:", config.PHYSICS_STEPS_PER_BRAIN, "PHYSICS_DT:", config.PHYSICS_DT)
