import sys
sys.path.insert(0, r"D:\DigitalFly\src")
import numpy as np
from body_multirate import MultiRateBody
b = MultiRateBody(decimation=10)
sim = b.sim
print("sim methods with 'ori' or 'quat' or 'rot':")
for m in dir(sim):
    if any(s in m.lower() for s in ("ori","quat","rot","pose","xpos","xmat")):
        print("  ", m)
print("fly name:", b.name, " thorax_idx:", b.thorax_idx)
try:
    q = sim.get_body_orientations(b.name)
    print("get_body_orientations ->", np.asarray(q).shape)
    print(np.asarray(q)[b.thorax_idx])
except Exception as e:
    print("no get_body_orientations:", e)
