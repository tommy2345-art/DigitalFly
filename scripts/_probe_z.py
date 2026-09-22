import sys
sys.path.insert(0, r"D:\DigitalFly\src")
sys.path.insert(0, r"D:\DigitalFly\tests")
import numpy as np
import step56a_acquisition as A
from brain import Brain
from sensors import SensorEncoder
from body_multirate import MultiRateBody
from motor import MotorDecoder

brain = Brain(seed=0); enc = SensorEncoder(brain)
body = MultiRateBody(decimation=10); dec = MotorDecoder(brain)
out, s = A.run_trial(brain, enc, body, dec, "L", 1.0, 0)
z = out["z"]
below = np.where(z < 0.2)[0]
print("z min:", z.min(), "at t:", out["t"][z.argmin()])
print("samples below 0.2:", below[:20], "t:", out["t"][below[:20]])
print("first 12 z:", np.round(z[:12], 4))
print("z after 0.1s: min", z[out["t"]>0.1].min())
print("yaw range (rad):", np.ptp(out["yaw"]), "  yaw end:", out["yaw"][-1])
