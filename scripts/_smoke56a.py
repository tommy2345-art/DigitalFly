import sys
sys.path.insert(0, r"D:\DigitalFly\src")
sys.path.insert(0, r"D:\DigitalFly\tests")
import numpy as np
import step56a_acquisition as A
from brain import Brain
from sensors import SensorEncoder
from body_multirate import MultiRateBody
from motor import MotorDecoder

brain = Brain(seed=0)
enc = SensorEncoder(brain)
body = MultiRateBody(decimation=10)
dec = MotorDecoder(brain)
print("LC10a_L n =", len(brain.sensory.get("LC10a_L", [])))
print("steer_L group n =", len(brain.group_index("steer_L")))
out, s = A.run_trial(brain, enc, body, dec, "L", 1.0, 0)
for k in ("neural_delta_base","neural_delta_main","turn_cmd_main","yaw_rate_main","curv_main","speed_main","esc_any","nan_count","fall_count","wall_s"):
    print(f"  {k:20s} = {s[k]}")
print("yaw_range:", float(np.ptp(out["yaw"])), "yaw_rate sample:", out["yaw_rate"][::200][:8])
print("x span:", float(out["x"][-1]-out["x"][0]), "y span:", float(out["y"][-1]-out["y"][0]))
