import sys, numpy as np
sys.path.insert(0, r"D:\DigitalFly\src")
import config
from brain import Brain
from motor import MotorDecoder
b = Brain(seed=0); dec = MotorDecoder(b); b.reset(seed=0); dec.window.clear()
print("RATE_WINDOW_STEPS =", config.RATE_WINDOW_STEPS)
print("steer_L group idx:", b.group_index("steer_L"), " steer_R:", b.group_index("steer_R"))
print("len steer_L:", len(b.group_index("steer_L")), " len steer_R:", len(b.group_index("steer_R")))
d = []
for k in range(200):
    f = b.step(injections=[])
    dec.update(f)
    d.append(dec._rate("steer_R") - dec._rate("steer_L"))
d = np.array(d)
print("unique delta values:", np.unique(np.round(d,4)))
print("counts:", {float(v): int((np.round(d,4)==v).sum()) for v in np.unique(np.round(d,4))})
print("steer_L rate sample:", [round(float(dec._rate('steer_L')),3) for _ in range(1)])

