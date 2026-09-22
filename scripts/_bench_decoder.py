import time, json, numpy as np, sys
from pathlib import Path
ROOT = Path(r"D:\DigitalFly"); sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"tests"))
import config
from brain import Brain
from motor import MotorDecoder
from steering_v2 import V2SteeringDecoder
POP = json.loads((ROOT/"config/steering_population_v2.json").read_text(encoding="utf-8"))
DEC = json.loads((ROOT/"config/steering_decoder_v2.json").read_text(encoding="utf-8").replace("\r",""))
CAL = config.load_motor_calibration()
b = Brain(seed=4000); m = MotorDecoder(b, calibration=CAL); d = V2SteeringDecoder(b, m, POP, DEC)
fired = b.step()
# warmup
for _ in range(5):
    m.update(fired); c = d.decode()
N=300
t=time.perf_counter()
for _ in range(N):
    m.update(fired); c = d.decode()
dt=(time.perf_counter()-t)/N*1000
print(f"decoder.update+decode: {dt:.3f} ms/call")
t=time.perf_counter()
for _ in range(N):
    c = d.decode()
dt=(time.perf_counter()-t)/N*1000
print(f"decode alone: {dt:.3f} ms/call")
print("groups in decoder:", list(d.__dict__.keys()))
import inspect
from steering_v2 import V2SteeringDecoder as V
print(inspect.getsource(V.decode)[:1500])
