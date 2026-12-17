import sys, numpy as np
sys.path.insert(0, r"D:\DigitalFly\src")
import config
from brain import Brain
from motor import MotorDecoder

WIN = 5
RUN_S = 30.0
b = Brain(seed=0)
BR = config.BRAIN_DT
n = int(RUN_S/BR)
sl = np.zeros(n); sr = np.zeros(n)
b.reset(seed=0)
Lidx = b.group_index("steer_L"); Ridx = b.group_index("steer_R")
for k in range(n):
    f = b.step(injections=[])
    sl[k] = np.isin(f, Lidx).sum()
    sr[k] = np.isin(f, Ridx).sum()
print(f"LC-> steer_L spikes over {RUN_S}s: total={sl.sum()} rate={sl.mean()/BR:.2f} Hz")
print(f"steer_R spikes over {RUN_S}s: total={sr.sum()} rate={sr.mean()/BR:.2f} Hz")
print(f"net R-L spikes = {sr.sum()-sl.sum()}")
# distribution of windowed counts (what decoder sees)
def roll(a, w):
    c = np.convolve(a, np.ones(w), 'valid')
    return c
for w in (5,10,20,50):
    cl = roll(sl,w); cr = roll(sr,w)
    d = (cr-cl)/w
    u,c = np.unique(np.round(d,3), return_counts=True)
    print(f"  win={w}: delta uniques={u[:6]}... frac_zero={ (np.round(d,3)==0).mean():.3f}")
