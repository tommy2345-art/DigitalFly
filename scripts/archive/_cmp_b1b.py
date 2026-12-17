import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from brain import Brain
from sensors import SensorEncoder
CFG = Path(__file__).resolve().parent.parent / "config"
POP = json.loads((CFG/"steering_population_v2.json").read_text(encoding="utf-8"))
Lpop=np.array(POP["left_cells"]); Rpop=np.array(POP["right_cells"])
b=Brain(seed=0); enc=SensorEncoder(b); idx=enc.idx["LC10a_R"]
nL,nR=len(Lpop),len(Rpop)
def ramp(c,w):
    c=np.cumsum(c); o=np.empty_like(c,float); o[:]=np.nan
    o[w-1:]=(c[w-1:]-np.concatenate([[0.],c[:-w]]))/w; return o
# replicate B1b protocol exactly: PRE20 STIM10 POST20, seed formula
PRE,STIM,POST=20,10,20; TOT=PRE+STIM+POST
for v in [0.4,0.8]:
    sL=np.zeros(TOT); sR=np.zeros(TOT)
    b.reset(seed=(ord('R')*100000+int(v*100)*1000+0))
    for k in range(TOT):
        inj=[(idx,v)] if (v>0 and PRE<=k<PRE+STIM) else None
        f=b.step(inj)
        if len(f):
            sL[k]=np.isin(f,Lpop).sum(); sR[k]=np.isin(f,Rpop).sum()
    rL=ramp(sL,10)/nL/0.02/1.0; rR=ramp(sR,10)/nR/0.02
    # careful: B1b used ramp_rate = mean count/tick / BRAIN_DT / n  -> Hz
    rL2=ramp(sL,10)/(10)/0.02/nL
    w0,w1=PRE+5,PRE+STIM
    print(f"v={v}: spikes L={sL.sum()} R={sR.sum()}  mean rateL={np.nanmean(rL2[w0:w1]):.3f} rateR={np.nanmean(ramp(sR,10)/10/0.02/nR[w0:w1] if False else (ramp(sR,10)/10/0.02/nR)[w0:w1]):.3f}")
    print(f"   delta = {np.nanmean((ramp(sR,10)/10/0.02/nR)[w0:w1]) - np.nanmean(rL2[w0:w1]):.3f}")
