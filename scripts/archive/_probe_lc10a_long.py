import sys, numpy as np
sys.path.insert(0, r"D:\DigitalFly\src")
from brain import Brain
from sensors import SensorEncoder
b = Brain(seed=0); enc = SensorEncoder(b); fb = b.brain
ct = fb.cell_type; sc = fb.superclass
dn_idx = np.flatnonzero(np.char.find(sc.astype(str), "descending") >= 0)

def probe(fam, s, v, ntrials=20, total=60, stim_on=20, stim_len=10, seed0=5000):
    idx = enc.idx[f"{fam}_{s}"]
    S = np.zeros((ntrials, len(dn_idx))); B = np.zeros((ntrials, len(dn_idx)))
    for tr in range(ntrials):
        b.reset(seed=seed0+tr)
        for k in range(total):
            fired = b.step(injections=[(idx,v)] if stim_on<=k<stim_on+stim_len else [])
            if stim_on<=k: 
                h=np.isin(fired,dn_idx)
                if h.any(): S[tr]+=np.bincount(np.searchsorted(dn_idx,fired[h]),minlength=len(dn_idx))
        b.reset(seed=seed0+tr)
        for k in range(total):
            fired = b.step(injections=[])
            if stim_on<=k:
                h=np.isin(fired,dn_idx)
                if h.any(): B[tr]+=np.bincount(np.searchsorted(dn_idx,fired[h]),minlength=len(dn_idx))
    return S, B

def roc(pos, neg):
    allv=np.concatenate([pos,neg]); o=np.argsort(allv,kind="mergesort")
    r=np.empty_like(o,float); r[o]=np.arange(1,allv.size+1)
    _,inv,cnt=np.unique(allv,return_inverse=True,return_counts=True)
    sr=np.zeros(cnt.size); np.add.at(sr,inv,r); avg=(sr/cnt)[inv]
    rp=avg[:len(pos)].sum()
    return (rp-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))

print("Longer window (10 ticks=200ms), 20 trials, 40 recovery steps:")
for fam,s in [("LC10a","L"),("LC10a","R")]:
    S,B = probe(fam,s,1.0)
    auc = np.array([roc(S[:,j],B[:,j]) for j in range(len(dn_idx))])
    # count DNs with any stim response
    nresp = int((S.sum(0) > 0).sum()); nbase = int((B.sum(0) > 0).sum())
    print(f"  {fam}_{s}: DNs firing during stim={nresp}, during baseline={nbase}, #AUC>=0.75={int((auc>=0.75).sum())}")
    top=np.argsort(-auc)[:6]
    for j in top:
        g=dn_idx[j]
        print(f"     {str(ct[g]):12s} side={sc[g] and ''}{'LR'[0] if False else ''} {str(fb.side[g])} auc={auc[j]:.2f} stim_spikes={S[:,j].sum():.0f} base={B[:,j].sum():.0f}")
