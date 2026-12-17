import json, numpy as np, sys
sys.path.insert(0, r"D:\DigitalFly\src")
from brain import Brain
d = json.load(open(r"D:\DigitalFly\config\steering_population_v2.json", encoding="utf-8"))
# re-derive top responders per family by rerunning a quick probe (small)
print("kept cell_types:", d["cell_types"])
print("n_left,n_right:", d["n_left"], d["n_right"])

from sensors import SensorEncoder
b = Brain(seed=0); enc = SensorEncoder(b)
fb = b.brain
ct = fb.cell_type; sc = fb.superclass; side = fb.side
dn_idx = np.flatnonzero(np.char.find(sc.astype(str), "descending") >= 0)

def roc(pos, neg):
    allv = np.concatenate([pos, neg]); order = np.argsort(allv, kind="mergesort")
    ranks = np.empty_like(order, float); ranks[order] = np.arange(1, allv.size+1)
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sr = np.zeros(cnt.size); np.add.at(sr, inv, ranks); avg = (sr/cnt)[inv]
    rp = avg[:len(pos)].sum()
    return (rp - len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))

for fam, s in [("LC10a","L"),("LC10a","R")]:
    idx = enc.idx.get(f"{fam}_{s}")
    S = np.zeros((10, len(dn_idx))); B = np.zeros((10, len(dn_idx)))
    for tr in range(10):
        b.reset(seed=tr)
        for k in range(20):
            fired = b.step(injections=[(idx,1.0)] if 5<=k<10 else [])
            if 5<=k<10:
                h = np.isin(fired, dn_idx)
                if h.any(): S[tr]+=np.bincount(np.searchsorted(dn_idx,fired[h]),minlength=len(dn_idx))
        b.reset(seed=tr)
        for k in range(20):
            fired = b.step(injections=[])
            if 5<=k<10:
                h = np.isin(fired, dn_idx)
                if h.any(): B[tr]+=np.bincount(np.searchsorted(dn_idx,fired[h]),minlength=len(dn_idx))
    auc = np.array([roc(S[:,j],B[:,j]) for j in range(len(dn_idx))])
    top = np.argsort(-auc)[:8]
    print(f"\n{fam}_{s}: top DNs by AUC")
    for j in top:
        g = dn_idx[j]
        print(f"  idx={g} type={ct[g]!s:14s} side={side[g]} auc={auc[j]:.3f} stim_rate={S[:,j].mean():.3f} base={B[:,j].mean():.3f}")
    # is DNa02 in the responsive set?
    anchor = b.group_index("steer_L") if s=="L" else b.group_index("steer_R")
    for a in anchor:
        jj = np.where(dn_idx==a)[0]
        if jj.size: print(f"  DNa02 anchor idx={a} auc={auc[jj[0]]:.3f} stim_rate={S[:,jj[0]].mean():.3f} base={B[:,jj[0]].mean():.3f}")
        else: print(f"  DNa02 anchor idx={a} NOT in dn_idx")
