import numpy as np, sys, collections
sys.path.insert(0, r"D:\DigitalFly\src")
from brain import Brain
b = Brain(seed=0)
fb = b.brain
sc = fb.superclass
ct = fb.cell_type
side = fb.side
print("superclass dtype:", sc.dtype, " sample:", sc[:5])
print("\n=== superclass counts ===")
for k, v in collections.Counter(sc.tolist()).most_common():
    print(f"  {k:40s} {v}")
# descending neuron mask
dn_mask = np.char.find(sc.astype(str), "descending") >= 0
print("\n# descending neurons (superclass contains 'descending'):", int(dn_mask.sum()))
dn_idx = np.flatnonzero(dn_mask)
print("DN side counts:", collections.Counter(side[dn_idx].tolist()))
print("\n=== DN cell_type counts (top 40) ===")
for k, v in collections.Counter(ct[dn_idx].tolist()).most_common(40):
    print(f"  {k:16s} {v}")
print("\n# distinct DN cell_types:", len(set(ct[dn_idx].tolist())))
