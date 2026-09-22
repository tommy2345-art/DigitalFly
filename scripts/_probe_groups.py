import sys, numpy as np
sys.path.insert(0, r"D:\DigitalFly\src")
import config
from brain import Brain
b = Brain(seed=0)
print("=== all group_* keys and sizes ===")
for k, v in sorted(b.groups.items()):
    print(f"  {k:20s} n={len(v)}")
print("\n=== cells containing 'steer'/'DN' in cell_type ===")
ct = b.cell_type
for name in sorted(set(ct[ct.astype(str).str.contains('DN', na=False)].tolist())):
    print("  ct:", name)
print("\nsuperclass present:", b.superclass is not None)
if b.superclass is not None:
    import collections
    print("superclasses:", collections.Counter(b.superclass.tolist()).most_common())
