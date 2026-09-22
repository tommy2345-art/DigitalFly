import sys, numpy as np
sys.path.insert(0, r"D:\DigitalFly\src")
from brain import Brain
b = Brain(seed=0)
fb = b.brain
# exact names used by the curated groups
for name in ["escape","backward","forward","punch","kick"]:
    L = b.group_index(f"{name}_L")
    print(f"{name}_L idx={L} types={[str(fb.cell_type[i]) for i in L]}")
print()
print("'DNg11' in 'DNg111' ?", "DNg11" in "DNg111")
print("DNg111 cells:", [str(fb.cell_type[i]) for i in np.flatnonzero(np.char.find(fb.cell_type.astype(str),'DNg111')>=0)][:5])
