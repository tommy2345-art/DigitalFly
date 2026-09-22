"""6A2b-2 probe - confirm looming cell-type indices on the LOCAL flybrain install.

Uses the official interface `brain.cells([type], side=...)` (as brain.py already does).
No selection, no subsetting: the full returned cell-type population per side.
Checks: non-empty, L/R disjoint, LC4/LPLC2 disjoint. Records sample neuron ids.
Also prints group keys (escape group) so we know the frozen escape readout.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from brain import Brain

b = Brain(seed=1)
print("=== brain.sensory populations (via brain.cells([ct], side)) ===")
for k in sorted(b.sensory):
    n = len(b.sensory[k])
    ex = b.sensory[k][:6].tolist() if n else []
    print(f"  {k:14s} = {n:4d}  first_ids={ex}")

lc4_L, lc4_R = b.sensory["LC4_L"], b.sensory["LC4_R"]
lplc2_L, lplc2_R = b.sensory["LPLC2_L"], b.sensory["LPLC2_R"]
lc10a_L, lc10a_R = b.sensory.get("LC10a_L", np.array([])), b.sensory.get("LC10a_R", np.array([]))

assert len(lc4_L) > 0 and len(lc4_R) > 0, "LC4 population empty"
assert len(lplc2_L) > 0 and len(lplc2_R) > 0, "LPLC2 population empty"

def disjoint(a, c, label):
    inter = set(a.tolist()) & set(c.tolist())
    assert not inter, f"{label} overlap: {sorted(inter)[:10]}"
    print(f"  OK disjoint: {label} (0 shared)")

print("\n=== overlap checks ===")
disjoint(lc4_L, lc4_R, "LC4_L & LC4_R")
disjoint(lplc2_L, lplc2_R, "LPLC2_L & LPLC2_R")
disjoint(lc4_L, lplc2_L, "LC4_L & LPLC2_L")
disjoint(lc4_R, lplc2_R, "LC4_R & LPLC2_R")
disjoint(lc4_L, lplc2_R, "LC4_L & LPLC2_R")
disjoint(lc4_R, lplc2_L, "LC4_R & LPLC2_L")
if len(lc10a_L):
    disjoint(lc4_L, lc10a_L, "LC4_L & LC10a_L")

print("\n=== escape group (frozen readout) ===")
for k in sorted(b.groups):
    print(f"  group[{k:12s}] = {len(b.groups[k]):4d}")
print("\ncounts:", {"LC4_L":len(lc4_L), "LC4_R":len(lc4_R),
                    "LPLC2_L":len(lplc2_L), "LPLC2_R":len(lplc2_R),
                    "LC10a_L":len(lc10a_L), "LC10a_R":len(lc10a_R)})
