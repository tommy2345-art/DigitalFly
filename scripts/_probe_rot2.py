import sys
sys.path.insert(0, r"D:\DigitalFly\src")
import numpy as np
from body_multirate import MultiRateBody
b = MultiRateBody(decimation=10)
R = np.asarray(b.sim.get_body_rotations(b.name))
print("rotations shape:", R.shape, "dtype", R.dtype)
print("thorax_idx:", b.thorax_idx, "n bodies:", R.shape[0] if R.ndim>1 else "?")
np.set_printoptions(precision=4, suppress=True)
if R.ndim == 3:
    print("thorax rot matrix:\n", R[b.thorax_idx])
elif R.ndim == 2:
    print("2d:", R.shape, "first row:", R[0])
