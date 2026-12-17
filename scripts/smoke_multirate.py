import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import time
from body_multirate import MultiRateBody

for dec in [1, 20, 50]:
    b = MultiRateBody(decimation=dec)
    b.reset(0)
    desc = b._command_to_descending({'forward': 0.6})
    t0 = time.perf_counter()
    for i in range(3000):
        b.step_with_descending(desc)
    wall = time.perf_counter() - t0
    p = b.get_thorax()
    cpg = b.cpg_diagnostics()
    print("dec=%3d  control_dt=%.3f ms  steps=3000 (%.2f s sim)  wall=%.2f s" % (
        dec, b.control_dt * 1000, 3000 * b.physics_dt, wall))
    print("        thorax=(%+.3f,%+.3f,%.3f)  phase_LF=%.3f mag_LF=%.3f" % (
        p[0], p[1], p[2], cpg['phase_LF'], cpg['mag_LF']))
