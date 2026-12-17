"""6B1: measure natural forward drift over the pre-onset phase, target ABSENT.
Reads the existing smoke trace (no new sim) if present; else reports what's available."""
import json
from pathlib import Path
ROOT = Path(r"D:\DigitalFly")
tr = ROOT / "logs" / "step6b1" / "step6b1_full_trace_AB_1seeds.jsonl"
rows = [json.loads(l) for l in tr.read_text(encoding="utf-8").splitlines()]
A = [r for r in rows if r["trial"].startswith("A_")]
import numpy as np
p = np.array([r["fly_pos"] for r in A]); t = np.array([r["sim_time"] for r in A])
pres = [i for i, r in enumerate(A) if r["target_world"] is not None]
i0 = pres[0] if pres else 0
print(f"ACTIVE start t={t[0]:.2f} pos={np.round(p[0],3)}")
print(f"target onset  t={t[i0]:.2f} pos={np.round(p[i0],3)}  (drift before onset: dx={p[i0,0]-p[0,0]:+.3f} mm)")
# per-second forward speed over ACTIVE
for a in range(0, min(140, len(t)-20), 25):
    dt = t[a+25]-t[a]; d = (p[a+25,0]-p[a,0])/dt
    print(f"  t~{t[a]:.2f}: forward speed ~{d:.3f} mm/s")
print(f"total ACTIVE drift dx={p[-1,0]-p[0,0]:+.3f} mm over {t[-1]-t[0]:.2f} s")
