import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from flybrain import FlyBrain

brain = FlyBrain(device="cuda", data=config.FLYBRAIN_DATA)
loom = brain.cells(["LC4", "LPLC2"], side="L")

# warm-up (JIT / cuda context / cache)
for i in range(200):
    brain.step()

# timed, steady-state
N = 1000
t0 = time.perf_counter()
for i in range(N):
    if 200 <= i < 210:
        brain.step(inject=[(loom, 0.8)])
    else:
        brain.step()
elapsed = time.perf_counter() - t0

print("=== steady-state (warm) ===")
print(f"{N} steps: {elapsed:.3f} s")
print(f"avg: {elapsed/N*1000:.3f} ms/step")
print(f"realtime headroom: brain budget 20 ms/step -> {'PASS' if elapsed/N < 0.020 else 'FAIL'}")
print(f"simulated seconds: {N*brain.dt:.1f}")
print(f"speed vs realtime: {(N*brain.dt)/elapsed:.2f}x")
