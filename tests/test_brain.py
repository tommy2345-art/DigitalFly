import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from flybrain import FlyBrain

brain = FlyBrain(device="cuda", data=config.FLYBRAIN_DATA)

loom = brain.cells(["LC4", "LPLC2"], side="L")
escape = brain.cells(["DNp01"], side="L")

print("loom neurons:", len(loom))
print("escape neurons:", len(escape))

t0 = time.perf_counter()

for i in range(500):
    if 50 <= i < 60:
        fired = brain.step(inject=[(loom, 0.8)])
    else:
        fired = brain.step()

elapsed = time.perf_counter() - t0

print("500 steps:", elapsed, "s")
print("avg:", elapsed / 500 * 1000, "ms/step")
print("simulation seconds:", 500 * brain.dt)
