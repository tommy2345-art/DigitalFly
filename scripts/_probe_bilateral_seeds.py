import sys, json
from pathlib import Path
ROOT = Path(r"D:\DigitalFly")
sys.path.insert(0, str(ROOT / "src"))
import config
from brain import Brain
from motor import MotorDecoder
from steering_v2 import V2SteeringDecoder
import numpy as np

pop = json.loads((ROOT / "config" / "steering_population_v2.json").read_text(encoding="utf-8"))
dec_cfg = json.loads((ROOT / "config" / "steering_decoder_v2.json").read_text(encoding="utf-8"))
cal = config.load_motor_calibration()

print("bilateral equal injection -> delta_pop, by seed")
print("  v    | seed1000 seed1001 seed1002")
for injv in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.72, 0.8]:
    row = []
    for seed in (1000, 1001, 1002):
        brain = Brain(seed=seed)
        motor = MotorDecoder(brain, calibration=cal)
        v2 = V2SteeringDecoder(brain, motor, pop, dec_cfg)
        il = brain.sensory.get("LC10a_L"); ir = brain.sensory.get("LC10a_R")
        for _ in range(int(0.5 / config.BRAIN_DT)):
            v2.update(brain.step())
        v2.finalize_baseline()
        inj = [(il, injv), (ir, injv)] if injv > 0 and len(il) and len(ir) else None
        for _ in range(int(0.4 / config.BRAIN_DT)):
            v2.update(brain.step(inj))
        d = v2.decode()["_diag"]
        row.append(d["delta_pop"])
    print(f"  {injv:4.2f} | {row[0]:+8.4f} {row[1]:+8.4f} {row[2]:+8.4f}")
