import sys, json
from pathlib import Path
ROOT = Path(r"D:\DigitalFly")
sys.path.insert(0, str(ROOT / "src"))
import config, numpy as np
from brain import Brain
from motor import MotorDecoder
from steering_v2 import V2SteeringDecoder

pop = json.loads((ROOT / "config" / "steering_population_v2.json").read_text(encoding="utf-8"))
dec_cfg = json.loads((ROOT / "config" / "steering_decoder_v2.json").read_text(encoding="utf-8"))
cal = config.load_motor_calibration()

def run(seed, v):
    brain = Brain(seed=seed)
    motor = MotorDecoder(brain, calibration=cal)
    v2 = V2SteeringDecoder(brain, motor, pop, dec_cfg)
    il = brain.sensory.get("LC10a_L"); ir = brain.sensory.get("LC10a_R")
    for _ in range(int(0.5 / config.BRAIN_DT)):
        v2.update(brain.step())
    v2.finalize_baseline()
    inj = [(il, v), (ir, v)] if v > 0 else None
    for _ in range(int(0.4 / config.BRAIN_DT)):
        v2.update(brain.step(inj))
    return v2.decode()["_diag"]

print("first call, seed1001 v=0.5 :", run(1001, 0.5))
print("after a seed1000 v=0.5 call:", run(1000, 0.5), " then seed1001 v=0.5:", run(1001, 0.5))
print("repeat seed1001 v=0.5 again :", run(1001, 0.5))
