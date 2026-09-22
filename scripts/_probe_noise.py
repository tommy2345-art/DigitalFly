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

# Is the bilateral imbalance reproducible for a FIXED seed (=> systematic)
# or does it vary run-to-run (=> stochastic spiking noise)?
v = 0.5
print(f"bilateral equal injection v={v}, seed 1001, 6 repeats:")
for rep in range(6):
    brain = Brain(seed=1001)
    motor = MotorDecoder(brain, calibration=cal)
    v2 = V2SteeringDecoder(brain, motor, pop, dec_cfg)
    il = brain.sensory.get("LC10a_L"); ir = brain.sensory.get("LC10a_R")
    for _ in range(int(0.5 / config.BRAIN_DT)):
        v2.update(brain.step())
    v2.finalize_baseline()
    inj = [(il, v), (ir, v)]
    for _ in range(int(0.4 / config.BRAIN_DT)):
        v2.update(brain.step(inj))
    d = v2.decode()["_diag"]
    print(f"  rep{rep}: rateL={d['rateL']:+.4f} rateR={d['rateR']:+.4f} delta_pop={d['delta_pop']:+.4f}")
