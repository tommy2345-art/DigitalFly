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

# baseline + symmetric bilateral injection at several levels
for label, injv in [("none", 0.0), ("bilat_0.30", 0.30), ("bilat_0.72", 0.72), ("bilat_0.80", 0.80)]:
    brain = Brain(seed=1000)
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
    print(f"{label:10s} rateL={d['rateL']:+.4f} rateR={d['rateR']:+.4f} delta_pop={d['delta_pop']:+.4f} baseline={d['baseline']:+.4f} delta_corr={d['delta_corr']:+.4f}")
