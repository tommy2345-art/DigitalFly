import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from brain import Brain
from motor import MotorDecoder
from body import Body
from steering_v2 import V2SteeringDecoder
CFG = Path(__file__).resolve().parent.parent / "config"
POP = json.loads((CFG/"steering_population_v2.json").read_text(encoding="utf-8"))
DEC = json.loads((CFG/"steering_decoder_v2.json").read_text(encoding="utf-8"))
CAL = json.loads(config.MOTOR_CALIBRATION_FILE.read_text(encoding="utf-8"))
brain = Brain(seed=0); motor = MotorDecoder(brain, calibration=CAL)
dec = V2SteeringDecoder(brain, motor, POP, DEC)
body = Body(); body.reset(seed=0)
idx = brain.sensory.get("LC10a_R")
for k in range(int(10/0.02)):
    dec.update(brain.step())
print("baseline_delta =", dec.finalize_baseline())
for k in range(int(2.0/0.02)):
    t=k*0.02
    inj=[(idx,0.8)] if 0.0<=t<2.0 else None
    dec.update(brain.step(inj))
    cmd=dec.decode()
    body.step_command(cmd)
    if k%25==0:
        p=body.get_thorax()
        print(f"k={k} turn={cmd['turn']:+.4f} dcorr={cmd['_diag']['delta_corr']:+.3f} pos=({p[0]:+.2f},{p[1]:+.2f},{p[2]:.2f})")
print("OK")
