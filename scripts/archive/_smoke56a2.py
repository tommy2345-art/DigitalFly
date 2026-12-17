import sys
sys.path.insert(0, r"D:\DigitalFly\src"); sys.path.insert(0, r"D:\DigitalFly\tests")
import step56a2_lowdrive as A
from brain import Brain
from sensors import SensorEncoder
from body_multirate import MultiRateBody
from motor import MotorDecoder
brain=Brain(seed=0); enc=SensorEncoder(brain); body=MultiRateBody(decimation=10); dec=MotorDecoder(brain)
print("LC10a_L idx n =", len(enc.idx.get("LC10a_L",[])))
tr=A.run_trial(brain,enc,body,dec,"L",0.30,0)
for k in ("injection_v","side","seed","lc10a_hz","dn_delta_mean","turn_cmd_main","delta_main","yaw_rate_main","yaw_rate_base","fall_count","nan_count","wall_s"):
    print(f"  {k:16s}= {tr[k]}")
