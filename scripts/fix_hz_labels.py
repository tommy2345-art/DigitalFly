import json
from pathlib import Path

p = Path(r"D:\DigitalFly\logs\sweep55\_sweep_summary.json")
j = json.loads(p.read_text(encoding="utf-8"))
j["chosen_decimation"] = 10
j["chosen_control_dt_ms"] = 1.0
j["chosen_control_hz"] = 1000
j["chosen_note"] = ("single-seed 5.5B scan let dec=5 pass, but the 3-seed stable-metric "
                    "validation (5.5C) FAILED dec=5 (escape peak 16.7%) and PASSED dec=10. "
                    "Final chosen = dec10 / 1.0 ms / 1000 Hz. control_hz = 1/control_dt.")
j["scan_order"] = ("lowest frequency first (50->20->10->5); single-seed first PASS was "
                   "dec=5 but superseded by 3-seed stable validation")
p.write_text(json.dumps(j, indent=2), encoding="utf-8")
print("fixed:", p)
print("chosen_decimation =", j["chosen_decimation"])
print("chosen_control_hz =", j["chosen_control_hz"])

# also refresh the bundle copy
dst = Path(r"C:\Users\GHY\Desktop\DigitalFly_日志与数据\logs\sweep55")
dst.mkdir(parents=True, exist_ok=True)
(dst / "_sweep_summary.json").write_text(json.dumps(j, indent=2), encoding="utf-8")
chosen = json.loads((Path(r"D:\DigitalFly\logs\sweep55\_chosen.json")).read_text(encoding="utf-8"))
(dst / "_chosen.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
print("bundle updated:", dst)
