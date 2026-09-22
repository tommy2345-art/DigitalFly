import json
from pathlib import Path
p = Path(r"D:\DigitalFly\config\seed_registry.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["vision"] = {
    "step6a1a_laterality": [1000],
    "step6a1a1_replication": [1000, 1001, 1002],
    "step6a1a2_evidence_diagnostic": [1000, 1001, 1002],
    "role": "diagnostic/calibration",
    "note": ("Seeds 1000-1002 were the consumed steering V2 holdout. They have now been "
             "used for VISION encoder parameter judgement (6A1a laterality, replication, "
             "evidence diagnostic). Therefore they are labelled diagnostic/calibration for "
             "the VISION encoder and MUST NOT be used as the Step 6A3 vision-encoder hold-out. "
             "Step 6A3 must draw a fresh, disjoint vision hold-out set.")
}
p.write_text(json.dumps(d, indent=2), encoding="utf-8")
print("patched")
print(json.dumps(d["vision"], indent=2))
