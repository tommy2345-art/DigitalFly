import json
from pathlib import Path
p = Path(r"D:\DigitalFly\config\seed_registry.json")
raw = p.read_text(encoding="utf-8")
d = json.loads(raw)

d["vision"] = {
    "vision_target_discovery/calibration": [1000, 1001, 1002],
    "step6a1a_laterality": [1000],
    "step6a1a1_replication": [1000, 1001, 1002],
    "step6a1a2_evidence_diagnostic": [1000, 1001, 1002],
    "step6a1b_operating_envelope": [1000, 1001, 1002],
    "role": "diagnostic/calibration",
    "note": "Seeds 1000-1002 were the consumed steering V2 holdout. Used for VISION encoder parameter judgement (6A1a/a1/a2 and 6A1b envelope). Labelled diagnostic/calibration for the VISION encoder; MUST NOT be used as the 6A3 vision-encoder hold-out."
}

d["vision_holdout"] = {
    "step6a3_encoder_holdout": {
        "status": "REGISTERED_NOT_YET_RUN",
        "required_count": 5,
        "candidates": [2000, 2001, 2002, 2003, 2004],
        "constraint": "must not intersect any discovery/calibration set; must NOT be used for ANY 6A1/6A2 parameter, threshold, criterion or formula selection",
        "registered_at": "2026-09-22",
        "note": "Registered now and HELD. Do NOT run until 6A1 (target) AND 6A2 (looming) are both characterised and vision params are locked into config/vision_encoder_v1.json (status=frozen_for_holdout)."
    }
}

d["closed_loop_holdout"] = {
    "step6c_full_system_holdout": {
        "status": "RESERVED_NOT_YET_RUN",
        "required_count": 5,
        "candidates": [3000, 3001, 3002, 3003, 3004],
        "constraint": "reserved for the FULL closed loop (retina -> encoder -> MaleCNS -> frozen decoder -> body -> world). MUST remain completely unseen by every prior and upcoming sub-step, including 6A3.",
        "registered_at": "2026-09-22",
        "note": "Reserved now so that whichever vision seeds 6A3 consumes are NOT reused here. Otherwise a later 6C 'unseen' claim would be contaminated."
    }
}

d["notes"] = list(d.get("notes", [])) + [
    "Vision hold-out 2000-2004 registered 2026-09-22 (not run). Closed-loop hold-out 3000-3004 reserved 2026-09-22 (not run)."
]

# preserve CRLF style
out = json.dumps(d, indent=2, ensure_ascii=False).replace("\n", "\r\n")
p.write_text(out, encoding="utf-8")
print("patched seed_registry.json")
print("vision_holdout candidates:", d["vision_holdout"]["step6a3_encoder_holdout"]["candidates"])
print("closed_loop_holdout candidates:", d["closed_loop_holdout"]["step6c_full_system_holdout"]["candidates"])
