import json
from pathlib import Path
p = Path(r"D:\DigitalFly\config\vision_encoder_v1.json")
raw = p.read_text(encoding="utf-8").replace("\r", "")
d = json.loads(raw)

d["status"] = "frozen_for_holdout"
d["final_frozen"] = False
d["freeze_note"] = ("6A1 (target) + 6A2 (looming) both characterised. Parameters locked; "
                    "6A3 hold-out (seeds 2000-2004) may only VALIDATE, never re-select. "
                    "Any change after seeing hold-out => vision_encoder_v1.1 + a fresh unseen set.")

d["target_encoder"]["kind"] = "appearance_driven_small_target_encoder"

d["looming_encoder"] = {
    "status": "implemented_frozen_for_holdout",
    "channel": "LC4 / LPLC2 (looming feature detectors) - SEPARATE from LC10a target",
    "area_measure": "responding-eye retinal dark area A(t) (ommatidia > dark_thresh)",
    "area_floor": 2.115,
    "area_floor_provenance": "step6a2b1: p99.5 of background/tiny-object apparent area",
    "expansion_rate_noise_floor_R0": 0.0,
    "R0_provenance": "step6a2b1: max(p99.5 static, p99.5 receding-positive) expansion rate; render deterministic -> 0",
    "rapid_reference_rate_R_hi": 38.5621,
    "R_hi_provenance": "step6a2b1: median over rapid trials of peak expansion rate",
    "transfer": "linear_clipped",
    "transfer_formula": "loom_strength = clip((expansion_rate - R0)/(R_hi - R0), 0, 1); injection_v = 0.8*loom_strength",
    "injection_v_cap": 0.8,
    "temporal_smoothing": False,
    "onset_confirmation_ticks": 1,
    "known_v1_property": "abrupt appearance onset yields a single high tick then zero; frozen escape readout does NOT false-trigger (6A2b-2/3/4: 0/3). No confirmation mechanism added in V1.",
    "combined_definition": "LC4 receives injection_v AND LPLC2 receives injection_v (equal per-pathway encoder output, NOT fixed-total 0.4+0.4 sharing)",
    "validated_chain": "6A2b-2 LC4-only, 6A2b-3 LPLC2-only, 6A2b-4 combined (calibration seeds 1000-1002; no body)"
}

p.write_text(json.dumps(d, indent=2, ensure_ascii=False).replace("\n", "\r\n"), encoding="utf-8")
print("status:", d["status"], "final_frozen:", d["final_frozen"])
print("looming status:", d["looming_encoder"]["status"])
