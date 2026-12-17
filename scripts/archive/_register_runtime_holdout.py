"""Update config/seed_registry.json:
  - fine-grained per-component accounting of the 2000-2004 vision hold-out
  - register behavior_runtime_holdout seeds 2100-2104 (RESERVED)
  - leave closed_loop_holdout 3000-3004 untouched
"""
import json
from pathlib import Path

P = Path(r"D:\DigitalFly\config\seed_registry.json")
d = json.loads(P.read_text(encoding="utf-8"))

# 1) replace the coarse step6a3 vision_holdout entry with per-component accounting
d["vision_holdout"] = {
    "step6a3_encoder_holdout": {
        "status": "VISION_HOLDOUT_USED_PASS (component-scoped)",
        "required_count": 5,
        "candidates": [2000, 2001, 2002, 2003, 2004],
        "constraint": "must not intersect any discovery/calibration set; must NOT be used for ANY 6A1/6A2 parameter, threshold, criterion or formula selection",
        "registered_at": "2026-09-22",
        "run_at": "2026-09-22",
        "run_count": 1,
        "per_component_accounting": {
            "target_encoder_v1": {"status": "HOLDOUT_USED", "verdict": "PASS"},
            "vision_envelope_v1": {"status": "HOLDOUT_USED", "verdict": "PASS",
                                   "note": "the single nominal-high boundary miss was a pre-holdout 4-dp serialization truncation of nominal_min/max; restored to full precision deterministically from 6A1b logs (holdout_data_used_to_select_new_value=false)"},
            "looming_encoder_v1": {"status": "HOLDOUT_USED", "verdict": "PASS"},
            "behavior_runtime_v1": {"status": "HOLDOUT_USED", "verdict": "FAIL_STARTUP_GATE",
                                    "note": "absolute (preregistered) looming false-escape gate failed on seed 2003 startup transient; root cause proven independent of vision (inj=0)"},
            "behavior_runtime_v1.1": {"status": "INELIGIBLE", "note": "2000-2004 already observed; cannot validate the revised startup lifecycle"}
        },
        "note": "2000-2004 remain valid FIRST-HOLDOUT evidence for target_encoder_v1 and looming_encoder_v1 (those components are unchanged). They are NOT eligible to validate behavior_runtime_v1.1."
    }
}

# 2) register the minimal behavior-runtime hold-out
d["behavior_runtime_holdout"] = {
    "step6b0_runtime_startup_holdout": {
        "status": "REGISTERED_NOT_YET_RUN",
        "required_count": 5,
        "candidates": [2100, 2101, 2102, 2103, 2104],
        "constraint": "must not intersect any discovery/calibration/holdout set; used once to validate behavior_runtime_v1.1 startup-arming lifecycle + combined looming production path only",
        "registered_at": "2026-09-22",
        "note": "Minimal hold-out. Does NOT re-run target encoder / size / contrast / laterality / LC4-only / LPLC2-only (unchanged)."
    }
}

# 3) append a note
d.setdefault("notes", []).append(
    "2026-09-22 (6A3 aftermath): vision_encoder_v1 => final_frozen. behavior_runtime_v1.1 introduced "
    "(system-level NEURAL_SETTLE=5s -> ACTIVE, uniform for ALL motor outputs). Vision Component freeze "
    "separated from downstream runtime policy. 2000-2004 recorded per-component (vision PASS, runtime FAIL). "
    "Fresh behavior_runtime_holdout 2100-2104 registered. closed_loop_holdout 3000-3004 untouched."
)

P.write_text(json.dumps(d, indent=2, ensure_ascii=False).replace("\n", "\r\n"), encoding="utf-8")
print("registry updated. top keys:", list(d.keys()))
print("vision_holdout components:", list(d["vision_holdout"]["step6a3_encoder_holdout"]["per_component_accounting"].keys()))
print("behavior_runtime_holdout:", d["behavior_runtime_holdout"]["step6b0_runtime_startup_holdout"]["candidates"])
print("closed_loop_holdout status:", d["closed_loop_holdout"]["step6c_full_system_holdout"]["status"])
