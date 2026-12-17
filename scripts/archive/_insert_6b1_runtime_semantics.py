"""Targeted TEXT insertion of a runtime_semantics block into
config/scenarios/step6b1_targets.json, immediately BEFORE the '"envelope"' key.
Preserves all existing formatting/ordering (no json round-trip)."""
from pathlib import Path
p = Path(r"D:\DigitalFly\config\scenarios\step6b1_targets.json")
raw = p.read_text(encoding="utf-8")
anchor = '  "envelope": {'
assert raw.count(anchor) == 1, f"anchor count = {raw.count(anchor)}"
block = (
    '  "runtime_semantics": {\n'
    '    "reference_initialization": "one_shot_pre_stimulus",\n'
    '    "reference_definition": "Immediately before target onset (one tick before ACTIVE onset, target ABSENT), the Vision Encoder appearance-change baseline (set_baseline) is captured ONCE from the current retinal luminance. No target is present at capture time.",\n'
    '    "refresh_during_active": "FORBIDDEN",\n'
    '    "audit": "set_baseline feeds evidence = clip(baseline - luminance) and therefore DOES change the real neural input (total_evidence, leftness, injection_v_L/R). It is NOT diagnostic-only.",\n'
    '    "episode_semantics": "no-target -> capture current retinal background ONCE -> target assay -> no refresh while ACTIVE.",\n'
    '    "forbidden": "Continuous background compensation (re-capturing the reference to follow the body during ACTIVE) would be a new adaptive vision algorithm and requires a future Vision/Sensory Runtime V2.",\n'
    '    "frozen_numerics_changed": false,\n'
    '    "reuse_in_step6c": "the same one-shot pre-stimulus reference semantic MUST be used by Step 6C"\n'
    '  },\n'
)
new = raw.replace(anchor, block + anchor, 1)
p.write_text(new, encoding="utf-8")
print("inserted; bytes", len(raw), "->", len(new))
import json
json.loads(new)  # validate
print("json valid")
