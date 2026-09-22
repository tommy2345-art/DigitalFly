"""Add the precise accounting lines to the runtime_semantics block in
config/scenarios/step6b1_targets.json (text insertion; preserves formatting)."""
from pathlib import Path
p = Path(r"D:\DigitalFly\config\scenarios\step6b1_targets.json")
raw = p.read_text(encoding="utf-8")
anchor = '    "frozen_numerics_changed": false,\n'
assert raw.count(anchor) == 1, raw.count(anchor)
add = (
    '    "accounting": "Vision Encoder V1 numerical model FINAL FROZEN; sensory reference '
    'lifecycle in 6B = one-shot pre-stimulus initialization; ACTIVE continuous refresh FORBIDDEN.",\n'
    '    "not_a_new_vision_version": "No Vision Encoder V1.1 is created: the numerical model is '
    'unchanged. This is 6B orchestration/runtime semantics only.",\n'
    '    "step6a3_scope_note": "Step 6A3 validated the numerical model under its own reference '
    'lifecycle; it did NOT validate this new one-shot pre-stimulus lifecycle. 6C must use the '
    'one-shot semantic exactly and must not claim 6A3 validated it.",\n'
)
new = raw.replace(anchor, anchor + add, 1)
p.write_text(new, encoding="utf-8")
import json
json.loads(new); print("json valid; bytes", len(raw), "->", len(new))
