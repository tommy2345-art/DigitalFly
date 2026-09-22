import json
p = r"D:\DigitalFly\config\vision_encoder_v1.json"
raw = open(p, "rb").read().decode("utf-8")
assert raw.endswith('"\r\r\n}'), repr(raw[-10:])
NL = "\r\r\n"
block = (
    ",\r\r\n"
    '  "semantic_correction_6b1": {\r\r\n'
    '    "step": "6B1 integration",\r\r\n'
    '    "date": "2026-09-22",\r\r\n'
    '    "component": "retina.appearance_change_score (LC10a target channel input)",\r\r\n'
    '    "numerical_change": "NONE",\r\r\n'
    '    "was": "appearance_change_score saturates at 1 for a static target (6A1b wording; true only for the FIRST onset frame)",\r\r\n'
    '    "now": "appearance_change_score responds to POSITIVE retinal-evidence increments. A newly appearing static target produces an onset response; a persistently unchanged retinal image does NOT produce sustained drive.",\r\r\n'
    '    "evidence": "6B1 closed loop: held static target -> te=0.956 (frame 1), te=0.000 (frames 2-4); scripts/_diag_6b1_baseline.py",\r\r\n'
    '    "note": "semantic interpretation corrected during Step 6B1 integration; numerical implementation unchanged (clip(ev - prev_evidence - motion_floor, 0))."\r\r\n'
    "  }\r\r\n"
    "}"
)
new = raw[: -len('"\r\r\n}')] + '"' + block
d = json.loads(new)
assert d["semantic_correction_6b1"]["numerical_change"] == "NONE"
open(p, "wb").write(new.encode("utf-8"))
print("inserted; keys:", list(d.keys()))
