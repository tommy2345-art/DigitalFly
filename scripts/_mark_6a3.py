import sys, json, hashlib
from pathlib import Path
ROOT = Path(r"D:\DigitalFly")

def sha(f):
    return hashlib.sha256((ROOT/f).read_bytes()).hexdigest()

def load_json(f):
    return json.loads((ROOT/f).read_text(encoding="utf-8").replace("\r", ""))

status = sys.argv[1] if len(sys.argv) > 1 else "USED_DIAGNOSTIC_AFTER_FAILED_HOLDOUT"
reg = load_json("config/seed_registry.json")
vh = reg["vision_holdout"]["step6a3_encoder_holdout"]
vh["status"] = status
vh["used_at"] = "2026-09-22"
vh["note"] = vh.get("note", "")
if status == "VISION_HOLDOUT_USED_PASS":
    vh["note"] = ("used once for the vision v1 hold-out; PASSED. These seeds are now SPENT "
                  "and must never be reused as a hold-out for any later vision encoder revision.")
else:
    vh["note"] = ("used once for the vision v1 hold-out; FAILED. Downgraded to diagnostic. "
                  "These seeds are SPENT; a fresh unseen set must be registered for v1.1.")
reg["vision_holdout"]["step6a3_encoder_holdout"] = vh
out = json.dumps(reg, indent=2, ensure_ascii=False).replace("\n", "\r\n")
(ROOT/"config/seed_registry.json").write_text(out, encoding="utf-8")
print("seed_registry vision_holdout.status ->", vh["status"])
