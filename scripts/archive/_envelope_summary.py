import json
from pathlib import Path
import numpy as np
L = Path(r"D:\DigitalFly\logs\step6a1")

def load(fn):
    return json.loads((L / fn).read_text())["rows"]

def core(rows):
    return [r for r in rows if r["azimuth_deg"] in (20, 40, -20, -40)]

def stats(rows, name):
    c = core(rows)
    ev = [r["retinal_total_evidence"] for r in c]
    ln = [abs(r["retinal_leftness"]) for r in c]
    mg = [r["signed_margin_quanta"] for r in c]
    return {
        "cond": name,
        "evidence_range_core": (round(min(ev), 3), round(max(ev), 3)),
        "min_abs_leftness": round(min(ln), 3),
        "min_margin_q": round(min(mg), 2),
        "med_margin_q": round(float(np.median(mg)), 2),
    }

print("=== RETINAL operating envelope summary (core angles) ===\n")
print(f"{'condition':>22} {'evid[min,max]':>18} {'min|left|':>10} {'minMarginQ':>11} {'medMarginQ':>11}")

size_rows = load("step6a1b1_size_sweep.json")
for sz in sorted(set(r["size"] for r in size_rows)):
    sub = [r for r in size_rows if r["size"] == sz]
    s = stats(sub, f"size={sz}")
    print(f"{s['cond']:>22} {str(s['evidence_range_core']):>18} {s['min_abs_leftness']:>10} "
          f"{s['min_margin_q']:>11} {s['med_margin_q']:>11}")

con_rows = load("step6a1b2_contrast_sweep.json")
for lv in ["C1.00", "C0.80", "C0.60", "C0.40", "C0.20"]:
    sub = [r for r in con_rows if r["contrast_level"] == lv]
    s = stats(sub, lv)
    print(f"{s['cond']:>22} {str(s['evidence_range_core']):>18} {s['min_abs_leftness']:>10} "
          f"{s['min_margin_q']:>11} {s['med_margin_q']:>11}")

mot_rows = load("step6a1b3_motion_sweep.json")
for lb in ["static", "v_slow", "v_med", "v_fast"]:
    sub = [r for r in mot_rows if r["motion_label"] == lb]
    s = stats(sub, lb)
    print(f"{s['cond']:>22} {str(s['evidence_range_core']):>18} {s['min_abs_leftness']:>10} "
          f"{s['min_margin_q']:>11} {s['med_margin_q']:>11}")
