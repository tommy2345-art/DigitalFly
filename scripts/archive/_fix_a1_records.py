import json
from pathlib import Path
p = Path(r"D:\DigitalFly\logs\step56a1\step56a1_audit.json")
d = json.loads(p.read_text(encoding="utf-8"))

d["regime_note"] = ("Region [0.10, 0.80] is a SUBTHRESHOLD / LOW-SATURATION operating region, "
                    "NOT a strictly linear regime: the 0.60->0.80 segment already shows compression.")
d["linear_fit_0p1_to_0p8"] = {
    "points": {"inject_v": [0.10, 0.30, 0.60, 0.80], "lc10a_hz": [5.6, 14.1, 25.1, 29.4]},
    "fit": "LC10a_Hz ~= 34.4 * inject_v + 3.1", "R2": 0.9866,
    "caveat": "approximate linearity only; 0.6->0.8 compressed",
}
# corrected landmarks: do not interpolate; report only measured anchors
d["firing_curve_landmarks"] = {
    "50pct_ceiling": {"target_hz": 25.0, "measured_inject_v": 0.60, "achieved_hz": 25.05},
    "90pct_ceiling": {"target_hz": 45.0, "measured_inject_v": 1.00, "achieved_hz": 45.25,
                      "note": "1.00 is already 90.6% of ceiling; entering LIF-dominated non-linear zone"},
    "75pct_ceiling": {"target_hz": 37.5, "measured_inject_v": None,
                      "note": "NOT measured; lies in the steep 0.8-1.0 transition; must not be reported as an interpolated measured value"},
    "25pct_ceiling": {"target_hz": 12.5, "measured_inject_v": 0.30, "achieved_hz": 14.06},
    "10pct_ceiling": {"target_hz": 5.0, "measured_inject_v": 0.10, "achieved_hz": 5.63},
}
d["frozen_conclusion"] = ("inject_v >= 1.0 begins a non-linear zone dominated by the discrete LIF "
                          "threshold/ceiling; 1.5+ is fully input-saturated. This plateau must NOT be "
                          "interpreted as physiological saturation of LC10a. V1 encoder cap = 0.8 is "
                          "therefore justified.")
p.write_text(json.dumps(d, indent=2), encoding="utf-8")
print("patched", p)

# append a correction section to the human table
t = Path(r"D:\DigitalFly\logs\step56a1\step56a1_table.csv")
t.write_text(t.read_text(encoding="utf-8") + "\n\n"
    "NOTE: [0.10,0.80] = subthreshold/low-saturation operating region (NOT strictly linear; 0.6->0.8 compressed).\n"
    "FIT: LC10a_Hz ~= 34.4*inject_v + 3.1 (R2=0.987) over 0.1/0.3/0.6/0.8 only.\n"
    "LANDMARK FIX: 75% of ceiling (37.5 Hz) was NOT measured; lies in the steep 0.8-1.0 transition.\n"
    "MEASURED: 1.00 -> 45.3 Hz = 90.6% of ceiling. inject_v>=1.0 = LIF-dominated non-linear zone; 1.5+ = input-saturated.\n",
    encoding="utf-8")
print("appended", t)
