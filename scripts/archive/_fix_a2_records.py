import json
from pathlib import Path

# ---- fix step56a2_id.json wording ----
p = Path(r"D:\DigitalFly\logs\step56a2\step56a2_id.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["conclusion_corrected"] = (
    "LC10a input layer is monotonic. Downstream steering DN keeps correct lateralisation "
    "and an overall increasing trend, but shows network-dynamics fluctuation (right side "
    "especially: 0.20->0.027, 0.30->0.013). Do NOT write 'all four layers monotonic'."
)
d["scale_decomposition"] = {
    "note": "compare like-for-like scales; DN delta, turn_cmd and yaw_rate are different units",
    "measured_at_inj_0.80_L": {"dn_delta": -0.090, "turn_cmd": -0.028, "yaw_rate_rad_s": -0.090},
    "decoder_cmd_per_delta": 0.31,
    "body_rad_s_per_cmd": 3.2,
    "naive_gain_if_ignoring_body": 9.0,
    "reply_corrected_gain": "~2.8 (turn_cmd~0.25 for 0.8 rad/s); Step 4B +/-0.8 is a COMMAND amplitude, NOT rad/s",
}
p.write_text(json.dumps(d, indent=2), encoding="utf-8")
print("patched", p)

# ---- fix the CSV conclusion line ----
t = Path(r"D:\DigitalFly\logs\step56a2\step56a2_table.csv")
t.write_text(t.read_text(encoding="utf-8") + "\n\n"
    "CORRECTION: LC10a input layer is monotonic; downstream steering DN keeps correct lateralisation and an\n"
    "overall increasing trend but shows network-dynamics fluctuation (right side especially). NOT 'all four layers monotonic'.\n"
    "SCALE WARNING: DN delta / turn_cmd / yaw_rate are different units. Measured (inj 0.80, L):\n"
    "  DN delta ~0.09 -> turn_cmd ~0.028 (decoder ~0.31 cmd/delta) -> yaw_rate ~0.09 rad/s (body ~3.2 rad/s/cmd).\n"
    "  Naive '0.8/0.09 = 9x' is WRONG (mixes neural and body scales). Corrected approx gain ~2.8.\n"
    "  Step 4B's +-0.8 is a COMMAND amplitude, NOT 0.8 rad/s. B0 body-transfer sweep is required first.\n",
    encoding="utf-8")
print("appended", t)
