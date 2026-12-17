import json
p = json.load(open(r"D:\DigitalFly\logs\step6a1\step6a1_optical_calibration.json"))
print("az | eye0col eye0sum | eye1col eye1sum")
for r in p["sweep"]:
    c0 = r["eye0_centroid_col"]; c1 = r["eye1_centroid_col"]
    s0 = "None" if c0 is None else round(c0, 1)
    s1 = "None" if c1 is None else round(c1, 1)
    print(f"{r['azimuth_deg']:+4d} | {str(s0):>7} {r['eye0_dark_sum']:6.2f} | {str(s1):>7} {r['eye1_dark_sum']:6.2f}")
print()
print("s_L =", p.get("s_L"), " s_R =", p.get("s_R"))
