import json
d = json.load(open(r"D:\DigitalFly\logs\step6a1\step6a1_laterality.json"))
for r in d["rows"]:
    print(f"az={r['azimuth_deg']:+4d} tot={r['total_evidence']:.3f} "
          f"leftness={r['leftness']:+.2f} injL={r['injection_v_L']:.3f} "
          f"injR={r['injection_v_R']:.3f} lateral={r['lateral_component']:+.3f}")
