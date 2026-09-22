import json
d = json.load(open(r"D:\DigitalFly\logs\step6a1\step6a1a1_replication.json"))
print(f"{'az':>5} {'seed':>5} {'injL':>6} {'injR':>6} {'ref':>6} | {'raw_dp':>8} {'ref_dp':>8} {'lateral':>8}")
for r in d["rows"]:
    print(f"{r['azimuth_deg']:>+5d} {r['seed']:>5} {r['inj_L']:>6.3f} {r['inj_R']:>6.3f} "
          f"{r['bilateral_ref_inj']:>6.3f} | {r['raw_delta_pop']:>+8.3f} "
          f"{r['reference_delta_pop']:>+8.3f} {r['lateral_component']:>+8.3f}")
