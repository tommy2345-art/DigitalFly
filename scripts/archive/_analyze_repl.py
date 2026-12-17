import json
d = json.load(open(r"D:\DigitalFly\logs\step6a1\step6a1a1_replication.json"))
rows = d["rows"]

def get(az, seed):
    return next(r for r in rows if r["azimuth_deg"] == az and r["seed"] == seed)

SEEDS = [1000, 1001, 1002]
print("A) RAW delta_pop sign consistency (no reference subtraction)")
for az in (-60, -40, -20, 0, 20, 40, 60):
    raw = [get(az, s)["raw_delta_pop"] for s in SEEDS]
    exp = "<0(left)" if az > 0 else (">0(right)" if az < 0 else "~0")
    ok = all((x < 0 if az > 0 else x > 0 if az < 0 else abs(x) <= 0.833) for x in raw)
    print(f"  az={az:+4d} expect {exp:9s} raw={['%+.3f'%x for x in raw]} all_ok={ok}")

print("\nB) RAW minus target-condition mean offset is NOT needed; but check BL(0) control:")
print("   (a body-only / no-injection baseline would be the true neutral, not v=0.5)")
