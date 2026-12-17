import json
d = json.load(open(r"D:\DigitalFly\state\sensory_calibration.json", encoding="utf-8"))
r = d["results"]
print("amount:", d["amount"], "trials:", d["trials"])
print("\nLC10a_L -> steer_L:", json.dumps(r["LC10a_L"]["steer_L"], indent=2))
print("\nLC10a_L -> steer_R:", json.dumps(r["LC10a_L"]["steer_R"], indent=2))
print("\nLC10a_R -> steer_R:", json.dumps(r["LC10a_R"]["steer_R"], indent=2))
print("\nBASE -> steer_L:", json.dumps(r["BASE"]["steer_L"], indent=2))
