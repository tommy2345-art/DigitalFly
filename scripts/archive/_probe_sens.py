import json
d = json.load(open(r"D:\DigitalFly\state\sensory_calibration.json", encoding="utf-8"))
def walk(o, pre="", depth=0):
    if depth > 3: return
    if isinstance(o, dict):
        for k in list(o.keys())[:12]:
            v = o[k]
            t = type(v).__name__
            n = len(v) if isinstance(v,(list,dict,str)) else ""
            print(f"{'  '*depth}{k}: {t} {n}")
            if isinstance(v,(dict,)) and depth<2: walk(v, pre, depth+1)
            elif isinstance(v,list) and v and isinstance(v[0],dict) and depth<2:
                print(f"{'  '*(depth+1)}[0] keys: {list(v[0].keys())}")
walk(d)
print("\nTOP KEYS:", list(d.keys()))
