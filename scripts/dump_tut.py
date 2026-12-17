import json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
tmp = os.path.join(os.environ["TEMP"], "flygym_tut")
for fn in ["4d_turning_controller", "4c_hybrid_controller", "4a_cpg_controller", "4b_rule_based_controller"]:
    nb = json.load(open(os.path.join(tmp, fn + ".ipynb"), encoding="utf-8"))
    with open(ROOT / "logs" / f"tut_{fn}.txt", "w", encoding="utf-8") as f:
        for i, c in enumerate(nb["cells"]):
            s = "".join(c["source"])
            f.write("\n##### %d %s #####\n%s\n" % (i, c["cell_type"], s))
    print("written", fn)
