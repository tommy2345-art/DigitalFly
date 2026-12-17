"""Extract the 6A1b retinal operating-envelope numbers PROGRAMMATICALLY from the
calibration logs and write them into config/vision_encoder_v1.json as
target_encoder.operating_envelope (status: calibration_candidate_pre_holdout).

Rules:
- values come ONLY from step6a1b1/2/3 logs (calibration seeds 1000-1002).
- 2000-2004 are NEVER read here.
- world size is recorded in provenance ONLY; not a runtime criterion.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\DigitalFly")
LOGS = ROOT / "logs" / "step6a1"
CFG = ROOT / "config" / "vision_encoder_v1.json"
CORE = (20, 40, -20, -40)


def rows(fn):
    return json.loads((LOGS / fn).read_text())["rows"]


def cond_stats(rs):
    c = [r for r in rs if r["azimuth_deg"] in CORE]
    ev = [r["retinal_total_evidence"] for r in c]
    ln = [abs(r["retinal_leftness"]) for r in c]
    mg = [r["signed_margin_quanta"] for r in c]
    # per-seed core-sign correctness
    seeds = sorted(set(r["seed"] for r in c))
    sign_ok = {}
    for s in seeds:
        good = True
        for r in [x for x in c if x["seed"] == s]:
            lf = r["retinal_leftness"]
            dp = r["raw_delta_pop"]
            if lf > 0.5 and not (dp < 0): good = False
            if lf < -0.5 and not (dp > 0): good = False
        sign_ok[s] = good
    centre = [r for r in rs if r["azimuth_deg"] == 0]
    ctr_turn = max(abs(r["turn_cmd"]) for r in centre) if centre else 0.0
    return {
        "ev_min": float(min(ev)), "ev_max": float(max(ev)),
        "leftness_min": float(min(ln)),
        "margin_min": float(min(mg)), "margin_med": float(np.median(mg)),
        "core_sign_all_seeds": all(sign_ok.values()),
        "centre_max_turn": float(ctr_turn),
    }


def classify(s):
    if not s["core_sign_all_seeds"] or s["margin_min"] < 3.0 - 1e-6:
        return "below_low_evidence_boundary"
    if s["leftness_min"] < 0.8 - 1e-9:
        return "beyond_spillover_boundary"
    return "nominal"


# ---- size sweep ----
size_rows = rows("step6a1b1_size_sweep.json")
size_stats = {}
for sz in sorted(set(r["size"] for r in size_rows)):
    sub = [r for r in size_rows if r["size"] == sz]
    size_stats[sz] = classify(cond_stats(sub))

# ---- contrast sweep ----
con_rows = rows("step6a1b2_contrast_sweep.json")
con_stats = {}
for lv in ["C1.00", "C0.80", "C0.60", "C0.40", "C0.20"]:
    sub = [r for r in con_rows if r["contrast_level"] == lv]
    con_stats[lv] = classify(cond_stats(sub))

# ---- motion sweep ----
mot_rows = rows("step6a1b3_motion_sweep.json")
mot_stats = {}
for lb in ["static", "v_slow", "v_med", "v_fast"]:
    sub = [r for r in mot_rows if r["motion_label"] == lb]
    mot_stats[lb] = classify(cond_stats(sub))

nominal_sizes = [sz for sz, v in size_stats.items() if v == "nominal"]
nominal_cons = [lv for lv, v in con_stats.items() if v == "nominal"]
nominal_mots = [lb for lb, v in mot_stats.items() if v == "nominal"]

# envelope evidence range = union over ALL nominal conditions (core, per visible eye)
def ev_of(rs, key=None, val=None, scalekey=None):
    c = [r for r in rs if r["azimuth_deg"] in CORE]
    if key is not None:
        c = [r for r in c if r[key] == val]
    return [r["retinal_total_evidence"] for r in c]

nom_ev = []
for sz in nominal_sizes:
    nom_ev += ev_of(size_rows, "size", sz)
for lv in nominal_cons:
    nom_ev += ev_of(con_rows, "contrast_level", lv)
for lb in nominal_mots:
    nom_ev += ev_of(mot_rows, "motion_label", lb)
# nominal evidence bound = min/max of the nominal conditions (lower bound is the
# weakest nominal condition's min; upper bound likewise)
ev_lo = float(min(nom_ev)); ev_hi = float(max(nom_ev))

# binding margin = min over core across nominal conditions
nom_margins = []
for rs, key, vals in ((size_rows, "size", nominal_sizes),
                      (con_rows, "contrast_level", nominal_cons),
                      (mot_rows, "motion_label", nominal_mots)):
    for v in vals:
        c = [r for r in rs if r["azimuth_deg"] in CORE and r[key] == v]
        nom_margins += [r["signed_margin_quanta"] for r in c]
margin_min_nominal = float(min(nom_margins))

envelope = {
    "status": "calibration_candidate_pre_holdout",
    "source": "step6a1b (calibration seeds 1000-1002 only; 2000-2004 NOT used)",
    "min_abs_leftness": 0.8,
    "total_evidence": {
        "nominal_min": round(ev_lo, 4),
        "nominal_max": round(ev_hi, 4),
        "note": "per visible eye, core angles +-20/+-40, over all nominal conditions"
    },
    "signed_margin_quanta": {
        "nominal_min": round(margin_min_nominal, 3),
        "metric": "MIN over core angles (binding; median is NOT used)"
    },
    "spillover": {
        "defined_by_abs_leftness_below": 0.8
    },
    "low_evidence_below_total_evidence": round(ev_lo, 4),
    "calibration_conditions": {
        "nominal_world_sizes": [round(s, 3) for s in sorted(nominal_sizes)],
        "nominal_contrast_levels": sorted(nominal_cons),
        "nominal_motion_labels": sorted(nominal_mots),
        "world_size_anchor": 0.08
    },
    "provenance": {
        "world_size_anchor": 0.08,
        "world_size_nominal_calibration": [0.06, 0.09],
        "world_size_not_used_at_runtime": True,
        "per_condition_verdicts": {
            "size": {str(k): v for k, v in size_stats.items()},
            "contrast": con_stats,
            "motion": mot_stats,
        },
    },
    "note": "CALIBRATION CANDIDATE ONLY. 6A3 hold-out (2000-2004) may only VALIDATE these boundaries, never re-select them."
}

cfg = json.loads(CFG.read_text(encoding="utf-8"))
cfg["target_encoder"]["operating_envelope"] = envelope
CFG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False).replace("\n", "\r\n"), encoding="utf-8")

print("=== extracted target operating envelope ===")
print(json.dumps(envelope, indent=2, ensure_ascii=False))
print("\nwritten ->", CFG)
