"""V1.2 A1 -- anatomical presentation gate.

Read-only gate over the A1 layer. It verifies that the anatomical organisation
is derived ONLY from declared dataset fields, that every neuron is accounted
for, that display filters never touch the recorded activity, and that the
coordinate honesty rules of VIS-3A still hold.

Checks
------
A1-0   read-only: no recording bytes change; no simulation runtime imported
A1-1   label completeness: every row has superclass / cell_type / side
A1-2   compartment partition is total and matches brain.npz exactly
A1-3   deterministic colours (same value on two independent instances)
A1-4   layer filter: displayed rows == located rows of those regions
A1-5   side filter: counts match the raw side array
A1-6   display filters never change the fired set or the reported tick
A1-7   inspector payload matches brain.npz arrays row-for-row
A1-8   camera presets are finite and anatomically nested (subview <= whole)
A1-9   region activity sums to the recorded fired count
A1-10  baseline fractions are finite and in [0,1]
A1-11  anatomy OFF is byte-identical to VIS-3 background behaviour
A1-12  superclass level partitions the dataset into its raw values
A1-13  no unlocated neuron is ever given a plotted position
A1-14  real GL frame renders region colours (isolated subprocess, best-effort)

Usage:
    .venv-vis\\Scripts\\python.exe -X utf8 tests\\a1_anatomy_gate.py [recording]

The recording defaults to recordings\\vis2a1\\run_full (the original audit
recording). The canonical demo recording also works after fetching the demo
assets:

    .venv-vis\\Scripts\\python.exe -X utf8 tests\\a1_anatomy_gate.py ^
        recordings\\demo\\v1.1_canonical_full
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PASSED, FAILED = [], []


def check(name, cond, extra=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f" {extra}" if not cond else ""))
    return bool(cond)


def _dir_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def main():
    rec = (Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1
           else REPO / "recordings" / "vis2a1" / "run_full")
    print("=" * 72)
    print("V1.2 A1 -- ANATOMICAL PRESENTATION GATE")
    print(f"  recording: {rec}")
    print("=" * 72)
    if not rec.is_dir():
        print("  A1_ANATOMY_FAIL: recording directory not found.")
        print("  Fetch the canonical demo first with "
              ".\\scripts\\fetch_demo_assets.ps1, then run:")
        print("    .venv-vis\\Scripts\\python.exe -X utf8 "
              "tests\\a1_anatomy_gate.py recordings\\demo\\v1.1_canonical_full")
        print("=" * 72)
        return 1

    import telemetry as tel
    from visualization.whole_brain_model import WholeBrainActivityModel
    from visualization.anatomy import (AnatomyModel, COMPARTMENT_GROUPS,
                                       COMPARTMENT_KEYS, COMPARTMENT_COLORS)
    from visualization.whole_brain_viewer import WholeBrainViewer, _BG_COLOR

    h_before = _dir_hash(rec)
    run = tel.read_run(rec)
    model = WholeBrainActivityModel(run)
    t0, t1 = model.tick_range
    mid = (t0 + t1) // 2

    # ---- A1-1 label completeness -----------------------------------------
    print("\n[A1-1] label completeness (dataset reality, disclosed)")
    sc = model.superclasses()
    ct = model.cell_types()
    sd = model.sides()
    check("every row has a superclass", int(np.sum(sc == "")) == 0,
          f"{int(np.sum(sc == ''))} empty")
    check("metadata length == neuron count",
          len(sc) == len(ct) == len(sd) == model.n_neurons,
          f"{len(sc)}/{len(ct)}/{len(sd)} vs {model.n_neurons}")
    # Empty cell_type / side values exist in the dataset. The rule is not
    # "there are none" but "they are counted and disclosed, never invented".
    from visualization.anatomy import AnatomyModel as _AM
    lc = _AM(model).label_completeness()
    check("empty cell_type count is disclosed",
          lc["empty_cell_type"] == int(np.sum(ct == "")),
          f"{lc['empty_cell_type']}")
    check("empty side count is disclosed",
          lc["empty_side"] == int(np.sum(sd == "")), f"{lc['empty_side']}")
    check("side vocabulary is reported as found",
          set(lc["side_values"]) <= {"L", "R", "M", "UNKNOWN", ""},
          str(lc["side_values"]))
    check("side counts sum to the dataset",
          sum(lc["side_values"].values()) == model.n_neurons)
    print(f"      disclosure: {lc['empty_cell_type']} rows without cell_type, "
          f"{lc['empty_side']} rows without side; sides={lc['side_values']}")

    # ---- A1-2 compartment partition --------------------------------------
    print("\n[A1-2] compartment partition")
    ana = AnatomyModel(model, level="compartment")
    table = ana.region_table()
    check("six compartments declared", len(table) == 6, str(len(table)))
    total = sum(r.n_total for r in table)
    check("compartment counts sum to the dataset", total == model.n_neurons,
          f"{total} vs {model.n_neurons}")

    # independent recomputation straight from brain.npz
    expected = {}
    for key, _label, members in COMPARTMENT_GROUPS:
        expected[key] = int(np.sum(np.isin(sc, list(members))))
    got = {r.key: r.n_total for r in table}
    check("per-compartment counts match an independent recount",
          got == expected, f"{got} vs {expected}")
    check("compartment ids are in range",
          ana.region_index_of_row().min() >= 0
          and ana.region_index_of_row().max() < 6)

    # ---- A1-3 deterministic colours --------------------------------------
    print("\n[A1-3] deterministic colours")
    ana2 = AnatomyModel(model, level="compartment")
    check("same colours from two instances",
          [r.color for r in ana.region_table()] ==
          [r.color for r in ana2.region_table()])
    check("compartment palette covers every key",
          set(COMPARTMENT_COLORS) >= set(k for k, _, _ in COMPARTMENT_GROUPS))
    check("descending is visually distinct from the active red",
          COMPARTMENT_COLORS["DESCENDING"][:3] != (0.98, 0.10, 0.05))

    # ---- A1-4 layer filter -----------------------------------------------
    print("\n[A1-4] layer filter")
    v = WholeBrainViewer(model, persistence=0)
    v.enable_anatomy(True)
    check("anatomy ON keeps all located points by default",
          v.background_count == model.n_located,
          f"{v.background_count} vs {model.n_located}")

    bg = v.set_visible_regions(["DESCENDING", "ASCENDING"])
    rows = bg["row_indices"]
    expect_rows = np.nonzero(
        np.isin(np.arange(model.n_neurons), ana.rows_of_region("DESCENDING"))
        | np.isin(np.arange(model.n_neurons), ana.rows_of_region("ASCENDING"))
    )[0]
    expect_rows = expect_rows[model.located_mask()[expect_rows]]
    check("displayed rows == located rows of the visible regions",
          np.array_equal(np.sort(rows), np.sort(expect_rows)),
          f"{rows.size} vs {expect_rows.size}")
    check("hidden located count disclosed",
          bg["n_hidden_located"] == model.n_located - rows.size,
          f"{bg['n_hidden_located']}")
    sel = (np.isin(ana.region_index_of_row(), [ana.region_keys().index("DESCENDING"),
                                               ana.region_keys().index("ASCENDING")]))
    check("hidden unlocated count disclosed",
          bg["n_unlocated_visible"] == int(np.sum(sel & ~model.located_mask())),
          f"{bg['n_unlocated_visible']}")
    v.set_visible_regions(None)
    check("clearing the filter restores every located neuron",
          v.background_count == model.n_located)

    # ---- A1-5 side filter ------------------------------------------------
    print("\n[A1-5] side filter")
    v.set_side("L")
    n_l = int(np.sum((sd == "L") & model.located_mask()))
    check("L filter shows exactly the located left neurons",
          v.background_count == n_l, f"{v.background_count} vs {n_l}")
    v.set_side("R")
    n_r = int(np.sum((sd == "R") & model.located_mask()))
    check("R filter shows exactly the located right neurons",
          v.background_count == n_r, f"{v.background_count} vs {n_r}")
    v.set_side("ALL")

    # ---- A1-6 display never changes activity -----------------------------
    print("\n[A1-6] display filters never change the recorded activity")
    info_ref = model.fired_positions(mid)
    fired_ref = info_ref["n_fired"]
    v.seek(mid)
    base_active = v.active_count
    base_tick = v._tick
    check("no focus: every located fired neuron is drawn",
          base_active == info_ref["positions"].shape[0],
          f"{base_active} vs {info_ref['positions'].shape[0]}")
    check("no focus: nothing is hidden by focus",
          v.active_hidden_by_focus == 0)

    v.set_visible_regions(["VNC"])
    v.set_side("L")
    v.seek(mid)
    check("fired count unchanged by layer/side filters",
          v.last_info["n_fired"] == fired_ref,
          f"{v.last_info['n_fired']} vs {fired_ref}")
    check("reported tick unchanged", v._tick == base_tick)
    check("shown + outside-focus == located fired (nothing vanishes)",
          v.active_count + v.active_hidden_by_focus
          == info_ref["positions"].shape[0],
          f"{v.active_count}+{v.active_hidden_by_focus} vs "
          f"{info_ref['positions'].shape[0]}")
    # every drawn active point must belong to the focused region AND side
    shown_rows = np.asarray(model.fired_indices(mid), dtype=np.int64)
    loc_rows = shown_rows[model.located_mask()[shown_rows]]
    vnc_i = ana.region_keys().index("VNC")
    want = int(np.sum((ana.region_index_of_row()[loc_rows] == vnc_i)
                      & (sd[loc_rows] == "L")))
    check("focused active cloud contains only in-focus neurons",
          v.active_count == want, f"{v.active_count} vs {want}")
    v.set_visible_regions(None)
    v.set_side("ALL")
    v.seek(mid)
    check("clearing focus restores the full active cloud",
          v.active_count == base_active and v.active_hidden_by_focus == 0)

    # ---- A1-7 inspector ---------------------------------------------------
    print("\n[A1-7] inspector payload")
    bad = 0
    for r in (0, 1, 12345, model.n_neurons - 1):
        d = ana.describe_row(r)
        if (d["male_cns_id"] != int(model.ids()[r])
                or d["cell_type"] != str(ct[r])
                or d["superclass"] != str(sc[r])
                or d["side"] != str(sd[r])):
            bad += 1
    check("row -> id/cell_type/superclass/side matches brain.npz", bad == 0,
          f"{bad} mismatches")
    probe = int(np.nonzero(ct == ct[0])[0][0])
    d = ana.describe_row(probe)
    check("cell_type_count matches an independent recount",
          d["cell_type_count"] == int(np.sum(ct == ct[probe])),
          f"{d['cell_type_count']}")
    hi = ana.rows_of_cell_type(ct[0])
    check("cell_type lookup returns every matching row",
          hi.size == int(np.sum(ct == ct[0])))

    # ---- A1-8 camera presets ---------------------------------------------
    print("\n[A1-8] camera presets")
    presets = ana.camera_presets()
    required = {"WHOLE", "OPTIC_LOBE", "CENTRAL_BRAIN", "VNC", "ASCENDING",
                "DESCENDING", "HIGHWAY"}
    check("required presets exist", required <= set(presets), str(sorted(presets)))
    finite = all(np.all(np.isfinite(p["center"])) and np.isfinite(p["distance"])
                 and p["distance"] > 0 for p in presets.values())
    check("every preset frame is finite with positive distance", finite)
    check("subviews are not wider than the whole",
          all(presets[k]["distance"] <= presets["WHOLE"]["distance"] + 1e-6
              for k in required if k in presets))
    check("highway view contains fewer points than the whole brain",
          presets["HIGHWAY"]["n"] < presets["WHOLE"]["n"])

    # ---- A1-9 region activity --------------------------------------------
    print("\n[A1-9] region activity accounting")
    act = ana.region_activity(mid)
    fired_total = int(sum(vv["fired"] for vv in act.values()))
    fired_loc = int(sum(vv["fired_located"] for vv in act.values()))
    info = model.fired_positions(mid)
    check("region fired counts sum to the recorded total",
          fired_total == info["n_fired"], f"{fired_total} vs {info['n_fired']}")
    check("region located counts sum to the located active set",
          fired_loc == info["positions"].shape[0],
          f"{fired_loc} vs {info['positions'].shape[0]}")
    check("fractions are in [0,1]",
          all(0.0 <= vv["fraction"] <= 1.0 for vv in act.values()))
    check("unlocated active counted, not dropped",
          sum(vv["fired_unlocated"] for vv in act.values())
          == info["n_unlocated_active"])

    # side-filtered readout must describe the filtered population
    act_l = ana.region_activity(mid, side="L")
    idx_mid = model.fired_indices(mid)
    n_fired_l = int(np.sum(sd[idx_mid] == "L"))
    check("side-filtered region activity sums to the L fired count",
          sum(vv["fired"] for vv in act_l.values()) == n_fired_l,
          f"{sum(vv['fired'] for vv in act_l.values())} vs {n_fired_l}")
    denom_l = sum(vv["n_located"] for vv in act_l.values())
    check("side-filtered denominator == located L neurons",
          denom_l == int(np.sum((sd == "L") & model.located_mask())),
          f"{denom_l}")

    # ---- A1-10 baseline ---------------------------------------------------
    print("\n[A1-10] baseline fractions")
    base = ana.baseline_fractions(window=10)
    check("baseline finite", all(np.isfinite(x) for x in base.values()))
    check("baseline within [0,1]", all(0.0 <= x <= 1.0 for x in base.values()))

    # ---- A1-11 anatomy OFF == VIS-3 --------------------------------------
    print("\n[A1-11] anatomy OFF is VIS-3 behaviour")
    voff = WholeBrainViewer(model, persistence=0)
    check("default anatomy is OFF", voff.anatomy_on is False)
    check("background count == located neurons (VIS-3 contract)",
          voff.background_count == model.n_located)
    check("default background colour is the VIS-3 slate",
          tuple(np.round(_BG_COLOR[:3], 3)) == (0.45, 0.52, 0.62))
    voff.seek(mid)
    check("default active count == located fired",
          voff.active_count == info["positions"].shape[0])

    # ---- A1-12 superclass level ------------------------------------------
    print("\n[A1-12] superclass level")
    sup = AnatomyModel(model, level="superclass")
    st = sup.region_table()
    uniq = sorted({str(x) for x in sc})
    check("one region per distinct superclass", len(st) == len(uniq),
          f"{len(st)} vs {len(uniq)}")
    check("superclass counts sum to the dataset",
          sum(r.n_total for r in st) == model.n_neurons)
    check("superclass colours are deterministic",
          [r.color for r in st] ==
          [r.color for r in AnatomyModel(model, level="superclass").region_table()])
    check("superclass regions are marked NOT derived",
          all(r.derived is False for r in st))

    # ---- A1-13 coordinate honesty ---------------------------------------
    print("\n[A1-13] coordinate honesty")
    full = ana.background()
    check("no plotted point has a NaN coordinate",
          bool(np.all(np.isfinite(full["positions"]))))
    check("plotted points == located neurons",
          full["n_visible"] == int(model.located_mask().sum()))
    check("unlocated neurons are never plotted",
          full["n_visible"] == model.n_neurons - model.n_unlocated)

    # ---- A1-0 read-only ---------------------------------------------------
    print("\n[A1-0] read-only / no simulation runtime")
    check("recording bytes unchanged", _dir_hash(rec) == h_before)
    for f in ("anatomy.py", "whole_brain_viewer.py"):
        src = (REPO / "src" / "visualization" / f).read_text(encoding="utf-8")
        bad = [x for x in ("import mujoco", "import flygym", "import brain",
                           "import controller", "import steering")
               if x in src]
        check(f"{f} imports no simulation runtime", not bad, str(bad))
    # panels.py legitimately imports mujoco for mj_forward() body rendering
    # (VIS-1), which is declared and read-only. It must not gain stepping code.
    psrc = (REPO / "src" / "visualization" / "panels.py").read_text(encoding="utf-8")
    bad = [x for x in ("mj_step(", "import flygym", "import controller",
                       "import steering", "from brain import", "import brain")
           if x in psrc]
    check("panels.py contains no stepping call / controller / steering import",
          not bad, str(bad))

    # ---- A1-14 GL frame ---------------------------------------------------
    print("\n[A1-14] real GL frame with anatomy colours (isolated subprocess)")
    import subprocess
    out_dir = REPO / "recordings" / "a1_gate"
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = (
        "import sys; sys.path.insert(0,'src')\n"
        "import vispy; vispy.use('glfw')\n"
        "import telemetry as tel, numpy as np, imageio.v3 as iio\n"
        "from visualization.whole_brain_model import WholeBrainActivityModel\n"
        "from visualization.whole_brain_viewer import WholeBrainViewer\n"
        "run=tel.read_run(sys.argv[1])\n"
        "m=WholeBrainActivityModel(run)\n"
        "v=WholeBrainViewer(m,persistence=0,anatomy=True)\n"
        "v.set_camera_preset('WHOLE')\n"
        "v.seek((m.tick_range[0]+m.tick_range[1])//2)\n"
        "img=v.render_frame(); g=img[...,:3].astype(int)\n"
        "r,gg,b=g[...,0],g[...,1],g[...,2]\n"
        "blue=int(((b>140)&(b-r>50)&(b-gg>30)).sum())\n"
        "green=int(((gg>120)&(gg-r>40)&(gg-b>20)).sum())\n"
        "orange=int(((r>180)&(gg>100)&(b<90)).sum())\n"
        "red=int(((r>150)&(r-gg>60)&(r-b>60)).sum())\n"
        "nw=int((g.mean(axis=2)<250).sum())\n"
        "iio.imwrite(sys.argv[2]+'/a1_anatomy_frame.png', img)\n"
        "v.set_visible_regions(['OPTIC_LOBE','CENTRAL_BRAIN'])\n"
        "v.set_camera_preset('BRAIN')\n"
        "f=v.render_frame(); fg=f[...,:3].astype(int)\n"
        "fr,fgc,fb=fg[...,0],fg[...,1],fg[...,2]\n"
        "fred=int(((fr>150)&(fr-fgc>60)&(fr-fb>60)).sum())\n"
        "iio.imwrite(sys.argv[2]+'/a1_brain.png', f)\n"
        "v.set_visible_regions(['DESCENDING','ASCENDING'])\n"
        "v.set_camera_preset('HIGHWAY')\n"
        "h=v.render_frame(); hg=h[...,:3].astype(int)\n"
        "hr,hgc,hb=hg[...,0],hg[...,1],hg[...,2]\n"
        "hred=int(((hr>150)&(hr-hgc>60)&(hr-hb>60)).sum())\n"
        "iio.imwrite(sys.argv[2]+'/a1_highway.png', h)\n"
        "print('A1FOCUS', hred, fred, v.active_count, v.active_hidden_by_focus)\n"
        "print('A1FRAME', nw, blue, green, orange, red)\n"
    )
    try:
        out = subprocess.run([sys.executable, "-X", "utf8", "-c", probe,
                              str(rec), str(out_dir)],
                             capture_output=True, text=True, cwd=str(REPO),
                             timeout=240)
        focus_line = [l for l in out.stdout.splitlines()
                      if l.startswith("A1FOCUS")]
        line = [l for l in out.stdout.splitlines() if l.startswith("A1FRAME")]
        if line:
            nw, blue, green, orange, red = map(int, line[0].split()[1:])
            check("GL frame rendered non-empty", nw > 1000, f"nw={nw}")
            check("GL frame shows optic-lobe (blue) points", blue > 100,
                  f"blue={blue}")
            check("GL frame shows central-brain (green) points", green > 100,
                  f"green={green}")
            check("GL frame shows VNC (orange) points", orange > 20,
                  f"orange={orange}")
            check("GL frame shows fired (red) points", red > 10, f"red={red}")
            if focus_line:
                hred, fred, act, hid = map(int, focus_line[0].split()[1:])
                # Regression for the depth-occlusion defect: a focused view must
                # still draw the fired overlay ON TOP of the background cloud.
                check("focused BRAIN view draws fired points", fred > 100,
                      f"red={fred}")
                check("focused HIGHWAY view draws fired points", hred > 10,
                      f"red={hred}")
                check("focused view discloses the out-of-focus fired count",
                      act > 0 and hid >= 0, f"shown={act} hidden={hid}")
            print(f"      wrote {out_dir / 'a1_anatomy_frame.png'} "
                  f"(nw={nw} blue={blue} green={green} orange={orange} red={red})")
        else:
            print("      GL subprocess produced no frame (non-fatal): "
                  f"{(out.stderr.strip().splitlines() or [''])[-1][:120]}")
    except Exception as ex:
        print(f"      GL render unavailable ({str(ex)[:80]}); non-fatal")

    print("\n" + "=" * 72)
    ok = not FAILED
    print("A1_ANATOMY_PASS" if ok else "A1_ANATOMY_FAIL")
    print(f"  passed={len(PASSED)} failed={len(FAILED)}")
    if FAILED:
        print("  failed: " + ", ".join(FAILED))
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
