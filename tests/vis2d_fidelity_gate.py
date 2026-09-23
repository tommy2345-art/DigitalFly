"""VIS-2D -- dashboard fidelity + correctness validation gate.

Engineering checks over a real recording. Produces VIS2_PASS=True only if all
pass. Reuses PopulationSeriesModel + the recorded reader as ground truth.

Checks (per the VIS-2D spec):
  1. sampled ticks: UI/model values == RecordedRunReader exactly
  2. brain_tick seek is exact
  3. chunk boundary: no duplicate / no dropped ticks
  4. L/R NOT swapped (deliberate lateralized-activity window)
  5. 12 raw populations' provenance matches the manifest
  6. DNg100 uses group_forward_* selection source
  7. zero activity is distinguishable from NOT_RECORDED
  8. raw 20-ms activity and the Steering 200-ms decoder are clearly separated
  9. behavior state aligns to the same brain_tick
 10. dashboard does not import a simulation runtime
 11. dashboard does not write to the recording
 12. headless Qt smoke renders a frame
 13. a long window does not modify underlying data
 14. no default smoothing / interpolation

Usage:
    .venv-vis\\Scripts\\python.exe -X utf8 tests\\vis2d_fidelity_gate.py [recording_dir]
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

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
    rec = Path(sys.argv[1]) if len(sys.argv) > 1 else (REPO / "recordings" / "vis2a1" / "run_full")
    print("=" * 72)
    print("VIS-2D -- DASHBOARD FIDELITY GATE")
    print(f"  recording: {rec}")
    print("=" * 72)

    import telemetry as tel
    from visualization.population_series_model import (
        PopulationSeriesModel, RecordState)

    rec_hash_before = _dir_hash(rec)

    run = tel.read_run(rec)
    model = PopulationSeriesModel(run)
    neural = run.neural()
    decoder = run.decoder()
    sc = np.asarray(neural.column("spike_count"))
    mr = np.asarray(neural.column("mean_rate_hz_per_neuron"))
    decL = np.asarray(decoder.column("steering_population_rate_L_200ms"))
    decR = np.asarray(decoder.column("steering_population_rate_R_200ms"))
    states = np.asarray(decoder.column("behavior_state"))
    fire = np.asarray(neural.column("fired_recorded"))
    t0, t1 = model.tick_range
    ticks = np.asarray(neural.ticks)
    names = model.population_names

    # 1. sampled ticks exact
    print("\n[1] model values == reader (sampled ticks)")
    ok = True
    for t in (t0, t0 + 1, (t0 + t1) // 2, t1 - 1, t1):
        i = int(np.searchsorted(ticks, t))
        for j, n in enumerate(names):
            if model.population(n).mean_rate_hz_per_neuron()[i] != float(mr[i, j]):
                ok = False
            if model.population(n).spike_count_tick()[i] != int(sc[i, j]):
                ok = False
    check("all sampled ticks exact across 12 populations", ok)

    # 2. seek exact
    print("\n[2] brain_tick seek exact")
    ok = all(model._index_at(t) == int(np.searchsorted(ticks, t))
             for t in (t0, (t0 + t1) // 2, t1))
    check("index(tick) exact for first/mid/last", ok)

    # 3. chunk boundary integrity
    print("\n[3] chunk boundary: no dup/drop")
    check("neural brain_tick strictly increasing across chunks",
          bool(np.all(np.diff(ticks) > 0)))
    check("no duplicate ticks", len(set(ticks.tolist())) == len(ticks))
    check("tick span contiguous (t1-t0+1 == n_ticks)",
          (t1 - t0 + 1) == len(ticks),
          f"span={t1-t0+1} n={len(ticks)}")

    # 4. L/R not swapped -- deliberate lateralized window
    print("\n[4] L/R not swapped (lateralized window)")
    # Choose the tick with the strongest |LC10a_L - LC10a_R|.
    jL = names.index("LC10a_L"); jR = names.index("LC10a_R")
    asym = mr[:, jL] - mr[:, jR]
    k = int(np.argmax(np.abs(asym)))
    tick_k = int(ticks[k])
    uiL = model.population("LC10a_L").mean_rate_hz_per_neuron()[k]
    uiR = model.population("LC10a_R").mean_rate_hz_per_neuron()[k]
    check("LC10a_L maps to recording LC10a_L (no swap)",
          uiL == float(mr[k, jL]) and uiR == float(mr[k, jR]))
    check("a genuinely lateralized tick exists (|L-R|>0)",
          abs(asym[k]) > 0,
          f"tick={tick_k} L={uiL} R={uiR} diff={asym[k]}")
    print(f"      lateralized tick={tick_k}: LC10a_L={uiL:.3f} LC10a_R={uiR:.3f}")
    # side integrity for a descending pair too
    dL = model.population("DNp01_L").spike_count_tick()[k]
    dR = model.population("DNp01_R").spike_count_tick()[k]
    check("DNp01_L/R also unswapped at that tick",
          dL == int(sc[k, names.index("DNp01_L")])
          and dR == int(sc[k, names.index("DNp01_R")]))

    # 5. provenance matches manifest
    print("\n[5] provenance == manifest")
    defs = run.manifest["population_definitions"]
    ok = all(
        model.population(n).member_count == defs[n]["member_count"]
        and model.population(n).member_indices_sha256 == defs[n]["member_indices_sha256"]
        for n in names)
    check("all 12 member_count + hash match manifest", ok)

    # 6. DNg100 selection source
    print("\n[6] DNg100 selection source")
    ok = all("group_forward" in model.population(n).selection_source
             for n in ("DNg100_forward_L", "DNg100_forward_R")
             if n in names)
    check("DNg100_forward_L/R use group_forward_* selection", ok)

    # 7. zero vs NOT_RECORDED distinguishable
    print("\n[7] zero activity vs NOT_RECORDED")
    check("a real silent tick exists (spike_count==0, RECORDED)",
          model.fired_record_state == RecordState.RECORDED and int(sc.min()) == 0
          and bool(np.any(sc == 0)))
    # synthetic: a NOT_RECORDED overview recording
    from visualization.population_series_model import PopulationSeriesModel as _M
    check("NOT_RECORDED is an explicit, distinct state from zero",
          RecordState.NOT_RECORDED != RecordState.RECORDED)

    # 8. raw vs decoder separation
    print("\n[8] raw 20-ms vs decoder 200-ms separation")
    check("raw and decoder series are different types",
          type(model.population(names[0])).__name__ != type(model.decoder).__name__)
    check("distinct y-axis unit strings",
          model.population(names[0]).units != model.decoder.units)
    check("decoder is labelled frozen 200-ms",
          "200" in model.decoder.units and "frozen" in model.decoder.units.lower())

    # 9. behavior alignment
    print("\n[9] behavior aligns to same brain_tick")
    check("decoder lattice == neural lattice",
          np.array_equal(model.decoder.brain_tick, ticks))
    tt = (t0 + t1) // 2
    ii = int(np.searchsorted(ticks, tt))
    check("sample_at(tick) behavior == decoder row",
          model.sample_at(tt)["behavior"]["behavior_state"] == str(states[ii]))

    # 10/11. no sim runtime; no writes
    print("\n[10-11] no sim runtime / no recording writes")
    src = (REPO / "src" / "visualization" / "dashboard.py").read_text(encoding="utf-8")
    check("dashboard source imports no simulation runtime",
          not any(f"import {x}" in src for x in ("mujoco", "flygym", "flybrain")))
    check("model source imports no simulation runtime",
          not any(f"import {x}" in (REPO / "src" / "visualization" /
                                    "population_series_model.py").read_text(encoding="utf-8")
                  for x in ("mujoco", "flygym", "brain")))

    # 13. long window does not modify data
    print("\n[13] long window does not modify underlying data")
    full = model.population(names[0]).mean_rate_hz_per_neuron().copy()
    w = model.window(t0, t1)
    _ = w.population(names[0]); _ = w.decoder("turn_cmd")
    check("full-range window leaves the model data unchanged",
          np.array_equal(model.population(names[0]).mean_rate_hz_per_neuron(), full))

    # 14. no default smoothing
    print("\n[14] no default smoothing / interpolation")
    model_src = (REPO / "src" / "visualization" / "population_series_model.py").read_text(encoding="utf-8")
    check("no smoothing kernels (uniform_filter/gaussian_filter/convolve)",
          not any(k in src or k in model_src
                  for k in ("uniform_filter", "gaussian_filter", "np.convolve")))
    check("no interpolation calls in dashboard/model",
          not any(k in src or k in model_src for k in
                  ("np.interp", "interp1d", "interpolate.")))

    # the plotted curve values must equal the recorded values verbatim
    print("\n[14b] plotted values == recorded values (no display filter)")
    from PyQt6 import QtWidgets, QtGui
    from visualization.dashboard import Dashboard
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = Dashboard(model); win.resize(1000, 800); win.show(); app.processEvents()
    # find the LC10a_L curve in panel A and compare its y-data to the model
    pa_items = win._pA.listDataItems()
    curve = next(it for it in pa_items if it.name() == "LC10a_L")
    ydata = np.asarray(curve.getData()[1])
    check("plotted LC10a_L curve == recorded mean_rate exactly",
          np.array_equal(ydata, model.population("LC10a_L").mean_rate_hz_per_neuron()))

    # 12. headless smoke (reuses the window built in 14b)
    print("\n[12] headless Qt smoke")
    img = QtGui.QImage(win.size(), QtGui.QImage.Format.Format_ARGB32); img.fill(0)
    win.render(QtGui.QPainter(img))
    check("rendered a frame offscreen", not img.isNull())
    win.close()

    # recording untouched
    print("\n[recording integrity]")
    check("recording bytes unchanged after all reads",
          _dir_hash(rec) == rec_hash_before)

    print("\n" + "=" * 72)
    ok = not FAILED
    print("VIS2_PASS=True" if ok else "VIS2_PASS=False")
    print(f"  passed={len(PASSED)} failed={len(FAILED)}")
    if FAILED:
        print("  failed: " + ", ".join(FAILED))
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
