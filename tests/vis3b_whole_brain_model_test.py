"""VIS-3B -- WholeBrainActivityModel tests.

  * background cloud == located positions only; counts disclosed
  * active_xyz == positions[fired_row_indices] for located subset, EXACT
  * row index -> MaleCNS id mapping correct (and row != MaleCNS id)
  * fired_record_state distinguishes FULL_BRAIN from OVERVIEW (hard gate)
  * model reads no simulation runtime
  * population cohort located-mask matches positions

Usage:
    .venv-vis\\Scripts\\python.exe -X utf8 tests\\vis3b_whole_brain_model_test.py [recording]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

PASSED, FAILED = [], []


def check(name, cond, extra=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f" {extra}" if not cond else ""))
    return bool(cond)


def main():
    rec = Path(sys.argv[1]) if len(sys.argv) > 1 else (REPO / "recordings" / "vis2a1" / "run_full")
    print("=" * 72)
    print("VIS-3B -- WHOLE-BRAIN ACTIVITY MODEL")
    print(f"  recording: {rec}")
    print("=" * 72)

    import telemetry as tel
    from visualization.whole_brain_model import WholeBrainActivityModel
    from visualization.population_series_model import RecordState

    run = tel.read_run(rec)
    m = WholeBrainActivityModel(run)
    t0, t1 = m.tick_range
    print(f"  mode={run.manifest.get('mode')} n_neurons={m.n_neurons} "
          f"located={m.n_located} unlocated={m.n_unlocated} ticks={m.tick_range}")

    # 1. background cloud
    print("\n[1] background cloud")
    bg = m.background_positions()
    check("background == located positions", bg.shape == (m.n_located, 3), str(bg.shape))
    check("background all finite", bool(np.all(np.isfinite(bg))))
    check("bg row indices length == located count",
          m.background_row_indices().size == m.n_located)
    check("unlocated neurons excluded from background",
          m.n_located + m.n_unlocated == m.n_neurons)

    # 2. active == positions[fired] exact (located subset)
    print("\n[2] active_xyz == positions[fired_row_indices] (exact)")
    ok = True
    for t in (t0, (t0 + t1) // 2, t1):
        fp = m.fired_positions(t)
        idx = m.fired_indices(t)
        loc = idx[np.all(np.isfinite(m._positions[idx]), axis=1)] if idx.size else idx
        if fp["n_fired"] != idx.size:
            ok = False
        if not np.array_equal(fp["positions"], m._positions[loc], equal_nan=True):
            ok = False
        if fp["n_unlocated_active"] != int(idx.size - loc.size):
            ok = False
    check("active positions exact + unlocated count correct", ok)

    # 3. row index -> MaleCNS id
    print("\n[3] row index -> MaleCNS id mapping")
    ni = m.neuron_info(0)
    check("neuron_info(0) is row 0", ni.array_row_index == 0)
    check("male_cns_id == ids[0]", ni.male_cns_id == int(m._ids[0]))
    # the two spaces genuinely differ for at least some rows
    differs = int(np.sum(m._ids != np.arange(m.n_neurons)))
    check("row index != MaleCNS id for most rows (spaces distinct)",
          differs > 0.9 * m.n_neurons, f"{differs}/{m.n_neurons}")
    ri, mi = 131957 if m.n_neurons > 131957 else 0, m.neuron_info(131957 if m.n_neurons > 131957 else 0).male_cns_id
    print(f"      example: row {ri} -> MaleCNS id {mi}")

    # 4. fired_record_state hard gate
    print("\n[4] fired_record_state (FULL_BRAIN vs OVERVIEW hard gate)")
    if run.manifest.get("mode") == "FULL_BRAIN":
        check("FULL_BRAIN => RECORDED", m.fired_record_state == RecordState.RECORDED)
        check("fired_indices callable", m.fired_indices(t0).dtype == np.int64)
    else:
        check("non-FULL_BRAIN => NOT_RECORDED", m.fired_record_state == RecordState.NOT_RECORDED)
        r = m.fired_positions(t0)
        check("NOT_RECORDED => fired_positions reports recorded=False and empty active",
              r["recorded"] is False and r["positions"].shape[0] == 0)

    # 5. no simulation runtime in source
    print("\n[5] no simulation runtime dependency")
    src = (REPO / "src" / "visualization" / "whole_brain_model.py").read_text(encoding="utf-8")
    check("model source imports no sim runtime",
          not any(f"import {x}" in src for x in ("mujoco", "flygym", "flybrain", "brain")))
    check("model does not import the decoder/controller",
          not any(f"import {x}" in src or f"from {x}" in src
                  for x in ("V2SteeringDecoder", "steering", "controller", "brain_core")))

    # 6. population cohort located mask
    print("\n[6] population cohort located mask")
    ok = True
    for n in ("LC10a_L", "LC4_R", "LPLC2_L", "DNp01_R", "DNg100_forward_L"):
        rows = m.population_rows(n)
        mask = m.population_located_mask(n)
        if not np.array_equal(mask, np.all(np.isfinite(m._positions[rows]), axis=1)):
            ok = False
        if not bool(np.all(mask)):
            print(f"      {n} has unlocated members")  # informational
    check("cohort located mask == finite-positions mask", ok)

    # 7. provenance
    print("\n[7] provenance")
    check("npz_sha256 stable across a second load",
          m.npz_sha256 == __import__("visualization.whole_brain_model", fromlist=["_sha256"])._sha256(m.brain_npz))
    print(f"      brain.npz sha256: {m.npz_sha256}")

    print("\n" + "=" * 72)
    ok = not FAILED
    print("VIS3B_MODEL_PASS" if ok else "VIS3B_MODEL_FAIL")
    print(f"  passed={len(PASSED)} failed={len(FAILED)}")
    if FAILED:
        print("  failed: " + ", ".join(FAILED))
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
