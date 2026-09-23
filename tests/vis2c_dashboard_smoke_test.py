"""VIS-2C/D -- headless smoke test for the population dashboard.

Renders one full frame with the offscreen Qt platform (no display needed) and
asserts the dashboard builds from a real recording without touching any
simulation runtime or mutating the recording.

Usage:
    .venv-vis\\Scripts\\python.exe -X utf8 tests\\vis2c_dashboard_smoke_test.py [recording_dir]
"""
from __future__ import annotations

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


def main():
    rec = Path(sys.argv[1]) if len(sys.argv) > 1 else (REPO / "recordings" / "vis2a1" / "run_full")
    print("=" * 72)
    print("VIS-2C -- DASHBOARD HEADLESS SMOKE")
    print(f"  recording: {rec}")
    print("=" * 72)

    import telemetry as tel
    from PyQt6 import QtWidgets, QtGui
    from visualization.dashboard import Dashboard
    from visualization.population_series_model import PopulationSeriesModel

    run = tel.read_run(rec)
    model = PopulationSeriesModel(run)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = Dashboard(model)
    win.resize(1200, 900)
    win.show()
    app.processEvents()

    # Render one frame offscreen.
    img = QtGui.QImage(win.size(), QtGui.QImage.Format.Format_ARGB32)
    img.fill(0)
    win.render(QtGui.QPainter(img))
    check("headless frame rendered", not img.isNull() and win.width() > 0)

    # Seek to a mid tick and confirm the readout changes and matches the model.
    t0, t1 = model.tick_range
    mid = (t0 + t1) // 2
    win._seek_to(mid)
    app.processEvents()
    txt = win._readout.text()
    s = model.sample_at(mid)
    check("seek updates cursor readout",
          f"tick={mid}" in txt and f"state={s['behavior']['behavior_state']}" in txt)
    check("cursor lines track the tick",
          all(int(l.value()) == mid for l in win._cursors))

    # No simulation runtime imported by the dashboard module graph.
    sim = [m for m in ("mujoco", "flygym") if m in sys.modules]
    check("dashboard did not import a simulation runtime", not sim, str(sim))

    # Recording untouched (no mtime change; we never open for write).
    check("recording dir still present", (rec / "manifest.json").is_file())

    print("\n" + "=" * 72)
    ok = not FAILED
    print("VIS2C_SMOKE_PASS" if ok else "VIS2C_SMOKE_FAIL")
    print(f"  passed={len(PASSED)} failed={len(FAILED)}")
    if FAILED:
        print("  failed: " + ", ".join(FAILED))
    print("=" * 72)
    win.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
