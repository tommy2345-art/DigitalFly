"""Closure-5 -- COCKPIT_FRAME_CAPTURE_PASS gate.

Unblocks the video export by proving the WHOLE-cockpit capture mechanism actually
captures the embedded VisPy GL surface (not just a correct Qt UI with a blank GL
region). Renders a small set of representative ticks, checks each region, and
writes the frames for eyeballing.

Must run with a REAL platform + real GL context (a desktop Qt platform; the
offscreen plugin cannot create a GL context). Run:

  set QT_SCALE_FACTOR=1
  .venv-vis\\Scripts\\python.exe -X utf8 tests\\cockpit_capture_gate.py

Read-only over the recording.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
REPO = _HERE.parent.parent
for p in (str(REPO / "src"), str(REPO / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

RUN = REPO / "recordings" / "demo" / "v1.1_canonical_full"
OUT = RUN.parent / "_capture_probe"

# Representative ticks: start, a strong ESCAPE tick, a high-fired-count tick,
# the tick with max |LC10a lateralization|, and the last tick.
PROBE_TICKS = [250, 290, 700, 1000, 1749]

CHECK = []
def chk(name, ok, detail=""):
    CHECK.append((name, bool(ok), detail))


def _nonblank(rgb):
    g = rgb[..., :3].astype(np.int32)
    return float((g.mean(axis=2) < 250).mean())


def main():
    import os
    os.environ["QT_SCALE_FACTOR"] = "1"
    os.environ.pop("QT_QPA_PLATFORM", None)  # need a real GL context

    import json
    prov = json.loads((RUN / "DEMO_PROVENANCE.json").read_text(encoding="utf-8"))
    acc = prov["acceptance_summary"]

    import vispy
    vispy.use("pyqt6")
    from PyQt6 import QtCore, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    from visualization.cockpit import build_cockpit
    from visualization.export_capture import capture_cockpit_frame, fit_to_canvas

    ck = build_cockpit(RUN)
    ck.resize(1920, 1080)
    ck.show()
    for _ in range(8):
        app.processEvents()

    nat = ck.brain_panel.canvas.native
    OUT.mkdir(parents=True, exist_ok=True)

    import imageio.v3 as iio
    per_tick = {}
    for t in PROBE_TICKS:
        ck.seek_and_settle(t)
        ck.header.repaint()
        raw = capture_cockpit_frame(ck)
        rh, rw = raw.shape[:2]
        tl = nat.mapTo(ck, QtCore.QPoint(0, 0))
        gx0, gy0 = max(0, tl.x()), max(0, tl.y())
        gx1, gy1 = min(rw, gx0 + nat.width()), min(rh, gy0 + nat.height())
        gl = raw[gy0:gy1, gx0:gx1, :3].astype(np.int32)
        r, g, b = gl[..., 0], gl[..., 1], gl[..., 2]
        red = int(((r > 120) & (r - g > 50) & (r - b > 50)).sum())
        slate = int(((b > 80) & (b - r >= 0) & (np.abs(g - b) < 40) &
                     (np.abs(r - g) < 60)).sum())
        hdr = ck.header.text()
        hud = ck.brain_panel._hud.text()
        fr = fit_to_canvas(raw, 1920, 1080)
        per_tick[t] = dict(
            raw_shape=[int(rw), int(rh)],
            shape=[int(fr.shape[1]), int(fr.shape[0])],
            gl_rect=[gx0, gy0, gx1, gy1],
            gl_nonblank=_nonblank(raw[gy0:gy1, gx0:gx1]),
            gl_red=red, gl_slate=slate,
            header=hdr, hud=hud,
            overall_nonblank=_nonblank(fr),
        )
        iio.imwrite(OUT / f"frame_{t:04d}.png", fr)

    # --- checks -------------------------------------------------------------
    chk("capture_size_fixed",
        all(v["shape"] == [1920, 1080] for v in per_tick.values()),
        str(per_tick[PROBE_TICKS[0]]["shape"]))

    # body region: left half of the middle band, nonblank
    # population region: band below the top row, nonblank
    fr0 = iio.imread(OUT / f"frame_{PROBE_TICKS[0]:04d}.png")
    h, w = fr0.shape[:2]
    chk("header_region_nonblank", _nonblank(fr0[0:60, :]) > 0.02,
        f"{_nonblank(fr0[0:60, :]):.4f}")
    chk("body_region_nonblank", _nonblank(fr0[100:h // 2, 0:w // 2]) > 0.05,
        f"{_nonblank(fr0[100:h // 2, 0:w // 2]):.4f}")
    chk("population_region_nonblank",
        _nonblank(fr0[h // 2:h - 100, :]) > 0.05,
        f"{_nonblank(fr0[h // 2:h - 100, :]):.4f}")

    # brain (GL) region: nonblank + active markers on known-active ticks
    for t in PROBE_TICKS:
        v = per_tick[t]
        chk(f"brain_region_nonblank_t{t}", v["gl_nonblank"] > 0.01,
            f"{v['gl_nonblank']:.4f}")
        chk(f"brain_active_markers_visible_t{t}", v["gl_red"] > 50,
            f"red={v['gl_red']}")

    # header tick text correct
    for t in PROBE_TICKS:
        chk(f"header_tick_text_t{t}", f"brain_tick {t} " in per_tick[t]["header"],
            per_tick[t]["header"][:40])
    # disclosure present in HUD
    chk("hud_located_unlocated_disclosure",
        "140,638 located / 166,700 total" in per_tick[290]["hud"]
        and "26,062 unlocated" in per_tick[290]["hud"])
    chk("hud_per_tick_counters",
        "Fired:" in per_tick[290]["hud"] and "located/rendered" in per_tick[290]["hud"]
        and "unlocated" in per_tick[290]["hud"])

    # escape tick present in acceptance summary (sanity that we probed a real one)
    chk("probed_a_real_escape_tick", 290 in acc.get("escape_ticks", []))

    (OUT / "capture_report.json").write_text(
        json.dumps(per_tick, indent=2), encoding="utf-8")

    passed = sum(1 for _, ok, _ in CHECK if ok)
    failed = len(CHECK) - passed
    print("=" * 72)
    for name, ok, detail in CHECK:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:36s} {detail}")
    print("=" * 72)
    print(f"wrote probe frames + capture_report.json -> {OUT}")
    print(f"COCKPIT_FRAME_CAPTURE_PASS passed={passed} failed={failed}")
    print(f"COCKPIT_FRAME_CAPTURE_PASS = {failed == 0}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
