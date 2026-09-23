"""Closure-5 -- canonical VIS-4 demo video export.

PRESENTATION/EXPORT ONLY. This script NEVER steps the simulation, NEVER
recomputes telemetry, NEVER calls mj_step/brain.step, and NEVER writes to the
recording. It replays the canonical recording in the released VIS-4 cockpit and
writes EXACTLY one video frame per recorded ACTIVE brain_tick.

Fidelity contract:

    frame n  <->  brain_tick (ACTIVE_first_tick + n)      for n in 0..N-1
    N frames / 50 fps = 30.000 s, matching 1500 ticks x 20 ms = 30.000 s

Export is driven by tick, not by wall-clock playback: for each tick we seek the
shared clock, let Qt + VisPy finish, capture the WHOLE cockpit window (including
the embedded GL brain map), and write one frame. No screen recording, no Play.

Usage:
  set QT_SCALE_FACTOR=1
  .venv-vis\\Scripts\\python.exe -X utf8 scripts\\export_v11_demo_video.py \
      --recording recordings/demo/v1.1_canonical_full \
      --out recordings/demo/DigitalFly_V1.1.1_VIS4_Demo_30s.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
REPO = _HERE.parent.parent
for p in (str(REPO / "src"), str(REPO / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT_W, OUT_H = 1920, 1080
FPS = 50
DISCLAIMER = "Recorded replay -- no re-simulation"


def _overlay_disclaimer(img: np.ndarray, text: str = DISCLAIMER) -> np.ndarray:
    """Burn a small unobtrusive corner label. No interpretive text."""
    from PyQt6 import QtCore, QtGui
    h, w = img.shape[:2]
    qimg = QtGui.QImage(img.tobytes(), w, h, w * 4,
                        QtGui.QImage.Format.Format_RGBA8888)
    qimg = qimg.copy()
    p = QtGui.QPainter(qimg)
    try:
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        font = QtGui.QFont("Consolas")
        font.setPointSize(11)
        font.setBold(True)
        p.setFont(font)
        fm = QtGui.QFontMetrics(font)
        tw = fm.horizontalAdvance(text)
        th = fm.height()
        pad = 8
        x = w - tw - pad * 3
        y = h - th - pad * 3
        p.setBrush(QtGui.QColor(0, 0, 0, 150))
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        p.drawRoundedRect(x - pad, y - pad, tw + pad * 2, th + pad * 2, 6, 6)
        p.setPen(QtGui.QColor(255, 255, 255, 235))
        p.drawText(x, y + fm.ascent(), text)
    finally:
        p.end()
    bpl = qimg.bytesPerLine()
    ptr = qimg.constBits()
    ptr.setsize(h * bpl)
    out = np.frombuffer(bytes(ptr), np.uint8).reshape(h, bpl // 4, 4)[:, :w, :].copy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", default=str(
        REPO / "recordings" / "demo" / "v1.1_canonical_full"))
    ap.add_argument("--out", default=str(
        REPO / "recordings" / "demo" / "DigitalFly_V1.1.1_VIS4_Demo_30s.mp4"))
    ap.add_argument("--width", type=int, default=OUT_W)
    ap.add_argument("--height", type=int, default=OUT_H)
    ap.add_argument("--fps", type=int, default=FPS)
    args = ap.parse_args()

    run = Path(args.recording)
    out_mp4 = Path(args.out)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    import os
    os.environ["QT_SCALE_FACTOR"] = "1"

    prov = json.loads((run / "DEMO_PROVENANCE.json").read_text(encoding="utf-8"))

    # Derive the frame range from the RECORDING (authoritative), not from a
    # provenance label, so the mapping is exactly one frame per recorded
    # ACTIVE tick. Cross-check against provenance.
    import telemetry as tel
    _rr = tel.read_run(run)
    _nt = _rr.neural()
    t_first = int(_nt.ticks[0])
    t_last = int(_nt.ticks[-1])
    n_frames = t_last - t_first + 1
    if int(prov["ACTIVE_first_tick"]) != t_first:
        raise SystemExit(
            f"provenance ACTIVE_first_tick {prov['ACTIVE_first_tick']} != "
            f"recording first tick {t_first}")
    if int(prov.get("recorded_tick_count", n_frames)) != n_frames:
        raise SystemExit(
            f"provenance recorded_tick_count {prov.get('recorded_tick_count')} "
            f"!= recording tick count {n_frames}")
    print(f"frame mapping: frame n <-> brain_tick {t_first}+n   "
          f"({n_frames} frames @ {args.fps} fps = "
          f"{n_frames / args.fps:.3f} s)   last tick {t_last}")

    import vispy
    vispy.use("pyqt6")
    from PyQt6 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    from visualization.cockpit import build_cockpit
    from visualization.export_capture import capture_cockpit_frame, fit_to_canvas

    ck = build_cockpit(run)
    ck.resize(1920, 1080)
    ck.show()
    for _ in range(10):
        app.processEvents()

    import imageio
    writer = imageio.get_writer(
        str(out_mp4), fps=args.fps, codec="libx264", quality=8,
        pixelformat="yuv420p", macro_block_size=None,
        ffmpeg_params=["-movflags", "+faststart"],
    )

    frames_written = 0
    try:
        for n in range(n_frames):
            tick = t_first + n
            ck.seek_and_settle(tick)
            ck.header.repaint()
            raw = capture_cockpit_frame(ck)
            fr = fit_to_canvas(raw, args.width, args.height)
            fr = _overlay_disclaimer(fr)
            writer.append_data(fr[..., :3])
            frames_written += 1
            if n % 100 == 0 or n == n_frames - 1:
                print(f"  frame {n+1}/{n_frames}  brain_tick {tick}")
    finally:
        writer.close()
        ck.close()

    print(f"frames_written={frames_written}")
    print(f"VIDEO_WRITTEN={out_mp4}")


if __name__ == "__main__":
    main()
