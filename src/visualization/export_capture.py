"""Closure-5 -- deterministic full-cockpit frame capture.

Captures the WHOLE VIS-4 cockpit window (header + VIS-1 body + VIS-3 whole-brain
GL map + VIS-2 populations + timeline/HUD) as one image per brain_tick. This is a
PRESENTATION/EXPORT helper only: it never steps the simulation, never recomputes
telemetry, and never mutates the recording.

Design note (why not just QWidget.grab()): a QWidget containing an embedded
OpenGL child (the VisPy SceneCanvas ``canvas.native``) can grab a correct Qt UI
with a BLANK GL region depending on the platform plugin. To be safe we composite:

    * the Qt window grab provides every non-GL region (header, panels, HUD text,
      timeline), with the GL widget's rect left as-is;
    * the VisPy canvas framebuffer is read directly via ``canvas.render()`` and
      pasted into the GL widget's rect in window coordinates.

If the direct grab already contains a non-blank GL region we still paste (it is
idempotent and guarantees one recorded tick per frame).

Requires a real window/platform with a working GL context (glfw or a desktop Qt
platform). Headless ``offscreen`` cannot create a GL context and is rejected.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
REPO = _HERE.parent.parent.parent
SRC = _HERE.parent.parent
for p in (str(SRC), str(REPO / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _nonzero_ratio(rgb: np.ndarray) -> float:
    if rgb.size == 0:
        return 0.0
    g = rgb[..., :3].astype(np.int32)
    return float((g.mean(axis=2) < 250).mean())


def capture_cockpit_frame(ck, *, tries: int = 6, settle_ms: int = 30):
    """Return one RGBA uint8 image of the whole cockpit window.

    Drives Qt + the VisPy canvas so the GL framebuffer is up to date for the
    current tick, then composites the GL surface over the Qt grab.
    """
    from PyQt6 import QtCore, QtGui, QtWidgets
    bp = ck.brain_panel
    canvas = bp.canvas

    # Let Qt and VisPy finish all pending work for the current tick.
    for _ in range(tries):
        QtWidgets.QApplication.processEvents()
        try:
            canvas.update()
        except Exception:
            pass
        QtWidgets.QApplication.processEvents()
        QtCore.QThread.msleep(settle_ms)

    qimg = ck.grab().toImage().convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
    w, h = qimg.width(), qimg.height()
    bpl = qimg.bytesPerLine()
    ptr = qimg.constBits()
    ptr.setsize(h * bpl)
    win = np.frombuffer(bytes(ptr), np.uint8).reshape(h, bpl // 4, 4)[:, :w, :].copy()

    # GL framebuffer, straight from VisPy (authoritative GL pixels).
    gl = None
    try:
        gl = np.asarray(canvas.render()).copy()  # (gh, gw, 4)
    except Exception:
        gl = None

    if gl is not None and gl.ndim == 3 and gl.shape[2] >= 3 and gl.size:
        # Map the GL widget rect into window coordinates.
        tl = bp.canvas.native.mapTo(ck, QtCore.QPoint(0, 0))
        gw = bp.canvas.native.width()
        gh = bp.canvas.native.height()
        x0, y0 = max(0, tl.x()), max(0, tl.y())
        x1, y1 = min(w, x0 + gw), min(h, y0 + gh)
        if x1 > x0 and y1 > y0:
            sub = gl
            # Nearest-neighbour resize of the GL frame to the widget rect.
            sh, sw = y1 - y0, x1 - x0
            yi = (np.arange(sh) * (sub.shape[0] / sh)).astype(np.int64).clip(0, sub.shape[0] - 1)
            xi = (np.arange(sw) * (sub.shape[1] / sw)).astype(np.int64).clip(0, sub.shape[1] - 1)
            resized = sub[yi][:, xi]
            if resized.shape[2] == 3:
                a = np.full(resized.shape[:2] + (1,), 255, np.uint8)
                resized = np.concatenate([resized, a], axis=2)
            win[y0:y1, x0:x1, :] = resized[..., :4]

    return win


def fit_to_canvas(img: np.ndarray, out_w: int = 1920, out_h: int = 1080,
                  bg=(255, 255, 255, 255)) -> np.ndarray:
    """Deterministically fit ``img`` into an exact ``out_w x out_h`` RGBA canvas.

    Preserves the source aspect ratio (nearest-neighbour, no smoothing), centred,
    padded with ``bg``. NEVER crops the source, so no panel/HUD is lost. Used to
    hold the export resolution fixed regardless of on-screen window geometry.
    """
    src = np.asarray(img)
    sh, sw = src.shape[:2]
    if src.shape[2] == 3:
        a = np.full(src.shape[:2] + (1,), 255, np.uint8)
        src = np.concatenate([src, a], axis=2)
    scale = min(out_w / sw, out_h / sh)
    dw, dh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    yi = (np.arange(dh) * (sh / dh)).astype(np.int64).clip(0, sh - 1)
    xi = (np.arange(dw) * (sw / dw)).astype(np.int64).clip(0, sw - 1)
    scaled = src[yi][:, xi]
    canvas = np.empty((out_h, out_w, 4), np.uint8)
    canvas[..., :] = np.asarray(bg, np.uint8)
    y0 = (out_h - dh) // 2
    x0 = (out_w - dw) // 2
    canvas[y0:y0 + dh, x0:x0 + dw, :] = scaled[..., :4]
    return canvas


def capture_is_healthy(win: np.ndarray, *, gl_rect=None) -> dict:
    """Structural health of a captured frame (not an aesthetic judgement)."""
    rep = {"shape": tuple(int(x) for x in win.shape)}
    rep["overall_nonblank_ratio"] = _nonzero_ratio(win)
    if gl_rect is not None:
        x0, y0, x1, y1 = gl_rect
        rep["gl_region_nonblank_ratio"] = _nonzero_ratio(win[y0:y1, x0:x1])
        g = win[y0:y1, x0:x1, :3].astype(np.int32)
        r, gg, b = g[..., 0], g[..., 1], g[..., 2]
        rep["gl_region_red_pixels"] = int(((r > 120) & (r - gg > 50) & (r - b > 50)).sum())
        rep["gl_region_slate_pixels"] = int(((b > 80) & (b - r >= 0) &
                                             (np.abs(gg - b) < 40) & (np.abs(r - gg) < 60)).sum())
    return rep
