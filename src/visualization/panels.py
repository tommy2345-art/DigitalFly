"""VIS-4B -- passive cockpit panels.

Each panel is a plain QWidget that renders exactly ONE recorded tick and exposes
``set_tick(k)``. Panels hold NO timer and NO current-tick state of their own:
the shared :class:`ReplayClock` (VIS-4A) is the only time authority and pushes
``set_tick`` on every change.

Three panels, one per PASSED viewer:

  BodyPanel       -- VIS-1 3D body replay (MuJoCo offscreen -> QImage).
                     Pose comes from ReplayModel.pose_at(k) which is
                     mj_forward() ONLY (never mj_step / brain / controller).
  PopulationPanel -- VIS-2 population dashboard (pyqtgraph), cursor moved to k.
  BrainPanel      -- VIS-3 whole-brain map (VisPy), active cloud for tick k.

Science discipline preserved end to end:
  * ``brain_tick`` is the only key; ``sim_time`` is display only.
  * "0 fired" (RECORDED) and "NOT_RECORDED" stay explicitly distinct.
  * unlocated active neurons are DISCLOSED, never plotted at the origin.
  * no smoothing, no interpolation, no data mutation.

This module imports telemetry + the three viewer models, but NO simulation
stepping: MuJoCo here is used for mj_forward() rendering of recorded state only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
REPO = _HERE.parent.parent.parent            # <repo>
SRC = _HERE.parent.parent                    # <repo>/src
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from visualization.population_series_model import (  # noqa: E402
    PopulationSeriesModel, RecordState)
from visualization.whole_brain_model import WholeBrainActivityModel  # noqa: E402

from PyQt6 import QtCore, QtGui, QtWidgets  # noqa: E402


# ===========================================================================
# VIS-1 -- body replay panel (MuJoCo offscreen -> QImage)
# ===========================================================================

class BodyPanel(QtWidgets.QWidget):
    """Passive 3D body-replay panel. ``set_tick(k)`` shows the recorded pose.

    Uses an offscreen MuJoCo renderer and displays the frame in a QLabel. No
    interactive GL context is created here, which keeps the cockpit integration
    risk low (per the VIS-4 plan). ReplayModel.pose_at does mj_forward() ONLY.
    """

    def __init__(self, replay_model, width: int = 480, height: int = 360,
                 parent=None):
        super().__init__(parent)
        from visualization.mujoco_replay import (make_renderer,
                                                 make_follow_camera,
                                                 aim_camera_at_fly)
        self.rm = replay_model
        self._w, self._h = int(width), int(height)
        self._renderer = make_renderer(self.rm.sim, self._w, self._h)
        self._camera = make_follow_camera(self.rm.model)
        self._aim = aim_camera_at_fly
        # thorax body id (same convention as the VIS-1 player / mp4 export)
        import mujoco
        self._thorax_id = 0
        m = self.rm.model
        for i in range(m.nbody):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i)
            if nm and nm.endswith("c_thorax"):
                self._thorax_id = i
                break

        self._label = QtWidgets.QLabel()
        self._label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._label.setMinimumSize(self._w, self._h)
        self._info = QtWidgets.QLabel("--")
        self._info.setStyleSheet("font-family:Consolas,monospace; font-size:10pt;")

        lay = QtWidgets.QVBoxLayout(self)
        title = QtWidgets.QLabel("VIS-1  body replay (canonical arena)")
        title.setStyleSheet("font-weight:600;")
        lay.addWidget(title)
        lay.addWidget(self._label, stretch=1)
        lay.addWidget(self._info)

        self.last_tick = None
        self.last_frame_sha = None

    def set_tick(self, tick: int):
        tick = int(tick)
        if tick == self.last_tick:
            return
        pose = self.rm.pose_at(tick)  # mj_forward ONLY
        self._aim(self._camera, self.rm.data, self._thorax_id)
        frame = self.rm.render_at(tick, self._renderer, self._camera)
        h, w = frame.shape[:2]
        img = QtGui.QImage(frame.data, w, h, 3 * w,
                           QtGui.QImage.Format.Format_RGB888)
        # copy: QImage does not own the numpy buffer
        self._label.setPixmap(QtGui.QPixmap.fromImage(img.copy()))
        self.last_tick = tick
        import hashlib
        self.last_frame_sha = hashlib.sha256(
            np.ascontiguousarray(frame).tobytes()).hexdigest()[:16]
        self._info.setText(
            f"tick={tick}  t={pose['sim_time']:.3f}s  "
            f"state={pose['behavior_state']}")

    def close(self):
        try:
            self._renderer.close()
        except Exception:
            pass


# ===========================================================================
# VIS-2 -- population dashboard panel (pyqtgraph)
# ===========================================================================

class PopulationPanel(QtWidgets.QWidget):
    """Passive population dashboard. ``set_tick(k)`` moves the shared cursor.

    Reuses the VIS-2C construction (all curves drawn once from recorded data),
    but strips the panel's own slider/seek/timer: the shared clock owns time.
    """

    def __init__(self, model: PopulationSeriesModel, parent=None):
        super().__init__(parent)
        import pyqtgraph as pg
        from visualization.dashboard import (_VISUAL, _DESCENDING, _COL_L,
                                             _COL_R, _series_xy)
        self.model = model
        self._pg = pg
        pg.setConfigOptions(antialias=True)

        t0, t1 = model.tick_range
        self._t0, self._t1 = t0, t1

        lay = QtWidgets.QVBoxLayout(self)
        title = QtWidgets.QLabel("VIS-2  recorded population dashboard")
        title.setStyleSheet("font-weight:600;")
        lay.addWidget(title)

        self._plot = pg.GraphicsLayoutWidget()
        lay.addWidget(self._plot, stretch=1)

        self._row = 0
        self._pA = self._add_panel("A. visual populations",
                                   "mean_rate_hz_per_neuron  (Hz/neuron, 20-ms bin)")
        for lp, rp in _VISUAL:
            self._rate(self._pA, lp, _COL_L)
            self._rate(self._pA, rp, _COL_R)

        self._pB = self._add_panel("B. descending neurons (impulse / raster)",
                                   "spike = impulse, 20-ms bin")
        for lp, rp in _DESCENDING:
            self._impulse(self._pB, lp, _COL_L, +1)
            self._impulse(self._pB, rp, _COL_R, -1)

        self._pC = self._add_panel("C. Steering V2 decoder -- 200 ms rolling",
                                   "Hz/neuron (frozen decoder; NOT raw 20-ms)")
        self._rate(self._pC, "steering_rate_L_200ms", _COL_L, decoder=True)
        self._rate(self._pC, "steering_rate_R_200ms", _COL_R, decoder=True)

        self._pD = self._add_panel("D. behavior timeline", "state / flags")
        self._behavior(self._pD)

        for p in (self._pB, self._pC, self._pD):
            p.setXLink(self._pA)

        self._cursors = []
        for p in (self._pA, self._pB, self._pC, self._pD):
            line = pg.InfiniteLine(angle=90, movable=False,
                                   pen=pg.mkPen((0, 0, 0), width=1,
                                                style=QtCore.Qt.PenStyle.DashLine))
            p.addItem(line)
            self._cursors.append(line)

        self._readout = QtWidgets.QLabel()
        self._readout.setStyleSheet("font-family:Consolas,monospace; font-size:9pt;")
        lay.addWidget(self._readout)

        self.last_tick = None
        self.set_tick(t0)

    # -- construction helpers ------------------------------------------------

    def _add_panel(self, title, ylabel):
        p = self._plot.addPlot(row=self._row, col=0)
        self._row += 1
        p.setTitle(title, size="9pt")
        p.setLabel("left", ylabel, size="7pt")
        p.setLabel("bottom", "brain_tick", size="7pt")
        p.showGrid(x=True, y=True, alpha=0.2)
        return p

    def _rate(self, plot, name, color, decoder=False):
        from visualization.dashboard import _series_xy
        if decoder:
            ticks = self.model.decoder.brain_tick
            vals = getattr(self.model.decoder, name)()
        else:
            s = self.model.population(name)
            ticks = s.brain_tick
            vals = s.mean_rate_hz_per_neuron()
        x, y = _series_xy(ticks, vals)
        plot.plot(x, y, pen=self._pg.mkPen(color, width=1.5), name=name)

    def _impulse(self, plot, name, color, side):
        s = self.model.population(name)
        ticks = np.asarray(s.brain_tick, dtype=float)
        spike = np.asarray(s.spike_count_tick(), dtype=float)
        rate = np.asarray(s.mean_rate_hz_per_neuron(), dtype=float)
        nz = spike > 0
        if not nz.any():
            return
        xs = np.repeat(ticks[nz], 3)
        v = rate[nz] * side
        base = np.zeros((nz.sum(), 3))
        base[:, 1] = v
        plot.plot(xs, base.reshape(-1), pen=self._pg.mkPen(color, width=1.2),
                  connect="pairs", name=name)
        plot.plot(ticks[nz], v, pen=None,
                  symbol="t" if side > 0 else "t1", symbolSize=7,
                  symbolBrush=self._pg.mkBrush(color))

    def _behavior(self, plot):
        plot.setYRange(-0.5, 1.5)
        ticks = self.model.decoder.brain_tick
        states = self.model.behavior.behavior_state()
        self._state_names = sorted({str(x) for x in states})
        ymap = {n: float(i) for i, n in enumerate(self._state_names)}
        yv = np.array([ymap[str(s)] for s in states])
        plot.plot(np.asarray(ticks, float), yv,
                  pen=self._pg.mkPen((40, 40, 40), width=1.3))
        esc = np.asarray(self.model.behavior.escape_cmd(), dtype=bool)
        if esc.any():
            plot.plot(np.asarray(ticks, float)[esc], yv[esc], pen=None,
                      symbol="o", symbolSize=6,
                      symbolBrush=self._pg.mkBrush((200, 40, 40)))

    # -- passive update ------------------------------------------------------

    def set_tick(self, tick: int):
        tick = min(max(int(tick), self._t0), self._t1)
        if tick == self.last_tick:
            return
        for line in self._cursors:
            line.setPos(tick)
        s = self.model.sample_at(tick)
        vis = self.model.visual_populations
        desc = self.model.descending_populations
        rs = s["fired_record_state"].value
        lines = [
            f"tick={tick}  t={s['sim_time']:.3f}s  fired={rs}  "
            f"state={s['behavior']['behavior_state']}",
            "  " + "  ".join(
                f"{n}={s['populations'][n]['mean_rate_hz_per_neuron']:6.2f}"
                for n in vis),
            "  " + "  ".join(
                f"{n}={s['populations'][n]['mean_rate_hz_per_neuron']:6.2f}"
                for n in desc),
            f"  dec L={s['decoder']['steering_rate_L_200ms']:6.2f} "
            f"R={s['decoder']['steering_rate_R_200ms']:6.2f} "
            f"turn={s['decoder']['turn_cmd']:+.3f} "
            f"esc={s['decoder']['escape_cmd']}",
        ]
        self._readout.setText("\n".join(lines))
        self.last_tick = tick

    def cursor_text(self) -> str:
        return self._readout.text()


# ===========================================================================
# VIS-3 -- whole-brain map panel (VisPy)
# ===========================================================================

class BrainPanel(QtWidgets.QWidget):
    """Passive whole-brain map. ``set_tick(k)`` updates the active cloud.

    Wraps a VisPy SceneCanvas. The backend MUST already be initialised by the
    shell (``vispy.use('pyqt6')``) BEFORE this is constructed.

    A1 (V1.2): optional anatomical presentation. Default OFF leaves the VIS-3
    behaviour byte-identical (grey cloud, red active). Turning it on only
    re-styles / filters the STATIC background; the active (fired) set and the
    reported tick never change.
    """

    def __init__(self, model: WholeBrainActivityModel, parent=None,
                 anatomy: bool = False):
        super().__init__(parent)
        from vispy import scene
        from vispy.scene.visuals import Markers
        from visualization.whole_brain_viewer import (
            _BG_COLOR, _ACTIVE_COLOR, _BG_SIZE, _BG_SIZE_ANATOMY, _ACTIVE_SIZE,
            _ACTIVE_SIZE_ANATOMY, _auto_distance, _HIGHLIGHT_COLOR)
        from visualization.anatomy import AnatomyModel

        self.model = model
        self._scene = scene
        self._Markers = Markers
        self._BG_COLOR, self._ACTIVE_COLOR = _BG_COLOR, _ACTIVE_COLOR
        self._BG_SIZE, self._ACTIVE_SIZE = _BG_SIZE, _ACTIVE_SIZE
        self._BG_SIZE_ANATOMY = _BG_SIZE_ANATOMY
        self._ACTIVE_SIZE_ANATOMY = _ACTIVE_SIZE_ANATOMY
        self._HIGHLIGHT_COLOR = _HIGHLIGHT_COLOR
        self._auto_distance = _auto_distance

        self.anatomy = AnatomyModel(model, level="compartment")
        self.anatomy_on = False
        self._visible = None
        self._side = "ALL"
        self._highlight_rows = None
        self.region_activity = {}
        self._baseline = None

        lay = QtWidgets.QVBoxLayout(self)
        title = QtWidgets.QLabel("VIS-3  whole-brain activity map")
        title.setStyleSheet("font-weight:600;")
        lay.addWidget(title)
        lay.addWidget(self._build_experimental_controls())

        self.canvas = scene.SceneCanvas(keys=None, show=False, bgcolor="white",
                                        size=(640, 480))
        lay.addWidget(self.canvas.native, stretch=1)
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = "turntable"
        self.view.camera.fov = 0

        bg = model.background_positions()
        self.background_count = int(bg.shape[0])
        self._bg_rows = np.asarray(model.background_row_indices(), dtype=np.int64)
        self._bg = Markers(parent=self.view.scene)
        self._bg.set_data(bg, face_color=_BG_COLOR, edge_color=None,
                          size=_BG_SIZE, symbol="o")
        self._active = Markers(parent=self.view.scene)
        # Fired points draw on top of the background cloud (see VIS-3C note:
        # depth testing would hide them inside the dense cloud).
        self._active.set_gl_state(depth_test=False, blend=True,
                                  blend_func=("src_alpha",
                                              "one_minus_src_alpha"))
        self._dummy = (np.asarray(bg[:1], np.float32) if bg.size
                       else np.zeros((1, 3), np.float32))
        self._set_active(np.empty((0, 3), np.float32))
        try:
            self.view.camera.set_range()   # no-ARG form (see VIS-3C notes)
        except Exception:
            self.view.camera.center = tuple(float(x) for x in bg.mean(axis=0))
            self.view.camera.distance = _auto_distance(bg)

        self.legend = QtWidgets.QLabel()
        self.legend.setStyleSheet("font-size:8pt;")
        self.legend.setVisible(False)
        lay.addWidget(self.legend)

        self._hud = QtWidgets.QLabel()
        self._hud.setStyleSheet("font-family:Consolas,monospace; font-size:9pt;")
        lay.addWidget(self._hud)

        self.active_count = 0
        self.active_unlocated = 0
        self.active_hidden_by_focus = 0
        self.last_tick = None
        self.set_tick(model.tick_range[0])
        if anatomy:
            self.set_anatomy(True)

    # -- A1 controls ---------------------------------------------------------

    def _build_experimental_controls(self) -> QtWidgets.QWidget:
        box = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)

        self.chk_anatomy = QtWidgets.QCheckBox("anatomy colours")
        self.chk_anatomy.stateChanged.connect(
            lambda _s: self.set_anatomy(self.chk_anatomy.isChecked()))
        row.addWidget(self.chk_anatomy)

        # One "focus" control drives BOTH the visible layer and the camera, so
        # what you select is what you see framed. No hidden second state.
        self.cmb_focus = QtWidgets.QComboBox()
        for label, regions in self.FOCUS_ITEMS:
            self.cmb_focus.addItem(label, regions)
        self.cmb_focus.currentIndexChanged.connect(lambda _i: self._apply_focus())
        row.addWidget(self.cmb_focus)

        self.cmb_side = QtWidgets.QComboBox()
        for lab, val in (("L+R", "ALL"), ("L", "L"), ("R", "R")):
            self.cmb_side.addItem(lab, val)
        self.cmb_side.currentIndexChanged.connect(lambda _i: self._apply_filters())
        row.addWidget(self.cmb_side)
        row.addStretch(1)
        return box

    #: focus label -> visible regions (None = all). Camera follows the same key.
    FOCUS_ITEMS = (
        ("all layers", None),
        ("brain (optic + central)", ["OPTIC_LOBE", "CENTRAL_BRAIN"]),
        ("optic lobe", ["OPTIC_LOBE"]),
        ("central brain", ["CENTRAL_BRAIN"]),
        ("VNC", ["VNC"]),
        ("ascending", ["ASCENDING"]),
        ("descending", ["DESCENDING"]),
        ("descending + ascending", ["DESCENDING", "ASCENDING"]),
    )

    #: focus regions -> camera preset key
    _FOCUS_PRESET = {
        None: "WHOLE",
        "OPTIC_LOBE,CENTRAL_BRAIN": "BRAIN",
        "OPTIC_LOBE": "OPTIC_LOBE",
        "CENTRAL_BRAIN": "CENTRAL_BRAIN",
        "VNC": "VNC",
        "ASCENDING": "ASCENDING",
        "DESCENDING": "DESCENDING",
        "DESCENDING,ASCENDING": "HIGHWAY",
    }

    def set_anatomy(self, on: bool):
        keep = self.last_tick if self.last_tick is not None else self.model.tick_range[0]
        self.anatomy_on = bool(on)
        self.legend.setVisible(self.anatomy_on)
        self._visible = self.cmb_focus.currentData()
        self._refresh_background()
        self._refresh_legend()
        self._apply_preset(self._visible)
        self.last_tick = None
        self.set_tick(keep)

    def _apply_filters(self):
        if not self.anatomy_on:
            return
        keep = self.last_tick if self.last_tick is not None else self.model.tick_range[0]
        self._side = self.cmb_side.currentData()
        self._refresh_background()
        self._refresh_legend()
        self.last_tick = None
        self.set_tick(keep)

    def _apply_focus(self):
        if not self.anatomy_on:
            return
        keep = self.last_tick if self.last_tick is not None else self.model.tick_range[0]
        self._visible = self.cmb_focus.currentData()
        self._refresh_background()
        self._refresh_legend()
        self._apply_preset(self._visible)
        self.last_tick = None
        self.set_tick(keep)

    def _apply_preset(self, regions):
        key = "ALL" if regions is None else ",".join(regions)
        name = self._FOCUS_PRESET.get(key, "WHOLE")
        presets = self.anatomy.camera_presets()
        p = presets.get(name)
        if p is None:
            return
        self.view.camera.center = tuple(float(v) for v in p["center"])
        self.view.camera.distance = float(p["distance"])
        self.view.camera.fov = 0

    def _refresh_background(self):
        if not self.anatomy_on:
            pos = self.model.background_positions()
            self._bg.set_data(pos, face_color=self._BG_COLOR, edge_color=None,
                              size=self._BG_SIZE, symbol="o")
            self._bg_rows = np.asarray(self.model.background_row_indices(),
                                       dtype=np.int64)
            self.background_count = int(pos.shape[0])
            return
        bg = self.anatomy.background(visible_regions=self._visible,
                                     side=self._side,
                                     highlight_rows=self._highlight_rows,
                                     highlight_color=self._HIGHLIGHT_COLOR)
        if bg["positions"].shape[0]:
            self._bg.set_data(bg["positions"], face_color=bg["colors"],
                              edge_color=None, size=self._BG_SIZE_ANATOMY,
                              symbol="o")
        else:
            self._bg.set_data(self._dummy.copy(), face_color=(0, 0, 0, 0),
                              edge_color=None, size=0.5, symbol="o")
        self._bg_rows = np.asarray(bg["row_indices"], dtype=np.int64)
        self.background_count = int(bg["n_visible"])

    def _refresh_legend(self):
        if not self.anatomy_on:
            return
        parts = []
        for key, label, n_total, rgba, _derived in [
                (r.key, r.label, r.n_total, r.color, r.derived)
                for r in self.anatomy.region_table()]:
            if self._visible is not None and key not in self._visible:
                continue
            r, g, b = (int(round(255 * c)) for c in rgba[:3])
            shown = self.anatomy.region_table()
            n_loc = next(x.n_located for x in shown if x.key == key)
            parts.append(
                f'<span style="background-color:rgb({r},{g},{b});">'
                f'&nbsp;&nbsp;&nbsp;</span>&nbsp;{label} '
                f'<span style="color:#666;">{n_total:,} ({n_loc:,} loc)</span>')
        parts.append("<i>compartments DERIVED from superclass "
                     "&mdash; not a neuropil annotation</i>")
        self.legend.setText("&nbsp;&nbsp;".join(parts))

    def _set_active(self, pts: np.ndarray):
        if pts.shape[0]:
            size = (self._ACTIVE_SIZE_ANATOMY if self.anatomy_on
                    else self._ACTIVE_SIZE)
            self._active.set_data(np.ascontiguousarray(pts, np.float32),
                                  face_color=self._ACTIVE_COLOR,
                                  edge_color=None, size=size,
                                  symbol="o")
        else:
            self._active.set_data(self._dummy.copy(),
                                  face_color=(0, 0, 0, 0), edge_color=None,
                                  size=0.5, symbol="o")

    def set_tick(self, tick: int):
        tick = int(tick)
        if tick == self.last_tick:
            return
        info = self.model.fired_positions(tick)
        n_total = self.model.n_located + self.model.n_unlocated
        self.region_activity = (self.anatomy.region_activity(tick, side=self._side)
                                if (self.anatomy_on and info["recorded"]) else {})
        if not info["recorded"]:
            self.active_count = 0
            self.active_unlocated = 0
            self.active_hidden_by_focus = 0
            self._set_active(np.empty((0, 3), np.float32))
            self._hud.setText(
                "FULL-BRAIN FIRING NOT RECORDED\n"
                f"Anatomy: {self.model.n_located:,} located / {n_total:,} total"
                f"   ({self.model.n_unlocated:,} unlocated)")
            self.last_tick = tick
            return
        # The fired overlay follows the same focus as the background cloud;
        # anything left outside the focus is counted and disclosed.
        rows = np.asarray(self.model.fired_indices(tick), dtype=np.int64)
        split = self.anatomy.split_active_rows(rows, self._visible, self._side)
        self.active_hidden_by_focus = int(split["n_hidden"])
        pts = (np.ascontiguousarray(self.model.positions()[split["shown"]], np.float32)
               if split["shown"].size else np.empty((0, 3), np.float32))
        self.active_count = int(pts.shape[0])
        self.active_unlocated = int(info["n_unlocated_active"])
        self._set_active(pts)
        hid = self.active_hidden_by_focus
        hid_s = f"  |  {hid:,} outside focus (not drawn)" if hid else ""
        text = (f"tick={tick}   Fired: {info['n_fired']:,} total  |  "
                f"{pts.shape[0]:,} located/rendered  |  "
                f"{self.active_unlocated:,} unlocated{hid_s}\n"
                f"Anatomy: {self.model.n_located:,} located / {n_total:,} total"
                f"   ({self.model.n_unlocated:,} unlocated)")
        if self.anatomy_on and self.region_activity:
            text += "\n" + self._region_line()
        self._hud.setText(text)
        self.last_tick = tick

    def _region_line(self) -> str:
        """One line: per-region fired count / located fraction, this tick."""
        labels = {r.key: r.label for r in self.anatomy.region_table()}
        items = [(labels.get(k, k), v["fired"], v["fraction"], v["fired_unlocated"])
                 for k, v in self.region_activity.items()]
        items.sort(key=lambda x: x[2], reverse=True)
        return "  ".join(f"{lab}={fired:,}({frac*100:.1f}%)"
                         for lab, fired, frac, _u in items)

    def render_frame(self):
        self.canvas.app.process_events()
        self.canvas.update()
        self.canvas.app.process_events()
        return self.canvas.render()
