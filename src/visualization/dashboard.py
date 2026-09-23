"""VIS-2C -- DigitalFly population dashboard (PyQt6 + pyqtgraph).

Read-only window over a PopulationSeriesModel. Four stacked panels sharing one
cursor on ``brain_tick``:

  Panel A  visual populations   LC10a / LC4 / LPLC2 (L/R)   mean_rate_hz_per_neuron
  Panel B  descending neurons   DNp01 / MDN / DNg100_forward impulse / raster
  Panel C  Steering V2 decoder  200-ms rolling L/R + delta + turn_cmd
  Panel D  behavior timeline    behavior_state + escape_cmd + behavior_armed

Rules honored:
  * values are drawn EXACTLY as recorded; no smoothing, no interpolation
  * single-cell / tiny populations use impulse bars, not smooth rate lines
  * raw neural series and the frozen 200-ms decoder are SEPARATE panels with
    distinct y-axis units
  * the shared cursor is the integer brain_tick; sim_time is shown but never
    used to join
  * the dashboard imports NO simulation runtime and NEVER writes recordings
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from visualization.population_series_model import (  # noqa: E402
    PopulationSeriesModel, RecordState)

import pyqtgraph as pg  # noqa: E402
from PyQt6 import QtCore, QtWidgets  # noqa: E402

# Display palette (deterministic; not data).
_COL_L = (235, 120, 80)     # left  -- warm
_COL_R = (80, 150, 235)     # right -- cool
_VISUAL = [
    ("LC10a_L", "LC10a_R"), ("LC4_L", "LC4_R"), ("LPLC2_L", "LPLC2_R"),
]
_DESCENDING = [
    ("DNp01_L", "DNp01_R"), ("MDN_L", "MDN_R"),
    ("DNg100_forward_L", "DNg100_forward_R"),
]


def _series_xy(ticks, values):
    return np.asarray(ticks, dtype=float), np.asarray(values, dtype=float)


class Dashboard(QtWidgets.QMainWindow):
    def __init__(self, model: PopulationSeriesModel, title: str = "DigitalFly"):
        super().__init__()
        self.model = model
        self.setWindowTitle(f"{title} -- population dashboard (VIS-2C)")
        pg.setConfigOptions(antialias=True, background="w", foreground="k")

        t0, t1 = model.tick_range
        self._t0, self._t1 = t0, t1

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)

        # Header.
        hdr = QtWidgets.QLabel()
        rs = model.fired_record_state
        hdr.setText(
            f"brain_tick {t0}..{t1}   |   fired stream: "
            f"{'RECORDED' if rs == RecordState.RECORDED else 'NOT_RECORDED'}"
            f"   |   population values drawn exactly as recorded (no smoothing)")
        hdr.setStyleSheet("font-weight:600;")
        root.addWidget(hdr)

        self._plot = pg.GraphicsLayoutWidget()
        root.addWidget(self._plot, stretch=1)

        # Viewbox link: all panels share one x (brain_tick).
        self._vb = None
        self._cursors = []
        self._row = 0

        self._pA = self._add_panel("A. visual populations",
                                   "mean_rate_hz_per_neuron  (Hz/neuron, 20-ms bin)")
        for lp, rp in _VISUAL:
            self._add_rate_curve(self._pA, lp, _COL_L)
            self._add_rate_curve(self._pA, rp, _COL_R)

        self._pB = self._add_panel("B. descending neurons (impulse / raster)",
                                   "mean_rate_hz_per_neuron  (spike = impulse, 20-ms bin)")
        for lp, rp in _DESCENDING:
            self._add_impulse(self._pB, lp, _COL_L, +1)
            self._add_impulse(self._pB, rp, _COL_R, -1)

        self._pC = self._add_panel("C. Steering V2 decoder -- 200 ms rolling",
                                   "Hz/neuron  (frozen decoder; NOT raw 20-ms activity)")
        self._add_rate_curve(self._pC, "steering_rate_L_200ms", _COL_L, decoder=True)
        self._add_rate_curve(self._pC, "steering_rate_R_200ms", _COL_R, decoder=True)

        self._pD = self._add_panel("D. behavior timeline",
                                   "state / flags")
        self._build_behavior(self._pD)

        self._link_views()

        # Cursor (a vertical line on every panel) + slider.
        self._slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._slider.setMinimum(t0); self._slider.setMaximum(t1)
        self._slider.setValue(t0)
        self._slider.valueChanged.connect(self._on_seek)
        root.addWidget(self._slider)

        self._readout = QtWidgets.QLabel()
        self._readout.setStyleSheet("font-family:Consolas,monospace;")
        root.addWidget(self._readout)

        for p in (self._pA, self._pB, self._pC, self._pD):
            line = pg.InfiniteLine(angle=90, movable=False,
                                   pen=pg.mkPen((0, 0, 0), width=1, style=QtCore.Qt.PenStyle.DashLine))
            p.addItem(line)
            self._cursors.append(line)
            p.scene().sigMouseClicked.connect(
                lambda ev, pp=p: self._on_click(ev, pp))

        self._on_seek(t0)
        self.resize(1200, 900)

    # -- panel helpers ------------------------------------------------------

    def _add_panel(self, title, ylabel):
        p = self._plot.addPlot(row=self._row, col=0)
        self._row += 1
        p.setTitle(title, size="10pt")
        p.setLabel("left", ylabel, size="8pt")
        p.setLabel("bottom", "brain_tick", size="8pt")
        p.showGrid(x=True, y=True, alpha=0.2)
        if self._vb is None:
            self._vb = p.getViewBox()
        return p

    def _link_views(self):
        for p in (self._pB, self._pC, self._pD):
            p.setXLink(self._pA)

    def _add_rate_curve(self, plot, name, color, decoder=False):
        if decoder:
            ticks = self.model.decoder.brain_tick
            vals = getattr(self.model.decoder, name)()
        else:
            s = self.model.population(name)
            ticks = s.brain_tick
            vals = s.mean_rate_hz_per_neuron()
        x, y = _series_xy(ticks, vals)
        plot.plot(x, y, pen=pg.mkPen(color, width=1.6), name=name)

    def _add_impulse(self, plot, name, color, side):
        """Single-cell / tiny population: vertical impulse per non-zero bin."""
        s = self.model.population(name)
        ticks = np.asarray(s.brain_tick, dtype=float)
        spike = np.asarray(s.spike_count_tick(), dtype=float)
        rate = np.asarray(s.mean_rate_hz_per_neuron(), dtype=float)
        nz = spike > 0
        # Draw as impulse stems from the baseline (side=+1 up / -1 down).
        xs = np.repeat(ticks[nz], 3)
        ys = np.zeros(xs.size)
        # build (0, v, 0) triplet per firing tick
        base = np.zeros((nz.sum(), 3))
        v = rate[nz] * side
        base[:, 1] = v
        ys = base.reshape(-1)
        plot.plot(xs, ys, pen=pg.mkPen(color, width=1.2), connect="pairs", name=name)
        # markers at the tips
        plot.plot(ticks[nz], v, pen=None, symbol="t" if side > 0 else "t1",
                  symbolSize=7, symbolBrush=pg.mkBrush(color))

    def _build_behavior(self, plot):
        plot.setYRange(-0.5, 1.5)
        self._pD.setXLink(self._pA)
        ticks = self.model.decoder.brain_tick
        states = self.model.behavior.behavior_state()
        esc = self.model.behavior.escape_cmd()
        armed = self.model.behavior.behavior_armed()
        # Map distinct states to y bands.
        names = sorted({str(x) for x in states})
        self._state_names = names
        ymap = {n: float(i) for i, n in enumerate(names)}
        yv = np.array([ymap[str(s)] for s in states])
        plot.plot(np.asarray(ticks, float), yv, pen=pg.mkPen((40, 40, 40), width=1.4))
        # escape markers
        e = np.asarray(esc, dtype=bool)
        if e.any():
            plot.plot(np.asarray(ticks, float)[e], yv[e], pen=None, symbol="o",
                      symbolSize=6, symbolBrush=pg.mkBrush((200, 40, 40)))
        plot.addLegend(size=(10, 8))
        plot.setLabel("left", "state")

    # -- interaction --------------------------------------------------------

    def _on_click(self, ev, plot):
        vb = plot.getViewBox()
        pt = vb.mapSceneToView(ev.scenePos())
        self._seek_to(int(round(pt.x())))

    def _on_seek(self, tick):
        self._seek_to(int(tick))

    def _seek_to(self, tick):
        t0, t1 = self._t0, self._t1
        tick = min(max(tick, t0), t1)
        if self._slider.value() != tick:
            self._slider.blockSignals(True); self._slider.setValue(tick)
            self._slider.blockSignals(False)
        for line in self._cursors:
            line.setPos(tick)
        self._readout.setText(self._format_readout(tick))

    def _format_readout(self, tick):
        s = self.model.sample_at(tick)
        vis = self.model.visual_populations
        lines = [
            f"tick={tick}  sim_time={s['sim_time']:.3f}s  "
            f"fired={s['fired_record_state'].value}  "
            f"state={s['behavior']['behavior_state']}",
            "  " + "  ".join(
                f"{n}={s['populations'][n]['mean_rate_hz_per_neuron']:6.2f}"
                for n in vis),
            "  " + "  ".join(
                f"{n}={s['populations'][n]['mean_rate_hz_per_neuron']:6.2f}"
                for n in self.model.descending_populations),
            f"  dec L={s['decoder']['steering_rate_L_200ms']:6.2f} "
            f"R={s['decoder']['steering_rate_R_200ms']:6.2f} "
            f"delta={s['decoder']['steering_delta']:+.3f} "
            f"turn={s['decoder']['turn_cmd']:+.3f} "
            f"esc={s['decoder']['escape_cmd']}",
        ]
        return "\n".join(lines)


def build_dashboard(run_dir, title="DigitalFly"):
    import telemetry as tel
    run = tel.read_run(run_dir)
    model = PopulationSeriesModel(run)
    return Dashboard(model, title=title)


def main():
    import argparse
    import telemetry as tel
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", nargs="?", default=str(REPO / "recordings" / "vis2a1" / "run_full"))
    args = ap.parse_args()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    run = tel.read_run(Path(args.recording))
    model = PopulationSeriesModel(run)
    win = Dashboard(model)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
