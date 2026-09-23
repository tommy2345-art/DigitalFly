"""VIS-4B -- DigitalFly unified cockpit (PyQt6 shell).

One window that drives VIS-1 (body replay), VIS-2 (population dashboard) and
VIS-3 (whole-brain map) from a single :class:`ReplayClock` on the single
``brain_tick`` timeline.

    ReplayClock
        |
        tick_changed(k)
        |-- BodyPanel.set_tick(k)
        |-- PopulationPanel.set_tick(k)
        '-- BrainPanel.set_tick(k)

There is exactly ONE QApplication, ONE Qt event loop, ONE VisPy Qt backend, and
ONE playback timer. The panels are passive: they never advance time themselves.

Layout (restrained; no new scientific panel):

    +--------------------------------------------------------------+
    | header: tick / t / play-pause / speed                        |
    +----------------------------+---------------------------------+
    | VIS-1 3D fly (canonical)   | VIS-3 whole-brain map           |
    +----------------------------+---------------------------------+
    | VIS-2 population dashboard (visuals/desc/decoder/behavior)   |
    +--------------------------------------------------------------+
    | <--|------------- shared timeline ----------------|-->       |
    +--------------------------------------------------------------+

Read-only over recordings. No Brain / controller / decoder / physics stepping.
``mj_forward`` renders recorded state for the body panel only.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
REPO = _HERE.parent.parent.parent            # <repo>  (src/visualization/x.py)
SRC = _HERE.parent.parent                    # <repo>/src
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
# mujoco_replay delegates to the verbatim production setup in tests/ (the same
# module VIS-1 uses); make it importable.
if str(REPO / "tests") not in sys.path:
    sys.path.insert(0, str(REPO / "tests"))

from visualization.replay_clock import ReplayClock, SPEEDS  # noqa: E402
from visualization.population_series_model import PopulationSeriesModel  # noqa: E402
from visualization.whole_brain_model import WholeBrainActivityModel  # noqa: E402
from visualization.replay_model import ReplayModel  # noqa: E402
from visualization.mujoco_replay import build_replay_sim  # noqa: E402
from visualization import panels as P  # noqa: E402

from PyQt6 import QtCore, QtWidgets  # noqa: E402

#: presentation frame interval; drives ONE timer. 20 ms ~= 50 Hz baseline. The
#: data cadence is 50 Hz; if the compositor cannot keep up the clock simply
#: advances further between displayed ticks (frames skipped, data unchanged).
_TICK_MS = 20


def build_cockpit(run_dir, parent=None):
    """Construct the cockpit for a recording directory (read-only)."""
    import telemetry as tel
    run = tel.read_run(run_dir)
    return Cockpit(run, parent=parent)


class Cockpit(QtWidgets.QMainWindow):
    def __init__(self, run, parent=None):
        super().__init__(parent)
        self.run = run
        self.setWindowTitle("DigitalFly cockpit (VIS-4)")

        # ---- models (read-only) ------------------------------------------
        self.pop_model = PopulationSeriesModel(run)
        self.brain_model = WholeBrainActivityModel(run)
        sim, _fly = build_replay_sim()
        self.replay_model = ReplayModel(run, sim, fly_name="my_fly")

        # ---- the ONE clock ------------------------------------------------
        t0 = min(self.replay_model.first_tick, self.pop_model.tick_range[0],
                 self.brain_model.tick_range[0])
        t1 = max(self.replay_model.last_tick, self.pop_model.tick_range[1],
                 self.brain_model.tick_range[1])
        self.clock = ReplayClock(t0, t1, start_tick=t0)

        # ---- layout --------------------------------------------------------
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)

        self.header = QtWidgets.QLabel()
        self.header.setStyleSheet("font-family:Consolas,monospace; font-weight:600;")
        root.addWidget(self.header)

        top = QtWidgets.QHBoxLayout()
        self.body_panel = P.BodyPanel(self.replay_model, 480, 360)
        self.brain_panel = P.BrainPanel(self.brain_model)
        top.addWidget(self.body_panel, stretch=1)
        top.addWidget(self.brain_panel, stretch=1)
        root.addLayout(top, stretch=3)

        self.pop_panel = P.PopulationPanel(self.pop_model)
        root.addWidget(self.pop_panel, stretch=2)

        # ---- shared timeline ----------------------------------------------
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setMinimum(self.clock.tick_min)
        self.slider.setMaximum(self.clock.tick_max)
        self.slider.setValue(self.clock.tick_min)
        self.slider.valueChanged.connect(self._on_slider)
        root.addWidget(self.slider)

        # ---- controls ------------------------------------------------------
        bar = QtWidgets.QHBoxLayout()
        self.btn_play = QtWidgets.QPushButton("Play")
        self.btn_play.clicked.connect(self._toggle)
        bar.addWidget(self.btn_play)
        self.btn_step_back = QtWidgets.QPushButton("<")
        self.btn_step_back.clicked.connect(lambda: self._seek(self.clock.tick - 1))
        bar.addWidget(self.btn_step_back)
        self.btn_step_fwd = QtWidgets.QPushButton(">")
        self.btn_step_fwd.clicked.connect(lambda: self._seek(self.clock.tick + 1))
        bar.addWidget(self.btn_step_fwd)
        self.btn_speed = QtWidgets.QPushButton("1.00x")
        self.btn_speed.clicked.connect(self._cycle_speed)
        bar.addWidget(self.btn_speed)
        bar.addStretch(1)
        root.addLayout(bar)

        # ---- subscribe the clock -> passive panels -------------------------
        self.clock.subscribe(self._on_tick)

        # ONE timer, owned by the clock's consumer.
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(_TICK_MS)
        self._timer.timeout.connect(self._tick)
        self._t0_mono = time.monotonic()

        # initial paint at the start tick
        self._on_tick(self.clock.tick)
        self.resize(1500, 1000)

    # -- clock -> panels -----------------------------------------------------

    def _on_tick(self, tick):
        tick = int(tick)
        self.body_panel.set_tick(tick)
        self.pop_panel.set_tick(tick)
        self.brain_panel.set_tick(tick)
        if self.slider.value() != tick:
            self.slider.blockSignals(True)
            self.slider.setValue(tick)
            self.slider.blockSignals(False)
        rs = self.pop_model.fired_record_state.value
        self.header.setText(
            f"DigitalFly   brain_tick {tick}   t={self._sim_time(tick):.3f}s   "
            f"fired={rs}   {'PLAYING' if self.clock.playing else 'PAUSED'}   "
            f"{self.clock.speed:.2f}x")

    def _sim_time(self, tick):
        try:
            return float(self.pop_model.sample_at(tick)["sim_time"])
        except Exception:
            return float("nan")

    # -- controls ------------------------------------------------------------

    def _seek(self, tick):
        self.clock.seek(tick)

    def _on_slider(self, value):
        self.clock.seek(value)

    def _toggle(self):
        now = time.monotonic() - self._t0_mono
        playing = self.clock.toggle(now)
        if playing:
            self._timer.start()
        else:
            self._timer.stop()
        self.btn_play.setText("Pause" if playing else "Play")

    def _cycle_speed(self):
        s = self.clock.cycle_speed()
        self.btn_speed.setText(f"{s:.2f}x")

    def _tick(self):
        now = time.monotonic() - self._t0_mono
        self.clock.update(now)
        if not self.clock.playing:
            self._timer.stop()
            self.btn_play.setText("Play")

    # -- introspection for the gate -----------------------------------------

    def panel_ticks(self):
        return {
            "body": self.body_panel.last_tick,
            "population": self.pop_panel.last_tick,
            "brain": self.brain_panel.last_tick,
        }

    def seek_and_settle(self, tick):
        """Seek the shared clock (exact, no timer) so every panel catches up."""
        self.clock.seek(tick)
        QtWidgets.QApplication.processEvents()
        return self.panel_ticks()

    def closeEvent(self, ev):
        self._timer.stop()
        try:
            self.body_panel.close()
        except Exception:
            pass
        super().closeEvent(ev)


def main():
    import argparse
    import telemetry as tel
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", nargs="?",
                    default=str(REPO / "recordings" / "vis2a1" / "run_full"))
    args = ap.parse_args()

    # ONE QApplication, ONE VisPy Qt backend, established FIRST -- before any
    # VisPy canvas is created (VIS-3 lesson: backend init order matters).
    import vispy
    vispy.use("pyqt6")

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    run = tel.read_run(Path(args.recording))
    win = Cockpit(run)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
