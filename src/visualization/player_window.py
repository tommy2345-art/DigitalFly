"""VIS-1C -- Qt player window (thin wrapper over PlayerState).

Play/pause, timeline seek, follow camera, 0.25x / 1x / 2x playback, and a
behavior-state overlay. Rendering never calls mj_step; the window only asks the
ReplayModel for a pose per displayed tick.

Import is lazy: importing this module does not require a display. Run it as a
script to open the window.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(REPO / "tests") not in sys.path:
    sys.path.insert(0, str(REPO / "tests"))

from visualization.player_state import PlayerState  # noqa: E402


def open_player(run_dir, width=960, height=720, fps=50):
    from PyQt6 import QtWidgets, QtCore, QtGui
    import mujoco
    import telemetry as tel
    from visualization.replay_model import ReplayModel
    from visualization.mujoco_replay import (
        build_replay_sim, make_renderer, make_follow_camera, aim_camera_at_fly)

    run = tel.read_run(run_dir)
    if not run.complete:
        raise RuntimeError(f"recording not complete: {run_dir}")
    sim, fly = build_replay_sim()
    rm = ReplayModel(run, sim, fly_name="my_fly")
    state = PlayerState(rm, tick_rate_hz=fps)
    renderer = make_renderer(sim, width, height)
    camera = make_follow_camera(rm.model)
    thorax_id = None
    model = rm.model
    for i in range(model.nbody):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        if nm and nm.endswith("c_thorax"):
            thorax_id = i
            break

    class Window(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("DigitalFly VIS-1 -- Recorded Body Replay")
            self._last_render = 0.0
            central = QtWidgets.QWidget()
            self.setCentralWidget(central)
            layout = QtWidgets.QVBoxLayout(central)

            self.view = QtWidgets.QLabel()
            self.view.setMinimumSize(width, height)
            self.view.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(self.view)

            self.overlay = QtWidgets.QLabel()
            self.overlay.setStyleSheet(
                "font-family: Consolas; font-size: 13px; padding: 4px;")
            layout.addWidget(self.overlay)

            bar = QtWidgets.QHBoxLayout()
            self.btn_play = QtWidgets.QPushButton("Play")
            self.btn_play.clicked.connect(self._toggle)
            bar.addWidget(self.btn_play)

            self.btn_speed = QtWidgets.QPushButton("1.0x")
            self.btn_speed.clicked.connect(self._cycle_speed)
            bar.addWidget(self.btn_speed)

            self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            self.slider.setMinimum(state.first_tick)
            self.slider.setMaximum(state.last_tick)
            self.slider.setValue(state.first_tick)
            self.slider.sliderMoved.connect(self._seek)
            bar.addWidget(self.slider, 1)
            layout.addLayout(bar)

            self.timer = QtCore.QTimer()
            self.timer.setInterval(int(1000 / fps))
            self.timer.timeout.connect(self._tick)
            self.timer.start()
            self._render(state.current_tick())

        def _toggle(self):
            state.toggle(time.monotonic())
            self.btn_play.setText("Pause" if state.playing else "Play")

        def _cycle_speed(self):
            s = state.cycle_speed()
            self.btn_speed.setText(f"{s:g}x")

        def _seek(self, v):
            state.seek(int(v))
            self._render(state.current_tick())

        def _tick(self):
            tick = state.update(time.monotonic())
            if tick != self.slider.value():
                self.slider.blockSignals(True)
                self.slider.setValue(tick)
                self.slider.blockSignals(False)
            # pace rendering at wall clock; skip display frames if lagging
            now = time.monotonic()
            if now - self._last_render >= (1.0 / fps) - 1e-4 or not state.playing:
                self._render(tick)
                self._last_render = now

        def _render(self, tick):
            rm.pose_at(tick)
            aim_camera_at_fly(camera, rm.data, thorax_id)
            renderer.update_scene(rm.data, camera=camera)
            img = renderer.render()
            h, w, _ = img.shape
            qimg = QtGui.QImage(img.data, w, h, 3 * w,
                                QtGui.QImage.Format.Format_RGB888)
            self.view.setPixmap(QtGui.QPixmap.fromImage(qimg.copy()))
            ov = state.overlay(tick)
            self.overlay.setText(
                f"tick {ov['brain_tick']}  t={ov['sim_time']:.2f}s  "
                f"state={ov['behavior_state']}  armed={ov['behavior_armed']}  "
                f"speed={state.speed:g}x")

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = Window()
    win.resize(width + 40, height + 120)
    win.show()
    return app, win


def main(argv):
    if len(argv) < 2:
        print("usage: player_window.py <run_dir>")
        return 2
    app, _ = open_player(Path(argv[1]))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
