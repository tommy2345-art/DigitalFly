"""VIS-3C -- Whole-brain point-cloud viewer (VisPy).

Two GPU marker layers over one WholeBrainActivityModel:

  BACKGROUND CLOUD : all located neurons, small/neutral, updated only when the
                     dataset/filter/camera changes.
  ACTIVE CLOUD     : only this tick's located fired neurons, emphasized,
                     updated every tick (a few hundred..few thousand points,
                     NOT a re-upload of all 166,700).

166,700 *individual* Qt items would be far too slow; this uses two marker
visuals. Connectome edges (25.6M) are NOT rendered.

Hard gate: if the recording has no fired stream (OVERVIEW), the active overlay
is disabled and the window shows

        FULL-BRAIN FIRING NOT RECORDED

never a black brain.

Visual semantics (v1, deliberately restrained): binary
  inactive  vs  fired-this-tick
No colour-by-rate / size-by-importance / brightness-by-connectivity, because the
recorded `fired` is a spike in one 20-ms bin, not a continuous rate.

Optional 'recent activity' persistence is DISPLAY-ONLY, OFF by default, labelled
'DISPLAY PERSISTENCE' -- it never changes the reported tick or data.

Read-only: the viewer never writes a recording and never imports Brain /
decoder / controller / physics.
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from visualization.population_series_model import RecordState  # noqa: E402
from visualization.whole_brain_model import WholeBrainActivityModel  # noqa: E402

import vispy  # noqa: E402
from vispy import scene  # noqa: E402
from vispy.scene.visuals import Markers  # noqa: E402

# Palette (deterministic display constants, not data). Deliberately saturated so
# the two layers are unambiguously separable on screen and in render tests.
_BG_COLOR = (0.45, 0.52, 0.62, 0.55)     # cool slate, semi-transparent
_ACTIVE_COLOR = (0.98, 0.10, 0.05, 1.0)  # vivid red, opaque
_BG_SIZE = 2.5
_ACTIVE_SIZE = 9.0


class WholeBrainViewer:
    """VisPy viewer for the whole-brain activity map.

    Parameters
    ----------
    model : WholeBrainActivityModel
    persistence : int
        Number of prior ticks shown as a DISPLAY PERSISTENCE trail (0 = off,
        the default). Never changes reported data.
    """

    def __init__(self, model: WholeBrainActivityModel, persistence: int = 0,
                 title: str = "DigitalFly Whole-Brain Map (VIS-3C)"):
        self.model = model
        self.persistence = max(0, int(persistence))
        self._trail = deque(maxlen=self.persistence or 1)

        self.canvas = scene.SceneCanvas(keys="interactive", show=True,
                                        bgcolor="white", size=(1000, 800),
                                        title=title)
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = "turntable"
        self.view.camera.fov = 0

        # Layer 1: background cloud (static until dataset/filter changes).
        bg = model.background_positions()
        self.background_count = int(bg.shape[0])
        self._bg = Markers(parent=self.view.scene)
        self._bg.set_data(bg, face_color=_BG_COLOR, edge_color=None,
                          size=_BG_SIZE, symbol="o")

        # Layer 2: active cloud (per tick). Start with one off-screen-safe dummy
        # point so the visual always has bounds (an empty Markers has none, which
        # would break a scene-level set_range).
        self._active = Markers(parent=self.view.scene)
        self._dummy = np.asarray(bg[:1], dtype=np.float32) if bg.size else \
            np.zeros((1, 3), np.float32)
        self._set_active_points(np.empty((0, 3), np.float32))

        self._t0, self._t1 = model.tick_range
        self._tick = self._t0
        self._recorded = model.fired_record_state == RecordState.RECORDED
        # Python-side mirror of what is displayed (queryable without GL, and the
        # source of truth for the smoke/gate tests).
        self.active_count = 0
        self.active_unlocated = 0
        self.last_info = None

        # Overlay text (NOT_RECORDED gate + tick readout).
        self._hud = scene.visuals.Text(
            "", parent=self.canvas.scene, color="black",
            pos=(12, 12), anchor_x="left", anchor_y="bottom", font_size=11)

        self.seek(self._t0)

        # Frame the whole cloud (centre the camera on the data, not the origin).
        # Frame from the BACKGROUND layer only: the active layer may be empty,
        # and an empty Markers has no bounds (scene set_range would raise).
        self.frame_camera()

    def frame_camera(self):
        """Auto-frame the camera on the whole scene.

        Note: the no-ARG ``set_range()`` form is required here -- it recomputes
        the viewbox transform. Passing explicit bounds alone leaves the viewbox
        transform stale and the clouds do not appear. The active layer is seeded
        with a dummy point at construction so this never raises on empty bounds.
        """
        try:
            self.view.camera.set_range()
        except Exception:
            b = self.model.background_positions()
            self.view.camera.center = tuple(float(x) for x in b.mean(axis=0))
            self.view.camera.distance = _auto_distance(b)

    # -- core ---------------------------------------------------------------

    def seek(self, tick: int) -> dict:
        """Jump to an exact brain_tick and update the active overlay."""
        tick = min(max(int(tick), self._t0), self._t1)
        self._tick = tick
        info = self.model.fired_positions(tick)
        self.last_info = info

        if not info["recorded"]:
            self.active_count = 0
            self.active_unlocated = 0
            self._set_active_points(np.empty((0, 3), np.float32))
            self._hud.text = ("FULL-BRAIN FIRING NOT RECORDED  (anatomy shown; "
                              "no activity overlay)   tick=%d" % tick)
            return info

        if self.persistence > 0:
            self._trail.append(info["positions"])
            pts = np.concatenate(list(self._trail)) if self._trail else \
                np.empty((0, 3), np.float32)
        else:
            pts = info["positions"]
        pts = np.ascontiguousarray(pts, dtype=np.float32)
        self.active_count = int(pts.shape[0])
        self.active_unlocated = int(info["n_unlocated_active"])
        self._set_active_points(pts)

        unloc = info["n_unlocated_active"]
        unloc_s = f"  active unlocated (no coords): {unloc}" if unloc else ""
        pers = f"  [DISPLAY PERSISTENCE {self.persistence} ticks]" if self.persistence else ""
        self._hud.text = (f"tick={tick}  fired={info['n_fired']}  "
                          f"shown={pts.shape[0]}{unloc_s}{pers}")
        return info

    def step(self, n: int = 1) -> dict:
        return self.seek(self._tick + n)

    def _set_active_points(self, pts: np.ndarray) -> None:
        """Upload active points. If empty, keep a single invisible placeholder at
        the cloud centre so the Markers visual never loses its bounds (keeps
        set_range / animation valid). ``active_count`` reflects the REAL count,
        not the placeholder."""
        if pts.shape[0]:
            self._active.set_data(np.ascontiguousarray(pts, dtype=np.float32),
                                  face_color=_ACTIVE_COLOR, edge_color=None,
                                  size=_ACTIVE_SIZE, symbol="o")
        else:
            self._active.set_data(self._dummy.copy(),
                                  face_color=(0, 0, 0, 0), edge_color=None,
                                  size=0.5, symbol="o")

    def render_frame(self):
        """Render one frame to an RGBA ndarray (requires a GL backend)."""
        self.canvas.app.process_events()
        self.canvas.update()
        self.canvas.app.process_events()
        return self.canvas.render()

    def set_population_filter(self, name):
        """Colour a population cohort within the located background.

        Does NOT change underlying activity; only re-styles the static cloud.
        None clears the filter.
        """
        if name is None:
            self._bg.set_data(self.model.background_positions(),
                              face_color=_BG_COLOR, edge_color=None,
                              size=_BG_SIZE, symbol="o")
            return
        rows = self.model.population_rows(name)
        loc = self.model.population_located_mask(name)
        rows = rows[loc]
        bg = self.model.background_positions()
        colors = np.tile(np.array(_BG_COLOR, np.float32),
                         (bg.shape[0], 1))
        # Map row -> position in the background cloud via the located index.
        all_loc_rows = self.model.background_row_indices()
        lookup = {int(r): k for k, r in enumerate(all_loc_rows)}
        ks = [lookup[int(r)] for r in rows if int(r) in lookup]
        if ks:
            colors[np.array(ks)] = np.array([0.10, 0.55, 0.20, 1.0], np.float32)
        self._bg.set_data(bg, face_color=colors, edge_color=None,
                          size=_BG_SIZE, symbol="o")

    def run(self):
        return self.canvas.app.run()


def _auto_distance(bg: np.ndarray) -> float:
    """Fallback framing distance from the data extent (used if set_range is not
    available)."""
    if bg.size == 0:
        return 100.0
    span = np.ptp(bg, axis=0)
    return float(3.0 * np.max(span))


def build_viewer(run_dir, persistence: int = 0, title=None):
    import telemetry as tel
    run = tel.read_run(run_dir)
    model = WholeBrainActivityModel(run)
    return WholeBrainViewer(model, persistence=persistence, title=title or
                            "DigitalFly Whole-Brain Map (VIS-3C)")


def main():
    import argparse
    import telemetry as tel
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", nargs="?", default=str(REPO / "recordings" / "vis2a1" / "run_full"))
    ap.add_argument("--persistence", type=int, default=0,
                    help="DISPLAY PERSISTENCE trail length in ticks (0=off, exact tick)")
    args = ap.parse_args()
    run = tel.read_run(Path(args.recording))
    model = WholeBrainActivityModel(run)
    v = WholeBrainViewer(model, persistence=args.persistence)
    return v.run()


if __name__ == "__main__":
    sys.exit(main())
