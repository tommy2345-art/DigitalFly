"""VIS-3C -- Whole-brain point-cloud viewer (VisPy), plus V1.2 A1 anatomy.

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

A1 (V1.2) adds optional ANATOMICAL PRESENTATION. Defaults are unchanged:
  * OFF by default -> byte-identical VIS-3 behaviour (grey cloud, red active).
  * ON -> background is coloured by compartment (or superclass), can be
    filtered by layer and side, framed by camera presets, and can highlight a
    cell type.
Anatomy is a *presentation/analysis* layer only. It never changes the active
(fired) set, the reported tick, or any recorded value; the active cloud stays
one saturated colour so "fired" keeps a single unambiguous meaning.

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
from visualization.anatomy import AnatomyModel  # noqa: E402

import vispy  # noqa: E402
from vispy import scene  # noqa: E402
from vispy.scene.visuals import Markers  # noqa: E402

# Palette (deterministic display constants, not data). Deliberately saturated so
# the two layers are unambiguously separable on screen and in render tests.
_BG_COLOR = (0.45, 0.52, 0.62, 0.55)     # cool slate, semi-transparent
_ACTIVE_COLOR = (0.98, 0.10, 0.05, 1.0)  # vivid red, opaque
_BG_SIZE = 2.5
#: Anatomy mode needs a heavier marker: at 2.5 px the per-point region colour is
#: almost entirely antialiased edge and the cloud reads as grey.
_BG_SIZE_ANATOMY = 5.0
_ACTIVE_SIZE = 9.0
#: With depth testing off (fired draws on top) a 9 px marker across ~10k fired
#: points buries the anatomy underneath. In anatomy mode the fired layer is a
#: finer, still-saturated overlay so both readings survive.
_ACTIVE_SIZE_ANATOMY = 4.0

#: Highlight colour for an inspected cell type (must read against every region
#: colour, including near-black DESCENDING).
_HIGHLIGHT_COLOR = (1.00, 0.85, 0.05, 1.0)


class WholeBrainViewer:
    """VisPy viewer for the whole-brain activity map.

    Parameters
    ----------
    model : WholeBrainActivityModel
    persistence : int
        Number of prior ticks shown as a DISPLAY PERSISTENCE trail (0 = off,
        the default). Never changes reported data.
    anatomy : bool
        Start with anatomical colouring on (default False = VIS-3 behaviour).
    anatomy_level : str
        "compartment" (derived grouping) or "superclass" (raw dataset field).
    """

    def __init__(self, model: WholeBrainActivityModel, persistence: int = 0,
                 title: str = "DigitalFly Whole-Brain Map (VIS-3C)",
                 anatomy: bool = False, anatomy_level: str = "compartment"):
        self.model = model
        self.persistence = max(0, int(persistence))
        self._trail = deque(maxlen=self.persistence or 1)

        # A1 state (inert until enable_anatomy()).
        self.anatomy_model = AnatomyModel(model, level=anatomy_level)
        self.anatomy_on = False
        self._visible_regions = None      # None = all
        self._side = "ALL"
        self._highlight_rows = None
        self.region_activity = {}
        self._baseline = None

        self.canvas = scene.SceneCanvas(keys="interactive", show=True,
                                        bgcolor="white", size=(1000, 800),
                                        title=title)
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = "turntable"
        self.view.camera.fov = 0

        # Layer 1: background cloud (static until dataset/filter changes).
        bg = model.background_positions()
        self.background_count = int(bg.shape[0])
        self._bg_rows = np.asarray(model.background_row_indices(), dtype=np.int64)
        self._bg = Markers(parent=self.view.scene)
        self._bg.set_data(bg, face_color=_BG_COLOR, edge_color=None,
                          size=_BG_SIZE, symbol="o")

        # Layer 2: active cloud (per tick). Start with one off-screen-safe dummy
        # point so the visual always has bounds (an empty Markers has none, which
        # would break a scene-level set_range).
        self._active = Markers(parent=self.view.scene)
        # The active layer must read as "on top": with depth testing on, fired
        # points embedded inside the dense background cloud are occluded by it
        # and the map can show zero red pixels while 9k neurons are firing.
        self._active.set_gl_state(depth_test=False, blend=True,
                                  blend_func=("src_alpha",
                                              "one_minus_src_alpha"))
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
        self.active_hidden_by_focus = 0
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

        if anatomy:
            self.enable_anatomy(True)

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

        # Region stats are only meaningful where the fired stream exists.
        # They follow the current side filter so the numbers and the visible
        # cloud describe the same population.
        self.region_activity = (
            self.anatomy_model.region_activity(tick, side=self._side)
            if info["recorded"] else {})

        if not info["recorded"]:
            self.active_count = 0
            self.active_unlocated = 0
            self.active_hidden_by_focus = 0
            self._set_active_points(np.empty((0, 3), np.float32))
            self._hud.text = ("FULL-BRAIN FIRING NOT RECORDED  (anatomy shown; "
                              "no activity overlay)   tick=%d" % tick)
            return info

        # The active overlay follows the SAME display selection as the
        # background, so a focused view never shows fired points that belong to
        # structures that were filtered out. The recorded fired set is
        # untouched: neurons left outside the selection are counted and
        # disclosed, exactly like hidden background points.
        rows = np.asarray(self.model.fired_indices(tick), dtype=np.int64)
        split = self.anatomy_model.split_active_rows(
            rows, self._visible_regions, self._side)
        self.active_hidden_by_focus = int(split["n_hidden"])

        if self.persistence > 0:
            self._trail.append(self.model.positions()[split["shown"]])
            pts = np.concatenate(list(self._trail)) if self._trail else \
                np.empty((0, 3), np.float32)
        else:
            pts = self.model.positions()[split["shown"]] if split["shown"].size \
                else np.empty((0, 3), np.float32)
        pts = np.ascontiguousarray(pts, dtype=np.float32)
        self.active_count = int(pts.shape[0])
        self.active_unlocated = int(info["n_unlocated_active"])
        self._set_active_points(pts)

        unloc = info["n_unlocated_active"]
        hid = self.active_hidden_by_focus
        self._hud.text = (f"tick={tick}  fired={info['n_fired']:,}  "
                          f"shown={pts.shape[0]:,}\n"
                          f"outside focus={hid:,}  unlocated (no coords)={unloc:,}"
                          + (f"  [DISPLAY PERSISTENCE {self.persistence} ticks]"
                             if self.persistence else ""))
        return info

    def step(self, n: int = 1) -> dict:
        return self.seek(self._tick + n)

    def _set_active_points(self, pts: np.ndarray) -> None:
        """Upload active points. If empty, keep a single invisible placeholder at
        the cloud centre so the Markers visual never loses its bounds (keeps
        set_range / animation valid). ``active_count`` reflects the REAL count,
        not the placeholder."""
        if pts.shape[0]:
            size = _ACTIVE_SIZE_ANATOMY if self.anatomy_on else _ACTIVE_SIZE
            self._active.set_data(np.ascontiguousarray(pts, dtype=np.float32),
                                  face_color=_ACTIVE_COLOR, edge_color=None,
                                  size=size, symbol="o")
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

    # -- A1: anatomical presentation ----------------------------------------

    def enable_anatomy(self, on: bool = True) -> dict:
        """Turn anatomical colouring on/off. Default OFF == VIS-3 behaviour."""
        self.anatomy_on = bool(on)
        bg = self._refresh_background()
        self.seek(self._tick)          # overlay follows the current focus
        return bg

    def set_visible_regions(self, keys=None) -> dict:
        """Show only the listed compartment/superclass keys (None = all).

        Display-only: the fired/active set is never affected.
        """
        if keys is not None:
            keys = list(keys)
            known = set(self.anatomy_model.region_keys())
            unknown = [k for k in keys if k not in known]
            if unknown:
                raise KeyError(f"unknown region keys: {unknown}")
            if len(keys) == len(known):
                keys = None
        self._visible_regions = keys
        bg = self._refresh_background()
        if self.anatomy_on:
            self.seek(self._tick)     # overlay follows the same focus
        return bg

    def set_side(self, side: str = "ALL") -> dict:
        """Display-only side filter: ALL / L / R."""
        if side not in ("ALL", "L", "R"):
            raise ValueError("side must be ALL/L/R")
        self._side = side
        bg = self._refresh_background()
        self.seek(self._tick)      # region readout follows the side filter
        return bg

    def highlight_cell_type(self, cell_type=None) -> dict:
        """Colour every neuron of one dataset ``cell_type`` (None clears)."""
        if cell_type is None:
            self._highlight_rows = None
        else:
            rows = self.anatomy_model.rows_of_cell_type(cell_type)
            self._highlight_rows = rows if rows.size else None
        return self._refresh_background()

    def _refresh_background(self) -> dict:
        """Rebuild the static cloud from the current A1 display state."""
        if not self.anatomy_on:
            pos = self.model.background_positions()
            rows = np.asarray(self.model.background_row_indices(), dtype=np.int64)
            self._set_bg_points(pos, _BG_COLOR)
            self._bg_rows = rows.astype(np.int64)
            self.background_count = int(pos.shape[0])
            self.background_hidden = 0
            self.background_unlocated_hidden = 0
            return {"n_visible": self.background_count,
                    "n_located_total": int(self.model.n_located),
                    "n_hidden_located": 0,
                    "n_unlocated_visible": 0}

        bg = self.anatomy_model.background(
            visible_regions=self._visible_regions,
            side=self._side,
            highlight_rows=self._highlight_rows,
            highlight_color=_HIGHLIGHT_COLOR,
        )
        self._set_bg_points(bg["positions"], bg["colors"])
        self._bg_rows = np.asarray(bg["row_indices"], dtype=np.int64)
        self.background_count = int(bg["n_visible"])
        self.background_hidden = int(bg["n_hidden_located"])
        self.background_unlocated_hidden = int(bg["n_unlocated_visible"])
        return bg

    def _set_bg_points(self, pos: np.ndarray, colors) -> None:
        """Upload background points; keep bounds valid when the selection is empty."""
        size = _BG_SIZE_ANATOMY if self.anatomy_on else _BG_SIZE
        if pos.shape[0]:
            self._bg.set_data(np.ascontiguousarray(pos, dtype=np.float32),
                              face_color=colors, edge_color=None,
                              size=size, symbol="o")
        else:
            self._bg.set_data(self._dummy.copy(),
                              face_color=(0, 0, 0, 0), edge_color=None,
                              size=0.5, symbol="o")

    def set_camera_preset(self, name: str) -> dict:
        """Frame a named anatomical view (WHOLE / BRAIN / OPTIC_LOBE / ...)."""
        presets = self.anatomy_model.camera_presets()
        if name not in presets:
            raise KeyError(f"unknown preset {name!r}; have {sorted(presets)}")
        p = presets[name]
        cam = self.view.camera
        cam.center = tuple(float(v) for v in p["center"])
        cam.distance = float(p["distance"])
        cam.fov = 0
        return p

    def camera_presets(self) -> dict:
        return self.anatomy_model.camera_presets()

    def legend(self) -> list:
        """Legend rows for the current level: (key, label, count, rgba, derived)."""
        return [(r.key, r.label, r.n_total, r.color, r.derived)
                for r in self.anatomy_model.region_table()]

    def region_readout(self) -> list:
        """Per-region activity for the current tick, ordered by fraction."""
        if not self.region_activity:
            return []
        labels = {r.key: r.label for r in self.anatomy_model.region_table()}
        items = [(k, labels.get(k, k), v["fired"], v["fraction"])
                 for k, v in self.region_activity.items()]
        items.sort(key=lambda x: x[3], reverse=True)
        return items

    def baseline_fractions(self, window: int = 50) -> dict:
        if self._baseline is None:
            self._baseline = self.anatomy_model.baseline_fractions(window)
        return self._baseline

    def describe(self, row: int) -> dict:
        """Inspector payload for one neuron (all datasets fields + region)."""
        return self.anatomy_model.describe_row(row)

    def set_population_filter(self, name):
        """Colour a population cohort within the located background.

        Does NOT change underlying activity; only re-styles the static cloud.
        None clears the filter.
        """
        if name is None:
            self._refresh_background()
            return
        rows = self.model.population_rows(name)
        loc = self.model.population_located_mask(name)
        rows = rows[loc]
        bg = self.model.background_positions()
        colors = np.tile(np.array(_BG_COLOR, np.float32),
                         (bg.shape[0], 1))
        # Map row -> position in the *currently displayed* cloud.
        lookup = {int(r): k for k, r in enumerate(self._bg_rows)}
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


def build_viewer(run_dir, persistence: int = 0, title=None,
                 anatomy: bool = False, anatomy_level: str = "compartment"):
    import telemetry as tel
    run = tel.read_run(run_dir)
    model = WholeBrainActivityModel(run)
    return WholeBrainViewer(model, persistence=persistence, title=title or
                            "DigitalFly Whole-Brain Map (VIS-3C)",
                            anatomy=anatomy, anatomy_level=anatomy_level)


def main():
    import argparse
    import telemetry as tel
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", nargs="?", default=str(REPO / "recordings" / "vis2a1" / "run_full"))
    ap.add_argument("--persistence", type=int, default=0,
                    help="DISPLAY PERSISTENCE trail length in ticks (0=off, exact tick)")
    ap.add_argument("--anatomy", action="store_true",
                    help="start with anatomical colouring")
    ap.add_argument("--anatomy-level", default="compartment",
                    choices=["compartment", "superclass"])
    ap.add_argument("--regions", default=None,
                    help="comma-separated compartment keys to show (default all)")
    ap.add_argument("--side", default="ALL", choices=["ALL", "L", "R"])
    ap.add_argument("--preset", default=None,
                    help="camera preset (WHOLE/BRAIN/OPTIC_LOBE/CENTRAL_BRAIN/VNC/HIGHWAY)")
    args = ap.parse_args()
    run = tel.read_run(Path(args.recording))
    model = WholeBrainActivityModel(run)
    v = WholeBrainViewer(model, persistence=args.persistence,
                         anatomy=args.anatomy, anatomy_level=args.anatomy_level)
    if args.regions:
        v.set_visible_regions([s.strip() for s in args.regions.split(",") if s.strip()])
    v.set_side(args.side)
    if args.preset:
        v.set_camera_preset(args.preset)
    return v.run()


if __name__ == "__main__":
    sys.exit(main())
