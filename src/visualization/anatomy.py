"""V1.2 A1 -- Anatomical presentation model.

Read-only layer on top of :class:`WholeBrainActivityModel`. It turns the
per-neuron metadata that is ALREADY in ``brain.npz`` into a display/analysis
organisation:

    superclass / cell_type / side  ->  compartments  ->  viewer + region stats

Provenance discipline (this module's whole point):

  * ``superclass``, ``cell_type``, ``side`` are **dataset fields** -- they are
    read, never inferred.
  * **Compartments are DERIVED**: a fixed grouping of superclass values into
    coarse anatomical compartments (Optic lobe / Central brain / VNC /
    Ascending / Descending / Other). This is a *label organisation*, NOT a
    neuropil annotation. No neuropil mesh, no EM volume, no region atlas is
    used or claimed. The UI must say so.
  * Coordinates are Dataset X/Y/Z. No biological axis name is asserted
    (same rule as VIS-3A).
  * 26,062 neurons have no coordinates. They still get a region label and
    still contribute to counts; they do not contribute a position. Never
    plotted at the origin, never silently dropped.

No file access beyond what the parent model already opened. No simulation
runtime, no decoder, no controller, no physics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Compartment grouping (DERIVED -- declared as such everywhere it surfaces)
# ---------------------------------------------------------------------------

COMPARTMENT_GROUPS: Sequence[tuple] = (
    ("OPTIC_LOBE", "Optic lobe",
     ("ol_intrinsic", "ol_sensory", "visual_projection",
      "visual_centrifugal", "visual_projection_tbc")),
    ("CENTRAL_BRAIN", "Central brain",
     ("cb_intrinsic", "cb_sensory", "cb_motor", "cb_endocrine",
      "cb_efferent", "cb_sensory_tbc")),
    ("VNC", "Ventral nerve cord",
     ("vnc_intrinsic", "vnc_motor", "vnc_sensory", "vnc_efferent",
      "vnc_endocrine", "vnc_tbc", "vnc_sensory_tbc")),
    ("ASCENDING", "Ascending",
     ("ascending_neuron", "sensory_ascending", "sensory_ascending_tbc",
      "efferent_ascending")),
    ("DESCENDING", "Descending",
     ("descending_neuron", "descending_neuron_tbc", "sensory_descending",
      "efferent_descending")),
    ("OTHER", "Other / ENS",
     ("ENS",)),
)

# Deterministic display palette. DESCENDING is near-black so that the active
# (fired) red stays unambiguous on screen; nothing else may be that dark.
COMPARTMENT_COLORS = {
    "OPTIC_LOBE":    (0.24, 0.52, 0.86, 1.0),
    "CENTRAL_BRAIN": (0.30, 0.70, 0.42, 1.0),
    "VNC":           (0.95, 0.62, 0.15, 1.0),
    "ASCENDING":     (0.55, 0.25, 0.75, 1.0),
    "DESCENDING":    (0.06, 0.06, 0.06, 1.0),
    "OTHER":         (0.55, 0.55, 0.55, 1.0),
}

#: Membership order, used for stable region ids.
COMPARTMENT_KEYS = tuple(k for k, _, _ in COMPARTMENT_GROUPS)

_SUPERCLASS_TO_KEY = {
    sc: key for key, _, members in COMPARTMENT_GROUPS for sc in members
}

#: Any superclass not in the table above lands here rather than being dropped.
FALLBACK_KEY = "OTHER"

#: Display placeholder for dataset rows whose label field is empty. The raw
#: value is always preserved in ``describe_row``; this is display only and is
#: counted in the disclosure, never silently merged.
MISSING_LABEL = "(unlabelled)"

LEVELS = ("compartment", "superclass")


@dataclass(frozen=True)
class RegionInfo:
    key: str
    label: str
    n_total: int
    n_located: int
    color: tuple
    derived: bool          # True = derived grouping, False = raw dataset field


def _golden_hue(i: int) -> tuple:
    """Deterministic, well-spread colour for index ``i`` (superclass level).

    Fixed formula, no RNG: the same superclass always gets the same colour on
    every machine and every run.
    """
    import colorsys
    h = (i * 0.6180339887498949) % 1.0
    s = 0.55 + 0.25 * ((i * 7) % 3) / 2.0
    v = 0.95 - 0.15 * ((i * 5) % 2)
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (float(r), float(g), float(b), 1.0)


class AnatomyModel:
    """Read-only anatomical organisation over a WholeBrainActivityModel.

    Parameters
    ----------
    brain_model:
        A constructed :class:`WholeBrainActivityModel`.
    level:
        ``"compartment"`` (default, derived) or ``"superclass"`` (raw field).
    """

    def __init__(self, brain_model, level: str = "compartment"):
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
        self.brain = brain_model
        self.level = level

        self._superclass = np.asarray(brain_model.superclasses())
        self._cell_type = np.asarray(brain_model.cell_types())
        self._side = np.asarray(brain_model.sides())
        self._ids = np.asarray(brain_model.ids())
        self._positions = np.asarray(brain_model.positions())
        self._located = np.asarray(brain_model.located_mask())
        self.n_neurons = int(self._positions.shape[0])

        if not (self._superclass.shape[0] == self._cell_type.shape[0]
                == self._side.shape[0] == self._ids.shape[0] == self.n_neurons):
            raise ValueError("per-neuron metadata length mismatch in brain.npz")

        self._keys, self._labels, self._colors, self._derived = self._build_regions()
        self._region_of_row = self._build_row_map()
        self._n_regions = len(self._keys)

    # -- construction -------------------------------------------------------

    def _build_regions(self):
        if self.level == "compartment":
            keys = list(COMPARTMENT_KEYS)
            labels = [lab for _, lab, _ in COMPARTMENT_GROUPS]
            colors = [COMPARTMENT_COLORS[k] for k in keys]
            derived = [True] * len(keys)
            return keys, labels, colors, derived

        # superclass level: sorted dataset values -> deterministic index
        uniq = sorted({str(v) for v in self._superclass})
        keys = uniq
        labels = uniq
        colors = [_golden_hue(i) for i in range(len(uniq))]
        derived = [False] * len(uniq)
        return keys, labels, colors, derived

    def _build_row_map(self) -> np.ndarray:
        if self.level == "compartment":
            idx = {k: i for i, k in enumerate(self._keys)}
            fallback = idx[FALLBACK_KEY]
            region_ids = np.fromiter(
                (idx[_SUPERCLASS_TO_KEY[str(sc)]] if str(sc) in _SUPERCLASS_TO_KEY
                 else fallback for sc in self._superclass),
                dtype=np.int16, count=self.n_neurons)
        else:
            idx = {k: i for i, k in enumerate(self._keys)}
            region_ids = np.fromiter(
                (idx[str(sc)] for sc in self._superclass),
                dtype=np.int16, count=self.n_neurons)
        return region_ids

    # -- region table -------------------------------------------------------

    def region_table(self) -> list:
        """RegionInfo per region, in stable order (counts from the dataset)."""
        counts = np.bincount(self._region_of_row, minlength=self._n_regions)
        loc_counts = np.bincount(self._region_of_row[self._located],
                                 minlength=self._n_regions)
        return [
            RegionInfo(key=self._keys[i],
                       label=self._labels[i],
                       n_total=int(counts[i]),
                       n_located=int(loc_counts[i]),
                       color=self._colors[i],
                       derived=bool(self._derived[i]))
            for i in range(self._n_regions)
        ]

    def region_keys(self) -> tuple:
        return tuple(self._keys)

    def region_index_of_row(self) -> np.ndarray:
        return self._region_of_row

    def rows_of_region(self, key: str) -> np.ndarray:
        try:
            r = self._keys.index(key)
        except ValueError:
            raise KeyError(f"unknown region {key!r}")
        return np.nonzero(self._region_of_row == r)[0]

    def region_of_row(self, row: int) -> RegionInfo:
        return self.region_table()[int(self._region_of_row[int(row)])]

    # -- background cloud ---------------------------------------------------

    def selection_mask(self, visible_regions: Optional[Iterable[str]] = None,
                       side: str = "ALL") -> np.ndarray:
        """Boolean (N,) over ALL neurons: is this neuron in the current display
        selection? Independent of whether it has a coordinate.

        Used by both the background cloud and the active overlay so a focused
        view can never show a point outside the selected region.
        """
        sel = np.ones(self.n_neurons, dtype=bool)

        if visible_regions is not None:
            allowed = set(visible_regions)
            unknown = allowed - set(self._keys)
            if unknown:
                raise KeyError(f"unknown regions: {sorted(unknown)}")
            sel &= np.isin(self._region_of_row, [self._keys.index(k)
                                                for k in allowed])

        if side in ("L", "R"):
            sel &= (self._side == side)
        elif side != "ALL":
            raise ValueError(f"side must be ALL/L/R, got {side!r}")
        return sel

    def background(
        self,
        visible_regions: Optional[Iterable[str]] = None,
        side: str = "ALL",
        highlight_rows: Optional[np.ndarray] = None,
        highlight_color: tuple = (0.10, 0.10, 0.10, 1.0),
        base_color: Optional[tuple] = None,
    ) -> dict:
        """Background point cloud with per-point colours.

        Returns a dict:
            positions   (n,3) float32   -- located, visible points only
            colors      (n,4) float32
            row_indices (n,)  int64     -- array_row_index of each point
            n_visible                   -- points drawn
            n_located_total             -- located neurons in the recording
            n_hidden_located            -- located but filtered out (disclosed)
            n_unlocated_visible         -- in a visible region but no coords
        """
        sel = self.selection_mask(visible_regions, side)
        mask = sel & self._located
        rows = np.nonzero(mask)[0]
        pos = np.ascontiguousarray(self._positions[rows], dtype=np.float32)

        if base_color is not None:
            colors = np.tile(np.asarray(base_color, np.float32), (rows.size, 1))
        else:
            palette = np.asarray(self._colors, dtype=np.float32)
            colors = palette[self._region_of_row[rows]]

        if highlight_rows is not None and np.size(highlight_rows):
            hs = np.asarray(highlight_rows, dtype=np.int64)
            sel = np.isin(rows, hs)
            if sel.any():
                colors[sel] = np.asarray(highlight_color, np.float32)

        n_located_total = int(self._located.sum())
        # Unlocated neurons that belong to the current DISPLAY selection: they
        # have a region label but no coordinate, and are disclosed as a count.
        n_unlocated_visible = int(np.sum(sel & ~self._located))

        return {
            "positions": pos,
            "colors": np.ascontiguousarray(colors, dtype=np.float32),
            "row_indices": rows.astype(np.int64),
            "n_visible": int(rows.size),
            "n_located_total": n_located_total,
            "n_hidden_located": int(n_located_total - rows.size),
            "n_unlocated_visible": n_unlocated_visible,
        }

    def split_active_rows(self, rows: np.ndarray,
                          visible_regions: Optional[Iterable[str]] = None,
                          side: str = "ALL") -> dict:
        """Split a tick's fired rows into shown / hidden-by-focus.

        ``hidden`` counts located fired neurons outside the current display
        selection. They are still part of the recorded fired set -- the viewer
        must disclose them, never silently drop them.
        """
        rows = np.asarray(rows, dtype=np.int64)
        sel = self.selection_mask(visible_regions, side)
        located = self._located[rows]
        shown = rows[located & sel[rows]]
        n_located_active = int(located.sum())
        return {"shown": shown,
                "n_located_active": n_located_active,
                "n_shown": int(shown.size),
                "n_hidden": n_located_active - int(shown.size)}

    # -- per-tick region activity -------------------------------------------

    def region_activity(self, tick: int, side: str = "ALL") -> dict:
        """Per-region fired counts at one recorded tick.

        Uses the parent model's fired stream. Located and unlocated fired
        neurons are both counted (region membership does not require a
        coordinate); the split is reported.

        ``side`` restricts BOTH the numerator (fired) and the denominator
        (located neurons of that region) to one side, so a side-filtered view
        and its readout describe the same population. Default ``ALL`` is the
        whole dataset.
        """
        idx = self.brain.fired_indices(tick)
        table = self.region_table()
        if side not in ("ALL", "L", "R"):
            raise ValueError(f"side must be ALL/L/R, got {side!r}")

        sel = np.ones(self.n_neurons, dtype=bool) if side == "ALL" else (self._side == side)
        denom = np.bincount(self._region_of_row[sel & self._located],
                            minlength=self._n_regions)
        idx_side = idx[sel[idx]] if idx.size else idx

        if idx_side.size == 0:
            return {ri.key: {"fired": 0, "fired_located": 0, "fired_unlocated": 0,
                             "n_located": int(denom[i]), "fraction": 0.0}
                    for i, ri in enumerate(table)}

        reg = self._region_of_row[idx_side]
        fired = np.bincount(reg, minlength=self._n_regions)
        fired_loc = np.bincount(reg[self._located[idx_side]],
                                minlength=self._n_regions)
        out = {}
        for i, ri in enumerate(table):
            n_loc = int(denom[i])
            out[ri.key] = {
                "fired": int(fired[i]),
                "fired_located": int(fired_loc[i]),
                "fired_unlocated": int(fired[i] - fired_loc[i]),
                "n_located": n_loc,
                "fraction": float(fired_loc[i] / n_loc) if n_loc else 0.0,
            }
        return out

    def baseline_fractions(self, window: int = 50) -> dict:
        """Mean per-region located-active fraction over the first ``window`` ticks.

        A plain descriptive baseline of the recording itself -- not a
        normative claim, not a threshold, not used for control.
        """
        t0, t1 = self.brain.tick_range
        ticks = list(range(t0, min(t0 + int(window), t1 + 1)))
        acc = {k: [] for k in self._keys}
        for t in ticks:
            act = self.region_activity(t)
            for k in self._keys:
                acc[k].append(act[k]["fraction"])
        return {k: float(np.mean(v)) if v else 0.0 for k, v in acc.items()}

    # -- cell-type inspection ------------------------------------------------

    def rows_of_cell_type(self, cell_type: str) -> np.ndarray:
        return np.nonzero(self._cell_type == str(cell_type))[0]

    def cell_type_counts(self, region_key: Optional[str] = None) -> dict:
        """cell_type -> count, optionally restricted to one region."""
        if region_key is None:
            ct = self._cell_type
        else:
            rows = self.rows_of_region(region_key)
            ct = self._cell_type[rows]
        vals, counts = np.unique(ct, return_counts=True)
        return {str(v): int(c) for v, c in zip(vals, counts)}

    def describe_row(self, row: int) -> dict:
        """Everything the inspector needs for one neuron."""
        i = int(row)
        ri = self.region_of_row(i)
        ct_raw = str(self._cell_type[i])
        side_raw = str(self._side[i])
        return {
            "array_row_index": i,
            "male_cns_id": int(self._ids[i]),
            "cell_type": ct_raw,
            "cell_type_label": ct_raw if ct_raw else MISSING_LABEL,
            "side": side_raw,
            "side_label": side_raw if side_raw else MISSING_LABEL,
            "superclass": str(self._superclass[i]),
            "region_key": ri.key,
            "region_label": ri.label,
            "region_derived": ri.derived,
            "located": bool(self._located[i]),
            "position": (tuple(float(v) for v in self._positions[i])
                         if self._located[i] else None),
            "cell_type_count": int(np.sum(self._cell_type == self._cell_type[i])),
        }

    # -- label completeness (disclosed, never fabricated) --------------------

    def label_completeness(self) -> dict:
        """Count rows whose declared label fields are empty."""
        return {
            "n_neurons": self.n_neurons,
            "empty_cell_type": int(np.sum(self._cell_type == "")),
            "empty_side": int(np.sum(self._side == "")),
            "side_values": {str(k): int(v) for k, v in
                            zip(*np.unique(self._side, return_counts=True))},
            "empty_superclass": int(np.sum(self._superclass == "")),
        }

    # -- camera presets ------------------------------------------------------

    def camera_presets(self) -> dict:
        """Named camera framings derived from the located point extents."""
        out = {}
        out["WHOLE"] = self._frame(self._located)
        out["BRAIN"] = self._frame(
            np.isin(self._region_of_row,
                    [self._keys.index(k) for k in ("OPTIC_LOBE", "CENTRAL_BRAIN")
                     if k in self._keys]))
        for k in ("OPTIC_LOBE", "CENTRAL_BRAIN", "VNC", "DESCENDING", "ASCENDING"):
            if k in self._keys:
                out[k] = self._frame(self._region_of_row == self._keys.index(k))
        if "DESCENDING" in self._keys and "ASCENDING" in self._keys:
            out["HIGHWAY"] = self._frame(np.isin(
                self._region_of_row,
                [self._keys.index("DESCENDING"), self._keys.index("ASCENDING")]))
        return out

    def _frame(self, mask: np.ndarray) -> dict:
        """Centre + distance that fit a point set.

        Distance is a fixed multiple of the bounding-box DIAGONAL. Using the
        diagonal rather than the longest single axis keeps elongated subsets
        (ascending / highway) from being framed *further away* than the whole
        brain, which would make a subview smaller on screen than the overview.
        """
        sel = np.asarray(mask, dtype=bool) & self._located
        pts = self._positions[sel]
        if pts.size == 0:
            return {"center": (0.0, 0.0, 0.0), "distance": 100.0, "n": 0}
        center = (pts.min(axis=0) + pts.max(axis=0)) * 0.5   # bbox centre
        span = np.ptp(pts, axis=0)
        diag = float(np.linalg.norm(span))
        dist = float(1.5 * max(diag, 1.0))
        return {"center": tuple(float(v) for v in center),
                "distance": dist,
                "n": int(pts.shape[0])}

    # -- disclosure ----------------------------------------------------------

    def disclosure(self) -> str:
        if self.level == "compartment":
            return ("Compartments DERIVED from superclass "
                    "(label organisation, NOT a neuropil annotation)")
        return "Superclass labels: raw brain.npz field"

    def summary(self) -> dict:
        table = self.region_table()
        return {
            "level": self.level,
            "n_regions": len(table),
            "n_neurons": self.n_neurons,
            "n_located": int(self._located.sum()),
            "n_unlocated": int(self.n_neurons - self._located.sum()),
            "regions": [{"key": r.key, "label": r.label,
                         "n_total": r.n_total, "n_located": r.n_located,
                         "derived": r.derived}
                        for r in table],
            "disclosure": self.disclosure(),
        }
