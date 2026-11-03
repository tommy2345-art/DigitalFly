"""VIS-3B -- WholeBrainActivityModel.

The single read-only data entry for the whole-brain map:

    RecordedRunReader  +  brain.npz           ->  WholeBrainActivityModel  ->  Viewer

Unlike VIS-2, this model DOES read brain.npz, because VIS-3 needs anatomical
positions. brain.npz is opened ONCE at init; the viewer never touches files.

It knows nothing about Brain / FlyGym / MuJoCo / the decoder / the controller.
Importing a simulation runtime here is a defect.

Canonical key is the integer ``brain_tick`` ONLY.

Hard semantics:
  * FULL_BRAIN recorded -> fired_row_indices present; active set is real.
  * OVERVIEW / not-recorded -> the viewer must show
    "FULL-BRAIN FIRING NOT RECORDED", NEVER a black brain implying silence.
    Exposed as ``activity.fired_record_state`` (VIS-2's RecordState).

Coordinate honesty:
  * 26062 neurons have no coordinates (all-NaN). The background cloud contains
    only located neurons; the model reports the located/unlocated split.
  * On a tick some active neurons may be unlocated; the model returns the
    located active positions AND the unlocated-active count, so the viewer can
    disclose it rather than silently dropping.
"""
from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from visualization.population_series_model import RecordState  # noqa: E402

#: Declared neuron ID space of fired events (row index into brain.npz).
FIRED_EVENT_ID_SPACE = "array_row_index"


class WholeBrainError(RuntimeError):
    pass


@dataclass(frozen=True)
class NeuronInfo:
    array_row_index: int
    male_cns_id: int
    cell_type: str
    side: str
    superclass: str
    position: Optional[tuple]      # None if unlocated
    located: bool


class WholeBrainActivityModel:
    """Read-only whole-brain model.

    Parameters
    ----------
    run:
        A ``telemetry.reader.RecordedRun`` (already complete).
    brain_npz:
        Path to ``brain.npz`` (positions + per-neuron metadata). If omitted,
        ``$FLY_DATA/brain.npz`` is used.
    """

    def __init__(self, run, brain_npz: Optional[Path] = None):
        self.run = run
        if brain_npz is None:
            data = Path(os.environ.get("FLY_DATA", str(REPO / "data" / "flybrain")))
            brain_npz = data / "brain.npz"
        self.brain_npz = Path(brain_npz)
        if not self.brain_npz.is_file():
            raise WholeBrainError(f"brain.npz not found: {self.brain_npz}")

        with np.load(self.brain_npz, allow_pickle=False) as z:
            self._positions = np.asarray(z["positions"])          # (N,3) float
            self._ids = np.asarray(z["ids"])                      # MaleCNS ids
            self._cell_type = np.asarray(z["cell_type"])
            self._side = np.asarray(z["side"])
            self._superclass = np.asarray(z["superclass"])

        self.n_neurons = int(self._positions.shape[0])
        if self._positions.shape != (self.n_neurons, 3):
            raise WholeBrainError("positions must be (N, 3)")

        # Located mask: a neuron is locatable iff all three coords are finite.
        self._located = np.all(np.isfinite(self._positions), axis=1)
        self.n_located = int(self._located.sum())
        self.n_unlocated = self.n_neurons - self.n_located

        # Static background cloud = located neurons only.
        self._bg_indices = np.nonzero(self._located)[0]
        self._bg_positions = np.ascontiguousarray(self._positions[self._bg_indices])

        # Provenance (computed once).
        self._npz_sha256 = _sha256(self.brain_npz)

        # Recording-side lattice / fired stream.
        neural = run.neural()
        self._ticks = np.asarray(neural.ticks, dtype=np.int64)
        if self._ticks.ndim != 1 or self._ticks.size == 0:
            raise WholeBrainError("recording has no neural ticks")
        if np.any(np.diff(self._ticks) <= 0):
            raise WholeBrainError("brain_tick must strictly increase")
        self._index = {int(t): i for i, t in enumerate(self._ticks)}

        self._fired_recorded = np.asarray(neural.column("fired_recorded"))
        self._has_fired_col = "fired_row_indices" in neural.columns
        self._fired = neural.column("fired_row_indices") if self._has_fired_col else None

        # Validate fired indices are in the declared id space, once.
        if self._fired is not None:
            for f in self._fired:
                if np.size(f):
                    arr = np.asarray(f)
                    if arr.size and (arr.min() < 0 or arr.max() >= self.n_neurons):
                        raise WholeBrainError(
                            "fired row index outside [0, N) in recording")

    # -- metadata -----------------------------------------------------------

    @property
    def npz_sha256(self) -> str:
        return self._npz_sha256

    @property
    def id_space(self) -> str:
        return FIRED_EVENT_ID_SPACE

    @property
    def tick_range(self):
        return int(self._ticks[0]), int(self._ticks[-1])

    def has_tick(self, tick: int) -> bool:
        return int(tick) in self._index

    def _index_at(self, tick: int) -> int:
        try:
            return self._index[int(tick)]
        except KeyError:
            raise WholeBrainError(f"tick {tick} not in recording")

    # -- recording-state semantics -----------------------------------------

    @property
    def fired_record_state(self) -> RecordState:
        if self._fired_recorded.size and bool(np.all(self._fired_recorded)):
            return RecordState.RECORDED
        return RecordState.NOT_RECORDED

    # -- background cloud ---------------------------------------------------

    def background_positions(self) -> np.ndarray:
        """All located neurons' positions, shape (n_located, 3). Static."""
        return self._bg_positions

    def background_row_indices(self) -> np.ndarray:
        return self._bg_indices

    # -- raw per-neuron metadata (read-only pass-through) -------------------

    def positions(self) -> np.ndarray:
        """Full (N, 3) position array, NaN where a neuron has no coordinate."""
        return self._positions

    def ids(self) -> np.ndarray:
        """MaleCNS neuron IDs, row-aligned with the fired id space."""
        return self._ids

    def cell_types(self) -> np.ndarray:
        return self._cell_type

    def sides(self) -> np.ndarray:
        return self._side

    def superclasses(self) -> np.ndarray:
        return self._superclass

    def located_mask(self) -> np.ndarray:
        """Boolean (N,): True iff all three coordinates are finite."""
        return self._located

    # -- activity per tick --------------------------------------------------

    def tick(self, k: int) -> int:
        self._index_at(k)   # validate
        return int(k)

    def fired_indices(self, tick: int) -> np.ndarray:
        """Recorded fired row indices at ``tick`` (array_row_index space).

        Raises if the fired stream was not recorded (caller must check
        ``fired_record_state`` first, or use ``fired_positions`` which encodes
        the distinction explicitly).
        """
        if self._fired is None:
            raise WholeBrainError(
                "fired stream NOT recorded (fired_row_indices absent); "
                "check fired_record_state before requesting activity")
        i = self._index_at(tick)
        return np.asarray(self._fired[i], dtype=np.int64)

    def fired_positions(self, tick: int):
        """Located active positions + located/unlocated counts at ``tick``.

        Returns a dict:
            recorded: bool                 -- was the fired stream recorded?
            n_fired: int                   -- total fired neurons this tick
            positions: (n_located_active,3) -- ONLY located active positions
            row_indices: (n_located_active,) -- their row indices
            n_unlocated_active: int        -- fired but no coordinates
        """
        if self._fired is None:
            return {
                "recorded": False, "n_fired": 0,
                "positions": np.empty((0, 3), dtype=self._positions.dtype),
                "row_indices": np.empty((0,), dtype=np.int64),
                "n_unlocated_active": 0,
            }
        idx = self.fired_indices(tick)
        if idx.size == 0:
            return {
                "recorded": True, "n_fired": 0,
                "positions": np.empty((0, 3), dtype=self._positions.dtype),
                "row_indices": np.empty((0,), dtype=np.int64),
                "n_unlocated_active": 0,
            }
        loc = self._located[idx]
        idx_loc = idx[loc]
        return {
            "recorded": True,
            "n_fired": int(idx.size),
            "positions": np.ascontiguousarray(self._positions[idx_loc]),
            "row_indices": idx_loc,
            "n_unlocated_active": int((~loc).sum()),
        }

    def fired_count(self, tick: int) -> int:
        if self._fired is None:
            return 0
        return int(self.fired_indices(tick).size)

    # -- neuron inspection --------------------------------------------------

    def neuron_info(self, row_index: int) -> NeuronInfo:
        i = int(row_index)
        if i < 0 or i >= self.n_neurons:
            raise WholeBrainError(f"row index {i} out of range")
        pos = (tuple(float(v) for v in self._positions[i])
               if self._located[i] else None)
        return NeuronInfo(
            array_row_index=i,
            male_cns_id=int(self._ids[i]),
            cell_type=str(self._cell_type[i]),
            side=str(self._side[i]),
            superclass=str(self._superclass[i]),
            position=pos,
            located=bool(self._located[i]),
        )

    def fired_at(self, tick: int, row_index: int) -> bool:
        if self._fired is None:
            return False
        idx = self.fired_indices(tick)
        return bool(np.any(idx == int(row_index)))

    # -- population cohorts (from the recording manifest) -------------------

    def population_rows(self, name: str) -> np.ndarray:
        defs = self.run.manifest.get("population_definitions", {})
        if name not in defs:
            raise WholeBrainError(f"unknown population {name!r}")
        return np.asarray(defs[name]["member_indices"], dtype=np.int64)

    def population_located_mask(self, name: str) -> np.ndarray:
        return self._located[self.population_rows(name)]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()
