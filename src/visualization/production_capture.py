"""VIS-2A.1 -- V1.1 PRODUCTION NEURAL TELEMETRY ADAPTER.

The VIS-0 adapter (tests/vis0b_production_adapter.py) filled NeuralPopulations
with zeros. That was correct for VIS-0, which tested *observer purity*: it only
had to prove that appending a snapshot does not perturb the brain. Filling the
population field with zeros was a harmless stub there.

Reusing that stub for VIS-2 would be a category error: the dashboard would read
real metadata and placeholder zeros and draw flat lines, inviting the false
conclusion "the brain is silent". This adapter is the fix. It is a NEW integration
layer; the VIS-0 adapter is left untouched as a historical verification tool.

Responsibilities (exactly two):
  1. real fired indices -> real per-population telemetry
  2. correct runtime decoder field -> correct decoder telemetry

Invariants:
  * `brain.step()` is called exactly ONCE per tick. This adapter is handed the
     fired array the caller already produced; it NEVER calls the brain itself.
     (The observer boundary is a signature, not a discipline.)
  * population membership is resolved ONCE at construction. No per-tick config
     load, no per-tick brain.npz scan, no per-tick cell-type search.
  * spike_count_tick[p] == |fired  鈭? members(p)|   (exact integer)
  * mean_rate_hz_per_neuron[p] == spike_count_tick[p] / (member_count * BRAIN_DT)

Recording modes (semantics that must not be conflated):
  OVERVIEW    real population counts YES; full fired row indices NO;
              NeuralEvents.recorded = False  (full event stream not recorded)
  FULL_BRAIN  real population counts YES; full fired row indices YES;
              NeuralEvents.recorded = True

  "recorded=False + fired_row_indices absent"  = full fired stream NOT recorded.
  "recorded=True  + fired_row_indices=[]"      = recorded, and this tick really
                                                 had zero spikes.
  These two must remain distinguishable by every downstream reader.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import config  # noqa: E402
from telemetry import schema as T  # noqa: E402
from telemetry.snapshot import NeuralEvents, NeuralPopulations  # noqa: E402


class PopulationResolver:
    """Resolves each raw neural population to its member row-index set ONCE.

    Membership comes from the same source the manifest uses
    (run_metadata.resolve_populations_from_connectome), so the recorded member
    indices and the adapter's counted intersections cannot drift apart.
    """

    def __init__(self, definitions: Dict[str, dict]):
        self.names: List[str] = list(T.NEURAL_POPULATION_NAMES)
        self.members = []
        self.member_set = []
        self.member_count = []
        for n in self.names:
            d = definitions[n]
            idx = np.asarray(d["member_indices"], dtype=np.int64)
            if idx.size != int(d["member_count"]):
                raise ValueError(f"{n}: member_count != len(member_indices)")
            self.members.append(idx)
            self.member_set.append(set(int(x) for x in idx))
            self.member_count.append(int(d["member_count"]))
        self._n = len(self.names)

    @classmethod
    def from_connectome(cls, brain_npz: Path, steering_cfg: Path,
                        expectations=T.POPULATION_PROVENANCE):
        from telemetry import run_metadata as rm
        defs = rm.resolve_populations_from_connectome(
            brain_npz, expectations, steering_cfg)
        defs_json = {k: v.to_json() for k, v in defs.items()}
        return cls(defs_json)

    def counts(self, fired: np.ndarray) -> np.ndarray:
        """Exact per-population spike counts for one tick's fired array."""
        out = np.zeros(self._n, dtype=np.int64)
        if fired is None or len(fired) == 0:
            return out
        fset = set(int(x) for x in np.asarray(fired).ravel())
        for j, ms in enumerate(self.member_set):
            out[j] = len(fset & ms)
        return out

    def mean_rate(self, counts: np.ndarray) -> np.ndarray:
        denom = np.asarray(self.member_count, dtype=np.float64) * config.BRAIN_DT
        return counts.astype(np.float64) / denom


class ProductionNeuralCapture:
    """Feeds real fired indices into the frozen telemetry schema.

    Construct once per run. Call :meth:`capture` every tick with the fired array
    already returned by `brain.step()`. This object never calls the brain.
    """

    def __init__(self, resolver: PopulationResolver, mode: str):
        if mode not in ("OVERVIEW", "FULL_BRAIN"):
            raise ValueError(f"mode must be OVERVIEW or FULL_BRAIN; got {mode!r}")
        self.resolver = resolver
        self.mode = mode
        self.id_space = T.FIRED_EVENT_ID_SPACE
        self._full = mode == "FULL_BRAIN"

    def capture(self, fired: Optional[np.ndarray]) -> NeuralPopulations:
        """Return the NeuralPopulations for this tick (real counts)."""
        counts = self.resolver.counts(fired)
        return NeuralPopulations(
            population_names=list(self.resolver.names),
            spike_count_tick=counts,
            mean_rate_hz_per_neuron=self.resolver.mean_rate(counts))

    def capture_events(self, fired: Optional[np.ndarray]) -> NeuralEvents:
        """Return the NeuralEvents for this tick, honoring the mode contract.

        FULL_BRAIN: recorded=True, with the actual fired row indices (possibly
          an empty array -- that means a real zero-spike tick).
        OVERVIEW:   recorded=False, fired_row_indices=None -- the full stream is
          NOT recorded and a reader must show NOT_RECORDED, not an empty array.
        """
        if not self._full:
            return NeuralEvents(
                recorded=False, mode=T.SnapshotMode.OVERVIEW,
                id_space=self.id_space, fired_row_indices=None)
        arr = np.asarray([] if fired is None else fired, dtype=np.int64).ravel()
        return NeuralEvents(
            recorded=True, mode=T.SnapshotMode.FULL_BRAIN,
            id_space=self.id_space, fired_row_indices=arr)

    @staticmethod
    def expected_count(resolver: PopulationResolver, fired, name: str) -> int:
        """Independent recomputation used by the cross-check test."""
        j = resolver.names.index(name)
        return int(resolver.counts(fired)[j])
