"""VIS-2B -- PopulationSeriesModel: the single read-only data entry point for
the population dashboard.

Definition (VIS-2):

    RecordedRunReader -> PopulationSeriesModel -> UI

The UI never reads NPZ, manifest, or brain.npz itself. This model reads ONLY
already-recorded telemetry. It knows nothing about MaleCNS, Brain, FlyGym,
MuJoCo, or simulation runtime; importing a simulation module here is a defect.

Primary key is the integer ``brain_tick`` ONLY. ``sim_time`` is a display field
and is never used to join.

Three series kinds, deliberately different types:
  1. raw neural population series (12 streams) -- mean_rate / spike_count
  2. decoder series (frozen 200 ms rolling readout) -- a DIFFERENT kind
  3. behavior series -- state timeline + flags

"Zero" and "not recorded" are distinct states, never inferred from array
emptiness:
  * spike_count_tick == 0          -> the population truly spiked zero times
  * fired_recorded == False        -> the single-neuron stream was NOT recorded
The model exposes this via an explicit ``RECORDED`` / ``NOT_RECORDED`` enum.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))


class SeriesModelError(RuntimeError):
    pass


class RecordState(str, Enum):
    """Explicit recorded-vs-not distinction. Never inferred from emptiness."""
    RECORDED = "RECORDED"
    NOT_RECORDED = "NOT_RECORDED"


#: Raw neural population groups (VIS-2B naming; role names preserved in full --
#: DNg100_forward_L/R must NOT be shortened to DNg100_L/R).
VISUAL_POPULATIONS = ("LC10a_L", "LC10a_R", "LC4_L", "LC4_R",
                      "LPLC2_L", "LPLC2_R")
DESCENDING_POPULATIONS = ("DNp01_L", "DNp01_R", "MDN_L", "MDN_R",
                          "DNg100_forward_L", "DNg100_forward_R")

#: Populations rendered as impulse/raster rather than smooth rate traces, with
#: their per-side member counts. A single spike in a 20 ms bin = 50 Hz, so a
#: smooth line would mislead. Recorded facts, used for display styling only.
SMALL_POPULATIONS = {
    "DNp01_L": 1, "DNp01_R": 1,
    "MDN_L": 2, "MDN_R": 2,
    "DNg100_forward_L": 1, "DNg100_forward_R": 1,
}

#: Canonical units for the raw 20 ms population series.
RAW_BIN_MS = 20.0
RAW_RATE_UNITS = "Hz/neuron, 20-ms bin"

#: Decoder series: frozen Steering V2 200 ms rolling readout. A DIFFERENT kind.
DECODER_WINDOW_MS = 200.0
DECODER_RATE_UNITS = "Hz/neuron, 200-ms rolling (frozen Steering V2)"
DECODER_RATE_QUANTUM_HZ = 1.0 / (6 * 0.2)   # 0.8333 Hz/neuron

_DECODER_KEYS = {
    "steering_rate_L_200ms": "steering_population_rate_L_200ms",
    "steering_rate_R_200ms": "steering_population_rate_R_200ms",
    "steering_delta": "steering_delta_pop",
    "steering_delta_corr": "steering_delta_corr",
    "steering_baseline": "steering_baseline",
    "turn_cmd": "turn_cmd",
    "forward_cmd": "forward_cmd",
    "reverse_cmd": "reverse_cmd",
    "escape_cmd": "escape_cmd",
}

_BEHAVIOR_KEYS = ("behavior_state", "behavior_armed", "runtime_phase")


@dataclass(frozen=True)
class PopulationMeta:
    """Per-population provenance, read ONCE from the manifest (not per tick)."""
    name: str
    member_count: int
    selection_source: str
    member_id_space: str
    member_indices_sha256: str
    source_role: str = ""
    selector: str = ""


class _NeuralSeries:
    """Raw neural population series for ONE population. Read-only view."""

    def __init__(self, model: "PopulationSeriesModel", pop_index: int, meta: PopulationMeta):
        self._m = model
        self._col = pop_index
        self.meta = meta
        self.name = meta.name
        self.member_count = meta.member_count
        self.selection_source = meta.selection_source
        self.member_id_space = meta.member_id_space
        self.member_indices_sha256 = meta.member_indices_sha256
        self.units = RAW_RATE_UNITS
        self.bin_ms = RAW_BIN_MS
        self.is_small = meta.name in SMALL_POPULATIONS

    @property
    def brain_tick(self) -> np.ndarray:
        return self._m._ticks

    @property
    def sim_time(self) -> np.ndarray:
        return self._m._sim_time

    def spike_count_tick(self, start: Optional[int] = None,
                         end: Optional[int] = None) -> np.ndarray:
        s, e = self._m._slice(start, end)
        return self._m._spike[:, self._col][s:e]

    def mean_rate_hz_per_neuron(self, start: Optional[int] = None,
                                end: Optional[int] = None) -> np.ndarray:
        s, e = self._m._slice(start, end)
        return self._m._rate[:, self._col][s:e]

    def value_at(self, tick: int) -> float:
        return float(self._m._rate[self._m._index_at(tick), self._col])


class _DecoderSeries:
    """Frozen Steering V2 200 ms rolling decoder readout. A DIFFERENT kind than
    the raw neural series -- never merge their labels or axes."""

    def __init__(self, model: "PopulationSeriesModel"):
        self._m = model
        self.units = DECODER_RATE_UNITS
        self.window_ms = DECODER_WINDOW_MS
        self.rate_quantum_hz = DECODER_RATE_QUANTUM_HZ

    @property
    def brain_tick(self) -> np.ndarray:
        return self._m._dec_ticks

    @property
    def sim_time(self) -> np.ndarray:
        return self._m._dec_sim_time

    def _col(self, key: str, start, end):
        s, e = self._m._slice(start, end, decoder=True)
        return self._m._dec[self._m._dec_key(key)][s:e]

    def steering_rate_L_200ms(self, start=None, end=None) -> np.ndarray:
        return self._col("steering_rate_L_200ms", start, end)

    def steering_rate_R_200ms(self, start=None, end=None) -> np.ndarray:
        return self._col("steering_rate_R_200ms", start, end)

    def steering_delta(self, start=None, end=None) -> np.ndarray:
        return self._col("steering_delta", start, end)

    def steering_delta_corr(self, start=None, end=None) -> np.ndarray:
        return self._col("steering_delta_corr", start, end)

    def turn_cmd(self, start=None, end=None) -> np.ndarray:
        return self._col("turn_cmd", start, end)

    def forward_cmd(self, start=None, end=None) -> np.ndarray:
        return self._col("forward_cmd", start, end)

    def reverse_cmd(self, start=None, end=None) -> np.ndarray:
        return self._col("reverse_cmd", start, end)

    def escape_cmd(self, start=None, end=None) -> np.ndarray:
        return self._col("escape_cmd", start, end)

    def value_at(self, tick: int, key: str) -> float:
        return float(self._m._dec[self._m._dec_key(key)][self._m._dec_index_at(tick)])


class _BehaviorSeries:
    """Behavior timeline: state + flags. For the bottom timeline and cursor
    annotation, NOT a neural trace."""

    def __init__(self, model: "PopulationSeriesModel"):
        self._m = model

    @property
    def brain_tick(self) -> np.ndarray:
        return self._m._dec_ticks

    def behavior_state(self, start=None, end=None) -> np.ndarray:
        s, e = self._m._slice(start, end, decoder=True)
        return self._m._dec["behavior_state"][s:e]

    def escape_cmd(self, start=None, end=None) -> np.ndarray:
        s, e = self._m._slice(start, end, decoder=True)
        return self._m._dec["escape_cmd"][s:e]

    def behavior_armed(self, start=None, end=None) -> np.ndarray:
        s, e = self._m._slice(start, end, decoder=True)
        return self._m._body["behavior_armed"][s:e]

    def runtime_phase(self, start=None, end=None) -> np.ndarray:
        s, e = self._m._slice(start, end)
        return self._m._body["runtime_phase"][s:e]

    def state_at(self, tick: int) -> str:
        return str(self._m._dec["behavior_state"][self._m._dec_index_at(tick)])

    def distinct_states(self) -> List[str]:
        return sorted({str(x) for x in self._m._dec["behavior_state"]})


class PopulationSeriesModel:
    """Read-only data model for the population dashboard.

    Construct directly from a loaded ``RecordedRun``:

        run = telemetry.read_run(dir)
        model = PopulationSeriesModel(run)

    Nothing else is required (no brain.npz, no config, no simulation).
    """

    def __init__(self, run):
        self.run = run

        neural = run.neural()
        decoder = run.decoder()
        body = run.body()
        self._body = {k: body.column(k) for k in body.columns}

        self._ticks = np.asarray(neural.ticks, dtype=np.int64)
        if self._ticks.ndim != 1 or self._ticks.size == 0:
            raise SeriesModelError("recording has no neural ticks")
        if np.any(np.diff(self._ticks) <= 0):
            raise SeriesModelError("brain_tick must strictly increase")
        self._index = {int(t): i for i, t in enumerate(self._ticks)}

        # sim_time is a DISPLAY field only; never used to join.
        self._sim_time = np.asarray(neural.column("sim_time")) \
            if "sim_time" in neural.columns else np.full(self._ticks.size, np.nan)

        self._spike = np.asarray(neural.column("spike_count"))
        self._rate = np.asarray(neural.column("mean_rate_hz_per_neuron"))
        if self._spike.ndim != 2 or self._spike.shape[0] != self._ticks.size:
            raise SeriesModelError("spike_count must be (n_ticks, n_populations)")
        self._fired_recorded = np.asarray(neural.column("fired_recorded"))

        # Population names in the manifest, restricted to raw neural streams.
        names = run.population_names()
        if self._spike.shape[1] != len(names):
            raise SeriesModelError(
                f"spike_count width {self._spike.shape[1]} != {len(names)} "
                f"manifest neural populations")
        self._names = list(names)
        self._col = {n: i for i, n in enumerate(names)}

        defs = run.manifest.get("population_definitions", {})
        self._meta: Dict[str, PopulationMeta] = {}
        for n in names:
            d = defs.get(n, {})
            self._meta[n] = PopulationMeta(
                name=n,
                member_count=int(d.get("member_count", -1)),
                selection_source=str(d.get("selection_source", "")),
                member_id_space=str(d.get("member_id_space", "")),
                member_indices_sha256=str(d.get("member_indices_sha256", "")),
                source_role=str(d.get("source_role", "")),
                selector=str(d.get("selector", "")),
            )

        # Decoder-aligned arrays (brain_tick lattice must match neural).
        self._dec_ticks = np.asarray(decoder.ticks, dtype=np.int64)
        if not np.array_equal(self._dec_ticks, self._ticks):
            raise SeriesModelError(
                "decoder brain_tick lattice differs from neural lattice")
        self._dec = {k: decoder.column(k) for k in decoder.columns}
        self._dec_map = dict(_DECODER_KEYS)
        for alias, real in self._dec_map.items():
            if real not in self._dec:
                raise SeriesModelError(f"decoder column {real!r} missing")
        self._dec_index = {int(t): i for i, t in enumerate(self._dec_ticks)}
        self._dec_sim_time = np.asarray(
            decoder.column("sim_time")) if "sim_time" in decoder.columns \
            else self._sim_time

        self._neural = {n: _NeuralSeries(self, self._col[n], self._meta[n])
                        for n in names}
        self.decoder = _DecoderSeries(self)
        self.behavior = _BehaviorSeries(self)

    # -- metadata -----------------------------------------------------------

    @property
    def population_names(self) -> List[str]:
        return list(self._names)

    @property
    def visual_populations(self) -> List[str]:
        return [n for n in VISUAL_POPULATIONS if n in self._col]

    @property
    def descending_populations(self) -> List[str]:
        return [n for n in DESCENDING_POPULATIONS if n in self._col]

    @property
    def tick_range(self) -> Tuple[int, int]:
        return int(self._ticks[0]), int(self._ticks[-1])

    def has_tick(self, tick: int) -> bool:
        return int(tick) in self._index

    def population(self, name: str) -> _NeuralSeries:
        if name not in self._neural:
            raise SeriesModelError(
                f"unknown population {name!r}; have {sorted(self._neural)}")
        return self._neural[name]

    def populations(self) -> List[_NeuralSeries]:
        return [self._neural[n] for n in self._names]

    # -- recording-state semantics (never inferred from emptiness) ----------

    @property
    def fired_record_state(self) -> RecordState:
        """Whether the single-neuron fired stream was recorded at all."""
        if self._fired_recorded.size and bool(np.all(self._fired_recorded)):
            return RecordState.RECORDED
        if self._fired_recorded.size and not bool(np.any(self._fired_recorded)):
            return RecordState.NOT_RECORDED
        # mixed (should not occur) -> report per-tick; treat as not-recorded
        return RecordState.NOT_RECORDED

    def fired_recorded_at(self, tick: int) -> bool:
        return bool(self._fired_recorded[self._index_at(tick)])

    # -- tick-index helpers -------------------------------------------------

    def _index_at(self, tick: int) -> int:
        try:
            return self._index[int(tick)]
        except KeyError:
            raise SeriesModelError(f"tick {tick} not in recording")

    def _dec_index_at(self, tick: int) -> int:
        try:
            return self._dec_index[int(tick)]
        except KeyError:
            raise SeriesModelError(f"tick {tick} not in recording")

    def _dec_key(self, alias: str) -> str:
        return self._dec_map.get(alias, alias)

    def _slice(self, start: Optional[int], end: Optional[int],
               decoder: bool = False):
        """Half-open [start, end) in brain_tick; None = full range."""
        ticks = self._dec_ticks if decoder else self._ticks
        lo = 0
        hi = len(ticks)
        if start is not None:
            lo = int(np.searchsorted(ticks, int(start), side="left"))
        if end is not None:
            hi = int(np.searchsorted(ticks, int(end), side="left"))
        return lo, hi

    # -- windowed access (the point of the model layer) ---------------------

    def window(self, start_tick: int, end_tick: int) -> "_Window":
        """Return a range-restricted view. Widgets use this instead of copying
        whole arrays. A window NEVER mutates underlying data; it only slices."""
        return _Window(self, int(start_tick), int(end_tick))

    # -- sample -------------------------------------------------------------

    def sample_at(self, tick: int) -> dict:
        """All recorded quantities at one tick, exactly as stored."""
        i = self._index_at(tick)
        di = self._dec_index_at(tick)
        # sim_time is a DISPLAY field only. The neural stream may not carry it
        # (then it is NaN); fall back to the decoder/body sim_time for display.
        st = float(self._sim_time[i])
        if not np.isfinite(st) and self._dec_sim_time is not None:
            st = float(self._dec_sim_time[di])
        out = {
            "brain_tick": int(tick),
            "sim_time": st,
            "fired_record_state": (RecordState.RECORDED
                                   if bool(self._fired_recorded[i])
                                   else RecordState.NOT_RECORDED),
            "populations": {},
            "decoder": {},
            "behavior": {},
        }
        for n in self._names:
            c = self._col[n]
            out["populations"][n] = {
                "spike_count_tick": int(self._spike[i, c]),
                "mean_rate_hz_per_neuron": float(self._rate[i, c]),
                "member_count": self._meta[n].member_count,
            }
        for alias in ("steering_rate_L_200ms", "steering_rate_R_200ms",
                      "steering_delta", "steering_delta_corr", "turn_cmd",
                      "forward_cmd", "reverse_cmd"):
            out["decoder"][alias] = float(self._dec[self._dec_key(alias)][di])
        out["decoder"]["escape_cmd"] = bool(self._dec["escape_cmd"][di])
        out["behavior"] = {
            "behavior_state": str(self._dec["behavior_state"][di]),
            "escape_cmd": bool(self._dec["escape_cmd"][di]),
            "behavior_armed": bool(self._body["behavior_armed"][i]),
            "runtime_phase": str(self._body["runtime_phase"][i]),
        }
        return out


class _Window:
    """A range-restricted, read-only view over a PopulationSeriesModel."""

    def __init__(self, model: PopulationSeriesModel, start_tick: int, end_tick: int):
        self._m = model
        self.start_tick = int(start_tick)
        self.end_tick = int(end_tick)
        s, e = model._slice(start_tick, end_tick)
        self.brain_tick = model._ticks[s:e]
        if self.brain_tick.size == 0:
            raise SeriesModelError(
                f"window [{start_tick}, {end_tick}) contains no ticks")

    @property
    def n_ticks(self) -> int:
        return int(self.brain_tick.size)

    def population(self, name: str, field: str = "mean_rate_hz_per_neuron") -> np.ndarray:
        return getattr(self._m.population(name), field)(
            self.start_tick, self.end_tick)

    def decoder(self, key: str) -> np.ndarray:
        return getattr(self._m.decoder, key)(self.start_tick, self.end_tick)

    def behavior(self, key: str) -> np.ndarray:
        return getattr(self._m.behavior, key)(self.start_tick, self.end_tick)
