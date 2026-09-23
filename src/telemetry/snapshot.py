"""Immutable per-tick telemetry snapshot (VIS-0b.1).

ARCHITECTURAL RULE (addendum sections 3-5):

    TelemetrySnapshot does NOT query the simulation.
    It RECEIVES values that the production pipeline already computed.

Consequently this module imports no runtime type -- no Brain, no Simulation, no
Controller, no Decoder, no FeatureExtractor, no BehaviourRuntime -- and opens no
file (not brain.npz, not config/**, not state/**). If you find yourself wanting
to import `src.brain` here, the value belongs upstream in the production tick.

Immutability is enforced structurally, not by `frozen=True` alone. A frozen
dataclass still exposes mutable ndarrays:

    @dataclass(frozen=True)
    class S: qpos: np.ndarray
    s.qpos[0] = 123        # succeeds! frozen only blocks attribute rebinding

So every array is (1) copied away from its source buffer via
``np.array(src, copy=True)`` and (2) marked ``writeable = False``. Both layers
matter: copy severs the link to live runtime memory; writeable=False prevents
mutation through the snapshot.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from .schema import (
    SnapshotMode,
    FIRED_EVENT_ID_SPACE,
    ARRAY_ROW_INDEX_RANGE,
)

# ---------------------------------------------------------------------------
# Immutability helpers
# ---------------------------------------------------------------------------

def _frozen(a: np.ndarray) -> np.ndarray:
    """Copy ``a`` off its source buffer and make the copy read-only.

    Two independent protections, because neither alone is sufficient:

    1. ``np.array(a, copy=True)`` severs the link to the live runtime buffer.
    2. ``flags.writeable = False`` blocks ordinary mutation through the snapshot.

    IMPORTANT LIMITATION: ``flags.writeable`` is REVERSIBLE. For an array that
    owns its data (``OWNDATA`` True, as the copy is), NumPy allows
    ``arr.flags.writeable = True`` to re-enable writes. This is not a bug in the
    freeze -- it is a property of NumPy -- but it means "read-only" here is a
    guard against ACCIDENTAL writes, not a hard defence against a caller
    deliberately re-enabling writes.

    The genuine protection is layer 1: the snapshot's memory is its own. A caller
    who forcibly re-enables writes mutates the snapshot, never the simulation.
    Use :func:`assert_all_arrays_readonly` to detect such tampering (e.g. in the
    recorder, before persisting a row).
    """
    out = np.array(a, copy=True)
    out.flags.writeable = False
    return out


def freeze_array(a) -> np.ndarray:
    """Public form of :func:`_frozen` for callers building snapshots by hand."""
    return _frozen(a)


def _frozen_optional(a) -> Optional[np.ndarray]:
    return None if a is None else _frozen(a)


# ---------------------------------------------------------------------------
# 1. Tick / lifecycle
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TickLifecycle:
    """Position on the 20 ms brain-tick lattice, plus call counters.

    The four ``*_count`` fields are CUMULATIVE OBSERVED COUNTERS supplied by the
    production loop -- never recomputed here from cadence configuration. The
    equivalence gate must verify "how many calls actually happened", not
    "how many a formula predicts should have happened".
    """

    brain_tick: int
    sim_time: float
    vision_frame_id: int

    runtime_phase: str
    behavior_armed: bool

    set_baseline_calls: int
    active_refresh_count: int
    reference_initialization_tick: Optional[int]

    # Cumulative call counters (observed, not derived).
    brain_step_count: int
    vision_read_count: int
    controller_step_count: int
    physics_step_count: int

    def __post_init__(self):
        if self.brain_tick < 0:
            raise ValueError("brain_tick must be >= 0")
        if self.active_refresh_count < 0:
            raise ValueError("active_refresh_count must be >= 0")


# ---------------------------------------------------------------------------
# 2. Body
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BodyState:
    """Body kinematics for this tick, as the frozen runtime exposes them.

    CANONICAL TIMING SEMANTICS (addendum section 3):

        body[k] is the state that PRODUCED vision[k].

    It is the state BEFORE this tick's command is applied, NOT the state after.
    The command at tick k is applied over [t_k, t_(k+1)); the resulting state
    appears as body[k+1]. Exactly one body state is stored per row.

    SOURCE OF TRUTH -- corrected against the real FlyGym API
    -------------------------------------------------------
    An earlier draft of this schema used ``qpos``/``qvel``, copied from the
    underlying MuJoCo model. That was wrong: FlyGym's ``Simulation`` exposes NO
    public qpos/qvel accessor. The internals (``_intern_qposadrs_by_fly``) are
    private and are not a stable interface. Recording qpos would have meant
    reaching into FlyGym internals, which the observer boundary forbids.

    The frozen runtime's actual, public, per-tick-usable kinematics are:

        get_joint_angles(fly)      -> (n_jointdofs,)        66 for this model
        get_joint_velocities(fly)  -> (n_jointdofs,)        66
        get_body_positions(fly)    -> (n_bodies, 3)         69 x 3
        get_body_rotations(fly)    -> (n_bodies, 4) wxyz    69 x 4

    ``joint_angles`` + ``joint_velocities`` + ``body_positions`` +
    ``body_rotations`` are therefore the replay source of truth: together they
    fully determine the rendered pose, and all four are cheap array reads with
    no side effects. ``thorax_*`` and ``yaw``/``yaw_rate`` are convenience
    projections for dashboards -- the dependency runs kinematics -> yaw, never
    the reverse; a viewer must not rebuild the body from yaw alone.

    Sizes are NOT asserted here (they are model properties recorded in the
    manifest); only structural shape rules are enforced.
    """

    joint_angles: np.ndarray             # (n_jointdofs,)
    joint_velocities: np.ndarray         # (n_jointdofs,)
    body_positions: np.ndarray           # (n_bodies, 3)
    body_rotations: np.ndarray           # (n_bodies, 4) wxyz

    thorax_position: np.ndarray          # (3,)
    thorax_quaternion: np.ndarray        # (4,) wxyz
    yaw: float
    yaw_rate: float
    forward_speed: float

    def __post_init__(self):
        object.__setattr__(self, "joint_angles", _frozen(self.joint_angles))
        object.__setattr__(self, "joint_velocities", _frozen(self.joint_velocities))
        object.__setattr__(self, "body_positions", _frozen(self.body_positions))
        object.__setattr__(self, "body_rotations", _frozen(self.body_rotations))
        object.__setattr__(self, "thorax_position", _frozen(self.thorax_position))
        object.__setattr__(self, "thorax_quaternion", _frozen(self.thorax_quaternion))

        if self.joint_angles.ndim != 1:
            raise ValueError(f"joint_angles must be 1-D; got {self.joint_angles.shape}")
        if self.joint_velocities.ndim != 1:
            raise ValueError(f"joint_velocities must be 1-D; got {self.joint_velocities.shape}")
        if self.joint_angles.size != self.joint_velocities.size:
            raise ValueError(
                f"joint_angles/joint_velocities size mismatch: "
                f"{self.joint_angles.size} vs {self.joint_velocities.size}")
        if self.body_positions.ndim != 2 or self.body_positions.shape[1] != 3:
            raise ValueError(
                f"body_positions must be (n_bodies, 3); got {self.body_positions.shape}")
        if (self.body_rotations.ndim != 2 or self.body_rotations.shape[1] != 4
                or self.body_rotations.shape[0] != self.body_positions.shape[0]):
            raise ValueError(
                f"body_rotations must be (n_bodies, 4) matching body_positions; "
                f"got {self.body_rotations.shape} vs {self.body_positions.shape}")
        if self.thorax_position.shape != (3,):
            raise ValueError(
                f"thorax_position must be (3,); got {self.thorax_position.shape}")
        if self.thorax_quaternion.shape != (4,):
            raise ValueError(
                f"thorax_quaternion must be (4,); got {self.thorax_quaternion.shape}")


# ---------------------------------------------------------------------------
# 3. Vision / sensory
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RetinalState:
    """What the retina MEASURED this tick (before neural injection).

    Kept strictly separate from :class:`SensoryDrive` so a viewer can show
    "retinal measurement -> encoder -> neural injection" as distinct stages
    instead of collapsing them into one "vision" blob.

    Every field here has an identified production source in the frozen
    encoders:

        total_evidence        target_encoder
        leftness              target_encoder
        lateral_evidence      target_encoder
        salience_L / _R       target_encoder   (per-eye salience, each in [0,1])
        stimulus_strength_L/R target_encoder
        expansion_rate_L/R    looming_encoder
        loom_strength_L/R     looming_encoder
        envelope_status       behaviour_runtime (per-tick membership)

    RULE: no field is recorded here unless the production pipeline already
    produced it. A concept that merely appears in design discussion -- e.g.
    "appearance_change_score" -- is NOT added, because deriving it here as
    evidence[t] - evidence[t-1] would violate the no-recompute contract. If a
    future frozen encoder exposes such an intermediate as a real attribute, it
    may be added as a later schema extension.

    REMOVED for exactly that reason: left_evidence / right_evidence. An earlier
    draft carried them as a suggested split of total_evidence, but the encoder
    does not publish them and they are not two halves of anything.
    total_evidence and leftness are independent normalised quantities:
    total = S_L + S_R and leftness = (S_L - S_R)/total, a RATIO in [-1,+1].
    Inverting that gives left_evidence = 0.5*(total + leftness), which is
    dimensionally meaningless and can go negative -- physically impossible
    evidence. The real per-eye values are salience_L / salience_R, which is what
    the encoder actually produces.
    """

    total_evidence: float
    leftness: float
    lateral_evidence: float
    salience_L: float
    salience_R: float
    stimulus_strength_L: float
    stimulus_strength_R: float
    loom_strength_L: float
    loom_strength_R: float
    expansion_rate_L: float
    expansion_rate_R: float
    envelope_status: str


@dataclass(frozen=True)
class SensoryDrive:
    """Injection currents handed to sensory populations this tick.

    Values are what the production tick passed into ``brain.step``; the snapshot
    records them rather than reconstructing them.
    """

    LC10a_L_injection: float
    LC10a_R_injection: float
    LC4_L_injection: float
    LC4_R_injection: float
    LPLC2_L_injection: float
    LPLC2_R_injection: float


# ---------------------------------------------------------------------------
# 4. Neural raw events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NeuralEvents:
    """Sparse fired-neuron events for this tick.

    The field is named ``fired_row_indices``, NOT ``neuron_ids``, because the two
    spaces are genuinely different and silently confusable:

        brain.step() returns  -> array_row_index    (0..166699)   [this field]
        brain.npz["ids"]      -> MaleCNS identifiers (10001..1471062202)

    A viewer converts with ``male_cns_id = brain.npz["ids"][row_index]``.

    VALIDITY FLAG (important): an empty array is NOT sufficient to express
    "no spikes". OVERVIEW mode does not record individual firings at all, so
    ``np.array([])`` there would be indistinguishable from "recorded, and this
    tick genuinely had zero spikes". ``recorded=False`` expresses the former;
    ``recorded=True`` plus an empty array expresses the latter.
    """

    recorded: bool
    mode: SnapshotMode
    id_space: str = FIRED_EVENT_ID_SPACE
    fired_row_indices: Optional[np.ndarray] = None
    spontaneous_count: int = 0

    def __post_init__(self):
        if not isinstance(self.mode, SnapshotMode):
            object.__setattr__(self, "mode", SnapshotMode(self.mode))
        if self.id_space != FIRED_EVENT_ID_SPACE:
            raise ValueError(
                f"fired events must be in {FIRED_EVENT_ID_SPACE!r}; got {self.id_space!r}")

        if self.recorded:
            if self.fired_row_indices is None:
                raise ValueError("recorded=True requires fired_row_indices (use an empty array)")
            arr = _frozen(np.asarray(self.fired_row_indices, dtype=np.int64))
            lo, hi = ARRAY_ROW_INDEX_RANGE
            if arr.size and (arr.min() < lo or arr.max() > hi):
                raise ValueError(
                    f"fired_row_indices outside {ARRAY_ROW_INDEX_RANGE}: "
                    f"min={arr.min()} max={arr.max()}")
            object.__setattr__(self, "fired_row_indices", arr)
            object.__setattr__(self, "spike_count", int(arr.size))
        else:
            # OVERVIEW: not recorded. Distinct from "recorded and empty".
            if self.fired_row_indices is not None:
                raise ValueError(
                    "recorded=False means 'not recorded'; do not pass an array "
                    "(an empty array would be indistinguishable from a real "
                    "zero-spike tick)")
            object.__setattr__(self, "spike_count", None)

    def is_distinguishable_from_empty(self) -> bool:
        """True when this object expresses a definite spike outcome."""
        return bool(self.recorded) or self.fired_row_indices is None


# ---------------------------------------------------------------------------
# 5. Neural populations
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NeuralPopulations:
    """Per-population aggregate activity for this tick.

    Only PER-TICK quantities live here. ``population_size`` and cohort hashes
    are static provenance and live in the manifest/schema
    (schema.POPULATION_PROVENANCE), so they are not repeated every tick.

    ``spike_count_tick`` is the raw observation; ``mean_rate_hz_per_neuron`` is
    the normalised display quantity:

        mean_rate_hz_per_neuron = spike_count_tick / (population_size * brain_dt)

    Display default is the mean rate, NOT the sum: cohort sizes span 135 down to
    1, so a summed trace would make LC10a look 135x more active than DNp01 for
    purely anatomical reasons.

    These are RAW population activities. The steering decoder's own 200 ms
    rolling rate is a different quantity and lives in :class:`DecoderBehavior`.
    """

    population_names: Tuple[str, ...]
    spike_count_tick: np.ndarray            # int64, one per population_names
    mean_rate_hz_per_neuron: np.ndarray     # float64, one per population_names

    def __post_init__(self):
        names = tuple(self.population_names)
        cnt = _frozen(np.asarray(self.spike_count_tick, dtype=np.int64))
        rate = _frozen(np.asarray(self.mean_rate_hz_per_neuron, dtype=np.float64))
        if cnt.shape != rate.shape:
            raise ValueError(f"count/rate shape mismatch: {cnt.shape} vs {rate.shape}")
        if cnt.shape != (len(names),):
            raise ValueError(
                f"expected {len(names)} entries to match population_names; "
                f"got shape {cnt.shape}")
        object.__setattr__(self, "population_names", names)
        object.__setattr__(self, "spike_count_tick", cnt)
        object.__setattr__(self, "mean_rate_hz_per_neuron", rate)

    def as_dict(self) -> dict:
        return {n: (int(c), float(r)) for n, c, r
                in zip(self.population_names, self.spike_count_tick,
                       self.mean_rate_hz_per_neuron)}


# ---------------------------------------------------------------------------
# 6. Decoder / behavior
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DecoderBehavior:
    """Frozen decoder state and gated behaviour output.

    Field names mirror the frozen implementation exactly:

      * ``steering_population_rate_L_200ms`` / ``_R_200ms`` come from
        ``SteeringPopulation.rates()`` -- (mean spikes/tick)/(BRAIN_DT), using
        the frozen rolling window (200 ms).
      * ``steering_delta_pop`` is the raw ``rR - rL`` readout;
        ``steering_delta_corr`` is that minus the frozen baseline;
        ``steering_baseline`` is the baseline itself.
      * ``turn_cmd`` is the final clipped turn command.
      * forward/reverse/escape come from the gated behaviour output.

    These are NOT raw population activities and must never be merged with
    :class:`NeuralPopulations`.
    """

    steering_population_rate_L_200ms: float
    steering_population_rate_R_200ms: float
    steering_delta_pop: float
    steering_delta_corr: float
    steering_baseline: float

    turn_cmd: float
    forward_cmd: float
    reverse_cmd: float
    escape_cmd: bool

    behavior_state: str


# ---------------------------------------------------------------------------
# The snapshot
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TelemetrySnapshot:
    """One immutable row of the telemetry time series.

    Assembled only from values the production tick already computed. Holds no
    reference to any runtime object.

    ``run_id``/``seed`` are identifiers for correlation, not measurements.
    """

    run_id: str
    seed: int

    lifecycle: TickLifecycle
    body: BodyState
    retinal: RetinalState
    drive: SensoryDrive
    events: NeuralEvents
    populations: NeuralPopulations
    decoder: DecoderBehavior

    def key(self) -> int:
        """CANONICAL primary key: ``brain_tick``.

        An integer, therefore exact. Every stream (body, vision, neural,
        decoder, events) joins on this, and the reader indexes by it.

        ``sim_time`` is deliberately NOT part of the key: it is a floating-point
        observation, and float equality is the wrong basis for relational
        joins, chunk stitching, or viewer seek. It remains available as an
        observed field, to be validated for monotonicity and cadence.
        """
        return self.lifecycle.brain_tick

    def time_key(self) -> Tuple[int, float]:
        """Convenience (brain_tick, sim_time) for debugging and display only."""
        return (self.lifecycle.brain_tick, self.lifecycle.sim_time)


# ---------------------------------------------------------------------------
# Integrity
# ---------------------------------------------------------------------------

class SnapshotIntegrityError(RuntimeError):
    """Raised when a snapshot's arrays were tampered with after construction."""


# ---------------------------------------------------------------------------
# Deep-freeze audit helper (used by tests, harmless in production)
# ---------------------------------------------------------------------------

def find_writeable_arrays(snap: TelemetrySnapshot, _path: str = None):
    """Return the paths of every writeable ndarray reachable from ``snap``."""
    bad = []
    root = _path or type(snap).__name__

    def walk(obj, path):
        if isinstance(obj, np.ndarray):
            if obj.flags.writeable:
                bad.append(path)
            return
        if isinstance(obj, (str, bytes, int, float, bool, type(None), SnapshotMode)):
            return
        if isinstance(obj, (tuple, list)):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]")
            return
        if hasattr(obj, "__dataclass_fields__"):
            for f in obj.__dataclass_fields__:
                walk(getattr(obj, f), f"{path}.{f}")

    walk(snap, root)
    return bad


def assert_no_writeable_arrays(snap: TelemetrySnapshot) -> None:
    """Alias of :func:`assert_all_arrays_readonly` with an explicit name."""
    assert_all_arrays_readonly(snap)


def assert_all_arrays_readonly(snap: TelemetrySnapshot) -> None:
    """Raise :class:`SnapshotIntegrityError` if any reachable array is writeable.

    Since ``flags.writeable`` can be re-enabled by a determined caller
    (see :func:`_frozen`), this is the check that detects post-construction
    tampering. The recorder should call it before persisting a row.
    """
    bad = find_writeable_arrays(snap)
    if bad:
        raise SnapshotIntegrityError(
            "snapshot arrays are writeable (tampered or unfrozen): "
            + ", ".join(bad))
