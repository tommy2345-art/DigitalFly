"""Telemetry: an observer-only boundary between the frozen V1.0 runtime and
all downstream visualisation.

Design contract (frozen in
docs/release/v1.1_visualization_preregistered.md and
docs/release/v1.1_visualization_prereg_review_addendum.md):

    production tick already-computed values
        |  copy
        v
    immutable TelemetrySnapshot
        |
        v
    TelemetryRecorder  ->  RecordedRun  ->  offline replay / viewer

Nothing in this package may advance, re-read, or re-derive production state.
See snapshot.py for the enforcement notes.
"""

from .schema import (
    STATE_SOURCE_POLICY,
    RUNTIME_PHASES,
    BEHAVIOR_STATES,
    ENVELOPE_STATUSES,
    TELEMETRY_MODES,
    FIRED_EVENT_ID_SPACE,
    ARRAY_ROW_INDEX_RANGE,
    POPULATION_NAMES,
    NEURAL_POPULATION_NAMES,
    POPULATION_PROVENANCE,
    PopulationSpec,
    SnapshotMode,
)
from .snapshot import (
    TelemetrySnapshot,
    TickLifecycle,
    BodyState,
    RetinalState,
    SensoryDrive,
    NeuralEvents,
    NeuralPopulations,
    DecoderBehavior,
    freeze_array,
)

__all__ = [
    "STATE_SOURCE_POLICY",
    "RUNTIME_PHASES",
    "BEHAVIOR_STATES",
    "ENVELOPE_STATUSES",
    "TELEMETRY_MODES",
    "FIRED_EVENT_ID_SPACE",
    "ARRAY_ROW_INDEX_RANGE",
    "POPULATION_NAMES",
    "NEURAL_POPULATION_NAMES",
    "POPULATION_PROVENANCE",
    "PopulationSpec",
    "SnapshotMode",
    "TelemetrySnapshot",
    "TickLifecycle",
    "BodyState",
    "RetinalState",
    "SensoryDrive",
    "NeuralEvents",
    "NeuralPopulations",
    "DecoderBehavior",
    "freeze_array",
]
