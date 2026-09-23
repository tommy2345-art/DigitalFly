"""Schema constants and provenance types for the telemetry boundary (VIS-0b.1).

This module is DATA, not behaviour: constants, enumerations, and the static
population provenance block. It performs no I/O, imports no runtime type, and
computes nothing about per-tick state.

All identity/provenance facts below were established empirically by
scripts/_probe_idspace.py (commit 3c329bd). Do not "correct" them by intuition.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

#: Where telemetry is permitted to obtain truth. Recorded verbatim in the
#: manifest so an audit can confirm the policy that was in force.
STATE_SOURCE_POLICY = (
    "live_runtime_objects_and_config_only;"
    "state/**_forbidden;"
    "no_recompute_of_production_state;"
    "recorder_holds_no_reference_to_runtime_objects"
)

# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

#: BehaviorRuntime phases, in order of occurrence.
RUNTIME_PHASES = ("NEURAL_SETTLE", "BASELINE_CALIBRATION", "ACTIVE", "DONE")

#: Gated behaviour states emitted by BehaviorRuntime.
BEHAVIOR_STATES = ("NORMAL", "ESCAPE", "RECOVERY")

#: Behavioral-envelope classification, per tick.
#:
#: Historically named "OOE" (out of envelope). OOE is an INTERVAL, not a point
#: event: the boundary semantics live in the events stream (OOE_ENTER /
#: OOE_EXIT), while this per-tick field carries the membership flag.
ENVELOPE_STATUSES = ("IN_ENVELOPE", "OUT_OF_ENVELOPE")

#: Recording modes. These differ in *what is recorded*, not in fidelity of the
#: tick lattice; the tick lattice is identical in both.
TELEMETRY_MODES = ("OVERVIEW", "FULL_BRAIN")


class SnapshotMode(str, Enum):
    """Per-snapshot record mode.

    OVERVIEW
        Rolling, bounded-cost record. Per-tick scalar/vector telemetry plus
        population aggregates. Individual fired neurons are NOT recorded.

    FULL_BRAIN
        Short-duration record (<= ~10 simulated seconds) that additionally
        stores the sparse set of neurons that fired on each tick.
    """

    OVERVIEW = "OVERVIEW"
    FULL_BRAIN = "FULL_BRAIN"


# ---------------------------------------------------------------------------
# Neuron identity
# ---------------------------------------------------------------------------

#: Index space in which ``brain.step()`` reports fired neurons.
#:
#: ESTABLISHED EMPIRICALLY (scripts/_probe_idspace.py, 40 steps / 331,906
#: events): observed fired min/max = 5/166697; all values fall in 0..166699;
#: NONE of them appear in brain.npz["ids"]. Verdict: array_row_index.
#:
#: This is the SAME space used by the curated ``group_*_L/R`` arrays and by the
#: ``cell_type``/``side``/``positions``/``superclass`` columns.
FIRED_EVENT_ID_SPACE = "array_row_index"

#: Valid range of FIRED_EVENT_ID_SPACE for the MaleCNS connectome.
ARRAY_ROW_INDEX_RANGE = (0, 166699)

#: MaleCNS neuron identifiers live in brain.npz["ids"] (int64, n=166700,
#: min=10001, max=1471062202, NOT contiguous). They are NOT what brain.step()
#: returns. A viewer maps row index -> MaleCNS id itself via ids[row_index].
MALE_CNS_ID_SOURCE = "brain.npz['ids']"

#: Provenance of the id mapping, with the hash algorithm stated explicitly
#: (a bare "sha256(array)" is ambiguous between .tobytes(), repr(), and file
#: bytes -- so we say which).
IDS_DTYPE = "int64"
IDS_SHAPE = (166700,)
IDS_SHA256_ALGORITHM = 'sha256(C-contiguous raw bytes of brain.npz["ids"])'

# ---------------------------------------------------------------------------
# Populations
# ---------------------------------------------------------------------------

#: Population key -> (cell_type, side) cohort. Keys carry an explicit role
#: suffix where a cell type is exposed through more than one route.
#:
#: NOTE on DNg100: the probe found DNg100 as BOTH a cell_type value (1 member
#: per side) AND a member of group_forward_L/R (1 per side). Whether these are
#: the same row index was NOT checked. The key is therefore spelled
#: ``DNg100_forward_*`` and pins its selection source, rather than leaving the
#: route ambiguous. See PopulationSpec.selection_source.
POPULATION_NAMES = (
    "LC10a_L", "LC10a_R",
    "LC4_L", "LC4_R",
    "LPLC2_L", "LPLC2_R",
    "DNp01_L", "DNp01_R",
    "MDN_L", "MDN_R",
    "DNg100_forward_L", "DNg100_forward_R",
    "steering_population_L", "steering_population_R",
)

#: Subset of populations that are raw sensory/visual projection targets.
#: The steering populations are readouts, not sensory populations, and must
#: never be merged into a raw-activity trace (addendum 5.8).
NEURAL_POPULATION_NAMES = (
    "LC10a_L", "LC10a_R",
    "LC4_L", "LC4_R",
    "LPLC2_L", "LPLC2_R",
    "DNp01_L", "DNp01_R",
    "MDN_L", "MDN_R",
    "DNg100_forward_L", "DNg100_forward_R",
)


@dataclass(frozen=True)
class PopulationSpec:
    """Static provenance for one population cohort.

    STATIC. This is manifest/schema metadata, deliberately NOT carried in every
    per-tick snapshot: population_size and member hashes do not change once
    resolved, so repeating 135/71/94 in every tick wastes space and invites
    drift between copies.
    """

    name: str
    source_role: str
    cell_type: str
    side: str
    selection_source: str
    member_id_space: str
    member_count: int
    member_indices_sha256: str
    excluded_from: tuple = ()


#: Measured cohorts (exact cell_type + exact side). Counts and index hashes come
#: from scripts/_probe_idspace.py; the full 64-hex hashes are computed at
#: setup time and written to the manifest. Values here are the authoritative
#: expected counts used by the equivalence gate.
POPULATION_PROVENANCE = {
    "LC10a_L": PopulationSpec(
        name="LC10a_L", source_role="visual_projection_target",
        cell_type="LC10a", side="L", selection_source="brain.npz cell_type+side",
        member_id_space=ARRAY_ROW_INDEX_RANGE and FIRED_EVENT_ID_SPACE,
        member_count=135, member_indices_sha256="122d3d3b234f8a1b"),
    "LC10a_R": PopulationSpec(
        name="LC10a_R", source_role="visual_projection_target",
        cell_type="LC10a", side="R", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=140, member_indices_sha256="aea7be4eeb4739d4"),
    "LC4_L": PopulationSpec(
        name="LC4_L", source_role="visual_projection_target",
        cell_type="LC4", side="L", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=71, member_indices_sha256="f0b018dbbd45b98a"),
    "LC4_R": PopulationSpec(
        name="LC4_R", source_role="visual_projection_target",
        cell_type="LC4", side="R", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=55, member_indices_sha256="b12c665c9a956e4a"),
    "LPLC2_L": PopulationSpec(
        name="LPLC2_L", source_role="visual_projection_target",
        cell_type="LPLC2", side="L", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=94, member_indices_sha256="db738185677b926d"),
    "LPLC2_R": PopulationSpec(
        name="LPLC2_R", source_role="visual_projection_target",
        cell_type="LPLC2", side="R", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=91, member_indices_sha256="56b6a56f2388b5c2"),
    "DNp01_L": PopulationSpec(
        name="DNp01_L", source_role="descending_steering_group",
        cell_type="DNp01", side="L", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=1, member_indices_sha256="23d7f42b1cdc1f0d"),
    "DNp01_R": PopulationSpec(
        name="DNp01_R", source_role="descending_steering_group",
        cell_type="DNp01", side="R", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=1, member_indices_sha256="af5570f5a1810b7a"),
    "MDN_L": PopulationSpec(
        name="MDN_L", source_role="descending_escape_group",
        cell_type="MDN", side="L", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=2, member_indices_sha256="3517e0f776ccc081"),
    "MDN_R": PopulationSpec(
        name="MDN_R", source_role="descending_escape_group",
        cell_type="MDN", side="R", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=2, member_indices_sha256="f119b3d4f12448a3"),
    "DNg100_forward_L": PopulationSpec(
        name="DNg100_forward_L", source_role="descending_forward_group",
        cell_type="DNg100", side="L",
        selection_source="group_forward_L (curated descending group)",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=1, member_indices_sha256="dd3168a635e96276",
        excluded_from=("steering_population_L", "steering_population_R")),
    "DNg100_forward_R": PopulationSpec(
        name="DNg100_forward_R", source_role="descending_forward_group",
        cell_type="DNg100", side="R",
        selection_source="group_forward_R (curated descending group)",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=1, member_indices_sha256="6e3989bfdab96750",
        excluded_from=("steering_population_L", "steering_population_R")),
    "steering_population_L": PopulationSpec(
        name="steering_population_L", source_role="decoder_readout_cohort",
        cell_type="(config-resolved)", side="L",
        selection_source="steering_population_v2 config",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=-1, member_indices_sha256=""),
    "steering_population_R": PopulationSpec(
        name="steering_population_R", source_role="decoder_readout_cohort",
        cell_type="(config-resolved)", side="R",
        selection_source="steering_population_v2 config",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=-1, member_indices_sha256=""),
}
