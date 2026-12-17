"""Schema constants and provenance types for the telemetry boundary (VIS-0b.1).

This module is DATA, not behaviour: constants, enumerations, and the static
population provenance block. It performs no I/O, imports no runtime type, and
computes nothing about per-tick state.

All identity/provenance facts below were established empirically by
scripts/archive/_probe_idspace.py (commit 3c329bd). Do not "correct" them by intuition.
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
#: ESTABLISHED EMPIRICALLY (scripts/archive/_probe_idspace.py, 40 steps / 331,906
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

    def __post_init__(self):
        # A cohort that has not been resolved must never reach a manifest or a
        # recording: mean_rate_hz_per_neuron is undefined without a real size.
        # Setup resolves members and asserts the count against the frozen
        # expectation; a mismatch is TELEMETRY_SETUP_FAIL and recording does
        # not start. No placeholder (-1) may survive into a run.
        if self.member_count <= 0:
            raise ValueError(
                f"population {self.name!r} has unresolved member_count="
                f"{self.member_count}; resolve the cohort in telemetry setup "
                f"before recording (TELEMETRY_SETUP_FAIL)")
        if not self.member_indices_sha256:
            raise ValueError(
                f"population {self.name!r} has no member_indices_sha256; an "
                f"unhashed cohort cannot be verified for drift")
        if self.member_id_space != FIRED_EVENT_ID_SPACE:
            raise ValueError(
                f"population {self.name!r} must declare member_id_space="
                f"{FIRED_EVENT_ID_SPACE!r}; got {self.member_id_space!r}")


#: Measured cohorts (exact cell_type + exact side). Counts and index hashes come
#: from scripts/archive/_probe_idspace.py; the full 64-hex hashes are computed at
#: setup time and written to the manifest. Values here are the authoritative
#: expected counts used by the equivalence gate.
POPULATION_PROVENANCE = {
    "LC10a_L": PopulationSpec(
        name="LC10a_L", source_role="visual_projection_target",
        cell_type="LC10a", side="L", selection_source="brain.npz cell_type+side",
        member_id_space=ARRAY_ROW_INDEX_RANGE and FIRED_EVENT_ID_SPACE,
        member_count=135, member_indices_sha256="122d3d3b234f8a1b74a492dbeb686454e4561515e1ba00b91b6009f55db9c993"),
    "LC10a_R": PopulationSpec(
        name="LC10a_R", source_role="visual_projection_target",
        cell_type="LC10a", side="R", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=140, member_indices_sha256="aea7be4eeb4739d4df5d6014edef9c0795fa08c353e51568a113f221f88c9061"),
    "LC4_L": PopulationSpec(
        name="LC4_L", source_role="visual_projection_target",
        cell_type="LC4", side="L", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=71, member_indices_sha256="f0b018dbbd45b98a645965afd4ad253af0a4d7a93b9ba299770c0588fe9d73a5"),
    "LC4_R": PopulationSpec(
        name="LC4_R", source_role="visual_projection_target",
        cell_type="LC4", side="R", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=55, member_indices_sha256="b12c665c9a956e4a87a6486546ccbce5120d700b735d5fce31622d3c4a2cd3c1"),
    "LPLC2_L": PopulationSpec(
        name="LPLC2_L", source_role="visual_projection_target",
        cell_type="LPLC2", side="L", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=94, member_indices_sha256="db738185677b926d41a69c207c10d746dc04ca3fa12ef1f2726e6289096e8796"),
    "LPLC2_R": PopulationSpec(
        name="LPLC2_R", source_role="visual_projection_target",
        cell_type="LPLC2", side="R", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=91, member_indices_sha256="56b6a56f2388b5c2a531b0d4340e55acfac9895f90e7e21f631bf166ec4a650f"),
    "DNp01_L": PopulationSpec(
        name="DNp01_L", source_role="descending_steering_group",
        cell_type="DNp01", side="L", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=1, member_indices_sha256="23d7f42b1cdc1f0d492ebd756ed0fe8003995dda554d99418d47a81813650207"),
    "DNp01_R": PopulationSpec(
        name="DNp01_R", source_role="descending_steering_group",
        cell_type="DNp01", side="R", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=1, member_indices_sha256="af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc"),
    "MDN_L": PopulationSpec(
        name="MDN_L", source_role="descending_escape_group",
        cell_type="MDN", side="L", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=2, member_indices_sha256="3517e0f776ccc081bc2f65d54a5b738685c83d08b1abeaefc27a90b4955e9301"),
    "MDN_R": PopulationSpec(
        name="MDN_R", source_role="descending_escape_group",
        cell_type="MDN", side="R", selection_source="brain.npz cell_type+side",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=2, member_indices_sha256="f119b3d4f12448a304aae2df735ce343a9b45c9f53ae25795ff9421cac9c4388"),
    "DNg100_forward_L": PopulationSpec(
        name="DNg100_forward_L", source_role="descending_forward_group",
        cell_type="DNg100", side="L",
        selection_source="group_forward_L (curated descending group)",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=1, member_indices_sha256="dd3168a635e962767dc4501dcef1d88bdfd9825d9c5a55d01dff715e7da9b5ec",
        excluded_from=("steering_population_L", "steering_population_R")),
    "DNg100_forward_R": PopulationSpec(
        name="DNg100_forward_R", source_role="descending_forward_group",
        cell_type="DNg100", side="R",
        selection_source="group_forward_R (curated descending group)",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=1, member_indices_sha256="6e3989bfdab9675089a296f8b974431cbf419dc763f2e14620cd2b8b03b7d741",
        excluded_from=("steering_population_L", "steering_population_R")),
    "steering_population_L": PopulationSpec(
        name="steering_population_L", source_role="decoder_readout_cohort",
        cell_type="L/R-matched DN set", side="L",
        selection_source="config/steering_population_v2.json left_cells "
                         "(DNb01, DNae002, DNg111, DNp54, DNae001, DNa02)",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=6,
        member_indices_sha256=
        "e15ec50f48dd52c6d06063d8814fe38b990d75d304b5b7876f7e528b8daaac81"),
    "steering_population_R": PopulationSpec(
        name="steering_population_R", source_role="decoder_readout_cohort",
        cell_type="L/R-matched DN set", side="R",
        selection_source="config/steering_population_v2.json right_cells "
                         "(DNb01, DNae002, DNg111, DNp54, DNae001, DNa02)",
        member_id_space=FIRED_EVENT_ID_SPACE,
        member_count=6,
        member_indices_sha256=
        "03cdc4bc6d49819ca5aab2675d9b8d2d1cbaaeaf2411b077b28126d55561fdae"),
}
