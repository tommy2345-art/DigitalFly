"""VIS-0b.1 smoke test: structural properties of the telemetry snapshot.

Development smoke only. Does NOT modify or replace the V1 tests.
Does NOT run OFF/OFF/OFF/ON (impossible without the recorder; VIS-0b.3).
Does NOT touch brain.npz, config/**, or state/**.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from telemetry.schema import (  # noqa: E402
    SnapshotMode, FIRED_EVENT_ID_SPACE, ARRAY_ROW_INDEX_RANGE,
    POPULATION_NAMES, NEURAL_POPULATION_NAMES, POPULATION_PROVENANCE,
    PopulationSpec,
)
from telemetry.snapshot import (  # noqa: E402
    TelemetrySnapshot, TickLifecycle, BodyState, RetinalState, SensoryDrive,
    NeuralEvents, NeuralPopulations, DecoderBehavior,
    assert_all_arrays_readonly, find_writeable_arrays, SnapshotIntegrityError,
)

FAILURES = []


def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    print(f"  [{tag}] {name}" + (f"  -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def build(source_qpos, source_qvel):
    """Build a snapshot from plain value buffers (no runtime objects involved)."""
    names = NEURAL_POPULATION_NAMES
    return TelemetrySnapshot(
        run_id="smoke",
        seed=1000,
        lifecycle=TickLifecycle(
            brain_tick=7, sim_time=0.14, vision_frame_id=7,
            runtime_phase="ACTIVE", behavior_armed=True,
            set_baseline_calls=1, active_refresh_count=0,
            reference_initialization_tick=120,
            brain_step_count=8, vision_read_count=8,
            controller_step_count=160, physics_step_count=1600,
        ),
        body=BodyState(
            joint_angles=source_qpos, joint_velocities=source_qvel,
            body_positions=np.zeros((3, 3)), body_rotations=np.tile(
                np.array([1.0, 0.0, 0.0, 0.0]), (3, 1)),
            thorax_position=np.array([1.0, 2.0, 3.0]),
            thorax_quaternion=np.array([1.0, 0.0, 0.0, 0.0]),
            yaw=0.1, yaw_rate=0.0, forward_speed=0.5,
        ),
        retinal=RetinalState(
            total_evidence=0.0, left_evidence=0.0, right_evidence=0.0,
            leftness=0.0, lateral_evidence=0.0,
            salience_L=0.0, salience_R=0.0,
            stimulus_strength_L=0.0, stimulus_strength_R=0.0,
            loom_strength_L=0.0, loom_strength_R=0.0,
            expansion_rate_L=0.0, expansion_rate_R=0.0,
            envelope_status="IN_ENVELOPE",
        ),
        drive=SensoryDrive(
            LC10a_L_injection=0.0, LC10a_R_injection=0.0,
            LC4_L_injection=0.0, LC4_R_injection=0.0,
            LPLC2_L_injection=0.0, LPLC2_R_injection=0.0,
        ),
        events=NeuralEvents(
            recorded=True, mode=SnapshotMode.FULL_BRAIN,
            fired_row_indices=np.array([5, 166697], dtype=np.int64),
        ),
        populations=NeuralPopulations(
            population_names=names,
            spike_count_tick=np.zeros(len(names), dtype=np.int64),
            mean_rate_hz_per_neuron=np.zeros(len(names)),
        ),
        decoder=DecoderBehavior(
            steering_population_rate_L_200ms=0.0, steering_population_rate_R_200ms=0.0,
            steering_delta_pop=0.0, steering_delta_corr=0.0, steering_baseline=0.0,
            turn_cmd=0.0, forward_cmd=0.0, reverse_cmd=0.0, escape_cmd=False,
            behavior_state="NORMAL",
        ),
    )


def main():
    print("=" * 74)
    print("VIS-0b.1 snapshot smoke")
    print("=" * 74)

    print("\n[1] copy semantics: snapshot decoupled from source buffer")
    src_qpos = np.arange(66, dtype=np.float64)
    src_qvel = np.arange(66, dtype=np.float64) * 0.5
    snap = build(src_qpos, src_qvel)

    src_qpos[0] = 999.0
    src_qvel[0] = 999.0
    check("source mutation does NOT leak into snapshot",
          snap.body.joint_angles[0] != 999.0 and snap.body.joint_velocities[0] != 999.0,
          f"joint_angles[0]={snap.body.joint_angles[0]}")

    print("\n[2] immutability: snapshot arrays cannot be written")
    try:
        snap.body.joint_angles[0] = 123.0
        raised = False
    except ValueError:
        raised = True
    check("writing snapshot.body.joint_angles raises", raised)

    # HONEST ASSERTION. flags.writeable is REVERSIBLE in NumPy for arrays that
    # own their data, so "cannot re-enable writes" is NOT a property we can
    # claim. What we CAN claim, and what actually matters, is that forcibly
    # re-enabling writes only ever touches the snapshot's OWN memory -- the
    # simulation buffer is severed by the copy. So: (a) forcing writes works,
    # (b) but it does not alias the source, and (c) tampering is detectable.
    alias_qpos = np.arange(66, dtype=np.float64)
    probe = build(alias_qpos, np.zeros(66))
    probe.body.joint_angles.flags.writeable = True
    probe.body.joint_angles[0] = 123.0
    check("forcible tamper affects ONLY the snapshot copy",
          probe.body.joint_angles[0] == 123.0 and alias_qpos[0] == 0.0,
          f"snapshot={probe.body.joint_angles[0]} source={alias_qpos[0]}")

    detected = find_writeable_arrays(probe)
    check("tampering is detectable via find_writeable_arrays",
          "TelemetrySnapshot.body.joint_angles" in detected, str(detected))

    print("\n[3] deep-freeze audit walks every field")
    try:
        assert_all_arrays_readonly(snap)
        audit_ok = True
    except SnapshotIntegrityError as e:
        audit_ok = False
        print(f"        {e}")
    check("assert_all_arrays_readonly passes", audit_ok)
    try:
        assert_all_arrays_readonly(probe)
        audit_blocks = False
    except SnapshotIntegrityError:
        audit_blocks = True
    check("audit REJECTS a tampered snapshot", audit_blocks)

    print("\n[4] frozen dataclass still blocks attribute rebinding")
    try:
        snap.body = None
        rebind_blocked = False
    except Exception:
        rebind_blocked = True
    check("attribute rebinding blocked", rebind_blocked)

    print("\n[5] fired-event ID space and validity flag")
    ev = snap.events
    check("id_space is array_row_index", ev.id_space == FIRED_EVENT_ID_SPACE,
          ev.id_space)
    check("fired dtype is integer", np.issubdtype(ev.fired_row_indices.dtype, np.integer),
          str(ev.fired_row_indices.dtype))
    lo, hi = ARRAY_ROW_INDEX_RANGE
    check("fired values within array range",
          bool((ev.fired_row_indices >= lo).all() and (ev.fired_row_indices <= hi).all()),
          f"min={ev.fired_row_indices.min()} max={ev.fired_row_indices.max()}")
    check("spike_count reported", ev.spike_count == 2, str(ev.spike_count))

    print("\n[6] out-of-range fired indices are rejected")
    try:
        NeuralEvents(recorded=True, mode=SnapshotMode.FULL_BRAIN,
                     fired_row_indices=np.array([999999], dtype=np.int64))
        rejected = False
    except ValueError:
        rejected = True
    check("out-of-range index rejected", rejected)

    print("\n[7] OVERVIEW 'not recorded' != 'recorded, zero spikes'")
    ov = NeuralEvents(recorded=False, mode=SnapshotMode.OVERVIEW)
    check("not-recorded has no array", ov.fired_row_indices is None)
    check("not-recorded has no spike_count", ov.spike_count is None)
    zr = NeuralEvents(recorded=True, mode=SnapshotMode.FULL_BRAIN,
                      fired_row_indices=np.array([], dtype=np.int64))
    check("recorded empty array is a distinct state",
          zr.recorded and zr.spike_count == 0 and ov.recorded is False)
    try:
        NeuralEvents(recorded=False, mode=SnapshotMode.OVERVIEW,
                     fired_row_indices=np.array([], dtype=np.int64))
        guard = False
    except ValueError:
        guard = True
    check("passing an array with recorded=False is refused", guard)

    print("\n[8] populations: per-tick only, static provenance in schema")
    pop = snap.populations
    check("population names include DNg100_forward_*",
          "DNg100_forward_L" in pop.population_names
          and "DNg100_forward_R" in pop.population_names)
    check("counts array is int64", pop.spike_count_tick.dtype == np.int64,
          str(pop.spike_count_tick.dtype))
    check("rates array is float64", pop.mean_rate_hz_per_neuron.dtype == np.float64,
          str(pop.mean_rate_hz_per_neuron.dtype))
    try:
        NeuralPopulations(population_names=("a",), spike_count_tick=np.zeros(2, dtype=np.int64),
                          mean_rate_hz_per_neuron=np.zeros(2))
        shape_guard = False
    except ValueError:
        shape_guard = True
    check("population name/count length mismatch rejected", shape_guard)

    print("\n[9] manifest-level provenance present for every population")
    missing = [n for n in POPULATION_NAMES if n not in POPULATION_PROVENANCE]
    check("all POPULATION_NAMES have provenance", not missing, str(missing))
    check("static population_size NOT in per-tick snapshot",
          not hasattr(pop, "population_size"))
    check("DNg100 records excluded_from steering cohort",
          POPULATION_PROVENANCE["DNg100_forward_L"].excluded_from
          == ("steering_population_L", "steering_population_R"))
    check("steering cohorts resolved to 6/6",
          POPULATION_PROVENANCE["steering_population_L"].member_count == 6
          and POPULATION_PROVENANCE["steering_population_R"].member_count == 6)
    check("every population has a resolved member_count > 0",
          all(sp.member_count > 0 for sp in POPULATION_PROVENANCE.values()))
    check("every population carries a member_indices_sha256",
          all(len(sp.member_indices_sha256) == 64 for sp in POPULATION_PROVENANCE.values()))
    check("steering L/R cohorts are matched in size",
          POPULATION_PROVENANCE["steering_population_L"].member_count
          == POPULATION_PROVENANCE["steering_population_R"].member_count)

    print("\n[9b] placeholder member_count cannot reach a recording")
    try:
        PopulationSpec(name="x", source_role="r", cell_type="c", side="L",
                       selection_source="s", member_id_space=FIRED_EVENT_ID_SPACE,
                       member_count=-1, member_indices_sha256="0" * 64)
        placeholder_ok = True
    except ValueError:
        placeholder_ok = False
    check("member_count=-1 is refused", not placeholder_ok)
    try:
        PopulationSpec(name="x", source_role="r", cell_type="c", side="L",
                       selection_source="s", member_id_space=FIRED_EVENT_ID_SPACE,
                       member_count=6, member_indices_sha256="")
        unhashed_ok = True
    except ValueError:
        unhashed_ok = False
    check("missing member_indices_sha256 is refused", not unhashed_ok)

    print("\n[10] raw population activity separated from decoder rolling rate")
    check("snapshot has no mixed rate field",
          not hasattr(pop, "steering_population_rate_200ms"))
    check("decoder owns the 200 ms rolling rate",
          hasattr(snap.decoder, "steering_population_rate_L_200ms"))

    print("\n[11] canonical join key is the integer brain_tick")
    check("key() returns brain_tick (int)", snap.key() == 7 and isinstance(snap.key(), int),
          f"{snap.key()!r}")
    check("time_key() keeps sim_time for display",
          snap.time_key() == (7, 0.14), str(snap.time_key()))

    print("\n[11b] no field without a production source")
    check("appearance_change_score removed",
          not hasattr(snap.retinal, "appearance_change_score"))
    check("salience_L/R present (target_encoder source)",
          hasattr(snap.retinal, "salience_L") and hasattr(snap.retinal, "salience_R"))
    check("stimulus_strength_L/R present (target_encoder source)",
          hasattr(snap.retinal, "stimulus_strength_L")
          and hasattr(snap.retinal, "stimulus_strength_R"))

    print("\n[12] no runtime import leaked into the telemetry package")
    import telemetry
    forbidden = ["brain", "body", "sensors", "behavior_runtime", "steering_v2",
                 "scheduler", "motor"]
    leaked = []
    for modname, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if modname in ("brain",) or modname.startswith("src."):
            leaked.append(modname)
    # Only modules imported by THIS script count.
    check("telemetry package did not import runtime modules",
          not [m for m in leaked if m in forbidden], str(leaked))

    print("\n" + "=" * 74)
    if FAILURES:
        print(f"VIS-0B1_SMOKE_FAIL  ({len(FAILURES)}): {FAILURES}")
        return 1
    print("VIS-0B1_SMOKE_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
