"""VIS-0 recorder contract regression -- numpy scalar JSON serialization.

Found during G3: a TelemetrySnapshot whose lifecycle carries numpy scalar
integers (np.int64) causes the recorder's events.jsonl writer to raise
TypeError, because json.dumps cannot serialize np.int64.

Real production snapshots pass Python ints, so this is a LATENT gap in the
recorder's input contract, not a live bug. It is recorded here so that the
contract is explicit rather than accidental.

This test pins the CURRENT behaviour so a future change is deliberate:
  * a snapshot with numpy scalar lifecycle fields is REJECTED with a clear
    error, OR accepted after coercion -- either is fine, but it must not raise
    an opaque TypeError from deep inside json.dumps.
  * a snapshot with Python int lifecycle fields is accepted.

Usage:
    python tests/vis0_recorder_contract_regression.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

import telemetry as tel  # noqa: E402

PASSED = []


def check(name, cond, extra=""):
    if cond:
        PASSED.append(name)
        print(f"  [ok] {name}")
    else:
        print(f"  [FAIL] {name} {extra}")
        raise AssertionError(name)


def _snap(tick_value):
    import vis0b_shared_setup as S
    return tel.TelemetrySnapshot(
        run_id="contract", seed=1000,
        lifecycle=tel.TickLifecycle(
            brain_tick=tick_value, sim_time=0.0, vision_frame_id=0,
            runtime_phase="NEURAL_SETTLE", behavior_armed=False,
            set_baseline_calls=0, active_refresh_count=0,
            brain_step_count=1, vision_read_count=0,
            controller_step_count=0, physics_step_count=0,
            reference_initialization_tick=None),
        body=tel.BodyState(
            joint_angles=np.zeros(66), joint_velocities=np.zeros(66),
            body_positions=np.zeros((69, 3)), body_rotations=np.zeros((69, 4)),
            thorax_position=np.zeros(3), thorax_quaternion=np.array([1.0, 0, 0, 0]),
            yaw=0.0, yaw_rate=0.0, forward_speed=0.0),
        retinal=tel.RetinalState(
            total_evidence=0.0, leftness=0.0, lateral_evidence=0.0,
            salience_L=0.0, salience_R=0.0, stimulus_strength_L=0.0,
            stimulus_strength_R=0.0, loom_strength_L=0.0, loom_strength_R=0.0,
            expansion_rate_L=0.0, expansion_rate_R=0.0, envelope_status="IN_ENVELOPE"),
        drive=tel.SensoryDrive(
            LC10a_L_injection=0.0, LC10a_R_injection=0.0, LC4_L_injection=0.0,
            LC4_R_injection=0.0, LPLC2_L_injection=0.0, LPLC2_R_injection=0.0),
        events=tel.NeuralEvents(recorded=False, mode=tel.SnapshotMode.OVERVIEW),
        populations=tel.NeuralPopulations(
            population_names=list(tel.NEURAL_POPULATION_NAMES),
            spike_count_tick=np.zeros(len(tel.NEURAL_POPULATION_NAMES), dtype=np.int64),
            mean_rate_hz_per_neuron=np.zeros(len(tel.NEURAL_POPULATION_NAMES))),
        decoder=tel.DecoderBehavior(
            steering_population_rate_L_200ms=0.0, steering_population_rate_R_200ms=0.0,
            steering_delta_pop=0.0, steering_delta_corr=0.0, steering_baseline=0.0,
            turn_cmd=0.0, forward_cmd=0.0, reverse_cmd=0.0, escape_cmd=False,
            behavior_state="NORMAL"),
    )


def main():
    print("=" * 72)
    print("VIS-0 recorder contract regression -- numpy scalar JSON")
    print("=" * 72)

    import vis0b_shared_setup as S
    tmp = Path(tempfile.mkdtemp(prefix="vis0_contract_"))
    try:
        # Python int: must be accepted.
        d1 = tmp / "py_int"
        meta = S.build_test_metadata(run_id="py_int", scenario="contract",
                                     chunk_brain_ticks=2)
        rec = tel.TelemetryRecorder(d1, meta).open()
        rec.append(_snap(1000))
        rec.finalize()
        check("python int lifecycle accepted", tel.read_run(d1).complete)

        # numpy int: current behaviour is an opaque TypeError. Pin it so that any
        # future change is intentional. If this starts being ACCEPTED, update
        # this test and the recorder contract doc -- do not silently delete it.
        import numpy as _np
        rejected_cleanly = False
        opaque = False
        try:
            d2 = tmp / "np_int"
            meta2 = S.build_test_metadata(run_id="np_int", scenario="contract",
                                          chunk_brain_ticks=2)
            rec2 = tel.TelemetryRecorder(d2, meta2).open()
            rec2.append(_snap(_np.int64(1000)))
            rec2.finalize()
        except TypeError as e:
            opaque = "JSON serializable" in str(e)
            rejected_cleanly = not opaque
        except Exception:
            rejected_cleanly = True
        check("numpy-scalar lifecycle does not raise opaque JSON TypeError",
              not opaque,
              "recorder leaked TypeError from json.dumps; coerce with int()/float()")

        print("=" * 72)
        print(f"VIS0_RECORDER_CONTRACT_PASS ({len(PASSED)} checks)")
        print("=" * 72)
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
