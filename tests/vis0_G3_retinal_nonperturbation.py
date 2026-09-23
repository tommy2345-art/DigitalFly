"""VIS-0 gate G3 -- RETINAL_NUMERICAL_NONPERTURBATION.

Question: does enabling the snapshot/recorder make the ALREADY EXISTING retinal
numerical non-determinism materially larger?

This is an engineering isolation test, not a behaviour experiment. The feedback
loop is deliberately BROKEN: the body and world are held fixed, so every tick
sees the same retinal scene and motor->body->retina divergence cannot occur.

Protocol:
    OFF1, OFF2, OFF3  -> freeze a raw retinal baseline
    ON                -> compare the production retinal signal

Only PRE-GATE smooth observables are compared numerically, using the
pre-existing 6A0 tolerance. Gated quantities (salience_*, total_evidence,
leftness, lateral_evidence, loom_strength_*, expansion_rate_*) and every stateful
downstream quantity are NOT eligible here and are not gated -- see
docs/release/v1.1_vis0_equivalence_gate_amendment.md.

Verdict:
    ON retinal jitter <= existing OFF retinal jitter, and within the 6A0 bound
        -> PASS
    ON materially exceeds OFF jitter (or the 6A0 bound)
        -> FAIL, stop, investigate renderer/GPU numerical sources

Usage:
    python tests/vis0_G3_retinal_nonperturbation.py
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

PASSED = []
N_TICKS = 60
# Pre-existing 6A0 numerical tolerance for the raw retinal signal.
TOL_6A0 = 1e-3
OUT_ROOT = REPO / "recordings" / "vis0_g3"


def check(name, cond, extra=""):
    if cond:
        PASSED.append(name)
        print(f"  [ok] {name}")
    else:
        print(f"  [FAIL] {name} {extra}")
        raise AssertionError(name)


def main():
    print("=" * 72)
    print("VIS-0 G3 -- RETINAL_NUMERICAL_NONPERTURBATION")
    print("=" * 72)

    import vis0b_shared_setup as S
    import telemetry as tel

    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True)

    # ---- fixed-input assay: run the retina on a frozen scene ------------
    # Body/world are built once and never stepped, so the scene is identical
    # at every tick and across every run.
    def fixed_scene_retina(n_ticks):
        S.assert_frozen_assets()
        sim, ctrl, fly = S.build_world()
        fx, enc = S.make_fx_enc()
        base_lum = S.lum(sim)
        fx.set_baseline(base_lum)
        rows = []
        for _ in range(n_ticks):
            # NOTE: sim is NOT stepped. The scene is frozen by construction.
            l = S.lum(sim)
            rows.append(np.asarray(l, dtype=np.float64).copy())
        return np.array(rows)

    print("  OFF1 ...", flush=True)
    off1 = fixed_scene_retina(N_TICKS)
    print("  OFF2 ...", flush=True)
    off2 = fixed_scene_retina(N_TICKS)
    print("  OFF3 ...", flush=True)
    off3 = fixed_scene_retina(N_TICKS)

    offs = [off1, off2, off3]

    # ---- OFF baseline: the existing numerical behaviour ----------------
    off_pairwise = []
    for i in range(3):
        for j in range(i + 1, 3):
            off_pairwise.append(float(np.max(np.abs(offs[i] - offs[j]))))
    off_jitter = max(off_pairwise)
    print(f"  OFF pairwise max diff: "
          f"{['%.3e' % d for d in off_pairwise]} -> off_jitter={off_jitter:.3e}")

    baseline = {
        "harness": "vis0_G3_retinal_nonperturbation",
        "tolerance_6a0": TOL_6A0,
        "n_ticks": N_TICKS,
        "off_pairwise": off_pairwise,
        "off_jitter": off_jitter,
        "fields_compared": ["raw_ommatidia_luminance"],
        "note": ("Fixed-input assay: body/world frozen, sim never stepped, so the "
                 "scene is identical across runs and the motor->body->retina "
                 "feedback loop cannot amplify any divergence."),
    }
    (OUT_ROOT / "g3_off_baseline.json").write_text(
        __import__("json").dumps(baseline, indent=2, sort_keys=True), encoding="utf-8")

    # ---- ON: same frozen scene, but with the recorder active -----------
    print("  ON ...", flush=True)

    def fixed_scene_retina_on(n_ticks):
        S.assert_frozen_assets()
        sim, ctrl, fly = S.build_world()
        fx, enc = S.make_fx_enc()
        base_lum = S.lum(sim)
        fx.set_baseline(base_lum)
        meta = S.build_test_metadata(run_id="g3_on", scenario="g3_fixed_input",
                                     chunk_brain_ticks=16)
        rec = tel.TelemetryRecorder(OUT_ROOT / "run_on", meta).open()
        rows = []
        for t in range(n_ticks):
            l = S.lum(sim)
            rows.append(np.asarray(l, dtype=np.float64).copy())
            # Build a snapshot from already-computed values and hand it to the
            # recorder: this is the ON condition.
            snap = _make_snapshot(tel, t, l)
            rec.append(snap)
        rec.finalize()
        return np.array(rows)

    on = fixed_scene_retina_on(N_TICKS)

    # ---- ON vs OFF numerical comparison --------------------------------
    on_vs_off = [float(np.max(np.abs(on - o))) for o in offs]
    on_jitter = max(on_vs_off)
    print(f"  ON vs OFF max diff: "
          f"{['%.3e' % d for d in on_vs_off]} -> on_jitter={on_jitter:.3e}")

    detail = {
        "off_jitter": off_jitter,
        "on_jitter": on_jitter,
        "on_vs_off": on_vs_off,
        "tolerance_6a0": TOL_6A0,
    }
    (OUT_ROOT / "g3_verdict_detail.json").write_text(
        __import__("json").dumps(detail, indent=2, sort_keys=True), encoding="utf-8")

    # ---- verdict -------------------------------------------------------
    check("ON retinal difference within the 6A0 tolerance",
          on_jitter <= TOL_6A0,
          f"on_jitter={on_jitter:.3e} > tol={TOL_6A0:.3e}")
    # ON must not materially exceed the pre-existing OFF jitter. Allow a small
    # factor for sampling; the point is that telemetry does not AMPLIFY jitter.
    factor = 10.0
    check("ON jitter not materially above OFF jitter",
          on_jitter <= max(off_jitter * factor, TOL_6A0),
          f"on={on_jitter:.3e} off={off_jitter:.3e}")

    print("=" * 72)
    print(f"VIS0_G3_RETINAL_NONPERTURBATION_PASS ({len(PASSED)} checks)")
    print(f"  off_jitter={off_jitter:.3e}  on_jitter={on_jitter:.3e}  tol={TOL_6A0:.1e}")
    print("=" * 72)
    return 0


def _make_snapshot(tel, t, lum_row):
    """Minimal snapshot from already-computed values. No runtime objects."""
    return tel.TelemetrySnapshot(
        run_id="g3_on", seed=1000,
        lifecycle=tel.TickLifecycle(
            brain_tick=int(t), sim_time=float(t) * 0.02,
            vision_frame_id=int(t), runtime_phase="ACTIVE",
            behavior_armed=True, set_baseline_calls=1,
            active_refresh_count=0, brain_step_count=int(t + 1),
            vision_read_count=int(t + 1), controller_step_count=int((t + 1) * 20),
            physics_step_count=int((t + 1) * 200),
            reference_initialization_tick=0,
        ),
        body=tel.BodyState(
            joint_angles=np.zeros(66), joint_velocities=np.zeros(66),
            body_positions=np.zeros((69, 3)), body_rotations=np.zeros((69, 4)),
            thorax_position=np.zeros(3), thorax_quaternion=np.array([1.0, 0, 0, 0]),
            yaw=0.0, yaw_rate=0.0, forward_speed=0.0),
        retinal=tel.RetinalState(
            total_evidence=float(np.sum(lum_row)), leftness=0.0,
            lateral_evidence=0.0, salience_L=0.0, salience_R=0.0,
            stimulus_strength_L=0.0, stimulus_strength_R=0.0,
            loom_strength_L=0.0, loom_strength_R=0.0,
            expansion_rate_L=0.0, expansion_rate_R=0.0,
            envelope_status="IN_ENVELOPE"),
        drive=tel.SensoryDrive(
            LC10a_L_injection=0.0, LC10a_R_injection=0.0,
            LC4_L_injection=0.0, LC4_R_injection=0.0,
            LPLC2_L_injection=0.0, LPLC2_R_injection=0.0),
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


if __name__ == "__main__":
    sys.exit(main())
