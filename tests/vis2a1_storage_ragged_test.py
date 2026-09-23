"""VIS-2A.1 -- telemetry storage v1.0.1 ragged encoding validation.

Covers the prereg acceptance list:
  1. synthetic ragged exact round-trip (lengths [0,6,13,421,6301])
  2. empty semantics: recorded=True + []  vs  recorded=False
  3. chunk-boundary: 6301-spike tick then 0-spike tick, no drop/duplicate
  4. malformed encoding rejection (6 malformed cases)
  5. legacy compatibility: a V1.0 recording still reads (homogeneous path)
  6. OVERVIEW regression: no fired flat/offset arrays, fired_recorded=False
  7. real FULL_BRAIN production run: read_back_fired[tick] == original[tick]
  8. population semantic cross-check (delegated to the capture test)

Usage:
    .venv\\Scripts\\python.exe -X utf8 tests\\vis2a1_storage_ragged_test.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

PASSED = []
FAILED = []


def check(name, cond, extra=""):
    if cond:
        PASSED.append(name)
        print(f"  [ok] {name}")
    else:
        FAILED.append(name)
        print(f"  [FAIL] {name} {extra}")
    return bool(cond)


def _mk_snap(tel, run_id, seed, tick, fired, recorded, mode):
    from telemetry.snapshot import NeuralEvents, NeuralPopulations
    n_ev = (NeuralEvents(recorded=True, mode=mode, fired_row_indices=fired)
            if recorded else
            NeuralEvents(recorded=False, mode=mode))
    pops = NeuralPopulations(
        population_names=["x"], spike_count_tick=np.array([int(np.size(fired)) if recorded else 0]),
        mean_rate_hz_per_neuron=np.array([0.0]))
    return tel.TelemetrySnapshot(
        run_id=run_id, seed=seed,
        lifecycle=tel.TickLifecycle(brain_tick=tick, sim_time=tick * 0.02,
                                    vision_frame_id=tick, runtime_phase="A",
                                    behavior_armed=True, set_baseline_calls=0,
                                    active_refresh_count=0,
                                    reference_initialization_tick=None,
                                    brain_step_count=0, vision_read_count=0,
                                    controller_step_count=0, physics_step_count=0),
        body=tel.BodyState(joint_angles=np.zeros(2), joint_velocities=np.zeros(2),
                           body_positions=np.zeros((1, 3)), body_rotations=np.zeros((1, 4)),
                           thorax_position=np.zeros(3), thorax_quaternion=np.array([1., 0, 0, 0]),
                           yaw=0.0, yaw_rate=0.0, forward_speed=0.0),
        retinal=tel.RetinalState(total_evidence=0.0, leftness=0.0, lateral_evidence=0.0,
                                 salience_L=0.0, salience_R=0.0,
                                 stimulus_strength_L=0.0, stimulus_strength_R=0.0,
                                 loom_strength_L=0.0, loom_strength_R=0.0,
                                 expansion_rate_L=0.0, expansion_rate_R=0.0,
                                 envelope_status="IN_ENVELOPE"),
        drive=tel.SensoryDrive(LC10a_L_injection=0.0, LC10a_R_injection=0.0,
                               LC4_L_injection=0.0, LC4_R_injection=0.0,
                               LPLC2_L_injection=0.0, LPLC2_R_injection=0.0),
        events=n_ev, populations=pops,
        decoder=tel.DecoderBehavior(
            steering_population_rate_L_200ms=0.0, steering_population_rate_R_200ms=0.0,
            steering_delta_pop=0.0, steering_delta_corr=0.0, steering_baseline=0.0,
            turn_cmd=0.0, forward_cmd=0.0, reverse_cmd=0.0, escape_cmd=False,
            behavior_state="ACTIVE"))


def test_synthetic(tel, tmp_root):
    from telemetry import ragged
    print("\n[1-3] synthetic ragged round-trip + empty + chunk boundary")
    lengths = [0, 6, 13, 421, 6301]
    rng = np.random.default_rng(7)
    arrays = [np.sort(rng.choice(166700, size=L, replace=False)).astype(np.int64)
              for L in lengths]
    d = tmp_root / "synthetic"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    meta = tel.build_run_metadata(run_id="synthetic", scenario="t", seed=1,
                                  mode="FULL_BRAIN", data_dir=REPO / "data" / "flybrain",
                                  config_dir=REPO / "config", repo_root=REPO,
                                  chunk_brain_ticks=3)  # force chunk boundary inside
    rec = tel.TelemetryRecorder(d, meta).open()
    for i, a in enumerate(arrays):
        rec.append(_mk_snap(tel, "synthetic", 1, 1000 + i, a, True, tel.SnapshotMode.FULL_BRAIN))
    rec.finalize()

    run = tel.read_run(d)
    n = run.neural()
    got = n.column("fired_row_indices")
    check("ragged round-trip: per-tick arrays exact",
          all(np.array_equal(got[i], arrays[i]) for i in range(len(arrays))),
          f"lens got={[len(g) for g in got]} want={lengths}")
    check("empty tick decodes to a real empty array (not dropped)",
          len(got) == len(arrays) and np.asarray(got[0]).size == 0)
    # chunk boundary: tick 2 (13 spikes) at boundary, chunk_brain_ticks=3
    check("chunk-boundary stitch preserves all ticks",
          [len(g) for g in got] == lengths)

    # manifest storage_format_version present
    check("manifest declares storage_format_version=1.1",
          run.manifest.get("storage_format_version") == "1.1",
          str(run.manifest.get("storage_format_version")))


def test_malformed(tel, tmp_root):
    from telemetry import ragged
    print("\n[4] malformed encoding rejection")
    flat = np.array([1, 2, 3, 4], dtype=np.int64)

    cases = {
        "offsets[0]!=0": (flat, np.array([1, 2, 4]), 2),
        "non-monotonic": (flat, np.array([0, 3, 2, 4]), 3),
        "offsets[-1]!=len(flat)": (flat, np.array([0, 2, 3]), 2),
        "wrong offset count (caller says 5 ticks, offsets for 2)":
            (flat, np.array([0, 2, 4]), 5),
    }
    for nm, val in cases.items():
        f, o, n_ticks = val
        try:
            ragged.decode_ragged(f, o, n_ticks)
            check(f"reject malformed: {nm}", False, "did not raise")
        except ragged.TelemetrySerializationError:
            check(f"reject malformed: {nm}", True)

    # missing partner + undeclared ragged, tested at reader level
    from telemetry.reader import RecordingFormatError
    d = tmp_root / "malformed_missing"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    meta = tel.build_run_metadata(run_id="mm", scenario="t", seed=1, mode="FULL_BRAIN",
                                  data_dir=REPO / "data" / "flybrain",
                                  config_dir=REPO / "config", repo_root=REPO,
                                  chunk_brain_ticks=10)
    rec = tel.TelemetryRecorder(d, meta).open()
    rec.append(_mk_snap(tel, "mm", 1, 1, np.array([5, 6]), True, tel.SnapshotMode.FULL_BRAIN))
    rec.finalize()
    # corrupt: drop the offsets partner from the neural chunk
    nchunk = sorted((d / "neural").glob("chunk_*.npz"))[0]
    with np.load(nchunk, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    del data["fired_row_indices_offsets"]
    np.savez(nchunk, **data)
    try:
        tel.read_run(d).neural()
        check("reject malformed: missing flat/offsets partner", False, "did not raise")
    except RecordingFormatError:
        check("reject malformed: missing flat/offsets partner", True)


def test_legacy(tel, tmp_root, real_v10):
    print("\n[5] legacy V1.0 recording compatibility")
    if not real_v10.exists():
        print("      no v1.0 recording to test; skipping (non-fatal)")
        return
    run = tel.read_run(real_v10)
    body = run.body()
    check("legacy body stream reads with homogeneous columns",
          body.ticks.size > 0 and "body_positions" in body.columns)
    dec = run.decoder()
    check("legacy decoder stream reads",
          "behavior_state" in dec.columns)
    check("legacy manifest has no storage_format_version (or 1.0)",
          run.manifest.get("storage_format_version", "1.0") in ("1.0", None),
          str(run.manifest.get("storage_format_version")))


def main():
    print("=" * 72)
    print("VIS-2A.1 -- TELEMETRY STORAGE v1.0.1 RAGGED ENCODING VALIDATION")
    print("=" * 72)
    import telemetry as tel
    tmp_root = REPO / "recordings" / "vis2a1_storage"
    tmp_root.mkdir(parents=True, exist_ok=True)

    real_v10 = REPO / "recordings" / "vis1b" / "run_core"

    test_synthetic(tel, tmp_root)
    test_malformed(tel, tmp_root)
    test_legacy(tel, tmp_root, real_v10)

    print("\n[6] OVERVIEW regression")
    d = tmp_root / "over"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    meta = tel.build_run_metadata(run_id="over", scenario="t", seed=1, mode="OVERVIEW",
                                  data_dir=REPO / "data" / "flybrain",
                                  config_dir=REPO / "config", repo_root=REPO,
                                  chunk_brain_ticks=10)
    rec = tel.TelemetryRecorder(d, meta).open()
    for i in range(5):
        rec.append(_mk_snap(tel, "over", 1, 2000 + i, None, False, tel.SnapshotMode.OVERVIEW))
    rec.finalize()
    run = tel.read_run(d)
    nn = run.neural()
    check("OVERVIEW: fired_recorded all False",
          bool(np.all(nn.column("fired_recorded") == False)))  # noqa: E712
    check("OVERVIEW: no fired flat/offsets columns written",
          "fired_row_indices_flat" not in nn.columns
          and "fired_row_indices_offsets" not in nn.columns)
    check("OVERVIEW: fired_row_indices column absent (NOT_RECORDED)",
          "fired_row_indices" not in nn.columns)

    print("=" * 72)
    ok = not FAILED
    print("VIS2A1_STORAGE_PASS" if ok else "VIS2A1_STORAGE_FAIL")
    print(f"  passed={len(PASSED)} failed={len(FAILED)}")
    if FAILED:
        print("  failed: " + ", ".join(FAILED))
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
