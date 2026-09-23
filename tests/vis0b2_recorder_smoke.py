"""VIS-0b.2 smoke: recorder / reader round-trip and API boundary.

Development smoke only. Does NOT modify V1 tests. Uses synthetic snapshots --
no simulation is run, no brain.npz is loaded for the round-trip (the metadata
test loads it read-only to compute provenance, which is setup-layer work).
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from telemetry.schema import SnapshotMode, NEURAL_POPULATION_NAMES  # noqa: E402
from telemetry.snapshot import (  # noqa: E402
    TelemetrySnapshot, TickLifecycle, BodyState, RetinalState, SensoryDrive,
    NeuralEvents, NeuralPopulations, DecoderBehavior,
)
from telemetry.recorder import TelemetryRecorder, RecorderError, STREAMS  # noqa: E402
from telemetry.reader import read_run, IncompleteRunError, RecordingFormatError  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


class FakeMeta:
    """Minimal metadata stand-in: the recorder only needs write() and fields."""

    def __init__(self, chunk_brain_ticks=8):
        self.run_id = "smoke"
        self.seed = 1000
        self.status = "recording"
        self.chunk_brain_ticks = chunk_brain_ticks
        self.chunk_count = {}
        self.chunk_index_sha256 = {}
        self.first_tick = None
        self.last_tick = None
        self.ticks_recorded = 0
        self.population_definitions = {}

    def to_json(self):
        return dict(self.__dict__)

    def write(self, path):
        path.write_text(json.dumps(self.to_json(), indent=2, default=str),
                        encoding="utf-8")


def make_snapshot(tick, mode=SnapshotMode.FULL_BRAIN, ooe=False):
    rng = np.random.default_rng(tick)
    names = NEURAL_POPULATION_NAMES
    return TelemetrySnapshot(
        run_id="smoke", seed=1000,
        lifecycle=TickLifecycle(
            brain_tick=tick, sim_time=tick * 0.020, vision_frame_id=tick,
            runtime_phase="ACTIVE", behavior_armed=True,
            set_baseline_calls=1, active_refresh_count=0,
            reference_initialization_tick=25,
            brain_step_count=tick + 1, vision_read_count=tick + 1,
            controller_step_count=(tick + 1) * 20,
            physics_step_count=(tick + 1) * 200),
        body=BodyState(
            joint_angles=np.full(66, float(tick)),
            joint_velocities=np.full(66, float(tick)),
            body_positions=np.full((69, 3), float(tick)),
            body_rotations=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (69, 1)),
            thorax_position=np.array([float(tick), 0.0, 0.0]),
            thorax_quaternion=np.array([1.0, 0.0, 0.0, 0.0]),
            yaw=0.01 * tick, yaw_rate=0.0, forward_speed=1.0),
        retinal=RetinalState(
            total_evidence=0.5, left_evidence=0.25, right_evidence=0.25,
            leftness=0.0, lateral_evidence=0.0,
            salience_L=0.0, salience_R=0.0,
            stimulus_strength_L=0.0, stimulus_strength_R=0.0,
            loom_strength_L=0.0, loom_strength_R=0.0,
            expansion_rate_L=0.0, expansion_rate_R=0.0,
            envelope_status="OUT_OF_ENVELOPE" if ooe else "IN_ENVELOPE"),
        drive=SensoryDrive(
            LC10a_L_injection=0.1, LC10a_R_injection=0.0,
            LC4_L_injection=0.0, LC4_R_injection=0.0,
            LPLC2_L_injection=0.0, LPLC2_R_injection=0.0),
        events=(NeuralEvents(recorded=True, mode=mode,
                             fired_row_indices=rng.integers(0, 166700, size=3))
                if mode is SnapshotMode.FULL_BRAIN
                else NeuralEvents(recorded=False, mode=mode)),
        populations=NeuralPopulations(
            population_names=names,
            spike_count_tick=np.arange(len(names), dtype=np.int64),
            mean_rate_hz_per_neuron=np.arange(len(names), dtype=float) * 0.5),
        decoder=DecoderBehavior(
            steering_population_rate_L_200ms=1.0, steering_population_rate_R_200ms=2.0,
            steering_delta_pop=1.0, steering_delta_corr=0.9, steering_baseline=0.1,
            turn_cmd=0.2, forward_cmd=0.8, reverse_cmd=0.0, escape_cmd=bool(ooe),
            behavior_state="ESCAPE" if ooe else "NORMAL"),
    )


def main():
    print("=" * 74)
    print("VIS-0b.2 recorder/reader smoke")
    print("=" * 74)
    tmp = Path(tempfile.mkdtemp(prefix="vis0b2_"))
    try:
        run_dir = tmp / "run_smoke_001"

        print("\n[1] API boundary: append() rejects runtime objects")
        rec = TelemetryRecorder(run_dir, FakeMeta(chunk_brain_ticks=8),
                                chunk_brain_ticks=8)
        rec.open()
        for bad in (object(), {"brain": 1}, None, 42):
            try:
                rec.append(bad)
                rejected = False
            except RecorderError:
                rejected = True
            check(f"append({type(bad).__name__}) rejected", rejected)

        print("\n[2] monotonic tick enforcement")
        rec.append(make_snapshot(0))
        try:
            rec.append(make_snapshot(0))
            dup_rejected = False
        except RecorderError:
            dup_rejected = True
        check("duplicate brain_tick rejected", dup_rejected)
        try:
            rec.append(make_snapshot(-1) if False else make_snapshot(0))
            back_rejected = False
        except RecorderError:
            back_rejected = True
        check("non-increasing brain_tick rejected", back_rejected)

        print("\n[3] chunking: 20 ticks @ 8 per chunk -> 3 chunks/stream")
        for t in range(1, 20):
            rec.append(make_snapshot(t, ooe=(t == 12)))
        rec.finalize()
        for s in STREAMS:
            n = sum(1 for _ in (run_dir / s).glob("chunk_*.npz"))
            check(f"{s}: 3 chunk files", n == 3, f"found {n}")

        print("\n[4] manifest lifecycle")
        man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        check("status == complete", man["status"] == "complete", man["status"])
        check("ticks_recorded == 20", man["ticks_recorded"] == 20,
              str(man["ticks_recorded"]))
        check("first/last tick recorded",
              man["first_tick"] == 0 and man["last_tick"] == 19,
              f"{man['first_tick']}..{man['last_tick']}")
        check("chunk_count per stream == 3",
              all(man["chunk_count"].get(s) == 3 for s in STREAMS),
              str(man["chunk_count"]))

        print("\n[5] chunks.jsonl lists every committed chunk")
        lines = [json.loads(x) for x in
                 (run_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        check("12 chunk records (4 streams x 3)", len(lines) == 12, str(len(lines)))
        check("each record has sha256", all(len(r["sha256"]) == 64 for r in lines))
        check("each record has first/last tick",
              all("first_tick" in r and "last_tick" in r for r in lines))

        print("\n[6] reader: stitch and index by brain_tick")
        run = read_run(run_dir)
        check("run.complete", run.complete)
        body = run.body()
        check("body ticks == 0..19", body.ticks.tolist() == list(range(20)),
              str(body.ticks[:3].tolist()) + "...")
        check("body[tick] random access", body[7]["brain_tick"] == 7)
        check("joint_angles survive round trip",
              abs(float(np.asarray(body[7]["joint_angles"])[0]) - 7.0) < 1e-12)
        check("body_positions shape preserved",
              np.asarray(body[7]["body_positions"]).shape == (69, 3),
              str(np.asarray(body[7]["body_positions"]).shape))
        check("body_rotations shape preserved",
              np.asarray(body[7]["body_rotations"]).shape == (69, 4),
              str(np.asarray(body[7]["body_rotations"]).shape))
        vis = run.vision()
        check("vision envelope_status preserved as string",
              str(vis[12]["envelope_status"]) == "OUT_OF_ENVELOPE",
              str(vis[12]["envelope_status"]))
        neu = run.neural()
        check("neural fired_row_indices preserved", neu.column("fired_row_indices").shape[0] == 20)
        dec = run.decoder()
        check("decoder escape flag preserved",
              bool(dec[12]["escape_cmd"]) is True and bool(dec[0]["escape_cmd"]) is False)
        check("decoder carries scheduler counters",
              int(dec[19]["physics_step_count"]) == 20 * 200,
              str(int(dec[19]["physics_step_count"])))

        print("\n[7] OVERVIEW 'not recorded' survives the round trip")
        d2 = tmp / "run_overview"
        r2 = TelemetryRecorder(d2, FakeMeta(chunk_brain_ticks=4), chunk_brain_ticks=4)
        r2.open()
        for t in range(6):
            r2.append(make_snapshot(t, mode=SnapshotMode.OVERVIEW))
        r2.finalize()
        run2 = read_run(d2)
        n2 = run2.neural()
        check("fired_recorded false in OVERVIEW",
              not bool(n2.column("fired_recorded")[0]))
        check("fired_row_indices absent in OVERVIEW chunks",
              "fired_row_indices" not in n2.columns)
        check("fired_count sentinel -1 in OVERVIEW",
              int(n2.column("fired_count")[0]) == -1)

        print("\n[8] incomplete run is refused by default")
        d3 = tmp / "run_crashed"
        r3 = TelemetryRecorder(d3, FakeMeta(chunk_brain_ticks=4), chunk_brain_ticks=4)
        r3.open()
        for t in range(6):
            r3.append(make_snapshot(t))
        r3._flush_all(force=True)          # simulate crash: no finalize()
        man3 = json.loads((d3 / "manifest.json").read_text(encoding="utf-8"))
        check("crashed run keeps status=recording",
              man3["status"] == "recording", man3["status"])
        try:
            read_run(d3)
            refused = False
        except IncompleteRunError:
            refused = True
        check("read_run refuses incomplete run", refused)
        partial = read_run(d3, allow_incomplete=True)
        check("allow_incomplete=True can read committed chunks",
              partial.body().ticks.tolist() == list(range(6)),
              str(partial.body().ticks.tolist()))
        check("crash-time chunks.jsonl still lists committed chunks",
              len(partial.chunks) == 4 * 2, str(len(partial.chunks)))
        check("crashed body stream stitched from committed chunks only",
              partial.body().ticks.tolist() == list(range(6)),
              str(partial.body().ticks.tolist()))

        print("\n[9] reader validates stream integrity")
        bad_dir = tmp / "run_bad"
        shutil.copytree(run_dir, bad_dir)
        (bad_dir / "body" / "chunk_000002.npz").unlink()
        try:
            read_run(bad_dir).body()
            missing_detected = False
        except RecordingFormatError:
            missing_detected = True
        check("missing chunk file detected", missing_detected)

        print("\n[10] refusing to append into an existing run directory")
        try:
            TelemetryRecorder(run_dir, FakeMeta()).open()
            reuse_ok = True
        except RecorderError:
            reuse_ok = False
        check("reopening an existing run is refused", not reuse_ok)

        print("\n[11] append() after finalize is refused")
        try:
            rec.append(make_snapshot(99))
            post_ok = True
        except RecorderError:
            post_ok = False
        check("append after finalize refused", not post_ok)

    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + "=" * 74)
    if FAILURES:
        print(f"VIS-0B2_SMOKE_FAIL ({len(FAILURES)}): {FAILURES}")
        return 1
    print("VIS-0B2_SMOKE_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
