"""VIS-0 gate G1 -- SERIALIZATION_PURITY.

Question: given identical snapshots, do Recorder and Reader change any value?

No simulation is run for the comparison itself. Real snapshots are produced by
the production snapshot builder, captured once, written through the real
TelemetryRecorder, read back through the real reader, and every value is
asserted to survive the round trip exactly.

Required:
  * integer fields      : exact
  * categorical fields  : exact
  * float arrays        : bit-exact
  * fired row indices   : exact, including ordering
  * population arrays   : bit-exact
  * chunk stitching     : exact across many chunk boundaries

Because the input is generated once, retinal non-determinism cannot appear here.
Any difference is a serialization defect, so this gate MUST pass.

Usage:
    python tests/vis0_G1_serialization_purity.py
"""
from __future__ import annotations

import glob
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
CHUNK = 7      # tiny chunk -> many boundaries to stitch


def check(name, cond, extra=""):
    if cond:
        PASSED.append(name)
        print(f"  [ok] {name}")
    else:
        print(f"  [FAIL] {name} {extra}")
        raise AssertionError(name)


def _be(a, b):
    """Bit-exact float comparison."""
    return np.asarray(a, dtype=np.float64).tobytes() == \
           np.asarray(b, dtype=np.float64).tobytes()


def main():
    print("=" * 72)
    print("VIS-0 G1 -- SERIALIZATION_PURITY")
    print("=" * 72)

    # Capture real snapshots from the frozen tick loop, with the recorder OFF.
    import vis0b_shared_setup as S
    from telemetry.recorder import TelemetryRecorder

    snaps = S.capture_snapshots(seed=1000, active_seconds=2.4)
    n = len(snaps)
    check("real snapshots captured", n >= 2, f"got {n}")
    print(f"  captured {n} real snapshots from the production loop")

    tmp = Path(tempfile.mkdtemp(prefix="vis0_g1_"))
    try:
        run_dir = tmp / "run"
        meta = S.build_test_metadata(run_id="g1_purity",
                                     scenario="serialization_purity",
                                     chunk_brain_ticks=CHUNK)
        rec = TelemetryRecorder(run_dir, meta).open()
        for s in snaps:
            rec.append(s)
        rec.finalize()

        run = tel.read_run(run_dir)
        check("run reads back complete", run.complete)
        check("tick count preserved", run.ticks_recorded == n,
              f"{run.ticks_recorded} != {n}")

        n_chunks = len(glob.glob(str(run_dir / "neural" / "*.npz")))
        check("multiple neural chunks written", n_chunks > 1, f"n={n_chunks}")

        ne = run.neural()
        bd = run.body()
        vi = run.vision()
        dec = run.decoder()

        # ---- integer identity, exact --------------------------------
        bt_in = np.array([int(s.lifecycle.brain_tick) for s in snaps], dtype=np.int64)
        check("brain_tick exact across chunk boundaries",
              np.array_equal(bt_in, ne.column("brain_tick").astype(np.int64)))

        # ---- fired row indices exact, including ordering -------------
        ok, first_bad = True, None
        for i, s in enumerate(snaps):
            want = np.asarray(s.events.fired_row_indices, dtype=np.int64)
            got = np.asarray(ne.column("fired_row_indices")[i], dtype=np.int64)
            if got.shape != want.shape or not np.array_equal(got, want):
                ok, first_bad = False, i
                break
        check("fired row indices exact per row", ok, f"first mismatch at {first_bad}")

        # ---- float columns bit-exact --------------------------------
        check("turn_cmd bit-exact",
              _be([s.decoder.turn_cmd for s in snaps], dec.column("turn_cmd")))
        check("forward_cmd bit-exact",
              _be([s.decoder.forward_cmd for s in snaps], dec.column("forward_cmd")))
        check("reverse_cmd bit-exact",
              _be([s.decoder.reverse_cmd for s in snaps], dec.column("reverse_cmd")))
        check("steering_delta_corr bit-exact",
              _be([s.decoder.steering_delta_corr for s in snaps],
                  dec.column("steering_delta_corr")))

        # ---- retinal float bit-exact --------------------------------
        check("total_evidence bit-exact",
              _be([s.retinal.total_evidence for s in snaps],
                  vi.column("total_evidence")))
        check("leftness bit-exact",
              _be([s.retinal.leftness for s in snaps], vi.column("leftness")))
        check("expansion_rate_L bit-exact",
              _be([s.retinal.expansion_rate_L for s in snaps],
                  vi.column("expansion_rate_L")))

        # ---- categorical exact --------------------------------------
        check("behavior_state exact",
              [s.decoder.behavior_state for s in snaps]
              == [str(x) for x in dec.column("behavior_state")])
        check("envelope_status exact",
              [s.retinal.envelope_status for s in snaps]
              == [str(x) for x in vi.column("envelope_status")])
        check("runtime_phase exact",
              [s.lifecycle.runtime_phase for s in snaps]
              == [str(x) for x in bd.column("runtime_phase")])

        # ---- population arrays bit-exact ----------------------------
        sc_in = np.array([s.populations.spike_count_tick for s in snaps],
                         dtype=np.int64)
        sc_out = np.asarray(ne.column("spike_count")).astype(np.int64)
        check("population spike_count exact", np.array_equal(sc_in, sc_out))

        mr_in = np.array([s.populations.mean_rate_hz_per_neuron for s in snaps],
                         dtype=np.float64)
        mr_out = np.asarray(ne.column("mean_rate_hz_per_neuron")).astype(np.float64)
        check("population mean rates bit-exact", _be(mr_in, mr_out))

        # ---- body arrays bit-exact ----------------------------------
        ja_in = np.array([s.body.joint_angles for s in snaps], dtype=np.float64)
        ja_out = np.asarray(bd.column("joint_angles")).astype(np.float64)
        check("joint_angles bit-exact", _be(ja_in, ja_out))

        bp_in = np.array([s.body.body_positions for s in snaps], dtype=np.float64)
        bp_out = np.asarray(bd.column("body_positions")).astype(np.float64)
        check("body_positions bit-exact", _be(bp_in, bp_out))

        # ---- OVERVIEW-vs-empty distinction preserved ------------------
        ok_phase = all(bool(ne.column("fired_recorded")[i]) == bool(s.events.recorded)
                       for i, s in enumerate(snaps))
        check("fired_recorded flag preserved", ok_phase)

        print("=" * 72)
        print(f"VIS0_G1_SERIALIZATION_PURITY_PASS ({len(PASSED)} checks)")
        print("=" * 72)
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
