"""VIS-0 gate G2 -- STRUCTURAL_NON_INVASIVENESS.

Question: does enabling telemetry change the control structure of the production
pipeline?

This runs the live full stack twice, recorder OFF then recorder ON, and verifies
ONLY structure. Behavioural trajectory equality is explicitly NOT required and
NOT checked -- see docs/release/v1.1_vis0_equivalence_gate_amendment.md.

Required (all exact):
  * brain step count == vision read count relation == controller count relation
    == physics count relation, unchanged ON vs OFF
  * retina read exactly once per ACTIVE tick (never twice)
  * set_baseline exactly ONCE for the whole run
  * active refresh count exactly ZERO
  * runtime phase sequence identical
  * cadence (sim_time delta) identical
  * source provenance (ids space, ids shape) identical
  * no extra sim.step

Usage:
    python tests/vis0_G2_structural_noninvariance.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

PASSED = []
ACTIVE_SECONDS = 5.0


def check(name, cond, extra=""):
    if cond:
        PASSED.append(name)
        print(f"  [ok] {name}")
    else:
        print(f"  [FAIL] {name} {extra}")
        raise AssertionError(name)


def main():
    print("=" * 72)
    print("VIS-0 G2 -- STRUCTURAL_NON_INVASIVENESS")
    print("=" * 72)

    import vis0b_production_adapter as adapter
    import telemetry as tel
    import vis0b_shared_setup as S

    off = adapter.run_for_telemetry_equivalence(
        seed=1000, active_seconds=ACTIVE_SECONDS, recorder=None)

    import tempfile, shutil
    tmp = Path(tempfile.mkdtemp(prefix="vis0_g2_"))
    try:
        run_dir = tmp / "run"
        meta = S.build_test_metadata(run_id="g2_struct", scenario="structural",
                                     chunk_brain_ticks=50)
        rec = tel.TelemetryRecorder(run_dir, meta).open()
        on = adapter.run_for_telemetry_equivalence(
            seed=1000, active_seconds=ACTIVE_SECONDS, recorder=rec)
        rec.finalize()

        # ---- counters unchanged -------------------------------------
        for k in ("brain_step_count", "vision_read_count",
                  "controller_step_count", "physics_step_count"):
            a = int(np.max(np.asarray(off[k])))
            b = int(np.max(np.asarray(on[k])))
            check(f"{k} unchanged ON vs OFF", a == b, f"OFF={a} ON={b}")

        # ---- the discipline relation holds in BOTH -------------------
        n_active = int(round(ACTIVE_SECONDS / 0.02))
        for tag, run in (("OFF", off), ("ON", on)):
            nb = int(np.max(np.asarray(run["brain_step_count"])))
            nv = int(np.max(np.asarray(run["vision_read_count"])))
            nc = int(np.max(np.asarray(run["controller_step_count"])))
            np_ = int(np.max(np.asarray(run["physics_step_count"])))
            check(f"{tag}: retina read exactly once per ACTIVE tick",
                  nv == n_active, f"{nv} != {n_active}")
            check(f"{tag}: controller = brain * 20", nc == nb * 20,
                  f"{nc} != {nb*20}")
            check(f"{tag}: physics = brain * 200", np_ == nb * 200,
                  f"{np_} != {nb*200}")

        # ---- lifecycle ----------------------------------------------
        check("set_baseline exactly once (ON)",
              int(np.max(np.asarray(on["set_baseline_calls"]))) == 1)
        check("active_refresh count exactly zero (ON)",
              int(np.max(np.asarray(on["active_refresh_count"]))) == 0)
        check("set_baseline count identical OFF vs ON",
              int(np.max(np.asarray(off["set_baseline_calls"])))
              == int(np.max(np.asarray(on["set_baseline_calls"]))))

        # ---- runtime phase sequence identical ------------------------
        check("runtime_phase sequence identical",
              list(map(str, off["runtime_phase"])) == list(map(str, on["runtime_phase"])))

        # ---- cadence identical --------------------------------------
        d_off = np.diff(np.asarray(off["sim_time"], dtype=float))
        d_on = np.diff(np.asarray(on["sim_time"], dtype=float))
        check("sim_time cadence identical",
              d_off.shape == d_on.shape and np.allclose(d_off, d_on, atol=1e-12))

        # ---- provenance ---------------------------------------------
        check("id space is array_row_index",
              tel.FIRED_EVENT_ID_SPACE == "array_row_index")
        # The recorded manifest carries the id-space provenance asserted at
        # setup time; read it back and require it to match schema constants.
        from telemetry.schema import IDS_DTYPE, IDS_SHAPE
        m = tel.read_run(run_dir).manifest
        check("manifest fired_event_id_space matches schema",
              m.get("fired_event_id_space") == tel.FIRED_EVENT_ID_SPACE,
              f"got {m.get('fired_event_id_space')!r}")
        check("manifest ids dtype matches schema",
              m.get("ids_dtype") == IDS_DTYPE, f"got {m.get('ids_dtype')!r}")
        check("manifest ids shape matches schema",
              tuple(m.get("ids_shape", ())) == tuple(IDS_SHAPE),
              f"got {m.get('ids_shape')!r}")
        check("array_row_index range is 0..166699",
              tuple(tel.ARRAY_ROW_INDEX_RANGE) == (0, 166699))

        # ---- ON actually recorded, and readable ----------------------
        run = tel.read_run(run_dir)
        check("ON run recorded and complete",
              run.complete and run.ticks_recorded == n_active,
              f"complete={run.complete} ticks={run.ticks_recorded}")

        print("=" * 72)
        print(f"VIS0_G2_STRUCTURAL_NONINVASIVENESS_PASS ({len(PASSED)} checks)")
        print("=" * 72)
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
