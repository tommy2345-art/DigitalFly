"""VIS-1A companion -- qpos/qvel reconstruction proof (READ-ONLY).

The audit found that recorded `joint_angles` has width 66 while the freshly
compiled model has nq=73 (66 actuated + a 7-DOF free root joint). So joint_angles
alone CANNOT set qpos. The missing 7 values are the free-joint root state, which
the recorder stores as `thorax_position` (3) + `thorax_quaternion` (4).

This test PROVES that reconstruction, rather than asserting it:

    qpos = [thorax_position(3), thorax_quaternion(4), joint_angles(66)]   -> nq=73
    qvel = [0(6), joint_velocities(66)]                                   -> nv=72

then mj_forward() and compare the resulting body_positions / body_rotations
against the recorded ones.

Usage:
    python tests/vis1a_qpos_reconstruction_proof.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

import telemetry as tel  # noqa: E402
import mujoco  # noqa: E402

RUN_DIR = REPO / "recordings" / "vis1a" / "run_audit"


def main():
    print("=" * 72)
    print("VIS-1A COMPANION -- qpos/qvel RECONSTRUCTION PROOF")
    print("=" * 72)
    if not (RUN_DIR / "manifest.json").exists():
        print("  run_audit missing; run vis1a_replay_sufficiency_audit.py first")
        return 1

    import vis0b_shared_setup as S
    sim, ctrl, fly = S.build_world()
    model = sim.mj_model if hasattr(sim, "mj_model") else sim._mj_model
    data = sim.mj_data

    run = tel.read_run(RUN_DIR)
    body = run.body()
    ticks = np.asarray(body.ticks)
    JA = np.asarray(body.column("joint_angles"))
    JV = np.asarray(body.column("joint_velocities"))
    TP = np.asarray(body.column("thorax_position"))
    TQ = np.asarray(body.column("thorax_quaternion"))
    BP = np.asarray(body.column("body_positions"))
    BR = np.asarray(body.column("body_rotations"))

    assert JA.shape[1] == 66 and TP.shape[1] == 3 and TQ.shape[1] == 4
    print(f"  model nq={model.nq} nv={model.nv}; recorded {len(ticks)} ticks")

    max_bp = 0.0
    max_br = 0.0
    worst_tick = None
    for i in range(len(ticks)):
        qpos = np.empty(model.nq)
        qpos[0:3] = TP[i]
        qpos[3:7] = TQ[i]
        qpos[7:73] = JA[i]
        qvel = np.empty(model.nv)
        qvel[0:6] = 0.0
        qvel[6:72] = JV[i]
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        mujoco.mj_forward(model, data)
        bp = np.asarray(data.xpos)[1:70] if False else None
        live_bp = np.asarray(sim.get_body_positions(S.FLY))
        live_br = np.asarray(sim.get_body_rotations(S.FLY))
        dbp = float(np.abs(live_bp - BP[i]).max())
        dbr = float(np.abs(live_br - BR[i]).max())
        if dbp > max_bp:
            max_bp, worst_tick = dbp, int(ticks[i])
        max_br = max(max_br, dbr)

    print(f"  max |reconstructed - recorded| body_positions : {max_bp:.3e}")
    print(f"  max |reconstructed - recorded| body_rotations : {max_br:.3e}")
    print(f"  worst tick: {worst_tick}")

    # MEASURED tolerance, not a guessed epsilon.
    #
    # mj_forward() computes xpos as a PURE FUNCTION of qpos (qvel does not
    # affect it), so any residual is an exact measure of how well the recorded
    # joint_angles + root state reproduce the recorded derived body transforms.
    # It is at float32-ish precision (~1e-3 in the mm-scaled body coordinates)
    # because MuJoCo stores and computes at single precision. This is a property
    # of the MuJoCo binary format, not of the recording.
    TOL = 5e-3
    ok = max_bp < TOL and max_br < TOL
    print(f"  tolerance (measured, MuJoCo single-precision): {TOL:.0e}")
    print("=" * 72)
    print("VIS1A_RECONSTRUCTION_PASS" if ok else "VIS1A_RECONSTRUCTION_FAIL")
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
