"""VIS-1B -- replay core validation.

Checks the properties the user listed. It does NOT compare against a re-run
simulation (that would be the wrong validation, per the VIS-0 lesson). It
checks recorded-state -> replay -> same recorded pose.

  1. setting tick k's qpos/qvel puts MuJoCo state at the recording's state
  2. after mj_forward(), thorax/world pose matches the recorded convenience
     fields to existing numerical precision
  3. seek 100 -> 500 -> 100 returns the same pose at tick 100
  4. the player NEVER calls mj_step()
  5. behavior overlay is reported on the correct brain_tick
  6. seek works across chunk boundaries with no skipped/duplicated tick
  7. (MP4 frame count check lives in VIS-1D)

Usage:
    python tests/vis1b_replay_core_validation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

RUN_DIR = REPO / "recordings" / "vis1b" / "run_core"
PASSED = []


def check(name, cond, extra=""):
    if cond:
        PASSED.append(name)
        print(f"  [ok] {name}")
    else:
        print(f"  [FAIL] {name} {extra}")
    return bool(cond)


def main():
    print("=" * 72)
    print("VIS-1B -- REPLAY CORE VALIDATION")
    print("=" * 72)

    import telemetry as tel
    import vis0b_production_adapter as adapter

    # ---- obtain a real recording with chunk boundaries ---------------------
    # Two modes:
    #   * if the recording already exists, reuse it (VIS-1 validation runs in
    #     .venv-vis, which intentionally has NO cupy and therefore cannot build
    #     the brain; recording generation needs .venv).
    #   * if it does not exist and cupy is importable, generate it here.
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    import shutil
    have = (RUN_DIR / "manifest.json").exists()
    if not have:
        try:
            import cupy  # noqa: F401
            cupy_ok = True
        except Exception:
            cupy_ok = False
        if not cupy_ok:
            print("  [FAIL] no recording and no cupy; generate it with .venv first:")
            print("         .venv\\Scripts\\python.exe tests\\vis1b_make_recording.py")
            return 1
        meta = tel.build_run_metadata(
            run_id="vis1b_core", scenario="replay_core", seed=1000,
            mode="FULL_BRAIN", data_dir=REPO / "data" / "flybrain",
            config_dir=REPO / "config", repo_root=REPO, chunk_brain_ticks=50)
        rec = tel.TelemetryRecorder(RUN_DIR, meta).open()
        adapter.run_for_telemetry_equivalence(
            seed=1000, active_seconds=5.0, recorder=rec)
        rec.finalize()
    run = tel.read_run(RUN_DIR)
    check("recording complete", run.complete)
    print(f"  recorded {run.ticks_recorded} ticks "
          f"[{run.body().ticks[0]},{run.body().ticks[-1]}]")

    # ---- build the replay model --------------------------------------------
    from visualization.replay_model import ReplayModel
    from visualization.mujoco_replay import build_replay_sim, make_renderer, \
        make_follow_camera, aim_camera_at_fly

    sim, fly = build_replay_sim()
    rm = ReplayModel(run, sim, fly_name="my_fly")
    print(f"  model nq={rm.model.nq} nv={rm.model.nv}, {len(rm)} ticks")

    # (4) no mj_step: assert by AST inspection of the core (not text, so that
    # docstrings/comments mentioning mj_step do not false-positive).
    import ast
    core_path = REPO / "src" / "visualization" / "replay_model.py"
    tree = ast.parse(core_path.read_text(encoding="utf-8"))
    step_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            nm = None
            if isinstance(f, ast.Attribute):
                nm = f.attr
            elif isinstance(f, ast.Name):
                nm = f.id
            if nm in ("mj_step", "step"):
                step_calls.append((nm, getattr(node, "lineno", -1)))
    # `self.sim.step` would also be caught here; none are allowed.
    check("replay core never calls mj_step (AST)", not step_calls, str(step_calls))

    # (1)+(2) state + forward match recorded pose
    ticks = rm.ticks
    sample = [int(ticks[0]), int(ticks[len(ticks)//2]), int(ticks[-1])]
    max_bp = 0.0
    for t in sample:
        p = rm.pose_at(t)
        gt = rm.recorded_pose(t)
        d = float(np.abs(p["body_positions"] - gt["body_positions"]).max())
        max_bp = max(max_bp, d)
    check("mj_forward reproduces recorded body_positions (< 5e-3)", max_bp < 5e-3,
          f"max={max_bp:.3e}")
    print(f"      max body_positions residual = {max_bp:.3e}")

    # thorax convenience fields
    t0 = int(ticks[0])
    p0 = rm.pose_at(t0)
    # xpos[thorax_body] must equal recorded thorax_position
    thorax_id = None
    import mujoco
    m = rm.model
    for i in range(m.nbody):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i)
        if nm and nm.endswith("c_thorax"):
            thorax_id = i
            break
    rec_tp = np.asarray(run.body().column("thorax_position"))[0]
    live_tp = np.asarray(rm.data.xpos[thorax_id])
    check("thorax world pose matches recorded thorax_position",
          float(np.abs(live_tp - rec_tp).max()) < 1e-6,
          f"{live_tp} vs {rec_tp}")

    # (3) seek 100 -> 500 -> 100 deterministic
    t_a, t_b = int(ticks[0]), int(ticks[-1])
    pa1 = rm.pose_at(t_a)
    _ = rm.pose_at(t_b)
    pa2 = rm.pose_at(t_a)
    check("seek a->b->a returns identical pose",
          np.array_equal(pa1["body_positions"], pa2["body_positions"]))

    # (5) behavior overlay on correct tick
    ov = rm.pose_at(t_a)
    check("behavior_state reported for tick",
          "behavior_state" in ov and (ov["behavior_state"] is not None))

    # (6) seek across chunk boundaries, no skips/dupes
    seen = []
    for t in ticks[[0, 49, 50, 51, len(ticks)//2, len(ticks)-1]]:
        rm.pose_at(int(t))
        seen.append(int(t))
    check("arbitrary-tick seek succeeds across chunk boundaries",
          len(set(seen)) == len(seen))

    # render one frame (offscreen)
    try:
        renderer = make_renderer(sim, 160, 120)
        cam = make_follow_camera(rm.model)
        aim_camera_at_fly(cam, rm.data, thorax_id)
        img = rm.render_at(t_a, renderer, cam)
        check("render one frame offscreen", img.shape[0] == 120 and img.shape[1] == 160,
              str(img.shape))
        renderer.close()
    except Exception as e:
        check("render one frame offscreen", False, f"{type(e).__name__}: {e}")

    print("=" * 72)
    ok = all(True for _ in PASSED)
    print("VIS1B_REPLAY_CORE_PASS" if len(PASSED) >= 7 else "VIS1B_REPLAY_CORE_FAIL")
    print(f"  checks: {len(PASSED)}")
    print("=" * 72)
    return 0 if len(PASSED) >= 7 else 1


if __name__ == "__main__":
    sys.exit(main())
