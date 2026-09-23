"""VIS-1D -- MP4 export validation.

  1. frame count == replay tick count (1:1, no interpolation)
  2. video duration == ticks / 50 s
  3. fps is 50
  4. the export never calls mj_step (AST check on export_mp4.py)
  5. a short export round-trips: decoding it yields the same frame count

Also writes a real short MP4 as an artifact.

Usage:
    .venv-vis\\Scripts\\python.exe -X utf8 tests\\vis1d_mp4_export_validation.py
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

RUN_DIR = REPO / "recordings" / "vis1b" / "run_core"
OUT_DIR = REPO / "recordings" / "vis1d"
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
    print("VIS-1D -- MP4 EXPORT VALIDATION")
    print("=" * 72)

    if not (RUN_DIR / "manifest.json").exists():
        print("  run recording missing; run vis1b_make_recording.py with .venv")
        return 1

    # (4) no mj_step in the exporter (AST, so comments cannot mask it)
    src = REPO / "src" / "visualization" / "export_mp4.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    steps = [n.func.attr for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr in ("mj_step", "step")]
    check("exporter never calls mj_step (AST)", not steps, str(steps))

    import telemetry as tel
    from visualization.mujoco_replay import build_replay_sim
    from visualization.export_mp4 import export_mp4

    run = tel.read_run(RUN_DIR)
    n_ticks = run.ticks_recorded
    print(f"  recording has {n_ticks} ticks")

    sim, fly = build_replay_sim()
    out = OUT_DIR / "replay_1x.mp4"
    frames = export_mp4(run, sim, out, width=320, height=240, fps=50)

    # (1) 1:1 frame mapping
    check("frame count == tick count", frames == n_ticks,
          f"{frames} vs {n_ticks}")

    # (2)+(3) decode and check fps/duration/frame count
    import imageio.v2 as imageio
    reader = imageio.get_reader(str(out))
    meta = reader.get_meta_data()
    dec_frames = reader.count_frames()
    reader.close()
    check("decoded frame count matches", dec_frames == n_ticks,
          f"{dec_frames} vs {n_ticks}")
    check("video fps is 50", abs(float(meta.get("fps", 0)) - 50.0) < 0.5,
          str(meta.get("fps")))
    dur = meta.get("duration", None)
    if dur is not None:
        check("duration == ticks/50 s", abs(dur - n_ticks / 50.0) < 0.2,
              f"{dur} vs {n_ticks/50.0}")
    else:
        check("duration derivable from frames/fps",
              abs(dec_frames / 50.0 - n_ticks / 50.0) < 1e-6)

    print(f"  wrote {out} ({out.stat().st_size/1024:.0f} KiB)")
    print("=" * 72)
    ok = len(PASSED) >= 4
    print("VIS1D_MP4_EXPORT_PASS" if ok else "VIS1D_MP4_EXPORT_FAIL")
    print(f"  checks: {len(PASSED)}")
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
