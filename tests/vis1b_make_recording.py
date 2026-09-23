"""VIS-1 -- generate a real recording for replay validation (needs .venv).

Recording generation requires the full brain stack (cupy), which lives in .venv,
not .venv-vis. Replay validation then runs in .venv-vis against this recording.

Usage:
    $env:FLY_DATA="D:\\DigitalFly\\data\\flybrain"
    .venv\\Scripts\\python.exe -X utf8 tests\\vis1b_make_recording.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

RUN = REPO / "recordings" / "vis1b" / "run_core"


def main():
    import telemetry as tel
    import vis0b_production_adapter as adapter

    if RUN.exists():
        shutil.rmtree(RUN)
    RUN.mkdir(parents=True, exist_ok=True)
    meta = tel.build_run_metadata(
        run_id="vis1b_core", scenario="replay_core", seed=1000,
        mode="FULL_BRAIN", data_dir=REPO / "data" / "flybrain",
        config_dir=REPO / "config", repo_root=REPO, chunk_brain_ticks=50)
    rec = tel.TelemetryRecorder(RUN, meta).open()
    adapter.run_for_telemetry_equivalence(
        seed=1000, active_seconds=5.0, recorder=rec)
    rec.finalize()
    run = tel.read_run(RUN)
    print(f"RECORDED complete={run.complete} ticks={run.ticks_recorded} "
          f"range=[{run.body().ticks[0]},{run.body().ticks[-1]}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
