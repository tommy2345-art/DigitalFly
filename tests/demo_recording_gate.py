"""Closure-4 -- DEMO_RECORDING_PASS gate for the canonical demo recording.

Read-only verification that the canonical FULL_BRAIN demo recording is a usable
artifact. It does NOT re-run the simulation and does NOT judge "prettiness"; it
only checks structural integrity and readability (docs/release/v1.1_demo_design.md
Part F).

Usage:
  .venv-vis\\Scripts\\python.exe -X utf8 tests\\demo_recording_gate.py [run_dir]
Default run_dir: recordings/demo/v1.1_canonical_full
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

DEFAULT_RUN = REPO / "recordings" / "demo" / "v1.1_canonical_full"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN
    checks = []

    def chk(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    chk("run_dir_exists", run.is_dir(), str(run))

    # --- manifest complete ---
    man_p = run / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.is_file() else {}
    chk("manifest_present", man_p.is_file())
    chk("manifest_status_complete", man.get("status") == "complete",
        str(man.get("status")))
    chk("manifest_mode_FULL_BRAIN", man.get("mode") == "FULL_BRAIN",
        str(man.get("mode")))

    # --- provenance ---
    prov_p = run / "DEMO_PROVENANCE.json"
    prov = json.loads(prov_p.read_text(encoding="utf-8")) if prov_p.is_file() else {}
    chk("provenance_present", prov_p.is_file())
    chk("provenance_demonstration",
        prov.get("artifact_role") == "demonstration"
        and prov.get("scientific_holdout") is False)
    chk("provenance_release_tag",
        prov.get("visualization_release_tag") == "digitalfly-v1.1.1-visualization",
        str(prov.get("visualization_release_tag")))

    import telemetry as tel
    from telemetry.reader import read_run

    rr = read_run(run)
    neural = rr.neural()
    ticks = np.asarray(neural.ticks)
    n_ticks = int(ticks.size)

    # --- exactly N ACTIVE ticks, strictly increasing brain_tick ---
    target = int(prov.get("recorded_tick_count", 0)) or n_ticks
    chk("tick_count_matches_provenance", n_ticks == target,
        f"stream={n_ticks} prov={prov.get('recorded_tick_count')}")
    chk("recording_complete_1500", n_ticks == 1500, f"n_ticks={n_ticks}")
    chk("brain_tick_strictly_increasing",
        bool(np.all(np.diff(ticks) > 0)),
        f"min_step={int(np.min(np.diff(ticks))) if n_ticks > 1 else 'n/a'}")

    # --- FULL_BRAIN firing readable ---
    fired_col = neural.column("fired_row_indices")
    recorded_col = neural.column("fired_recorded")
    n_recorded = int(np.sum(np.asarray(recorded_col)))
    fired_counts = np.asarray([np.asarray(f).size for f in fired_col])
    chk("full_brain_firing_recorded", n_recorded == n_ticks,
        f"recorded_ticks={n_recorded}/{n_ticks}")
    chk("has_firing", int(fired_counts.sum()) > 0,
        f"total_fired_events={int(fired_counts.sum())}")

    # --- population telemetry readable ---
    pop_defs = man.get("population_definitions", {})
    from telemetry.schema import NEURAL_POPULATION_NAMES
    pops = [n for n in NEURAL_POPULATION_NAMES if n in pop_defs]
    chk("population_definitions_present", len(pops) >= 12, f"n={len(pops)}")
    mean_col = neural.column("mean_rate_hz_per_neuron")
    chk("population_mean_rate_readable",
        np.asarray(mean_col).shape[0] == n_ticks)

    # --- body replay readable (VIS-1) ---
    body = rr.body()
    ja = body.column("joint_angles")
    n_joints = int(np.asarray(ja[0]).size) if len(body) else 0
    chk("body_replay_readable", len(body) == n_ticks and n_joints == 66,
        f"body_ticks={len(body)} joints={n_joints}")

    # --- whole-brain viewer readable (VIS-3) ---
    try:
        from visualization.whole_brain_model import WholeBrainActivityModel
        wb = WholeBrainActivityModel(rr)
        wb_tick0 = wb.view(0) if hasattr(wb, "view") else None
        chk("whole_brain_viewer_readable",
            int(getattr(wb, "n_located", 0)) > 0,
            f"located={getattr(wb, 'n_located', '?')} "
            f"unlocated={getattr(wb, 'n_unlocated', '?')}")
    except Exception as e:
        chk("whole_brain_viewer_readable", False, f"error: {e}")

    # --- VIS-4 cockpit opens ---
    try:
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from visualization.cockpit import build_cockpit
        from PyQt6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        ck = build_cockpit(run)
        chk("vis4_cockpit_opens", ck is not None)
        ck.close()
    except Exception as e:
        chk("vis4_cockpit_opens", False, f"error: {e}")

    # --- provenance hashes exact (brain/weights) + recording tree ---
    for key in ("brain_npz", "weights_npz"):
        d = prov.get(key, {})
        p = Path(d.get("path", ""))
        if p.is_file():
            got = sha256_file(p)
            chk(f"{key}_hash_exact", got == d.get("sha256"),
                f"{got[:16]} vs {str(d.get('sha256'))[:16]}")
        else:
            chk(f"{key}_hash_exact", False, "file missing")

    # --- recording tree stable under read (re-hash vs SHA256SUMS) ---
    sums_p = run / "SHA256SUMS.txt"
    stable = True
    detail = ""
    if sums_p.is_file():
        for line in sums_p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            h, name = line.split("  ", 1)
            fp = run / name
            if not fp.is_file() or sha256_file(fp) != h:
                stable = False
                detail = f"mismatch: {name}"
                break
    else:
        stable = False
        detail = "SHA256SUMS.txt missing"
    chk("recording_tree_stable_under_read", stable, detail)

    # --- report ---
    passed = sum(1 for _, ok, _ in checks if ok)
    failed = len(checks) - passed
    print("=" * 68)
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:36s} {detail}")
    print("=" * 68)
    print(f"DEMO_RECORDING_PASS passed={passed} failed={failed} "
          f"total={len(checks)}")
    print(f"DEMO_RECORDING_PASS = {failed == 0}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
