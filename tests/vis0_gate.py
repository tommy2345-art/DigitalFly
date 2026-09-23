"""VIS-0 aggregate gate -- G1 + G2 + G3 + supporting smokes.

Runs the three replacement gates defined in
docs/release/v1.1_vis0_equivalence_gate_amendment.md and prints a single
VIS0_PASS verdict. Each gate is an independent subprocess so one failure cannot
mask another.

Usage:
    python tests/vis0_gate.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = str(REPO / ".venv" / "Scripts" / "python.exe")

GATES = [
    ("G1_SERIALIZATION_PURITY", "tests/vis0_G1_serialization_purity.py",
     "VIS0_G1_SERIALIZATION_PURITY_PASS"),
    ("G2_STRUCTURAL_NONINVASIVENESS", "tests/vis0_G2_structural_noninvariance.py",
     "VIS0_G2_STRUCTURAL_NONINVASIVENESS_PASS"),
    ("G3_RETINAL_NONPERTURBATION", "tests/vis0_G3_retinal_nonperturbation.py",
     "VIS0_G3_RETINAL_NONPERTURBATION_PASS"),
]

SUPPORTING = [
    ("snapshot_smoke", "tests/vis0b1_snapshot_smoke.py", "VIS-0B1_SMOKE_PASS"),
    ("recorder_smoke", "tests/vis0b2_recorder_smoke.py", "VIS-0B2_SMOKE_PASS"),
    ("metadata_smoke", "tests/vis0b2_metadata_smoke.py", "VIS-0B2_METADATA_PASS"),
    ("harness_selftest", "tests/vis0b_equivalence_selftest.py", "VIS-0B3_SELFTEST_PASS"),
    ("recorder_contract", "tests/vis0_recorder_contract_regression.py",
     "VIS0_RECORDER_CONTRACT_PASS"),
]


def run(label, path, marker):
    print(f"--- {label} ---", flush=True)
    p = subprocess.run([PY, "-X", "utf8", str(REPO / path)],
                       cwd=str(REPO), capture_output=True, text=True)
    combined = (p.stdout or "") + (p.stderr or "")
    ok = marker in combined
    tail = [l for l in combined.splitlines() if marker in l]
    print(f"    {'[ok]' if ok else '[FAIL]'} {tail[-1] if tail else '(no marker)'}")
    return ok


def main():
    print("=" * 72)
    print("VIS-0 AGGREGATE GATE")
    print("=" * 72)
    results = {}
    for label, path, marker in GATES:
        results[label] = run(label, path, marker)
    print("--- supporting ---")
    for label, path, marker in SUPPORTING:
        results[label] = run(label, path, marker)

    print("=" * 72)
    for k, v in results.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    all_ok = all(results.values())
    print("=" * 72)
    print(f"VIS0_PASS={all_ok}")
    print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
