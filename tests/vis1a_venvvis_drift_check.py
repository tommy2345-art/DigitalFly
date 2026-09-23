"""VIS-1A -- .venv-vis drift check.

Compares the critical V1 package versions in `.venv` against `.venv-vis`.
Any drift in a V1 critical package is a SETUP FAIL: the visualization
environment must be a version-compatible super-set of the V1 runtime, not a
"fresh Python environment".

Usage:
    .venv-vis\\Scripts\\python.exe tests\\vis1a_venvvis_drift_check.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

CRITICAL = ["numpy", "scipy", "mujoco", "flygym", "flybrain"]

PROBE = (
    "import importlib.metadata as md, json;"
    "out={};"
    "\nfor n in %r:\n"
    "    try: out[n]=md.version(n)\n"
    "    except Exception: out[n]=None\n"
    "print(json.dumps(out))"
)


def versions(py: Path):
    code = PROBE % (CRITICAL,)
    p = subprocess.run([str(py), "-c", code], capture_output=True, text=True)
    for line in reversed((p.stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"probe failed: {p.stderr}")


def main():
    print("=" * 72)
    print("VIS-1A -- .venv-vis CRITICAL-PACKAGE DRIFT CHECK")
    print("=" * 72)
    base = versions(REPO / ".venv" / "Scripts" / "python.exe")
    vis = versions(REPO / ".venv-vis" / "Scripts" / "python.exe")
    ok = True
    for n in CRITICAL:
        b, v = base.get(n), vis.get(n)
        same = (b == v)
        ok = ok and same
        print(f"  {'[ok] ' if same else '[FAIL]'} {n:10} .venv={b}  "
              f".venv-vis={v}")
    print("=" * 72)
    print("VIS1A_VENVVIS_NO_DRIFT" if ok else "VIS1A_VENVVIS_DRIFT_FAIL")
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
