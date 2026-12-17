"""Lightweight repository checks that need no GPU, data, or recording.

Run:
    python tests/ci_static_checks.py

Checked here:
- every Python file under src/, tests/, and scripts/ parses;
- the frozen config assets still have their expected raw-byte SHA-256 prefix;
- required public files exist;
- core public files no longer contain the original workstation path;
- JSON files under config/ parse.

The heavier scientific gates live in tests/ and require the connectome data,
CUDA, and/or a recording.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS = {
    ".git", ".venv", ".venv-vis", "data", "recordings", "logs",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
}

FROZEN_ASSETS = {
    "config/vision_encoder_v1.json": "0826c75e0b5d9f6c",
    "config/steering_decoder_v2.json": "ccf56fac1798fa8b",
    "config/behavior_runtime_v1.1.json": "60ebbecfeab23b04",
    "config/calibration/motor_calibration.json": "87623ce2a7e70132",
    # Required simulation input (eye layout), not an experiment output.
    "logs/step6a0/ommatidia_centroids.npy": "66c7b2361fcd8a4c",
}

REQUIRED_FILES = [
    "README.md",
    "INSTALL.md",
    "LICENSE",
    "NOTICE",
    "CITATION.cff",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "THIRD_PARTY_NOTICES.md",
    "requirements.txt",
    "requirements-lock.txt",
    "requirements-vis.txt",
    "requirements-vis-lock.txt",
    "scripts/run.ps1",
    "scripts/setup.ps1",
    "scripts/verify.ps1",
    "scripts/fetch_demo_assets.ps1",
    "docs/KNOWN_LIMITATIONS.md",
    "docs/assets/demo_preview.gif",
    "logs/step6a0/ommatidia_centroids.npy",
]

# Files that are part of the public interface and must stay portable.
PUBLIC_PATH_FILES = [
    "README.md",
    "INSTALL.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "THIRD_PARTY_NOTICES.md",
    "CITATION.cff",
    "src/config.py",
    "scripts/run.ps1",
    "scripts/setup.ps1",
    "scripts/verify.ps1",
    "scripts/fetch_demo_assets.ps1",
    ".gitignore",
]

failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    if not condition:
        failures.append(name)


def walk_files(suffixes: tuple[str, ...]) -> list[Path]:
    found: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
            continue
        if path.suffix.lower() in suffixes:
            found.append(path)
    return sorted(found)


def main() -> int:
    print("=" * 74)
    print("DigitalFly static repository checks")
    print("=" * 74)

    print("\n[1] Python syntax")
    py_files = walk_files((".py",))
    syntax_errors = []
    for path in py_files:
        try:
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        except SyntaxError as exc:
            syntax_errors.append(f"{path.relative_to(ROOT)}: {exc}")
    check(f"{len(py_files)} Python files parse", not syntax_errors,
          "; ".join(syntax_errors[:3]))

    print("\n[2] Frozen asset hashes")
    for rel, expected in FROZEN_ASSETS.items():
        path = ROOT / rel
        actual = hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else "missing"
        check(f"{rel} == {expected}", actual == expected, actual)

    print("\n[3] Required public files")
    missing = [rel for rel in REQUIRED_FILES if not (ROOT / rel).exists()]
    check("required files present", not missing, ", ".join(missing))

    print("\n[4] Portable paths in public files")
    bad: list[str] = []
    for rel in PUBLIC_PATH_FILES:
        path = ROOT / rel
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for needle in ("D:\\DigitalFly", "C:\\Users\\GHY", "E:\\DigitalFly", "G:\\DigitalFly"):
            if needle in text:
                bad.append(f"{rel} contains {needle}")
    check("no workstation paths in public interface files", not bad, "; ".join(bad))

    print("\n[5] Config JSON parses")
    config_errors = []
    for path in sorted((ROOT / "config").rglob("*.json")):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            config_errors.append(f"{path.relative_to(ROOT)}: {exc}")
    check("all config JSON files parse", not config_errors,
          "; ".join(config_errors[:3]))

    print("\n" + "=" * 74)
    if failures:
        print(f"CI_STATIC_FAIL ({len(failures)} failure(s))")
        return 1
    print("CI_STATIC_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
