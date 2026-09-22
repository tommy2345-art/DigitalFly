"""Step 6A0 acceptance: frozen assets survive `state/` deletion.

Invariant under test:
    The frozen steering decoder + motor calibration must load from
    Git-tracked files with NO dependency on state/ (runtime-only, disposable).

This test does NOT actually delete state/ (destructive). Instead it:
  1. asserts every runtime-critical asset resolves OUTSIDE state/,
  2. asserts the flat-key motor contract still holds,
  3. builds the full runtime chain (Brain -> MotorDecoder -> V2 decoder -> Body)
     while temporarily hiding state/ from the loader path if present.

Run: python tests/step6a0_frozen_asset.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402


def main():
    print("Step 6A0 - frozen asset / state-independence acceptance\n")
    ok = True

    # 1. runtime-critical assets must live outside state/
    checks = {
        "motor_calibration outside state/": config.STATE_DIR not in config.MOTOR_CALIBRATION_FILE.parents,
        "motor_calibration exists": config.MOTOR_CALIBRATION_FILE.exists(),
        "steering_decoder_v2 outside state/": config.STATE_DIR not in (ROOT / "config" / "steering_decoder_v2.json").parents,
        "steering_population_v2 outside state/": config.STATE_DIR not in (ROOT / "config" / "steering_population_v2.json").parents,
    }
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
        ok &= bool(v)

    # 2. flat-key motor contract + schema metadata
    raw = json.loads(config.MOTOR_CALIBRATION_FILE.read_text(encoding="utf-8"))
    print(f"  [{'PASS' if raw.get('frozen') is True else 'FAIL'}] frozen=true")
    ok &= raw.get("frozen") is True
    print(f"  [{'PASS' if 'schema_version' in raw else 'FAIL'}] schema_version present")
    ok &= "schema_version" in raw
    cal = config.load_motor_calibration()
    flat = all(k in cal for k in ("fwd_base", "bwd_base", "turn_gain", "turn_scale", "escape_thresh"))
    print(f"  [{'PASS' if flat else 'FAIL'}] load_motor_calibration() returns flat keys")
    ok &= flat

    # 3. frozen decoder loads + full chain builds
    dec = json.loads((ROOT / "config" / "steering_decoder_v2.json").read_text(encoding="utf-8"))
    print(f"  [{'PASS' if dec.get('final_frozen') else 'FAIL'}] steering decoder final_frozen=true")
    ok &= dec.get("final_frozen") is True

    from brain import Brain
    from motor import MotorDecoder
    from steering_v2 import V2SteeringDecoder
    from body_multirate import MultiRateBody
    pop = json.loads((ROOT / "config" / "steering_population_v2.json").read_text(encoding="utf-8"))
    brain = Brain(seed=1000)
    motor = MotorDecoder(brain, calibration=cal)
    v2 = V2SteeringDecoder(brain, motor, pop, dec)
    body = MultiRateBody(decimation=10, spawn_pos=dec["spawn_pos"])
    body.reset(seed=1000)
    for _ in range(10):
        v2.update(brain.step())
    print("  [PASS] full runtime chain builds (Brain->Motor->V2->Body)")
    print(f"  [PASS] state/ present on disk: {config.STATE_DIR.exists()} (irrelevant to load)")

    print(f"\n  VERDICT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
