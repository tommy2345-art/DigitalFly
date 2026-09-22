"""Decoder validation: does the calibrated decoder stay silent at baseline
and respond correctly to calibrated stimuli?

Checks (the 'first real milestone'):
  1. baseline (no stim)      -> escape False, |turn| small, forward ~0
  2. LC4-L                   -> escape True
  3. LC10a-R                 -> turn > 0 (rightward)
  4. repeated identical stim -> reproducible command (low variance)

Run:  python tests\validate_decoder.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from brain import Brain
from motor import MotorDecoder

CAL = json.loads(config.MOTOR_CALIBRATION_FILE.read_text(encoding="utf-8"))
GROUPS = [f"{b}_{s}" for b in config.DESCENDING_GROUPS for s in ("L", "R")]


def run(brain, decoder, stim=None, steps=200, warmup=50):
    brain.reset(seed=1234)
    decoder.window.clear()
    for _ in range(warmup):
        fired = brain.step()
        decoder.update(fired)
    cmds = []
    for _ in range(steps):
        inj = None
        if stim:
            inj = []
            for ct, side, amt in stim:
                idx = brain.sensory.get(f"{ct}_{side}")
                if idx is not None and idx.size:
                    inj.append((idx, amt))
        fired = brain.step(inj)
        decoder.update(fired)
        cmds.append(decoder.decode())
    return cmds


def summarise(cmds):
    return {
        "forward": float(np.mean([c["forward"] for c in cmds])),
        "reverse": float(np.mean([c["reverse"] for c in cmds])),
        "turn": float(np.mean([c["turn"] for c in cmds])),
        "escape_frac": float(np.mean([c["escape"] for c in cmds])),
    }


def main():
    brain = Brain(seed=1234)
    dec = MotorDecoder(brain, calibration=CAL)

    print("=== 1. baseline (no stimulus) ===")
    base = summarise(run(brain, dec))
    print(f"  {base}")
    ok_base = (base["escape_frac"] < 0.10) and (abs(base["turn"]) < 0.30) and (base["forward"] < 0.20)
    print(f"  -> {'PASS' if ok_base else 'FAIL'} (want escape~0, turn small, fwd small)")

    print("\n=== 2. LC4-L (left looming) ===")
    r = summarise(run(brain, dec, stim=[("LC4", "L", 2.0)]))
    print(f"  {r}")
    ok_esc = r["escape_frac"] > 0.5
    print(f"  -> {'PASS' if ok_esc else 'FAIL'} (want escape_frac > 0.5)")

    print("\n=== 3. LC10a-R (right target) ===")
    r = summarise(run(brain, dec, stim=[("LC10a", "R", 2.0)]))
    print(f"  {r}")
    ok_turn = r["turn"] > 0.05
    print(f"  -> {'PASS' if ok_turn else 'FAIL'} (want turn > 0)")

    print("\n=== 4. repeatability (3 repeats of LC4-L) ===")
    reps = [summarise(run(brain, dec, stim=[("LC4", "L", 2.0)]))["escape_frac"] for _ in range(3)]
    print(f"  escape_frac over repeats: {[round(x,3) for x in reps]}  std={np.std(reps):.4f}")
    ok_rep = np.std(reps) < 0.10
    print(f"  -> {'PASS' if ok_rep else 'FAIL'} (want std < 0.10)")

    print("\n=== verdict ===")
    allok = ok_base and ok_esc and ok_turn and ok_rep
    print("MILESTONE:", "REACHED - calibrated decoder is selective & reproducible"
          if allok else "NOT YET")


if __name__ == "__main__":
    main()
