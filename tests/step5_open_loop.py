"""Step 5 - Brain -> body OPEN LOOP.

Architecture under test (nothing else):

    artificial sensory stimulation
        -> MaleCNS
        -> calibrated decoder
        -> HybridTurningController
        -> body actually moves

Deliberately NOTHING else: no vision, no touch, no proprioceptive feedback.

Two output channels with DIFFERENT logic (per review):
  - steering : LC10a_L - LC10a_R  -> continuous turn command
  - escape   : LC4 / LPLC2 crossing threshold -> EVENT state machine
               (NORMAL -> ESCAPE -> RECOVERY -> NORMAL), because escape
               saturates at drive=1 and is fundamentally a discrete event.

Acceptance: the DIRECTION / INTENSITY / EVENT STRUCTURE of the neural signal
must survive all the way to actual body motion.

Records at every brain tick: neural group counts, decoded command,
controller input, body velocity, yaw, height, position, fall/NaN.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from brain import Brain
from motor import MotorDecoder
from body import Body

CAL = json.loads(config.MOTOR_CALIBRATION_FILE.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ escape FSM
class EscapeStateMachine:
    """LC4/LPLC2 looming threshold -> finite motor primitive.

    NORMAL -> (loom above threshold) -> ESCAPE -> (burst done) -> RECOVERY
           -> (refractory done) -> NORMAL
    """
    NORMAL, ESCAPE, RECOVERY = 0, 1, 2

    def __init__(self):
        self.state = self.NORMAL
        self.timer = 0
        self.burst_ticks = int(config.ESCAPE_BURST_S / config.BRAIN_DT)
        self.recovery_ticks = int(config.ESCAPE_RECOVERY_S / config.BRAIN_DT)

    def reset(self):
        self.state = self.NORMAL
        self.timer = 0

    def step(self, loom_rate: float, threshold: float) -> bool:
        """Return True while the escape primitive should fire."""
        if self.state == self.NORMAL:
            if loom_rate > threshold:
                self.state = self.ESCAPE
                self.timer = self.burst_ticks
        elif self.state == self.ESCAPE:
            self.timer -= 1
            if self.timer <= 0:
                self.state = self.RECOVERY
                self.timer = self.recovery_ticks
        elif self.state == self.RECOVERY:
            self.timer -= 1
            if self.timer <= 0:
                self.state = self.NORMAL
        return self.state == self.ESCAPE


# ------------------------------------------------------------------ one run
def run_open_loop(brain_disabled=False, stim=None, seconds=10.0, seed=7,
                  verbose=True):
    """stim: list of (cell_type, side, amount) applied every brain tick."""
    brain = None if brain_disabled else Brain(seed=seed)
    dec = None if brain_disabled else MotorDecoder(brain, calibration=CAL)
    fsm = EscapeStateMachine()
    body = Body()
    body.reset(seed=0)

    n_ticks = int(seconds / config.BRAIN_DT)
    log = []
    t0 = time.perf_counter()

    for tick in range(n_ticks):
        # ---- 1. neural side ----
        if brain_disabled:
            command = {"forward": 0.0, "reverse": 0.0, "turn": 0.0, "escape": False}
            loom_rate = 0.0
        else:
            inj = []
            if stim:
                for ct, side, amt in stim:
                    idx = brain.sensory.get(f"{ct}_{side}")
                    if idx is not None and idx.size:
                        inj.append((idx, amt))
            fired = brain.step(inj if inj else None)
            dec.update(fired)
            command = dec.decode()
            loom_rate = dec._rate("escape_L") + dec._rate("escape_R")

        # ---- 2. escape FSM (event channel) ----
        escaping = fsm.step(loom_rate, CAL["escape_thresh"])
        command = dict(command)
        command["escape"] = escaping

        # ---- 3. body ----
        body.step_command(command)
        p = body.get_thorax()
        log.append({
            "tick": tick,
            "loom_rate": loom_rate,
            "fwd": command["forward"],
            "turn": command["turn"],
            "escape": int(escaping),
            "fsm": fsm.state,
            "x": float(p[0]), "y": float(p[1]), "z": float(p[2]),
        })
        if verbose and tick % 25 == 0:
            print(f"  tick {tick:4d} cmd fwd={command['forward']:.2f} "
                  f"turn={command['turn']:+.2f} esc={int(escaping)} "
                  f"pos=({p[0]:+.2f},{p[1]:+.2f}) z={p[2]:.2f}")
    wall = time.perf_counter() - t0
    rt = (n_ticks * config.BRAIN_DT) / wall
    if verbose:
        print(f"  wall {wall:.1f}s for {seconds:.0f}s sim -> {rt:.3f}x realtime")
    return log, body, rt


def summarise(log):
    x = np.array([r["x"] for r in log])
    y = np.array([r["y"] for r in log])
    z = np.array([r["z"] for r in log])
    deltas = np.stack([np.diff(x), np.diff(y)], 1)
    good = np.linalg.norm(deltas, axis=1) > 1e-6
    heading = (float(np.degrees(np.arctan2(deltas[good, 1].mean(), deltas[good, 0].mean())))
               if good.sum() else 0.0)
    return {
        "dx": float(x[-1] - x[0]), "dy": float(y[-1] - y[0]),
        "path_len": float(np.abs(np.diff(x)).sum() + 0),
        "heading": heading,
        "z_min": float(z.min()), "z_mean": float(z.mean()),
        "nan": int(np.isnan(x).sum()),
        "escape_ticks": int(sum(r["escape"] for r in log)),
        "n_ticks": len(log),
    }


def main():
    conds = [
        ("baseline (no stimulus)", None),
        ("LC10a-L (turn left)", [("LC10a", "L", 4.0)]),
        ("LC10a-R (turn right)", [("LC10a", "R", 4.0)]),
        ("LC4-L (escape trigger)", [("LC4", "L", 2.0)]),
        ("LC4-R (escape trigger)", [("LC4", "R", 2.0)]),
    ]
    out = {}
    for name, stim in conds:
        print(f"\n=== {name} ===")
        log, body, rt = run_open_loop(stim=stim, seconds=10.0)
        s = summarise(log)
        s["realtime"] = rt
        out[name] = s
        print(f"  SUMMARY: dx {s['dx']:+.2f} dy {s['dy']:+.2f} heading {s['heading']:+.1f} "
              f"z_min {s['z_min']:.2f} nan {s['nan']} escape_ticks {s['escape_ticks']}/{s['n_ticks']}")

    p = config.STATE_DIR / "step5_open_loop.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsaved -> {p}")

    print("\n=== VERDICT ===")
    print("  baseline near-zero motion :", "PASS" if abs(out["baseline (no stimulus)"]["dx"]) < 5 else "CHECK")
    print("  LC10a-L heads left  (<0)  :", "PASS" if out["LC10a-L (turn left)"]["heading"] < 0 else "CHECK")
    print("  LC10a-R heads right (>0)  :", "PASS" if out["LC10a-R (turn right)"]["heading"] > 0 else "CHECK")
    print("  LC4 triggers escape bursts:",
          "PASS" if out["LC4-L (escape trigger)"]["escape_ticks"] > out["baseline (no stimulus)"]["escape_ticks"] else "CHECK")


if __name__ == "__main__":
    main()
