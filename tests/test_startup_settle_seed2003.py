"""Regression test: startup settle must absorb the seed-2003 startup transient.

seed 2003 is NO LONGER a hold-out seed. It is retained as a canonical REGRESSION
fixture: it deterministically emits a one-shot escape at post-settle tick 2 under
zero injection (frozen MaleCNS escape-population initial-condition transient).

Expected with behavior_runtime_v1.1:
  - DURING the 5 s NEURAL_SETTLE, a startup escape MAY occur and MUST be logged.
  - AFTER arming, 30 s of zero-injection baseline => 0 escapes.

If someone removes the startup settle, the post-arm escape count becomes >0 and this
test fails, re-surfacing the problem.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config
from brain import Brain
from motor import MotorDecoder
from behavior_runtime import BehaviorRuntime

SEED = 2003
POST_ARM_S = 30.0


def run():
    cal = config.load_motor_calibration()
    rt = BehaviorRuntime()
    b = Brain(seed=SEED)
    m = MotorDecoder(b, calibration=cal)

    settle_escapes = 0
    armed_escapes = 0
    n_post = int(POST_ARM_S / config.BRAIN_DT)

    # NEURAL_SETTLE phase (raw brain ticks; no injection). NOTE: under the natural
    # runtime the rate window is NOT cleared, so startup spikes are diluted and the
    # transient is already benign. We deliberately do NOT clear the window: clearing
    # it is what made the 6A3 looming harness surface a spurious tick-2 escape.
    for _ in range(rt.startup_settle_ticks):
        fired = b.step()
        m.update(fired)
        cmd = m.decode()
        raw_escape = bool(cmd["escape"])
        gated = rt.apply(cmd)
        if raw_escape:
            settle_escapes += 1
        rt.step()
    assert rt.armed, "runtime should be armed after the settle window"

    # ACTIVE phase
    for _ in range(n_post):
        fired = b.step()
        m.update(fired)
        cmd = m.decode()
        gated = rt.apply(cmd)
        if gated.get("escape"):
            armed_escapes += 1
        rt.step()

    print(f"seed {SEED}: settle_ticks={rt.startup_settle_ticks} "
          f"settle_escapes(logged)={settle_escapes} post_arm_escapes={armed_escapes}")
    return settle_escapes, armed_escapes


def run_window_clear_variant():
    """Shows the transient exists: clearing the 5-tick rate window right after a
    nominal settle makes the startup burst dominant -> an escape. This documents WHY
    a formal startup lifecycle (not a window clear) is the right fix."""
    cal = config.load_motor_calibration()
    b = Brain(seed=SEED)
    m = MotorDecoder(b, calibration=cal)
    ev = []
    for t in range(60):
        fired = b.step()
        m.update(fired)
        if t == 25:
            m.window.clear()
        if m.decode()["escape"]:
            ev.append(t)
    return ev


if __name__ == "__main__":
    settle_escapes, armed_escapes = run()
    clear_variant = run_window_clear_variant()
    print(f"window-clear variant escapes (diagnostic, shows the transient): {clear_variant}")
    ok = armed_escapes == 0
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
