"""VIS-4A -- shared ReplayClock gate.

Verifies the single-time-authority semantics the cockpit depends on:

  * one clock drives N subscribers; they all receive the SAME tick;
  * seek is exact and clamps to [tick_min, tick_max];
  * step is exact;
  * playback advances from wall clock at tick_rate * speed and skips display
    frames without changing the tick sequence monotonicity;
  * speed changes NEVER change data: seeking to k, changing speed, and seeking
    back to k yields identical state; advance() never edits recorded values
    (the clock holds no data at all);
  * play/pause is a single boolean on the one clock;
  * sim_time is NOT used: the clock is constructed from integer ticks only.

Headless: imports no Qt, Visual, MuJoCo, telemetry.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from visualization.replay_clock import ReplayClock, SPEEDS, TICK_RATE_HZ  # noqa: E402

PASSED = []
FAILED = []


def check(name, ok, detail=""):
    (PASSED if ok else FAILED).append(name)
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def main():
    print("=" * 72)
    print("VIS-4A -- SHARED REPLAY CLOCK GATE")
    print("=" * 72)

    # 1. construction + bounds
    print("\n[1] construction and bounds")
    c = ReplayClock(100, 500)
    check("tick_min/tick_max stored", (c.tick_min, c.tick_max) == (100, 500))
    check("starts at tick_min", c.tick == 100)
    check("not playing initially", c.playing is False)
    check("default speed 1x", c.speed == 1.0)
    check("tick_max<tick_min rejected", _raises(lambda: ReplayClock(10, 5)))
    check("only integer ticks (no sim_time arg)",
          "sim_time" not in ReplayClock.__init__.__code__.co_varnames)

    # 2. seek is exact + clamps
    print("\n[2] seek exact + clamp")
    c.seek(312)
    check("seek exact", c.tick == 312)
    c.seek(1)
    check("seek clamps to min", c.tick == 100)
    c.seek(9999)
    check("seek clamps to max", c.tick == 500)
    c.seek(250)
    check("seek back exact", c.tick == 250)

    # 3. step is exact
    print("\n[3] step exact")
    c.seek(250)
    check("step +1", c.step(1) == 251)
    check("step -10", c.step(-10) == 241)
    check("step clamps at max", c.seek(499) or c.step(50) == 500)

    # 4. tick_changed fan-out to N subscribers: all receive SAME tick
    print("\n[4] one clock -> N subscribers, same tick")
    seen = {"body": [], "pop": [], "brain": []}
    c = ReplayClock(100, 500)
    c.subscribe(lambda k: seen["body"].append(k))
    c.subscribe(lambda k: seen["pop"].append(k))
    c.subscribe(lambda k: seen["brain"].append(k))
    c.seek(200)
    c.seek(300)
    c.step(-5)  # 295
    check("all three saw identical ticks", seen["body"] == seen["pop"] == seen["brain"])
    check("fired on each change", seen["body"] == [200, 300, 295])
    # no-op seek does not emit
    n = len(seen["body"])
    c.seek(295)
    check("no-op seek does not re-emit", len(seen["body"]) == n)

    # 5. playback: advance from wall clock; frames skipped, not data
    print("\n[5] playback pacing (presentation only)")
    c = ReplayClock(0, 10_000, speed=1.0, tick_rate_hz=50.0)
    c.play(now=0.0)
    check("playing after play()", c.playing is True)
    c.update(0.0)
    check("t=0 -> tick 0", c.tick == 0)
    c.update(0.5)          # 0.5 s * 50 Hz * 1x = 25 ticks
    check("0.5s @1x -> +25 ticks", c.tick == 25, f"tick={c.tick}")
    # a slow frame: 0.30 s -> 15 ticks jumped (display frames skipped)
    before = c.tick
    c.update(0.80)
    check("slow frame jumps (frames skipped, tick advances)",
          c.tick - before == 15, f"jumped {c.tick - before}")
    c.set_speed(2.0)
    before = c.tick
    c.update(1.00)         # 0.2 s * 50 * 2 = 20 ticks
    check("speed 2x doubles wall-clock rate", c.tick - before == 20)
    c.set_speed(0.25)
    before = c.tick
    c.update(1.20)         # 0.2 * 50 * 0.25 = 2.5 -> 2 ticks
    check("speed 0.25x quarters rate", c.tick - before == 2)

    # 6. speed change does NOT change data / position semantics
    print("\n[6] speed change never mutates position or data")
    c.seek(777)
    p0 = c.position
    c.set_speed(2.0); c.set_speed(0.25); c.set_speed(1.0)
    check("seek position unaffected by speed changes", c.position == p0 == 777.0)
    check("clock holds no data arrays", not any(
        isinstance(v, (list, tuple)) and v and not isinstance(v[0], (int, float))
        for v in vars(c).values()))

    # 7. play/pause single boolean; end behaviour
    print("\n[7] single play/pause owner")
    c = ReplayClock(0, 10, speed=1.0)
    check("pause() then playing False", (c.pause() or c.playing) is False)
    c.play(0.0)
    c.update(0.4)          # 20 ticks > max 10 -> clamp to 10 and stop
    check("clamps at max and stops", c.tick == 10 and c.playing is False)
    c.play(1.0)
    check("play() at end restarts from min", c.tick == 0 and c.playing is True)

    # 8. SPEEDS frozen set
    print("\n[8] frozen presentation speeds")
    c = ReplayClock(0, 10)
    c.set_speed(0.25); check("cycle 0.25->1", c.cycle_speed() == 1.0)
    check("cycle 1->2", c.cycle_speed() == 2.0)
    check("cycle 2->0.25", c.cycle_speed() == 0.25)
    check("speeds are (0.25,1,2)", SPEEDS == (0.25, 1.0, 2.0))
    check("tick rate 50 Hz", TICK_RATE_HZ == 50.0)
    check("reject speed<=0", _raises(lambda: c.set_speed(0)))

    print("\n" + "=" * 72)
    ok = not FAILED
    print(f"VIS4A_CLOCK_{'PASS' if ok else 'FAIL'}  passed={len(PASSED)} failed={len(FAILED)}")
    if FAILED:
        print("failed:", FAILED)
    print("=" * 72)
    return 0 if ok else 1


def _raises(fn):
    try:
        fn()
        return False
    except Exception:
        return True


if __name__ == "__main__":
    sys.exit(main())
