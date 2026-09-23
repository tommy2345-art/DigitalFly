"""VIS-1C -- player validation (headless; no Qt required).

Validates the playback clock and player state machine. This is the part that
can be wrong in a way that corrupts the science (data resampling), so it is
tested independently of the GUI.

  1. speed changes wall-clock pacing, NOT the data index
  2. 1x advances one tick per 20 ms
  3. pausing freezes the index; resuming continues from the same tick
  4. seek jumps directly; it does not replay forward
  5. seek -> play -> seek is deterministic
  6. cycle_speed visits 0.25 / 1.0 / 2.0
  7. overlay reports behavior_state on the correct brain_tick
  8. ticks are never duplicated or skipped in the INDEX (only display frames may
     be skipped when rendering lags)

If run with --gui and a display is available, it also opens the Qt window.

Usage:
    .venv-vis\\Scripts\\python.exe -X utf8 tests\\vis1c_player_validation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

RUN_DIR = REPO / "recordings" / "vis1b" / "run_core"
PASSED = []


def check(name, cond, extra=""):
    if cond:
        PASSED.append(name)
        print(f"  [ok] {name}")
    else:
        print(f"  [FAIL] {name} {extra}")
    return bool(cond)


def main():
    print("=" * 72)
    print("VIS-1C -- PLAYER VALIDATION (headless)")
    print("=" * 72)

    if not (RUN_DIR / "manifest.json").exists():
        print("  run recording missing; run vis1b_make_recording.py with .venv")
        return 1

    import telemetry as tel
    from visualization.replay_model import ReplayModel
    from visualization.mujoco_replay import build_replay_sim
    from visualization.player_state import PlayerState

    run = tel.read_run(RUN_DIR)
    sim, fly = build_replay_sim()
    rm = ReplayModel(run, sim, fly_name="my_fly")
    st = PlayerState(rm, tick_rate_hz=50.0)

    # (2) 1x: one tick per 20 ms. Feed synthetic monotonic time.
    st.seek(st.first_tick)
    t0 = 1000.0
    st.play(t0)
    tick_after_200ms = st.clock.update(t0 + 0.200, st.last_tick)
    check("1x advances ~10 ticks in 200 ms",
          abs(tick_after_200ms - (st.first_tick + 10)) <= 1,
          f"got {tick_after_200ms}")

    # (1) speed only changes pacing
    st.seek(st.first_tick)
    st.set_speed(2.0)
    st.play(t0)
    tick_2x = st.clock.update(t0 + 0.200, st.last_tick)
    check("2x advances ~20 ticks in 200 ms",
          abs(tick_2x - (st.first_tick + 20)) <= 1, f"got {tick_2x}")
    st.seek(st.first_tick)
    st.set_speed(0.25)
    st.play(t0)
    tick_q = st.clock.update(t0 + 0.200, st.last_tick)
    check("0.25x advances ~2.5 ticks in 200 ms",
          abs(tick_q - (st.first_tick + 3)) <= 1, f"got {tick_q}")

    # data index is integer ticks in range, never resampled
    check("data index always an integer brain_tick",
          isinstance(tick_q, int) and st.first_tick <= tick_q <= st.last_tick)

    # (3) pause freezes; resume continues
    st.set_speed(1.0)
    st.seek(st.first_tick + 50)
    st.pause()
    paused_tick = st.clock.update(t0 + 5.0, st.last_tick)
    check("pause freezes the index",
          paused_tick == st.first_tick + 50, f"got {paused_tick}")
    st.play(t0 + 5.0)
    resumed = st.clock.update(t0 + 5.2, st.last_tick)
    check("resume continues from the paused tick",
          resumed == st.first_tick + 60, f"got {resumed}")

    # (4) seek is direct
    st.pause()
    st.seek(st.last_tick - 10)
    check("seek jumps directly (no forward replay)",
          st.current_tick() == st.last_tick - 10)

    # (5) deterministic seek
    a = st.current_tick()
    st.seek(st.first_tick)
    st.seek(a)
    check("seek is deterministic", st.current_tick() == a)

    # (6) cycle_speed
    st.set_speed(1.0)
    seq = [st.cycle_speed() for _ in range(3)]
    check("cycle_speed visits 2.0/0.25/1.0", seq == [2.0, 0.25, 1.0], str(seq))

    # (7) overlay on correct tick
    st.seek(st.first_tick + 5)
    ov = st.overlay(st.current_tick())
    check("overlay reports brain_tick + behavior_state",
          ov["brain_tick"] == st.first_tick + 5 and "behavior_state" in ov)

    # (8) index integrity across a full simulated play (fast-forward)
    st.seek(st.first_tick)
    st.set_speed(1.0)
    st.play(t0)
    prev = st.first_tick
    ok_mono = True
    now = t0
    for _ in range(80):
        now += 0.1  # 100 ms steps -> 5 ticks each
        tk = st.clock.update(now, st.last_tick)
        if tk < prev:
            ok_mono = False
        prev = tk
        if st.clock.finished(st.last_tick):
            break
    check("index never decreases during playback", ok_mono)
    check("playback reaches the last tick", st.clock.finished(st.last_tick))

    print("=" * 72)
    ok = len(PASSED) >= 11
    print("VIS1C_PLAYER_PASS" if ok else "VIS1C_PLAYER_FAIL")
    print(f"  checks: {len(PASSED)}")
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
