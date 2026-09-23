"""VIS-1C -- player state machine (headless-testable, no Qt import).

Holds everything the window needs and nothing that requires a display:
play/pause, seek, speed, follow camera placement, behavior overlay lookup.
The Qt window in player_window.py is a thin wrapper over this.
"""
from __future__ import annotations

from .playback import PlaybackClock


class PlayerState:
    """Pure playback state over a ReplayModel. No rendering, no Qt."""

    def __init__(self, replay_model, tick_rate_hz: float = 50.0):
        self.rm = replay_model
        self.clock = PlaybackClock(tick_rate_hz=tick_rate_hz, speed=1.0,
                                   start_tick=replay_model.first_tick)
        self.speeds = (0.25, 1.0, 2.0)

    # -- data bounds ---------------------------------------------------------

    @property
    def first_tick(self) -> int:
        return self.rm.first_tick

    @property
    def last_tick(self) -> int:
        return self.rm.last_tick

    # -- controls ------------------------------------------------------------

    def play(self, now):
        if self.clock.finished(self.last_tick):
            self.clock.seek(self.first_tick)
        self.clock.play(now)

    def pause(self):
        self.clock.pause()

    def toggle(self, now):
        self.clock.toggle(now)

    def set_speed(self, speed: float):
        self.clock.set_speed(speed)

    def cycle_speed(self):
        i = self.speeds.index(self.clock.speed) if self.clock.speed in self.speeds else 0
        self.clock.set_speed(self.speeds[(i + 1) % len(self.speeds)])
        return self.clock.speed

    def seek(self, tick: int):
        tick = max(self.first_tick, min(self.last_tick, int(tick)))
        self.clock.seek(tick)

    def seek_fraction(self, frac: float):
        span = self.last_tick - self.first_tick
        self.seek(self.first_tick + int(round(frac * span)))

    # -- per-frame ------------------------------------------------------------

    def update(self, now) -> int:
        """Advance clock; return the integer brain_tick to display."""
        return self.clock.update(now, self.last_tick)

    def current_tick(self) -> int:
        return self.clock.data_tick()

    @property
    def speed(self) -> float:
        return self.clock.speed

    @property
    def playing(self) -> bool:
        return self.clock.playing

    # -- overlay --------------------------------------------------------------

    def overlay(self, tick: int) -> dict:
        """Behavior-state overlay for the given brain_tick."""
        i = self.rm._index.get(int(tick))
        if i is None:
            return {"brain_tick": int(tick), "behavior_state": None,
                    "sim_time": None}
        return {
            "brain_tick": int(tick),
            "behavior_state": (None if self.rm.behavior_state is None
                               else str(self.rm.behavior_state[i])),
            "sim_time": float(self.rm.sim_time[i]),
            "behavior_armed": bool(self.rm._behavior_armed[i]),
        }
