"""VIS-1C -- playback clock.

Separates DATA time (integer brain_tick, the only index) from WALL-CLOCK
pacing. Speed changes how fast we advance the *display* through recorded ticks;
it never changes, resamples, or interpolates the recorded data.

At 1x, one brain tick is 20 ms of wall clock => 50 replay frames/s. That is the
natural baseline: sim_dt == 0.020 s per tick.

If rendering cannot keep up, frames are SKIPPED for display; the tick index
still advances correctly and no data is altered.
"""
from __future__ import annotations


class PlaybackClock:
    """Maps wall-clock elapsed time to a playback position (in ticks).

    Parameters
    ----------
    tick_rate_hz:
        Data tick rate. 50 Hz (20 ms/tick) for DigitalFly.
    speed:
        Wall-clock multiplier. 1.0 = real time.
    start_tick:
        Position to begin at.
    """

    def __init__(self, tick_rate_hz: float = 50.0, speed: float = 1.0,
                 start_tick: int = 0):
        self.tick_rate_hz = float(tick_rate_hz)
        self.speed = float(speed)
        self.playing = False
        self._pos = float(start_tick)
        self._last_time = None

    # -- display position (float ticks; floored for the actual data index) ---

    @property
    def position(self) -> float:
        return self._pos

    def data_tick(self) -> int:
        """The integer brain_tick currently displayed."""
        return int(self._pos)

    # -- controls ------------------------------------------------------------

    def play(self, now):
        self.playing = True
        self._last_time = now

    def pause(self):
        self.playing = False
        self._last_time = None

    def toggle(self, now):
        if self.playing:
            self.pause()
        else:
            self.play(now)

    def set_speed(self, speed: float):
        if speed <= 0:
            raise ValueError("speed must be > 0")
        self.speed = float(speed)

    def seek(self, tick: int):
        """Jump directly to a tick. Does not replay forward to get there."""
        self._pos = float(int(tick))

    # -- advance -------------------------------------------------------------

    def update(self, now, max_tick: int) -> int:
        """Advance the position from wall-clock elapsed time.

        Returns the integer data tick to display. Advances monotonically; never
        resamples recorded data. Display frames may be skipped when the tick
        index jumps by >1, which is correct: data is unchanged, only the number
        of rendered frames differs.
        """
        if self.playing and self._last_time is not None:
            dt = now - self._last_time
            if dt > 0:
                self._pos += dt * self.tick_rate_hz * self.speed
        self._last_time = now if self.playing else None
        if self._pos >= max_tick:
            self._pos = float(max_tick)
            self.playing = False
        if self._pos < 0:
            self._pos = 0.0
        return int(self._pos)

    def finished(self, max_tick: int) -> bool:
        return int(self._pos) >= int(max_tick)
