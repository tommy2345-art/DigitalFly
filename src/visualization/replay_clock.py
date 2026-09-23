"""VIS-4A -- Shared replay clock (the single time authority for the cockpit).

There is exactly ONE of these in the application and exactly ONE playback timer.
No panel keeps its own current tick or its own timer; panels are passive and
expose ``set_tick(k)``. The flow is strictly:

    ReplayClock
        |
        tick_changed(k)
        |-- BodyPanel.set_tick(k)
        |-- PopulationPanel.set_tick(k)
        '-- BrainPanel.set_tick(k)

The clock stores only:
    current_brain_tick, playing, playback_speed, tick_min, tick_max

`brain_tick` is the ONLY primary key. `sim_time` is display-only and is never
used for joining, seeking, cursors, or state queries.

Speed changes the WALL-CLOCK presentation rate only. It never changes
``brain_tick``, the recorded ``sim_time``, or any recorded neural value, and it
never interpolates: the integer tick is floored from a float position and the
recorded frame at that integer tick is shown as-is. If rendering cannot keep up
at 1x, display frames are skipped (the tick index still advances correctly);
the recording is never modified.

This module imports no Qt, no VisPy, no MuJoCo, no telemetry IO, no sim runtime.
It is a pure, headless-testable state machine.
"""
from __future__ import annotations


class ReplayClockError(RuntimeError):
    pass


#: The single, frozen set of presentation speeds (VIS-1 definition).
SPEEDS = (0.25, 1.0, 2.0)

#: Data cadence: one brain tick == 20 ms == 50 Hz. Presentation only.
TICK_RATE_HZ = 50.0


class ReplayClock:
    """The one shared clock. Drives every panel from a single tick index.

    Parameters
    ----------
    tick_min, tick_max:
        Inclusive recorded tick bounds. The clock never leaves this range.
    start_tick:
        Initial tick (defaults to ``tick_min``).
    tick_rate_hz:
        Data cadence used to convert wall-clock time to ticks. 50 Hz default.
    speed:
        Initial wall-clock multiplier (must be one of :data:`SPEEDS`).

    A "now" value is any monotonically increasing number of seconds (the shell
    passes a single monotonic clock; tests pass explicit values).
    """

    def __init__(self, tick_min: int, tick_max: int,
                 start_tick: int | None = None,
                 tick_rate_hz: float = TICK_RATE_HZ,
                 speed: float = 1.0):
        tick_min = int(tick_min)
        tick_max = int(tick_max)
        if tick_max < tick_min:
            raise ReplayClockError(
                f"tick_max ({tick_max}) < tick_min ({tick_min})")
        self.tick_min = tick_min
        self.tick_max = tick_max
        self.tick_rate_hz = float(tick_rate_hz)
        self.speed = float(speed)

        self.playing = False
        self._pos = float(tick_min if start_tick is None else
                          self._clamp(start_tick))
        self._last_time = None
        #: last tick pushed to listeners (so advance() only emits on change).
        self._last_emitted = self.tick

        # Subscribers: called with the integer tick on every CHANGE.
        self._listeners = []

    # -- wiring --------------------------------------------------------------

    def subscribe(self, fn):
        """Register ``fn(tick)`` to be called whenever the displayed tick changes.

        Returns the function (so it can be passed to :meth:`unsubscribe`).
        """
        if fn not in self._listeners:
            self._listeners.append(fn)
        return fn

    def unsubscribe(self, fn):
        if fn in self._listeners:
            self._listeners.remove(fn)

    def _emit(self, tick: int):
        for fn in list(self._listeners):
            fn(tick)

    # -- position ------------------------------------------------------------

    @property
    def tick(self) -> int:
        """The integer brain_tick currently displayed (the only primary key)."""
        return int(self._pos)

    @property
    def position(self) -> float:
        """Float playback position in ticks (presentation detail, not data)."""
        return self._pos

    def _clamp(self, tick) -> int:
        return max(self.tick_min, min(self.tick_max, int(tick)))

    # -- controls ------------------------------------------------------------

    def seek(self, tick):
        """Jump to a tick. Exact: the tick you ask for is the tick shown.

        Does not advance through intermediate ticks and never alters data.
        """
        new = self._clamp(tick)
        changed = new != self.tick
        self._pos = float(new)
        if changed:
            self._emit(new)
        return new

    def step(self, n: int = 1):
        """Step by ``n`` ticks (exact, does not start playback)."""
        return self.seek(self.tick + int(n))

    def play(self, now):
        if self.finished():
            self._pos = float(self.tick_min)
            self._emit(self.tick)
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
        return self.playing

    def set_speed(self, speed):
        """Set the wall-clock multiplier. Data is NEVER affected."""
        speed = float(speed)
        if speed <= 0:
            raise ReplayClockError("speed must be > 0")
        self.speed = speed
        return self.speed

    def cycle_speed(self):
        i = SPEEDS.index(self.speed) if self.speed in SPEEDS else 0
        return self.set_speed(SPEEDS[(i + 1) % len(SPEEDS)])

    # -- advance -------------------------------------------------------------

    def update(self, now):
        """Advance from wall-clock elapsed time; return the integer tick shown.

        Presentation only: ``dt * tick_rate * speed`` ticks elapse; the integer
        part is displayed. Display frames for skipped intermediate ticks are
        intentionally NOT rendered (data is unchanged), so a slower renderer
        drops frames rather than corrupting time.
        """
        if self.playing and self._last_time is not None:
            dt = now - self._last_time
            if dt > 0:
                self._pos += dt * self.tick_rate_hz * self.speed

        self._last_time = now if self.playing else None

        if self._pos >= self.tick_max:
            self._pos = float(self.tick_max)
            if self.playing:
                self.playing = False
                self._last_time = None
        if self._pos < self.tick_min:
            self._pos = float(self.tick_min)

        new = int(self._pos)
        if new != self._last_emitted:
            self._last_emitted = new
            self._emit(new)
        return new

    def finished(self) -> bool:
        return self.tick >= self.tick_max

    def at_start(self) -> bool:
        return self.tick <= self.tick_min
