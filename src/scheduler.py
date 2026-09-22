"""Scheduler + main loop: couples brain and body at fixed clocks.

  brain  : 50 Hz   (dt = 20 ms)
  physics: 10 kHz  (dt = 0.1 ms, 200 steps per brain tick)

Per brain tick:
   1. read body sensors
   2. encode -> sensory injection
   3. advance MaleCNS one step
   4. decode descending spikes -> high-level command
   5. advance 200 physics steps
"""
from __future__ import annotations

import time
import csv
from datetime import datetime

import psutil
import numpy as np

import config
from brain import Brain
from motor import MotorDecoder
from sensors import SensorEncoder
from body import Body
from state import FlyState


class Scheduler:
    def __init__(self):
        self.brain = Brain()
        self.decoder = MotorDecoder(self.brain, calibration=self._load_calibration())
        self.encoder = SensorEncoder(self.brain)
        self.body = Body()
        self.state = FlyState()
        self.state.load()

        self.running = False
        self.tick = 0
        config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self.log_path = config.LOGS_DIR / f"run_{datetime.now():%Y%m%d_%H%M%S}.csv"
        self._csv = None
        self._writer = None

    @staticmethod
    def _load_calibration():
        """Load the Step 3B motor calibration; fall back to config defaults."""
        import json
        p = config.MOTOR_CALIBRATION_FILE
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
        return config.MOTOR_DEFAULTS

    def _open_log(self):
        self._csv = open(self.log_path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._csv)
        self._writer.writerow(
            ["wall_s", "sim_s", "tick", "fwd", "rev", "turn", "escape",
             "ram_used_gb", "ms_per_tick"]
        )

    def run(self, max_ticks: int | None = None, target_sim_seconds: float | None = None):
        self._open_log()
        self.running = True
        print(f"[scheduler] starting. log -> {self.log_path}")
        print(self.brain.describe())
        print(f"[scheduler] brain dt={config.BRAIN_DT}s, "
              f"physics dt={config.PHYSICS_DT}s, "
              f"{config.PHYSICS_STEPS_PER_BRAIN} physics steps/brain tick")

        wall0 = time.perf_counter()
        try:
            while self.running:
                tick0 = time.perf_counter()

                # 1-2. sense
                world_state = self.body.read_state()
                injections = self.encoder.from_state(world_state)

                # 3. brain
                fired = self.brain.step(injections)

                # 4. decode
                self.decoder.update(fired)
                command = self.decoder.decode()

                # 5. body
                self.body.step_physics(command)

                # bookkeeping
                self.tick += 1
                self.state.data["age_sim_seconds"] = self.tick * config.BRAIN_DT
                self.state.maybe_save()

                wall = time.perf_counter() - wall0
                tick_ms = (time.perf_counter() - tick0) * 1000.0
                ram = psutil.Process().memory_info().rss / 1e9
                self._writer.writerow([
                    f"{wall:.3f}", f"{self.state.data['age_sim_seconds']:.3f}",
                    self.tick, f"{command['forward']:.3f}", f"{command['reverse']:.3f}",
                    f"{command['turn']:.3f}", int(command["escape"]),
                    f"{ram:.3f}", f"{tick_ms:.3f}",
                ])

                if self.tick % 50 == 0:
                    self._csv.flush()
                    print(f"[tick {self.tick:6d}] sim={self.state.data['age_sim_seconds']:7.1f}s "
                          f"cmd={command} ram={ram:.2f}GB {tick_ms:.1f}ms/tick")

                if max_ticks and self.tick >= max_ticks:
                    break
                if target_sim_seconds and self.state.data["age_sim_seconds"] >= target_sim_seconds:
                    break
        except KeyboardInterrupt:
            print("\n[scheduler] interrupted.")
        finally:
            self.running = False
            self.state.save()
            if self._csv:
                self._csv.close()
            print(f"[scheduler] stopped at tick {self.tick}, "
                  f"sim age {self.state.data['age_sim_seconds']:.1f}s")


if __name__ == "__main__":
    Scheduler().run(max_ticks=100)
