"""Brain wrapper: the MaleCNS spiking connectome running on the GPU.

IMPORTANT (learned the hard way):
  - flybrain already ships a *curated* descending-neuron interface in
    `brain.groups`. Do NOT hand-roll cell-type lookups: `cells(['DNa02'])`
    returns a different set than the intended motor group. Use `groups`.
  - `brain.fired` is a CuPy array of fired neuron indices for the last step.
    `brain.step()` ALSO returns a NumPy array of the same. Use the returned
    value (already NumPy) and avoid implicit CuPy->NumPy conversion.
  - `brain.reset(seed=N)` makes runs reproducible.
"""
from __future__ import annotations

import time
import numpy as np

from flybrain import FlyBrain

import config


# The curated motor groups shipped with flybrain (see brain.groups).
MOTOR_GROUPS = {
    "forward": "forward",
    "backward": "backward",
    "steer": "steer",
    "escape": "escape",
    "punch": "punch",
    "kick": "kick",
}


class Brain:
    def __init__(self, device: str = None, seed: int | None = None):
        self.device = device or config.BRAIN_DEVICE
        self.brain = FlyBrain(device=self.device, data=config.FLYBRAIN_DATA)
        self.dt = self.brain.dt  # 0.020 s
        self.n = self.brain.n
        if seed is not None:
            self.brain.reset(seed=seed)

        # curated descending groups: {'forward_L': idx_array, ...}
        self.groups = {}
        for key, arr in self.brain.groups.items():
            self.groups[key] = np.asarray(arr, dtype=np.int64)

        # sensory / feature-detector populations (visual front-end)
        self.sensory = {}
        for ct in config.SENSORY_CELL_TYPES:
            for side in ("L", "R"):
                try:
                    self.sensory[f"{ct}_{side}"] = np.asarray(
                        self.brain.cells([ct], side=side), dtype=np.int64
                    )
                except Exception:
                    self.sensory[f"{ct}_{side}"] = np.array([], dtype=np.int64)

    # ------------------------------------------------------------ stepping
    def step(self, injections=None):
        """Advance one brain step. Returns the NumPy array of fired indices."""
        inject = []
        if injections:
            for idx, amount in injections:
                if idx is not None and len(idx) > 0:
                    inject.append((idx, amount))
        if inject:
            return self.brain.step(inject=inject)
        return self.brain.step()

    def reset(self, seed: int | None = None):
        self.brain.reset(seed=seed)

    # ------------------------------------------------------------ interface
    def group_index(self, name: str) -> np.ndarray:
        return self.groups.get(name, np.array([], dtype=np.int64))

    def describe(self):
        lines = ["Brain interface (curated descending groups):"]
        for key in sorted(self.groups):
            lines.append(f"  {key:12s} = {len(self.groups[key]):4d} neurons")
        lines.append("Sensory populations:")
        for key in sorted(self.sensory):
            n = len(self.sensory[key])
            if n:
                lines.append(f"  {key:14s} = {n:4d}")
        return "\n".join(lines)


if __name__ == "__main__":
    b = Brain(seed=1)
    print(b.describe())
    t0 = time.perf_counter()
    for i in range(500):
        b.step()
    el = time.perf_counter() - t0
    print(f"500 steps in {el:.3f}s -> {el/500*1000:.3f} ms/step")
