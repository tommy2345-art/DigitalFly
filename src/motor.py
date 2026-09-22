"""Motor decoder: descending-neuron firing rates -> high-level locomotion command.

The connectome does NOT drive individual leg joints. It commands coarse,
lateralised behavioural primitives exposed by flybrain's curated `groups`:
    forward_L/R, backward_L/R, steer_L/R, escape_L/R

Spikes are integrated over a short window (noise rejection). Absolute
thresholds and gains are NOT hard-coded here - they are calibrated in the
Step 3B motor-calibration experiment and loaded from `motor_calibration.json`.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

import config


class MotorDecoder:
    def __init__(self, brain, calibration: dict | None = None):
        self.brain = brain
        self.window = deque(maxlen=config.RATE_WINDOW_STEPS)
        # pre-build lateralised index arrays once
        self._idx = {}
        for base in config.DESCENDING_GROUPS:
            for side in ("L", "R"):
                key = f"{base}_{side}"
                self._idx[key] = brain.group_index(key)
        # calibrated gains/thresholds (fallback to neutral defaults)
        self.cal = calibration or config.MOTOR_DEFAULTS

    # ------------------------------------------------------------
    @staticmethod
    def _count(fired: np.ndarray, idx: np.ndarray) -> int:
        if idx is None or idx.size == 0 or fired is None or fired.size == 0:
            return 0
        # `fired` holds neuron indices; count membership in the group
        return int(np.isin(fired, idx, assume_unique=False).sum())

    def update(self, fired):
        self.window.append({k: self._count(fired, idx) for k, idx in self._idx.items()})

    def _rate(self, key: str) -> float:
        if not self.window:
            return 0.0
        return float(np.mean([c.get(key, 0) for c in self.window]))

    # ------------------------------------------------------------
    def decode(self) -> dict:
        """Return the high-level locomotion command (calibrated)."""
        fwd = self._rate("forward_L") + self._rate("forward_R")
        bwd = self._rate("backward_L") + self._rate("backward_R")
        steer_l = self._rate("steer_L")
        steer_r = self._rate("steer_R")
        esc = self._rate("escape_L") + self._rate("escape_R")

        c = self.cal
        forward = float(np.clip((fwd - c["fwd_base"]) / c["fwd_scale"], 0.0, 1.0))
        reverse = float(np.clip((bwd - c["bwd_base"]) / c["bwd_scale"], 0.0, 1.0))
        turn = float(np.tanh(c["turn_gain"] * (steer_r - steer_l) / c["turn_scale"]))
        escape = bool(esc > c["escape_thresh"])

        return {"forward": forward, "reverse": reverse, "turn": turn, "escape": escape}
