"""Steering decoder V2 - population readout -> turn command.

Replaces the single-cell DNa02 steering path with an equal-weight mean firing
rate over the frozen 6-cell L/R-matched population (200 ms rolling window).

    delta_pop   = rate_R - rate_L              [Hz/neuron]
    delta_corr  = delta_pop - baseline_delta   (per-instance)
    effective   = 0 if |delta_corr| <= dz else sign(d)*(|d|-dz)   (soft threshold)
    turn        = clip(gain * effective, -turn_max, +turn_max)

Forward / backward / escape channels are UNCHANGED (still from MotorDecoder).
DNa02 anchor is logged separately, never used for the turn command.
"""
from __future__ import annotations

from collections import deque

import numpy as np

import config
from cell_exclusion import is_excluded  # noqa: F401  (documents exact-match policy)


def _cfg_dead_zone(cfg: dict) -> float:
    """Accept both config shapes:
      legacy: cfg['dead_zone']['chosen']
      frozen: cfg['dead_zone']['value']  (or flat scalar)
    """
    dz = cfg["dead_zone"]
    if isinstance(dz, dict):
        if "value" in dz:
            return dz["value"]
        if "chosen" in dz:
            return dz["chosen"]
        raise KeyError("dead_zone dict must contain 'value' or 'chosen'")
    return dz


def _cfg_gain(cfg: dict) -> float:
    """Accept both config shapes:
      legacy: cfg['gain']['g0_theoretical']
      frozen: cfg['gain'] as a scalar (or cfg['gain']['g0_theoretical'])
    """
    g = cfg["gain"]
    if isinstance(g, dict):
        if "g0_theoretical" in g:
            return g["g0_theoretical"]
        if "value" in g:
            return g["value"]
        raise KeyError("gain dict must contain 'g0_theoretical' or 'value'")
    return g


class SteeringPopulation:
    """Rolling-window firing-rate readout of a matched L/R cell population."""

    def __init__(self, brain, left_cells, right_cells, window_ticks: int, anchor_L=None, anchor_R=None):
        self.brain = brain
        self.L = np.asarray(left_cells, dtype=np.int64)
        self.R = np.asarray(right_cells, dtype=np.int64)
        self.nL = max(1, len(self.L))
        self.nR = max(1, len(self.R))
        self.window_ticks = int(window_ticks)
        self.win = deque(maxlen=self.window_ticks)
        # separate spike trains for the DNa02 anchor (for logging only)
        self.anchor_L = set(int(x) for x in (anchor_L if anchor_L is not None else []))
        self.anchor_R = set(int(x) for x in (anchor_R if anchor_R is not None else []))
        self.anchor_win = deque(maxlen=self.window_ticks)

    def update(self, fired):
        if fired is None or len(fired) == 0:
            self.win.append((0.0, 0.0))
            self.anchor_win.append((0.0, 0.0))
            return
        cL = float(np.isin(fired, self.L).sum())
        cR = float(np.isin(fired, self.R).sum())
        self.win.append((cL, cR))
        aL = float(sum(1 for x in fired if int(x) in self.anchor_L))
        aR = float(sum(1 for x in fired if int(x) in self.anchor_R))
        self.anchor_win.append((aL, aR))

    # --- rates in Hz/neuron over the rolling window
    def rates(self):
        if not self.win:
            return 0.0, 0.0
        T = self.window_ticks * config.BRAIN_DT
        cL = np.mean([c[0] for c in self.win])
        cR = np.mean([c[1] for c in self.win])
        # mean spikes per tick -> spikes/s per neuron: (c / n) / BRAIN_DT
        rL = (cL / self.nL) / config.BRAIN_DT
        rR = (cR / self.nR) / config.BRAIN_DT
        return float(rL), float(rR)

    def anchor_rates(self):
        if not self.anchor_win:
            return 0.0, 0.0
        T = self.window_ticks * config.BRAIN_DT
        aL = np.mean([c[0] for c in self.anchor_win]) / T
        aR = np.mean([c[1] for c in self.anchor_win]) / T
        return float(aL), float(aR)

    @staticmethod
    def delta(rL, rR):
        return rR - rL


class V2SteeringDecoder:
    """Wraps SteeringPopulation + baseline/dead-zone/gain, plus reuse of the
    standard forward/backward/escape decoder."""

    def __init__(self, brain, motor_decoder, pop_cfg, decoder_cfg):
        self.motor = motor_decoder
        self.pop = SteeringPopulation(
            brain,
            pop_cfg["left_cells"], pop_cfg["right_cells"],
            decoder_cfg.get("window_ticks", 10),
            anchor_L=pop_cfg.get("anchor_steer_L"), anchor_R=pop_cfg.get("anchor_steer_R"),
        )
        self.warmup_ticks = int(decoder_cfg.get("warmup_ticks", int(10 / config.BRAIN_DT)))
        self.dz = float(_cfg_dead_zone(decoder_cfg))
        self.gain = float(_cfg_gain(decoder_cfg))
        self.turn_max = float(decoder_cfg["turn_max"])
        self._warm = deque()
        self.baseline_delta = None
        self._t = 0

    def update(self, fired):
        self.motor.update(fired)
        self.pop.update(fired)
        rL, rR = self.pop.rates()
        d = rR - rL
        if self._t < self.warmup_ticks:
            self._warm.append(d)
        self._t += 1

    def finalize_baseline(self):
        self.baseline_delta = float(np.median(self._warm)) if self._warm else 0.0
        return self.baseline_delta

    def decode(self):
        base = self.motor.decode()
        rL, rR = self.pop.rates()
        d_raw = rR - rL
        b = self.baseline_delta if self.baseline_delta is not None else 0.0
        d_corr = d_raw - b
        if abs(d_corr) <= self.dz:
            eff = 0.0
        else:
            eff = np.sign(d_corr) * (abs(d_corr) - self.dz)
        turn = float(np.clip(self.gain * eff, -self.turn_max, self.turn_max))
        base["turn"] = turn
        aL, aR = self.pop.anchor_rates()
        base["_diag"] = {"rateL": rL, "rateR": rR, "delta_pop": d_raw,
                         "baseline": b, "delta_corr": d_corr, "effective": eff,
                         "anchor_L": aL, "anchor_R": aR}
        return base

