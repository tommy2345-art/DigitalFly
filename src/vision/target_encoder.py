"""Target (LC10a) encoder - retina -> stimulus_strength -> injection_v.

This is an APPEARANCE-DRIVEN SMALL-TARGET ENCODER (V1). Its core information is:
    contrast evidence  x  small-object gate  x  appearance/change gate
It is NOT a generic motion detector; sustained-motion / looming expansion is
handled by the separate LC4/LPLC2 encoder (Step 6A2).

THREE-LEVEL VARIABLE SEPARATION (do not collapse):
    retinal measurement  (dark evidence, area, eccentricity, appearance change)
        -> stimulus_strength in [0,1]      (per eye)
        -> explicit transfer
        -> injection_v in [0,0.8]          (per LC10a channel)

v1 transfer is deliberately trivial:  injection_v = 0.8 * stimulus_strength
(0.8 is the top of the validated non-ceiling working range from 5.6A.1).

SALIENCE:
    salience_eye = contrast_score * small_object_gate(area) * appearance_change_score
Position (eccentricity) does NOT enter salience. It only shifts how the total
salience is DISTRIBUTED between the left and right steering channels, so a
target crossing the centreline changes allocation smoothly (no step).

small_object_gate is piecewise-linear (NOT a hard threshold) so injection does
not jump when area crosses a boundary.

PROVENANCE (6A1b-3, semantic only; numerics unchanged):
    motion_term_semantics = "appearance/onset-driven; not a true motion estimator"
"""
from __future__ import annotations

import numpy as np


class TargetEncoder:
    def __init__(self, injection_cap: float = 0.8,
                 gate_too_small: int = 1, gate_full_lo: int = 4,
                 gate_full_hi: int = 40, gate_too_large: int = 200,
                 lateral_sharpness: float = 1.0):
        self.injection_cap = float(injection_cap)
        self.g_too_small = int(gate_too_small)
        self.g_full_lo = int(gate_full_lo)
        self.g_full_hi = int(gate_full_hi)
        self.g_too_large = int(gate_too_large)
        self.lateral_sharpness = float(lateral_sharpness)

    # ---------------------------------------------------------------- gate
    def small_object_gate(self, area: int) -> float:
        a = area
        if a <= self.g_too_small:
            return 0.0
        if a < self.g_full_lo:
            return (a - self.g_too_small) / (self.g_full_lo - self.g_too_small)
        if a <= self.g_full_hi:
            return 1.0
        if a < self.g_too_large:
            return (self.g_too_large - a) / (self.g_too_large - self.g_full_hi)
        return 0.0

    # ---------------------------------------------------------------- encode
    def step(self, features: dict) -> dict:
        eyes = features["eyes"]
        salience = []
        ecc = []
        for e in eyes:
            g = self.small_object_gate(e.object_area)
            s = float(np.clip(e.contrast_score * g * e.appearance_change_score, 0.0, 1.0))
            salience.append(s)
            ecc.append(e.local_eccentricity)

        S_L, S_R = salience[0], salience[1]     # eye0 = left, eye1 = right

        # ALLOCATION (position -> channels only; never into magnitude).
        # Established empirically (step6a1_optical_calibration):
        #   eye0 (LEFT)  covers az in [-10, +63]  (its fovea faces fly-left)
        #   eye1 (RIGHT) covers az in [-63, +10]  (its fovea faces fly-right)
        #   az = 0 (fly front) is seen by BOTH eyes (balanced binocular).
        # Therefore the eye that SEES the target tells you which half it is in:
        #   only eye0 sees it -> target is on the fly's LEFT
        #   only eye1 sees it -> target is on the fly's RIGHT
        #   both see it       -> target is near the centreline
        # This is a position->channel allocation only; it does NOT scale magnitude.
        total = S_L + S_R
        # leftness in [-1,+1] from the balance of lateral evidence (smooth)
        if total > 1e-9:
            leftness = float((S_L - S_R) / total)
        else:
            leftness = 0.0
        bias = 0.5 * (1.0 + leftness)          # [0,1], 0.5 = balanced
        stim_L = float(np.clip(total * bias, 0.0, 1.0))
        stim_R = float(np.clip(total * (1.0 - bias), 0.0, 1.0))

        inj_L = self.injection_cap * stim_L
        inj_R = self.injection_cap * stim_R

        return {
            "salience_L": S_L, "salience_R": S_R,
            "total_evidence": total,
            "lateral_evidence": S_L - S_R,    # + = left, - = right
            "leftness": leftness, "bias": bias,
            "stimulus_strength_L": stim_L, "stimulus_strength_R": stim_R,
            "injection_v_L": inj_L, "injection_v_R": inj_R,
        }
