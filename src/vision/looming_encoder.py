"""Looming (LC4 / LPLC2) encoder - retina -> expansion -> loom_strength -> injection_v.

SEPARATE from the LC10a target encoder. Looming is an "area is GROWING" detector;
object SIZE alone does not trigger it (receding carries a large area yet expansion
is 0). This is the LC4/LPLC2 feature-detector property.

THREE-LEVEL VARIABLE SEPARATION (do not collapse):
    retinal measurement  (per-eye dark area A(t))
        -> expansion_rate in [0,inf) s^-1
        -> loom_strength in [0,1]
        -> injection_v in [0,0.8]

V1 transfer is low-parameter (two data-calibrated constants):
    relative_growth(t) = max(0, A(t)-A(t-1)) / max(A(t-1), A_floor)
    expansion_rate(t)  = relative_growth(t) / vision_dt          [s^-1]
    loom_strength      = clip( (expansion_rate - R0) / (R_hi - R0), 0, 1 )
    injection_v        = 0.8 * loom_strength
No sigmoid slope, no learned weights, no temporal smoothing / confirmation (V1).

Calibrated constants come from step6a2b1 (calibration seeds 1000-1002):
    A_floor = 2.115      (background apparent-area noise p99.5)
    R0      = 0.0000     (max[p99.5 static, p99.5 receding+] expansion rate)
    R_hi    = 38.5621    (median rapid-trial peak expansion rate)

KNOWN V1 PROPERTY (documented, not patched): an abrupt appearance onset gives a
single high tick (A_prev ~ 0 -> large dA), then zero. The frozen escape readout
does NOT false-trigger on it (6A2b-2/3/4 all 0/3), so no confirmation mechanism
is added in V1.
"""
from __future__ import annotations

import numpy as np


class LoomingEncoder:
    def __init__(self, a_floor: float, r0: float, r_hi: float,
                 vision_dt: float = 0.020, injection_cap: float = 0.8):
        self.a_floor = float(a_floor)
        self.r0 = float(r0)
        self.r_hi = float(r_hi)
        self.vision_dt = float(vision_dt)
        self.injection_cap = float(injection_cap)
        self.prev_area = None      # per-eye last A(t)

    def reset(self):
        self.prev_area = None

    def step(self, area_per_eye) -> dict:
        """area_per_eye: length-2 sequence of dark areas [A_L, A_R] for this frame.

        Returns per-eye expansion_rate, loom_strength, injection_v.
        First frame after reset: expansion = 0 (no previous).
        """
        a = np.asarray(area_per_eye, dtype=np.float64)
        if self.prev_area is None:
            rates = np.zeros(2)
        else:
            d = np.clip(a - self.prev_area, 0.0, None)
            rel = d / np.maximum(self.prev_area, self.a_floor)
            rates = rel / self.vision_dt
        self.prev_area = a.copy()

        loom = np.clip((rates - self.r0) / (self.r_hi - self.r0), 0.0, 1.0)
        inj = self.injection_cap * loom
        return {
            "expansion_rate_L": float(rates[0]), "expansion_rate_R": float(rates[1]),
            "loom_strength_L": float(loom[0]), "loom_strength_R": float(loom[1]),
            "injection_v_L": float(inj[0]), "injection_v_R": float(inj[1]),
        }
