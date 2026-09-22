"""Sensors: convert the simulated world/body state into MaleCNS stimulation.

Two levels (see plan V0 / V1):
  V0 - direct injection into named visual feature-detector populations
       (LC4 / LPLC2 / LPLC1 / LC10a). Used for neural calibration.
  V1 - full compound-eye (ommatidia) drive via fly.add_vision(). Later phase.

Phase 1 calibrates at the V0 level so a stimulus error is distinguishable from
a brain-propagation error.
"""
from __future__ import annotations

import numpy as np

import config


class SensorEncoder:
    def __init__(self, brain):
        self.brain = brain
        # sensory neuron index arrays keyed by "CT_SIDE" (e.g. "LC4_L")
        self.idx = brain.sensory

    # ---------------------------------------------------------------- vision
    def visual_injection(self, cell_type: str, side: str, intensity: float):
        """Return an (idx, amount) injection for a visual population.

        cell_type: one of config.SENSORY_CELL_TYPES (e.g. 'LC4')
        side:      'L' or 'R'
        intensity: stimulation amount (units depend on flybrain; 0 disables)
        """
        idx = self.idx.get(f"{cell_type}_{side}")
        if idx is None or len(idx) == 0:
            return None
        return (idx, float(intensity))

    # ---------------------------------------------------------------- touch
    def touch_injection(self, contact: dict, gain: float = 0.5):
        """Map left/right/front collision flags to sensory stimulation.

        NOTE: mechanosensory populations are not yet wired; this is a
        placeholder that reuses the slow-loom population so the pathway can be
        exercised. Replace with dedicated touch cells when available.
        """
        out = []
        for side in ("L", "R"):
            if contact.get(side, False):
                inj = self.visual_injection("LPLC2", side, gain)
                if inj:
                    out.append(inj)
        return out

    # ---------------------------------------------------------------- world
    def from_state(self, state: dict):
        """Build a full injection list for one brain step from a world state dict.

        Expected state keys (all optional):
            looming : {'L': intensity, 'R': intensity}   -> LC4
            target  : {'L': intensity, 'R': intensity}   -> LC10a
            motion  : {'L': intensity, 'R': intensity}   -> LPLC2
            contact : {'L': bool, 'R': bool, 'front': bool}
        """
        injections = []
        for key, cell in (("looming", "LC4"), ("target", "LC10a"), ("motion", "LPLC2")):
            if key in state:
                for side, val in state[key].items():
                    if val > 0:
                        inj = self.visual_injection(cell, side, val)
                        if inj:
                            injections.append(inj)
        if "contact" in state:
            injections.extend(self.touch_injection(state["contact"]))
        return injections
