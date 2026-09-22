"""Retinal feature extraction - world -> retina only.

CAUSAL BOUNDARY (frozen by design decision):
    This module reads ONLY the ommatidia readout. It NEVER reads MuJoCo world
    position, azimuth, or target size. All geometry comes from the retina itself.

Per eye, from the raw ommatidia luminance we compute:
    dark_evidence[i]      = max(0, baseline[i] - luminance[i])   (target = dark)
    contrast_score        = aggregated dark evidence (normalised [0,1])
    object_area           = count of ommatidia above a dark threshold
    local_eccentricity    = (dark-blob column centroid) - fovea_col_eye
    appearance_change_score = temporal increase of dark evidence

SEMANTICS (6A1b): `appearance_change_score` is an APPEARANCE/ONSET-change gate —
it responds to a dark object appearing/changing, and saturates at 1 for a static
target. It is NOT a generic motion/optic-flow estimator; sustained-motion /
looming sensitivity belongs to the separate LC4/LPLC2 encoder (Step 6A2).

Position (local_eccentricity) is used ONLY to DISTRIBUTE salience into L/R
channels. It never multiplies into the salience magnitude, so a small target at
the field edge is not encoded as a "stronger" stimulus.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class EyeFeatures:
    dark_evidence: np.ndarray          # (n_ommatidia,) clipped dark evidence
    contrast_score: float              # [0,1] summed dark evidence, normalised
    object_area: int                   # # ommatidia with dark evidence > thresh
    local_eccentricity: float          # centroid col - fovea col (px, signed)
    appearance_change_score: float     # [0,1] from temporal dark-evidence increase
    # SEMANTICS (6A1b): this is an APPEARANCE/ONSET-change quantity, not a true
    # motion estimator. It saturates at 1 for a static target, because the first
    # frame in which the target appears is itself a large one-shot increase over
    # the empty-scene baseline. Named accordingly; the value is unchanged.


class RetinalFeatureExtractor:
    """Stateful: holds baseline + previous dark evidence for appearance change."""

    def __init__(self, centroids: np.ndarray, fovea_col_L: float, fovea_col_R: float,
                 dark_thresh: float = 0.15, contrast_norm: float = 6.0,
                 motion_floor: float = 5e-3, motion_norm: float = 0.05):
        # centroids: (n_ommatidia, 2) -> (row, col); we use col
        self.cols = np.asarray(centroids, dtype=np.float64)[:, 1]
        self.fovea_col = [float(fovea_col_L), float(fovea_col_R)]
        self.dark_thresh = float(dark_thresh)
        self.contrast_norm = float(contrast_norm)
        # NOTE: motion_floor / motion_norm are the historical parameter names for
        # the appearance/onset change detector; kept as-is (numerics frozen).
        self.motion_floor = float(motion_floor)
        self.motion_norm = float(motion_norm)
        self.baseline = None               # (2, n_ommatidia)
        self.prev_evidence = None          # (2, n_ommatidia)

    # ---------------------------------------------------------------- baseline
    def set_baseline(self, luminance: np.ndarray):
        """luminance: (2, n_ommatidia). Baseline = empty/neutral scene."""
        self.baseline = np.asarray(luminance, dtype=np.float64).copy()
        self.prev_evidence = np.zeros_like(self.baseline)

    # ---------------------------------------------------------------- per frame
    def step(self, luminance: np.ndarray) -> dict:
        """luminance: (2, n_ommatidia). Returns per-eye EyeFeatures + diagnostics."""
        lum = np.asarray(luminance, dtype=np.float64)
        if self.baseline is None:
            raise RuntimeError("set_baseline() must be called before step()")

        evidence = np.clip(self.baseline - lum, 0.0, None)     # (2, n_ommatidia)

        feats = []
        for e in range(2):
            ev = evidence[e]
            contrast = float(np.clip(ev.sum() / self.contrast_norm, 0.0, 1.0))
            area = int((ev > self.dark_thresh).sum())
            # centroid only over clearly-dark ommatidia
            m = ev > self.dark_thresh
            if m.sum() > 0:
                ecc = float((ev[m] * self.cols[m]).sum() / ev[m].sum() - self.fovea_col[e])
            else:
                ecc = 0.0
            # appearance/onset change: positive temporal increase, above noise floor.
            # (historical name: motion; semantics = appearance/onset change, NOT a
            #  true sustained-motion estimator)
            inc = np.clip(ev - self.prev_evidence[e] - self.motion_floor, 0.0, None)
            appearance = float(np.clip(inc.sum() / self.motion_norm, 0.0, 1.0))
            feats.append(EyeFeatures(ev, contrast, area, ecc, appearance))

        self.prev_evidence = evidence
        return {"eyes": feats}
