"""VIS-1B -- MuJoCo wiring for the replay model (headless-capable).

Provides the model-building and camera/renderer setup the replay core needs.
Kept separate from replay_model.py so the core stays free of scene construction.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "tests") not in sys.path:
    sys.path.insert(0, str(REPO / "tests"))


def build_replay_sim():
    """Build the canonical arena + fly, exactly as production does.

    Delegates to the verbatim production setup so the compiled model is
    identical to the one the recording was made against.
    """
    import vis0b_shared_setup as S
    S.assert_frozen_assets()
    sim, ctrl, fly = S.build_world()
    return sim, fly


def make_renderer(sim, width=640, height=480):
    """Create an offscreen MuJoCo renderer bound to the sim's model."""
    import mujoco
    model = getattr(sim, "mj_model", None) or getattr(sim, "_mj_model")
    renderer = mujoco.Renderer(model, height=height, width=width)
    return renderer


def make_follow_camera(model, distance=2.2, azimuth=90.0, elevation=-20.0):
    """A camera that will be aimed at the fly each frame by the player."""
    import mujoco
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def aim_camera_at_fly(camera, data, body_id):
    """Point the follow camera at a body (typically the thorax)."""
    import mujoco
    camera.lookat[:] = data.xpos[body_id]
