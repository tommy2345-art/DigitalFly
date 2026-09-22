"""Step 6A0 helper - build a vision-enabled flat-ground sim with a target object.

NO MaleCNS, NO decoder, NO behavior tuning. This is purely the WORLD -> RETINA
interface. Reused by step6a0_vision_smoke.py and step6a0_positioning.py.

Coordinate convention (fly spawns at SPAWN, quat identity => faces world +X):
    +x  = fly FORWARD
    +y  = fly LEFT   (right-handed frame, z up)
    -y  = fly RIGHT
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config  # noqa: E402

from flygym.compose import NeuroMechFly, FlatGroundWorld, KinematicPosePreset  # noqa: E402
from flygym.anatomy import (  # noqa: E402
    AxisOrder, JointPreset, Skeleton, ActuatedDOFPreset, ContactBodiesPreset)
from flygym.utils.math import Rotation3D  # noqa: E402
from flygym.simulation import Simulation  # noqa: E402

FLY = "my_fly"
SPAWN = [0.0, 0.0, 0.7]


def build_vision_sim(target_pos=None, target_size=0.03, target_rgb=(0.0, 0.0, 0.0),
                     spawn=SPAWN, spawn_yaw=0.0):
    """Compose a fly + flat ground + optional sphere target, with eye vision on.

    target_pos: world (x,y,z) of a dark sphere, or None for an empty scene.
    spawn_yaw : yaw rotation of the fly about z (rad); default faces +x.
    """
    fly = NeuroMechFly(name=FLY)
    skeleton = Skeleton(joint_preset=JointPreset.ALL_BIOLOGICAL,
                        axis_order=AxisOrder.ROLL_PITCH_YAW)
    neutral = KinematicPosePreset.NEUTRAL
    fly.add_joints(skeleton, neutral_pose=neutral)
    actuated = skeleton.get_actuated_dofs_from_preset(ActuatedDOFPreset.LEGS_ACTIVE_ONLY)
    fly.add_actuators(actuated, actuator_type="position", neutral_input=neutral, kp=50)
    fly.colorize()
    fly.add_vision()                      # <-- REQUIRED for eye cameras to exist

    world = FlatGroundWorld()
    half = spawn_yaw / 2.0
    quat = [np.cos(half), 0.0, 0.0, np.sin(half)]  # yaw about z
    world.add_fly(fly, spawn, Rotation3D("quat", quat),
                  bodysegs_with_ground_contact=ContactBodiesPreset.LEGS_THORAX_ABDOMEN_HEAD)

    if target_pos is not None:
        import mujoco
        body = world.mjcf_root.worldbody
        body.add_geom(name="target", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                      size=[target_size], pos=list(target_pos),
                      rgba=[target_rgb[0], target_rgb[1], target_rgb[2], 1.0],
                      group=0, contype=0, conaffinity=0)

    sim = Simulation(world, timestep=1e-4)
    sim.reset()
    sim.warmup()
    return sim, fly, world


def eye_camera_ids(sim):
    return np.asarray(sim._intern_eye_camera_ids_by_fly[FLY], dtype=np.int32)


def read_ommatidia(sim):
    """(2, n_ommatidia, 2) float32, first dim = [left_eye, right_eye] (per FlyGym docs)."""
    return np.asarray(sim.get_ommatidia_readouts(FLY))


def luminance(om):
    """Collapse the pale/yellow channel pair into a single per-ommatidium intensity.

    Each ommatidium is EITHER pale OR yellow, so exactly one channel is non-zero.
    luminance = sum over the 2 channels -> shape (n_cameras, n_ommatidia).
    """
    return np.asarray(om, dtype=np.float64).sum(axis=-1)
