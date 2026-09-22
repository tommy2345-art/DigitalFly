"""Body: NeuroMechFly walking body driven by the FlyGym hybrid turning controller.

The controller takes a TWO-VALUE descending signal:
    descending = [left_drive, right_drive]
      [ +1,  +1]  -> forward
      [ -1,  -1]  -> backward
      [1.2, 0.4]  -> turn left   (left CPG gain higher)
      [0.4, 1.2]  -> turn right  (right CPG gain higher)

This is the natural landing point for the MaleCNS descending groups, so the
brain can drive it directly:
    forward  group -> both drives up
    backward group -> both drives negative
    steer_L  group -> left drive up (turn left)
    steer_R  group -> right drive up (turn right)
    escape   group -> short high-gain burst (accel + sharp turn), NOT flight

IMPORTANT (V1 scope): FlyGym 2.1 ships the walking/locomotion body. There is no
wing-powered takeoff. `escape` is therefore defined as a fast turn + speed
burst, not flight.
"""
from __future__ import annotations

import numpy as np

from flygym import Simulation
from flygym.compose import FlatGroundWorld
from flygym.anatomy import BodySegment, ContactBodiesPreset
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import (
    HybridTurningController,
    HybridControllerObservation,
    LocomotionAction,
    PreprogrammedSteps,
    apply_locomotion_action,
    make_locomotion_fly,
)

import config


class Body:
    def __init__(self, name: str = "my_fly", spawn_pos=None):
        self.name = name
        self.fly = make_locomotion_fly(name=name, add_adhesion=True, colorize=True)

        world = FlatGroundWorld()
        pos = spawn_pos if spawn_pos is not None else [0, 0, 0.8]
        world.add_fly(
            self.fly,
            pos,
            Rotation3D("quat", [1, 0, 0, 0]),
            bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
            add_ground_contact_sensors=False,
        )
        self.world = world
        self.sim = Simulation(world, timestep=config.PHYSICS_DT)

        self.dof_order = self.fly.get_actuated_jointdofs_order("position")
        self.preprogrammed_steps = PreprogrammedSteps()
        self.controller = HybridTurningController(
            timestep=self.sim.timestep,
            preprogrammed_steps=self.preprogrammed_steps,
            output_dof_order=self.dof_order,
        )

        # index of the thorax body for position tracking
        self.thorax_idx = self.fly.get_bodysegs_order().index(BodySegment("c_thorax"))

        # put the fly in its default pose and settle
        init = LocomotionAction(
            joint_angles=self.preprogrammed_steps.default_pose_by_dof_order(self.dof_order),
            adhesion_onoff=np.ones(6, dtype=bool),
        )
        apply_locomotion_action(self.sim, self.name, init)
        self.reset()

    # ------------------------------------------------------------ control
    def reset(self, seed: int = 0):
        self.sim.reset()
        self.controller.reset(seed=seed)
        self._x0 = None

    def step_with_descending(self, descending: np.ndarray):
        """Advance ONE physics step with the given 2-value descending signal."""
        obs = HybridControllerObservation.from_sim(self.sim, self.name)
        action = self.controller.step(np.asarray(descending, dtype=float), obs)
        apply_locomotion_action(self.sim, self.name, action)
        self.sim.step()

    def step_command(self, command: dict, steps: int = None):
        """Advance a full brain tick worth of physics using a high-level command.

        command keys: forward, reverse, turn, escape (as produced by MotorDecoder).
        """
        d = self._command_to_descending(command)
        n = steps if steps is not None else config.PHYSICS_STEPS_PER_BRAIN
        for _ in range(n):
            self.step_with_descending(d)

    # ------------------------------------------------------------ mapping
    @staticmethod
    def _command_to_descending(command: dict | None) -> np.ndarray:
        """Map a high-level command to the controller's 2-value descending signal.

        This is the exact seam where the connectome meets the body.
        """
        if not command:
            return np.array([0.0, 0.0])
        fwd = float(command.get("forward", 0.0))
        rev = float(command.get("reverse", 0.0))
        turn = float(command.get("turn", 0.0))       # -1 left .. +1 right
        esc = bool(command.get("escape", False))

        base = fwd - rev                              # forward positive, reverse negative
        # neutral walking bias only when there is a nonzero locomotion command
        bias = 0.0
        if base > 0 or turn != 0 or esc:
            bias = 0.5                                # forward-walking baseline
        elif base < 0:
            bias = -0.5                               # reverse: negative baseline
        left = bias + base
        right = bias + base
        # turning: differential drive (right turn => right drive up)
        left -= turn * config.TURN_DESCENDING_GAIN
        right += turn * config.TURN_DESCENDING_GAIN

        if esc:
            # V1 escape = fast straight burst + sharp turn (not flight)
            left += config.ESCAPE_DESCENDING_BOOST
            right += config.ESCAPE_DESCENDING_BOOST

        left = float(np.clip(left, -1.5, 1.5))
        right = float(np.clip(right, -1.5, 1.5))
        return np.array([left, right])

    # ------------------------------------------------------------ sensing
    def read_state(self) -> dict:
        bp = np.asarray(self.sim.get_body_positions(self.name))
        thorax = bp[self.thorax_idx]
        if self._x0 is None:
            self._x0 = thorax.copy()
        return {
            "position": thorax.copy(),
            "displacement": thorax - self._x0,
            "height": float(thorax[2]),
            "body_positions": bp,
        }

    def get_thorax(self) -> np.ndarray:
        return np.asarray(self.sim.get_body_positions(self.name))[self.thorax_idx]

    @property
    def time(self):
        return self.sim.time
