"""Multi-rate body: HybridTurningController decoupled from physics timestep.

KEY PRINCIPLE (from review):
    physics_dt is FIXED at 0.1 ms (the validated Step 4 reference condition).
    control_dt = decimation * physics_dt.
    The controller is created with timestep=control_dt, so its CPG integrates
    the CORRECT internal time. It is called once every `decimation` physics
    steps; the resulting joint targets are HELD (zero-order hold) across the
    intermediate physics steps.

    The WRONG way (which slows the CPG's internal clock by Nx) would be to call
    the controller every N steps while still constructing it with
    timestep=physics_dt.

decimation = 1 reproduces the official loop exactly.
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


class MultiRateBody:
    def __init__(self, name: str = "my_fly", decimation: int = 1,
                 spawn_pos=None):
        assert decimation >= 1
        self.name = name
        self.decimation = int(decimation)

        self.physics_dt = config.PHYSICS_DT
        self.control_dt = self.decimation * self.physics_dt

        self.fly = make_locomotion_fly(name=name, add_adhesion=True, colorize=True)
        world = FlatGroundWorld()
        pos = spawn_pos if spawn_pos is not None else [0, 0, 0.8]
        world.add_fly(
            self.fly, pos, Rotation3D("quat", [1, 0, 0, 0]),
            bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
            add_ground_contact_sensors=False,
        )
        self.world = world
        self.sim = Simulation(world, timestep=self.physics_dt)

        self.dof_order = self.fly.get_actuated_jointdofs_order("position")
        self.preprogrammed_steps = PreprogrammedSteps()
        # controller integrates on the CONTROL clock, not the physics clock
        self.controller = HybridTurningController(
            timestep=self.control_dt,
            preprogrammed_steps=self.preprogrammed_steps,
            output_dof_order=self.dof_order,
        )
        self.thorax_idx = self.fly.get_bodysegs_order().index(BodySegment("c_thorax"))

        self._current_action = None
        self._phys_step = 0

        init = LocomotionAction(
            joint_angles=self.preprogrammed_steps.default_pose_by_dof_order(self.dof_order),
            adhesion_onoff=np.ones(6, dtype=bool),
        )
        apply_locomotion_action(self.sim, self.name, init)
        self.reset()

    # ---------------------------------------------------------------- reset
    def reset(self, seed: int = 0):
        self.sim.reset()
        self.controller.reset(seed=seed)
        self._phys_step = 0
        self._current_action = LocomotionAction(
            joint_angles=self.preprogrammed_steps.default_pose_by_dof_order(self.dof_order),
            adhesion_onoff=np.ones(6, dtype=bool),
        )

    # ---------------------------------------------------------------- step
    def step_with_descending(self, descending: np.ndarray, timing: dict | None = None):
        """Advance ONE physics step.

        The controller runs only when phys_step % decimation == 0; otherwise the
        previous LocomotionAction is re-applied unchanged (zero-order hold).
        """
        import time
        if self._phys_step % self.decimation == 0:
            t0 = time.perf_counter()
            obs = HybridControllerObservation.from_sim(self.sim, self.name)
            t1 = time.perf_counter()
            self._current_action = self.controller.step(
                np.asarray(descending, dtype=float), obs)
            t2 = time.perf_counter()
            if timing is not None:
                timing["observation"].append((t1 - t0) * 1e6)
                timing["controller"].append((t2 - t1) * 1e6)

        t3 = time.perf_counter()
        apply_locomotion_action(self.sim, self.name, self._current_action)
        self.sim.step()
        t4 = time.perf_counter()
        if timing is not None:
            timing["apply_physics"].append((t4 - t3) * 1e6)

        self._phys_step += 1

    def step_command(self, command: dict, steps: int = 1):
        d = self._command_to_descending(command)
        for _ in range(steps):
            self.step_with_descending(d)

    # ---------------------------------------------------------------- CPG state
    def cpg_diagnostics(self) -> dict:
        """Snapshot the CPG internal state at the current control step."""
        cpg = self.controller.cpg_network
        phases = np.asarray(getattr(cpg, "curr_phases"))
        mags = np.asarray(getattr(cpg, "curr_magnitudes"))
        return {
            "phase_LF": float(phases[0]), "phase_LM": float(phases[1]),
            "phase_LH": float(phases[2]), "phase_RF": float(phases[3]),
            "phase_RM": float(phases[4]), "phase_RH": float(phases[5]),
            "mag_LF": float(mags[0]), "mag_LM": float(mags[1]),
            "mag_LH": float(mags[2]), "mag_RF": float(mags[3]),
            "mag_RM": float(mags[4]), "mag_RH": float(mags[5]),
        }

    def adhesion(self) -> list:
        if self._current_action is None or self._current_action.adhesion_onoff is None:
            return [False] * 6
        return [bool(x) for x in self._current_action.adhesion_onoff]

    # ---------------------------------------------------------------- sensing
    def get_thorax(self) -> np.ndarray:
        return np.asarray(self.sim.get_body_positions(self.name))[self.thorax_idx]

    def read_state(self) -> dict:
        bp = np.asarray(self.sim.get_body_positions(self.name))
        return {"position": bp[self.thorax_idx].copy(), "body_positions": bp}

    def read_yaw(self) -> float:
        """Thorax yaw (rad) from the body quaternion (w,x,y,z)."""
        q = np.asarray(self.sim.get_body_rotations(self.name))[self.thorax_idx]
        w, x, y, z = q
        # yaw (Z rotation) from quaternion
        return float(np.arctan2(2.0 * (w * z + x * y),
                                1.0 - 2.0 * (y * y + z * z)))

    @property
    def time(self):
        return self.sim.time

    # ---------------------------------------------------------------- mapping
    @staticmethod
    def _command_to_descending(command: dict | None) -> np.ndarray:
        """Map high-level command to the 2-value descending signal.

        IDENTICAL to body.py (locked; do not change during Step 5.5).
        """
        if not command:
            return np.array([0.0, 0.0])
        fwd = float(command.get("forward", 0.0))
        rev = float(command.get("reverse", 0.0))
        turn = float(command.get("turn", 0.0))
        esc = bool(command.get("escape", False))

        base = fwd - rev
        bias = 0.0
        if base > 0 or turn != 0 or esc:
            bias = 0.5
        elif base < 0:
            bias = -0.5
        left = bias + base
        right = bias + base
        left -= turn * config.TURN_DESCENDING_GAIN
        right += turn * config.TURN_DESCENDING_GAIN
        if esc:
            left += config.ESCAPE_DESCENDING_BOOST
            right += config.ESCAPE_DESCENDING_BOOST
        left = float(np.clip(left, -1.5, 1.5))
        right = float(np.clip(right, -1.5, 1.5))
        return np.array([left, right])
