"""VIS-1B -- pure replay model (no GUI, no mj_step).

Definition (VIS-1):

    RecordedRunReader -> recorded qpos/qvel -> set MuJoCo state -> mj_forward
    -> derive render pose

READ-ONLY w.r.t. the recording. The brain is never re-executed, and mj_step()
is NEVER called: physics time does not advance. mj_forward() only recomputes
derived quantities (body transforms, geom positions) from the pose we set.

The primary index is the integer brain_tick. sim_time is a display field only.
Seek jumps directly to an arbitrary tick; it does not replay forward to get
there.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import mujoco  # noqa: E402


class ReplayModelError(RuntimeError):
    pass


class ReplayModel:
    """Reconstruct body pose for recorded ticks.

    Parameters
    ----------
    reader_run:
        A `telemetry.reader.RecordedRun` (already `complete`).
    sim:
        A built FlyGym `Simulation` whose model defines the joint order. Built
        once by the caller; the replay model only sets state on it.
    fly_name:
        Fly name used by the recording (production uses "my_fly").

    The class deliberately does NOT import Brain / Simulation-building code and
    does NOT open `state/**`.
    """

    def __init__(self, reader_run, sim, fly_name: str = "my_fly"):
        self.run = reader_run
        self.sim = sim
        self.fly_name = fly_name
        self.model = getattr(sim, "mj_model", None) or getattr(sim, "_mj_model")
        self.data = sim.mj_data
        if self.model is None:
            raise ReplayModelError("could not reach the MuJoCo model")

        body = reader_run.body()
        self.ticks = np.asarray(body.ticks, dtype=np.int64)
        if self.ticks.ndim != 1 or self.ticks.size == 0:
            raise ReplayModelError("recording has no ticks")
        if np.any(np.diff(self.ticks) <= 0):
            raise ReplayModelError("brain_tick must strictly increase")

        self._JA = np.asarray(body.column("joint_angles"))
        self._JV = np.asarray(body.column("joint_velocities"))
        self._TP = np.asarray(body.column("thorax_position"))
        self._TQ = np.asarray(body.column("thorax_quaternion"))
        self.sim_time = np.asarray(body.column("sim_time"))
        self.behavior_state = None
        try:
            self.behavior_state = np.asarray(
                reader_run.decoder().column("behavior_state"))
        except Exception:
            pass
        self._behavior_armed = np.asarray(body.column("behavior_armed"))

        # index by tick
        self._index = {int(t): i for i, t in enumerate(self.ticks)}

        nq_act = self._JA.shape[1]
        if nq_act + 7 != self.model.nq:
            raise ReplayModelError(
                f"joint_angles width {nq_act} + free joint (7) != nq "
                f"{self.model.nq}")

    # -- introspection -------------------------------------------------------

    def __len__(self):
        return len(self.ticks)

    @property
    def first_tick(self):
        return int(self.ticks[0])

    @property
    def last_tick(self):
        return int(self.ticks[-1])

    def has_tick(self, tick: int) -> bool:
        return int(tick) in self._index

    # -- core: set state + forward (NO STEP) ---------------------------------

    def _qpos_from_row(self, i: int) -> np.ndarray:
        qpos = np.empty(self.model.nq, dtype=np.float64)
        qpos[0:3] = self._TP[i]
        qpos[3:7] = self._TQ[i]
        qpos[7:7 + self._JA.shape[1]] = self._JA[i]
        return qpos

    def _qvel_from_row(self, i: int) -> np.ndarray:
        qvel = np.zeros(self.model.nv, dtype=np.float64)
        # free-joint root velocity is not recorded; left at zero (pose-only).
        qvel[6:6 + self._JV.shape[1]] = self._JV[i]
        return qvel

    def pose_at(self, tick: int) -> dict:
        """Set state to the recorded tick and run mj_forward. Return derived pose.

        This is the ONLY place MuJoCo is advanced, and it is mj_forward() only.
        """
        tick = int(tick)
        if tick not in self._index:
            raise ReplayModelError(f"tick {tick} not in recording")
        i = self._index[tick]
        self.data.qpos[:] = self._qpos_from_row(i)
        self.data.qvel[:] = self._qvel_from_row(i)
        mujoco.mj_forward(self.model, self.data)
        return {
            "brain_tick": tick,
            "sim_time": float(self.sim_time[i]),
            "body_positions": np.asarray(self.sim.get_body_positions(self.fly_name)),
            "body_rotations": np.asarray(self.sim.get_body_rotations(self.fly_name)),
            "behavior_state": (None if self.behavior_state is None
                               else str(self.behavior_state[i])),
        }

    def recorded_pose(self, tick: int) -> dict:
        """The recorded ground truth for this tick (for validation only)."""
        i = self._index[int(tick)]
        return {
            "brain_tick": int(tick),
            "body_positions": np.asarray(self.run.body().column("body_positions"))[i],
            "body_rotations": np.asarray(self.run.body().column("body_rotations"))[i],
        }

    # -- render --------------------------------------------------------------

    def render_at(self, tick: int, renderer, camera) -> np.ndarray:
        """Reconstruct pose at `tick` and render one frame. No mj_step."""
        self.pose_at(tick)
        renderer.update_scene(self.data, camera=camera)
        return renderer.render()
