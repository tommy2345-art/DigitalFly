"""6B0 probe: can ONE sim host both vision eyes AND the locomotion controller?"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(r"D:\DigitalFly")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
import config
from flygym import Simulation
from flygym.compose import FlatGroundWorld
from flygym.anatomy import ContactBodiesPreset
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import (
    HybridTurningController, LocomotionAction, PreprogrammedSteps, make_locomotion_fly)
from vision_world import luminance

FLY = "my_fly"
fly = make_locomotion_fly(name=FLY, add_adhesion=True, colorize=True)
fly.add_vision()
world = FlatGroundWorld()
world.add_fly(fly, [0, 0, 0.8], Rotation3D("quat", [1, 0, 0, 0]),
              bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
              add_ground_contact_sensors=False)
import mujoco
world.mjcf_root.worldbody.add_geom(name="target", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                   size=[0.1], pos=[0.45, 0.35, 0.8],
                                   rgba=[0, 0, 0, 1], group=0, contype=0, conaffinity=0)
sim = Simulation(world, timestep=config.PHYSICS_DT)
sim.reset(); sim.warmup()
print("built ok. has eyes:", FLY in getattr(sim, "_intern_eye_camera_ids_by_fly", {}))
om = np.asarray(sim.get_ommatidia_readouts(FLY))
print("ommatidia shape:", om.shape, "| luminance range:", luminance(om).min(), luminance(om).max())
# step a bit and confirm vision changes as the body moves
dof_order = fly.get_actuated_jointdofs_order("position")
ps = PreprogrammedSteps()
ctrl = HybridTurningController(timestep=config.PHYSICS_DT, preprogrammed_steps=ps, output_dof_order=dof_order)
act = LocomotionAction(joint_angles=ps.default_pose_by_dof_order(dof_order), adhesion_onoff=np.ones(6, dtype=bool))
from flygym_demo.complex_terrain import apply_locomotion_action, HybridControllerObservation
apply_locomotion_action(sim, FLY, act)
for i in range(200):
    if i % 10 == 0:
        obs = HybridControllerObservation.from_sim(sim, FLY)
        act = ctrl.step(np.array([0.5, 0.0]), obs)
    apply_locomotion_action(sim, FLY, act); sim.step()
bp = np.asarray(sim.get_body_positions(FLY))
print("after 200 steps sim.time=", sim.time, "thorax pos sample:", bp[len(bp)//2][:3])
print("PROBE OK")
