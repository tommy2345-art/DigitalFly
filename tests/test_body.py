"""Body-only test: compose NeuroMechFly, add to FlatGroundWorld, step physics."""
import time
import numpy as np

from flygym.compose import NeuroMechFly, FlatGroundWorld, KinematicPosePreset
from flygym.anatomy import AxisOrder, JointPreset, Skeleton, ActuatedDOFPreset, ContactBodiesPreset
from flygym.utils.math import Rotation3D
from flygym.simulation import Simulation

print("composing fly ...")
fly = NeuroMechFly(name="my_fly")
skeleton = Skeleton(joint_preset=JointPreset.ALL_BIOLOGICAL, axis_order=AxisOrder.ROLL_PITCH_YAW)
neutral_pose = KinematicPosePreset.NEUTRAL

joints = fly.add_joints(skeleton, neutral_pose=neutral_pose)
actuated = skeleton.get_actuated_dofs_from_preset(ActuatedDOFPreset.LEGS_ACTIVE_ONLY)
actuators = fly.add_actuators(actuated, actuator_type="position", neutral_input=neutral_pose, kp=50)
fly.colorize()

print(f"joints={len(joints)} actuators={len(actuators)}")

print("composing world ...")
world = FlatGroundWorld()
spawn_pos = [0, 0, 0.7]
spawn_rot = Rotation3D(format="quat", values=[1, 0, 0, 0])
world.add_fly(fly, spawn_pos, spawn_rot,
              bodysegs_with_ground_contact=ContactBodiesPreset.LEGS_THORAX_ABDOMEN_HEAD)

print("building simulation ...")
sim = Simulation(world, timestep=1e-4)
sim.warmup()

N = 2000
t0 = time.perf_counter()
ok = True
for i in range(N):
    try:
        sim.step()
    except Exception as e:
        print("step error at", i, ":", e)
        ok = False
        break
elapsed = time.perf_counter() - t0

print(f"stepped {N} physics steps in {elapsed:.3f} s")
print(f"=> {elapsed/N*1e6:.1f} us/physics-step")
print(f"=> 200 steps (=1 brain tick of 20ms) = {elapsed/N*200*1000:.2f} ms")
print(f"=> physics speed vs realtime: {(N*1e-4)/elapsed:.2f}x")
print("body-only:", "PASS" if ok else "FAIL")

try:
    bp = np.asarray(sim.get_body_positions("my_fly"))
    print("body positions shape:", bp.shape)
    ja = np.asarray(sim.get_joint_angles("my_fly"))
    print("joint angles shape:", ja.shape)
    print("fly z-height (should be ~0.7):", float(bp[..., 2].max()) if bp.size else "n/a")
except Exception as e:
    print("signal read err:", e)
