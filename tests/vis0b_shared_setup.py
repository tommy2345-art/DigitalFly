"""Shared production-tick setup, extracted from step6c_final_holdout.py.

WHY THIS EXISTS
---------------
tests/step6c_final_holdout.py is NOT import-safe: importing it executes a module
level gate preamble that re-verifies the already-consumed hold-out registry and
ABORTS (SystemExit) with "BAD". It must never be imported by anything that is not
that test itself.

Rather than modify the frozen V1 test (forbidden) or re-declare constants by
hand (drift-prone), this module extracts the exact setup needed to run the
production tick: the same imports, the same constants read from the same frozen
config, and the same `build_world` / `make_fx_enc` / `lum` helpers, copied
verbatim.

Everything here is a faithful copy. If step6c changes, this must change with it.
A drift check compares the frozen config hashes at runtime.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import config  # noqa: E402
from flygym import Simulation  # noqa: E402
from flygym.compose import FlatGroundWorld  # noqa: E402
from flygym.anatomy import ContactBodiesPreset  # noqa: E402
from flygym.utils.math import Rotation3D  # noqa: E402
from flygym_demo.complex_terrain import (  # noqa: E402
    HybridTurningController, PreprogrammedSteps,
    apply_locomotion_action, HybridControllerObservation, make_locomotion_fly)
from vision.retinal_features import RetinalFeatureExtractor  # noqa: E402
from vision.target_encoder import TargetEncoder  # noqa: E402
from vision.looming_encoder import LoomingEncoder  # noqa: E402
from brain import Brain  # noqa: E402
from motor import MotorDecoder  # noqa: E402
from steering_v2 import V2SteeringDecoder  # noqa: E402
from body_multirate import MultiRateBody  # noqa: E402
from behavior_runtime import BehaviorRuntime, load_runtime_config  # noqa: E402

FLY = "my_fly"
VEC = json.loads((ROOT / "config" / "vision_encoder_v1.json").read_text(encoding="utf-8"))
RT_CFG = load_runtime_config()
POP = json.loads((ROOT / "config" / "steering_population_v2.json").read_text(encoding="utf-8"))
DEC = json.loads((ROOT / "config" / "steering_decoder_v2.json")
                 .read_text(encoding="utf-8").replace("\r", ""))
CAL = config.load_motor_calibration()
FEAT = VEC["features"]
GATE = VEC["target_encoder"]["small_object_gate"]
TE = VEC["target_encoder"]
ENV = TE["operating_envelope"]
ENV_MIN = float(ENV["total_evidence"]["nominal_min"])
ENV_MAX = float(ENV["total_evidence"]["nominal_max"])
CENTROIDS = config.LOGS_DIR / "step6a0" / "ommatidia_centroids.npy"

BRAIN_DT = config.BRAIN_DT
DECIM = int(DEC["decimation"])
PHYS_PER_TICK = int(round(BRAIN_DT / config.PHYSICS_DT))
FALL_Z = 0.2
FALL_SUSTAIN_TICKS = 20

FROZEN = {
    "vision_encoder_v1.json": "0826c75e0b5d9f6c",
    "steering_decoder_v2.json": "ccf56fac1798fa8b",
    "behavior_runtime_v1.1.json": "60ebbecfeab23b04",
    "calibration/motor_calibration.json": "87623ce2a7e70132",
}


def sha16(rel):
    import hashlib
    return hashlib.sha256((ROOT / "config" / rel).read_bytes()).hexdigest()[:16]


def _finite(x):
    a = np.asarray(x, dtype=np.float64)
    return bool(np.isfinite(a).all())


def make_fx_enc():
    fx = RetinalFeatureExtractor(
        np.load(CENTROIDS), VEC["retina"]["fovea_col_L"], VEC["retina"]["fovea_col_R"],
        dark_thresh=FEAT["dark_thresh"], contrast_norm=FEAT["contrast_norm"],
        motion_floor=FEAT["motion_floor"], motion_norm=FEAT["motion_norm"])
    enc = TargetEncoder(
        injection_cap=TE["injection_cap"], gate_too_small=GATE["too_small"],
        gate_full_lo=GATE["full_lo"], gate_full_hi=GATE["full_hi"],
        gate_too_large=GATE["too_large"], lateral_sharpness=TE["lateral_sharpness"])
    return fx, enc


def make_loom_encoder():
    _lcfg = VEC["looming_encoder"]
    return LoomingEncoder(
        a_floor=float(_lcfg["area_floor"]),
        r0=float(_lcfg["expansion_rate_noise_floor_R0"]),
        r_hi=float(_lcfg["rapid_reference_rate_R_hi"]),
        vision_dt=BRAIN_DT, injection_cap=float(_lcfg["injection_v_cap"]))


def lum(sim):
    return np.asarray(sim.get_ommatidia_readouts(FLY), dtype=np.float64).sum(axis=-1)


def build_world():
    fly = make_locomotion_fly(name=FLY, add_adhesion=True, colorize=True)
    fly.add_vision()
    world = FlatGroundWorld()
    world.add_fly(fly, [0, 0, 0.8], Rotation3D("quat", [1, 0, 0, 0]),
                  bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
                  add_ground_contact_sensors=False)
    sim = Simulation(world, timestep=config.PHYSICS_DT)
    sim.reset()
    sim.warmup()
    ctrl = HybridTurningController(
        timestep=config.PHYSICS_DT, preprogrammed_steps=PreprogrammedSteps(),
        output_dof_order=fly.get_actuated_jointdofs_order("position"))
    return sim, ctrl, fly


def build_agents(seed):
    """Construct the full per-run agent stack exactly as run_seed() does."""
    sim, ctrl, fly = build_world()
    brain = Brain(seed=seed)
    motor = MotorDecoder(brain, calibration=CAL)
    dec = V2SteeringDecoder(brain, motor, POP, DEC)
    rt = BehaviorRuntime(RT_CFG)
    fx, enc = make_fx_enc()
    loom = make_loom_encoder()
    return dict(sim=sim, ctrl=ctrl, fly=fly, brain=brain, motor=motor,
                dec=dec, rt=rt, fx=fx, enc=enc, loom=loom)


def assert_frozen_assets():
    """Verify the frozen config hashes match, as step6c's G1 does."""
    bad = []
    for rel, prefix in FROZEN.items():
        got = sha16(rel)
        if not got.startswith(prefix):
            bad.append(f"{rel}: {got} != {prefix}")
    if bad:
        raise RuntimeError("FROZEN_ASSET_INTEGRITY_FAIL: " + "; ".join(bad))
    return True


def capture_snapshots(seed: int, active_seconds: float):
    """Run the production tick with the recorder OFF and return the snapshot list.

    Each element is the same immutable TelemetrySnapshot object a live ON run
    would hand to the recorder. Used by G1 to serialise independently.
    """
    import vis0b_production_adapter as adapter
    sink = []
    adapter.run_for_telemetry_equivalence(
        seed=seed, active_seconds=active_seconds,
        recorder=None, snapshot_sink=sink)
    return sink


def build_test_metadata(run_id: str, scenario: str, mode: str = "FULL_BRAIN",
                        chunk_brain_ticks: int = 1000):
    """Build RunMetadata with real frozen-config provenance for a test run."""
    import telemetry as tel
    return tel.build_run_metadata(
        run_id=run_id, scenario=scenario, seed=1000, mode=mode,
        data_dir=ROOT / "data" / "flybrain",
        config_dir=ROOT / "config", repo_root=ROOT,
        chunk_brain_ticks=chunk_brain_ticks)
