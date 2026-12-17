"""Central configuration for the digital fly project.

All timings and paths are defined here so the rest of the code stays clean.
"""
from __future__ import annotations
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
# The repository root is derived from this file so a clone can live anywhere.
# DIGITALFLY_ROOT overrides the repository root; FLY_DATA overrides the
# connectome data directory (the same variable the flybrain package uses).
PROJECT_ROOT = Path(
    os.environ.get("DIGITALFLY_ROOT", Path(__file__).resolve().parents[1])
)
DATA_DIR = PROJECT_ROOT / "data"
_fly_data = os.environ.get("FLY_DATA")
_local_flybrain = DATA_DIR / "flybrain"
if _fly_data:
    _env_flybrain = Path(_fly_data)
    # Honour a valid custom FLY_DATA, but do not let a stale user-level
    # variable (for example after moving/deleting the original checkout) hide
    # usable data inside this checkout.
    if (_env_flybrain / "brain.npz").exists() or not (_local_flybrain / "brain.npz").exists():
        FLYBRAIN_DATA = _env_flybrain
    else:
        FLYBRAIN_DATA = _local_flybrain
else:
    FLYBRAIN_DATA = _local_flybrain
FLYGYM_DATA = DATA_DIR / "flygym"
LOGS_DIR = PROJECT_ROOT / "logs"
RECORDINGS_DIR = PROJECT_ROOT / "recordings"
STATE_DIR = PROJECT_ROOT / "state"
SRC_DIR = PROJECT_ROOT / "src"

FLY_ID = "BlueFly-001"
STATE_FILE = STATE_DIR / "fly_state.json"

# ---------------------------------------------------------------- clocks
# MaleCNS brain time step (50 Hz) -> one brain step = 20 ms
BRAIN_DT = 0.020
BRAIN_HZ = 1.0 / BRAIN_DT

# MuJoCo physics time step
PHYSICS_DT = 0.0001
# how many physics steps per single brain step
PHYSICS_STEPS_PER_BRAIN = int(round(BRAIN_DT / PHYSICS_DT))  # = 200

# ---------------------------------------------------------------- brain
NEURON_COUNT = 166_700
CONNECTOME_EDGES = 25_582_938
BRAIN_DEVICE = "cuda"

# Descending motor groups: these are the names flybrain itself exposes in
# `brain.groups` (a curated interface - do NOT hand-roll cell-type lookups).
# Each has an _L and _R cohort.
DESCENDING_GROUPS = [
    "forward",   # forward locomotion
    "backward",  # backward walking
    "steer",     # turning (left/right)
    "escape",    # escape / takeoff
    "punch",     # foreleg punch
    "kick",      # hindleg kick
]

# visual feature-detector populations used as the sensory interface
SENSORY_CELL_TYPES = ["LC4", "LPLC2", "LPLC1", "LC10a"]

# ---------------------------------------------------------------- decoding
# firing-rate integration window (brain steps)
RATE_WINDOW_STEPS = 5           # 5 * 20 ms = 100 ms

# Motor decoder defaults. These are PLACEHOLDERS; real values come from the
# Step 3B calibration experiment (state/motor_calibration.json).
MOTOR_DEFAULTS = {
    "fwd_base": 0.0,        # baseline forward-group firing (from Step 2.5)
    "fwd_scale": 5.0,
    "bwd_base": 0.0,
    "bwd_scale": 5.0,
    "turn_gain": 1.5,
    "turn_scale": 5.0,
    "escape_thresh": 5.0,
}
# Frozen calibration ASSET (versioned, git-tracked). NOT runtime state.
# Moved out of state/ on 2026-09-22: state/ means "variable, disposable,
# recoverable at runtime"; a frozen decoder's calibration is neither.
CALIBRATION_DIR = PROJECT_ROOT / "config" / "calibration"
MOTOR_CALIBRATION_FILE = CALIBRATION_DIR / "motor_calibration.json"


def load_motor_calibration() -> dict:
    """Load the frozen motor calibration as a FLAT dict (motor.py contract).

    Accepts both the flat legacy shape and the versioned schema with a nested
    `calibration` block. Falls back to MOTOR_DEFAULTS if missing/corrupt.
    """
    import json
    p = MOTOR_CALIBRATION_FILE
    if not p.exists():
        return dict(MOTOR_DEFAULTS)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return dict(MOTOR_DEFAULTS)
    if isinstance(raw, dict) and "calibration" in raw and isinstance(raw["calibration"], dict):
        return dict(raw["calibration"])
    return dict(raw)

# escape is an EVENT, not a continuous value (LC4 saturates at drive=1).
# FSM primitive timing (seconds of simulated time).
ESCAPE_BURST_S = 0.30       # duration of the escape motor burst
ESCAPE_RECOVERY_S = 1.00    # refractory period before another escape can fire

# ---------------------------------------------------------------- body mapping
# high-level command -> HybridTurningController 2-value descending signal
TURN_DESCENDING_GAIN = 0.8     # differential drive per unit turn
ESCAPE_DESCENDING_BOOST = 0.7  # V1 escape = speed burst (NOT flight)

# ---------------------------------------------------------------- persistence
STATE_SAVE_EVERY_SIM_SECONDS = 10.0

# ---------------------------------------------------------------- logging
CSV_HZ = 10.0
NEURAL_SUMMARY_HZ = 5.0

# ---------------------------------------------------------------- safety
RAM_SAFETY_GB = 14.5            # warn threshold for total system memory use
