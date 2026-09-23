"""Per-run metadata for telemetry recordings (VIS-0b.2).

Separated from TelemetrySnapshot on purpose:

    RunMetadata      -- once per run      (this module)
    TelemetrySnapshot -- once per brain tick
    TelemetryRecorder -- persistence
    RecordedRunReader -- reconstruction

RunMetadata carries everything that is true for the whole run and therefore must
NOT be repeated in every tick: Git provenance, the unreconstructible MaleCNS data
hashes, cadences, population definitions and their member hashes, id-space
definitions, scenario, and the schema version.

This module performs no simulation access. It READS files (config, brain.npz) to
compute provenance -- which is setup-layer work, not per-tick work. That is the
correct place for it: the snapshot must never open a file.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Version of the on-disk telemetry format. Bump on any breaking change to the
#: chunk layout, manifest fields, or snapshot semantics.
SCHEMA_VERSION = "telemetry-1.0"

#: Default chunk size, in brain ticks. An IMPLEMENTATION PARAMETER, not a
#: scientific model parameter: it is recorded in the manifest so a reader can
#: stitch chunks, but changing it changes nothing about the recorded science.
DEFAULT_CHUNK_BRAIN_TICKS = 1000


# ---------------------------------------------------------------------------
# Hashing helpers -- algorithms stated explicitly, never implied
# ---------------------------------------------------------------------------

def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Streaming SHA256 of a file's raw bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_rows(indices) -> str:
    """SHA256 of a row-index list.

    Algorithm: sha256 over the C-contiguous int64 little-endian byte view of the
    ascending-sorted indices. Sorting makes the hash order-independent, so a
    cohort identified by a set yields a stable hash.
    """
    arr = np.asarray(sorted(int(i) for i in indices), dtype="<i8")
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _git(*args: str, cwd: Optional[Path] = None) -> Optional[str]:
    try:
        out = subprocess.run(["git", *args], cwd=str(cwd) if cwd else None,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Population definition (static, per run)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PopulationDefinition:
    """Static definition of one population cohort, resolved once per run."""

    name: str
    source_role: str
    selector: str
    selection_source: str
    member_id_space: str
    member_count: int
    member_indices: list          # ascending row indices
    member_indices_sha256: str
    excluded_from: list = field(default_factory=list)

    def __post_init__(self):
        if self.member_count <= 0:
            raise ValueError(f"unresolved cohort {self.name!r}")
        if self.member_count != len(self.member_indices):
            raise ValueError(
                f"{self.name!r}: member_count={self.member_count} but "
                f"{len(self.member_indices)} indices")
        if len(self.member_indices_sha256) != 64:
            raise ValueError(f"{self.name!r}: member_indices_sha256 must be 64 hex chars")

    def to_json(self) -> dict:
        d = asdict(self)
        d["member_indices"] = [int(i) for i in self.member_indices]
        return _json_safe(d)


# ---------------------------------------------------------------------------
# Run metadata
# ---------------------------------------------------------------------------

@dataclass
class RunMetadata:
    """Everything true for the whole run. Written once, at start of recording."""

    run_id: str
    scenario: str
    seed: int
    mode: str                     # OVERVIEW | FULL_BRAIN

    # Git provenance -- full object ids, short forms are display-only.
    runtime_base_tag_name: str
    runtime_base_tag_object_full: Optional[str]
    runtime_base_commit_full: Optional[str]
    visualization_commit_full: Optional[str]

    # Unreconstructible data provenance. `data/flybrain/` is gitignored and
    # cannot be rebuilt from the repository, so these matter more than any
    # source commit: two identical commits can point at different connectome
    # data. Both are REQUIRED -- a run without them is not reproducible.
    brain_npz_path: str
    brain_npz_sha256: str
    brain_npz_size: int
    weights_npz_path: str
    weights_npz_sha256: str
    weights_npz_size: int

    # Neuron id-space definitions.
    fired_event_id_space: str
    array_row_index_range: list
    ids_dtype: str
    ids_shape: list
    ids_sha256: str

    # Cadences. Recorded as the RELATION inputs, not a baked controller count.
    brain_dt: float
    physics_dt: float
    decimation: int
    physics_steps_per_brain_tick: int
    controller_steps_per_brain_tick: int

    # Frozen config asset hashes.
    config_hashes: dict = field(default_factory=dict)

    # Populations.
    population_definitions: dict = field(default_factory=dict)

    # Environment pins.
    python_version: str = ""
    platform_info: str = ""
    package_versions: dict = field(default_factory=dict)

    # Policy and format.
    state_source_policy: str = ""
    schema_version: str = SCHEMA_VERSION
    #: Physical on-disk encoding version, versioned INDEPENDENTLY of the logical
    #: schema. "1.0" = homogeneous NPZ columns only (d416abe). "1.1" adds
    #: explicit flat/offset encoding for schema-declared ragged fields
    #: (FULL_BRAIN fired events). A reader must branch on this.
    storage_format_version: str = "1.1"
    chunk_brain_ticks: int = DEFAULT_CHUNK_BRAIN_TICKS

    # Populated at finalise.
    status: str = "recording"
    chunk_count: dict = field(default_factory=dict)
    chunk_index_sha256: dict = field(default_factory=dict)
    first_tick: Optional[int] = None
    last_tick: Optional[int] = None
    ticks_recorded: int = 0

    def to_json(self) -> dict:
        d = asdict(self)
        d["population_definitions"] = {
            k: (v.to_json() if isinstance(v, PopulationDefinition) else v)
            for k, v in self.population_definitions.items()}
        return _json_safe(d)

    def write(self, path: Path) -> None:
        """Atomically write manifest.json."""
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)


def _json_safe(obj):
    """Recursively convert numpy scalars/arrays to JSON-native Python types.

    A snapshot or metadata object may legitimately carry numpy scalars
    (np.int64, np.float64, np.bool_) or ndarrays. json.dump cannot serialise
    those and would otherwise leak an opaque TypeError from deep inside the
    encoder. This makes the manifest writer robust to that, deterministically.
    """
    import numpy as _np
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, _np.bool_):
        return bool(obj)
    if isinstance(obj, _np.integer):
        return int(obj)
    if isinstance(obj, _np.floating):
        return float(obj)
    if isinstance(obj, _np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    return obj


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def package_versions() -> dict:
    out = {}
    for name in ("numpy", "scipy", "mujoco", "flygym", "flybrain", "cupy"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            out[name] = None
    return out


def hash_config_dir(config_dir: Path) -> dict:
    """SHA256 of every frozen config asset, keyed by path relative to config_dir."""
    out = {}
    if not config_dir.is_dir():
        return out
    for p in sorted(config_dir.rglob("*.json")):
        out[str(p.relative_to(config_dir)).replace("\\", "/")] = sha256_file(p)
    return out


def resolve_populations_from_connectome(brain_npz: Path, expectations: dict,
                                        steering_cfg: Optional[Path] = None) -> dict:
    """Resolve every population cohort against the real connectome.

    expectations maps population name -> PopulationSpec (from telemetry.schema).
    Rows come from exact predicates, or from the frozen steering config for the
    decoder readout cohorts.

    Raises on any mismatch: an unresolved cohort must fail loudly as
    TELEMETRY_SETUP_FAIL rather than start a run with a placeholder.
    """
    from .schema import FIRED_EVENT_ID_SPACE

    d = np.load(brain_npz, allow_pickle=True)
    ct, sd = d["cell_type"], d["side"]

    steering = None
    if steering_cfg is not None and Path(steering_cfg).is_file():
        steering = json.load(open(steering_cfg, encoding="utf-8"))

    out = {}
    for name, spec in expectations.items():
        if name.startswith("steering_population_"):
            if steering is None:
                raise ValueError(
                    f"TELEMETRY_SETUP_FAIL: {name} needs steering config, none given")
            key = "left_cells" if name.endswith("_L") else "right_cells"
            rows = [int(r) for r in steering[key]]
            nkey = "n_left" if name.endswith("_L") else "n_right"
            expected = int(steering.get(nkey, len(rows)))
            if len(rows) != expected:
                raise ValueError(
                    f"TELEMETRY_SETUP_FAIL: {name} resolved {len(rows)} members "
                    f"but the frozen config declares {expected}")
        else:
            rows = [int(r) for r in np.flatnonzero((ct == spec.cell_type)
                                                   & (sd == spec.side))]
            if not rows:
                raise ValueError(
                    f"TELEMETRY_SETUP_FAIL: {name} resolved to zero members "
                    f"(cell_type={spec.cell_type!r} side={spec.side!r})")

        if len(rows) != spec.member_count:
            raise ValueError(
                f"TELEMETRY_SETUP_FAIL: {name} resolved {len(rows)} members, "
                f"schema expectation is {spec.member_count}")

        rows = sorted(rows)
        digest = sha256_rows(rows)
        if spec.member_indices_sha256 and digest != spec.member_indices_sha256:
            raise ValueError(
                f"TELEMETRY_SETUP_FAIL: {name} member hash mismatch: "
                f"resolved {digest[:16]} vs expected "
                f"{spec.member_indices_sha256[:16]}")

        out[name] = PopulationDefinition(
            name=name, source_role=spec.source_role,
            selector=f"cell_type == {spec.cell_type!r} AND side == {spec.side!r}",
            selection_source=spec.selection_source,
            member_id_space=FIRED_EVENT_ID_SPACE,
            member_count=len(rows), member_indices=rows,
            member_indices_sha256=digest,
            excluded_from=list(spec.excluded_from))
    return out


def build_run_metadata(
    run_id: str,
    scenario: str,
    seed: int,
    mode: str,
    data_dir: Path,
    config_dir: Path,
    repo_root: Path,
    chunk_brain_ticks: int = DEFAULT_CHUNK_BRAIN_TICKS,
) -> RunMetadata:
    """Assemble RunMetadata from the real environment.

    Reads config/ and brain.npz/weights.npz to compute provenance. This is setup
    work, performed once, outside the tick loop.
    """
    from .schema import (STATE_SOURCE_POLICY, FIRED_EVENT_ID_SPACE,
                         ARRAY_ROW_INDEX_RANGE, IDS_DTYPE, IDS_SHAPE,
                         POPULATION_PROVENANCE)

    brain_npz = Path(data_dir) / "brain.npz"
    weights_npz = Path(data_dir) / "weights.npz"

    ids = np.load(brain_npz, allow_pickle=True)["ids"]
    ids_hash = hashlib.sha256(np.ascontiguousarray(ids).tobytes()).hexdigest()

    import config as _cfg  # noqa: PLC0415  (runtime config module)

    # NOTE: decimation is a property of the frozen steering decoder config, NOT
    # of src/config.py. Sourcing it from the wrong place would silently record a
    # controller count that never ran.
    dec_cfg = json.loads(
        (Path(config_dir) / "steering_decoder_v2.json")
        .read_text(encoding="utf-8").replace("\r", ""))
    phys_per_tick = int(round(_cfg.BRAIN_DT / _cfg.PHYSICS_DT))
    decim = int(dec_cfg["decimation"])
    ctrl_steps = len(range(0, phys_per_tick, decim))

    steering_cfg = Path(config_dir) / "steering_population_v2.json"

    md = RunMetadata(
        run_id=run_id,
        scenario=scenario,
        seed=seed,
        mode=mode,
        runtime_base_tag_name="digitalfly-v1.0",
        runtime_base_tag_object_full=_git("rev-parse", "digitalfly-v1.0", cwd=repo_root),
        runtime_base_commit_full=_git("rev-parse", "digitalfly-v1.0^{}", cwd=repo_root),
        visualization_commit_full=_git("rev-parse", "HEAD", cwd=repo_root),
        brain_npz_path=str(brain_npz),
        brain_npz_sha256=sha256_file(brain_npz),
        brain_npz_size=brain_npz.stat().st_size,
        weights_npz_path=str(weights_npz),
        weights_npz_sha256=sha256_file(weights_npz),
        weights_npz_size=weights_npz.stat().st_size,
        fired_event_id_space=FIRED_EVENT_ID_SPACE,
        array_row_index_range=list(ARRAY_ROW_INDEX_RANGE),
        ids_dtype=IDS_DTYPE,
        ids_shape=list(IDS_SHAPE),
        ids_sha256=ids_hash,
        brain_dt=float(_cfg.BRAIN_DT),
        physics_dt=float(_cfg.PHYSICS_DT),
        decimation=decim,
        physics_steps_per_brain_tick=phys_per_tick,
        controller_steps_per_brain_tick=ctrl_steps,
        config_hashes=hash_config_dir(Path(config_dir)),
        python_version=platform.python_version(),
        platform_info=f"{platform.system()} {platform.release()} {platform.machine()}",
        package_versions=package_versions(),
        state_source_policy=STATE_SOURCE_POLICY,
        chunk_brain_ticks=chunk_brain_ticks,
    )
    md.population_definitions = resolve_populations_from_connectome(
        brain_npz, POPULATION_PROVENANCE, steering_cfg)
    return md
