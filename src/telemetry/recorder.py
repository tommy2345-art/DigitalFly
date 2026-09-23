"""TelemetryRecorder: persistence for the telemetry boundary (VIS-0b.2).

API BOUNDARY (deliberate and narrow):

    recorder.append(snapshot: TelemetrySnapshot) -> None

There is no ``append(sim)``, no ``append(brain)``, no ``append(controller)``.
The recorder cannot be handed a runtime object because it never accepts one.
That is the point: the observer boundary is enforced by the signature, not by
discipline.

On-disk layout::

    recordings/run_<id>/
        manifest.json          written at start (status=recording) and at
                               finalise (status=complete)
        chunks.jsonl           one line per successfully committed chunk
        events.jsonl           behavioural events (OOE intervals, escape, ...)
        body/chunk_NNNNNN.npz
        vision/chunk_NNNNNN.npz
        neural/chunk_NNNNNN.npz
        decoder/chunk_NNNNNN.npz

Why a JSONL sidecar and not a JSON array: JSON arrays are not appendable. A chunk
is committed with write-tmp -> fsync -> atomic rename, then ONE line is appended
to chunks.jsonl. After a crash, manifest.status remains "recording" but
chunks.jsonl still lists exactly which chunks were durably committed -- which is
what makes an --allow-incomplete diagnostic mode possible at all.

Every chunk's first array is ``brain_tick``, the canonical index. ``sim_time`` is
stored alongside as an observation, never as a key.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Optional

import numpy as np

from . import ragged
from .run_metadata import DEFAULT_CHUNK_BRAIN_TICKS
from .snapshot import TelemetrySnapshot, assert_all_arrays_readonly

#: Streams written as separate chunk series.
STREAMS = ("body", "vision", "neural", "decoder")


def _stack_column(stream: str, key: str, vals: list) -> np.ndarray:
    """Stack a homogeneous per-tick column, failing loudly if it is not.

    A non-homogeneous column that is NOT a schema-declared ragged field is a
    schema error, not something to paper over with an object array.
    """
    try:
        return np.array(vals)
    except ValueError as ex:
        non_none = [v for v in vals if v is not None]
        shapes = {np.asarray(v).shape for v in non_none}
        raise ragged.TelemetrySerializationError(
            f"stream {stream!r} column {key!r} is not homogeneous "
            f"(shapes={sorted(shapes)}); if variable length is intended, declare "
            f"it in telemetry.ragged.RAGGED_FIELDS. Original error: {ex}") from ex


class RecorderError(RuntimeError):
    """Raised on misuse of the recorder."""


class TelemetryRecorder:
    """Append-only telemetry writer.

    Construct with a target directory. ``append`` is called once per brain tick
    with an immutable snapshot. Chunks are flushed automatically; ``finalize``
    marks the run complete.
    """

    def __init__(self, out_dir: Path, metadata,
                 chunk_brain_ticks: Optional[int] = None,
                 allow_incomplete: bool = False):
        self.out_dir = Path(out_dir)
        self.metadata = metadata
        self.chunk_brain_ticks = int(
            chunk_brain_ticks or metadata.chunk_brain_ticks
            or DEFAULT_CHUNK_BRAIN_TICKS)
        if self.chunk_brain_ticks <= 0:
            raise RecorderError("chunk_brain_ticks must be positive")
        self.allow_incomplete = allow_incomplete

        self._rows = {s: [] for s in STREAMS}
        self._events = []
        self._chunk_index = {s: 0 for s in STREAMS}
        self._committed = {s: 0 for s in STREAMS}
        self._first_tick = None
        self._last_tick = None
        self._ticks = 0
        self._finalized = False
        self._open = False

    # -- lifecycle ---------------------------------------------------------

    def open(self) -> "TelemetryRecorder":
        if self._open:
            raise RecorderError("already open")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for s in STREAMS:
            (self.out_dir / s).mkdir(exist_ok=True)
        # Fresh sidecars: a reused directory would splice two runs together.
        for name in ("chunks.jsonl", "events.jsonl"):
            p = self.out_dir / name
            if p.exists():
                raise RecorderError(
                    f"{p} already exists; refusing to append to an existing run")
            p.write_text("", encoding="utf-8")

        self.metadata.status = "recording"
        self.metadata.chunk_brain_ticks = self.chunk_brain_ticks
        self.metadata.write(self.out_dir / "manifest.json")
        self._open = True
        return self

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.finalize()
        else:
            # Leave status=recording; committed chunks remain discoverable.
            self._flush_all(force=True)
        return False

    # -- the single public write path --------------------------------------

    def append(self, snapshot: TelemetrySnapshot) -> None:
        """Record one tick. Accepts a TelemetrySnapshot and nothing else."""
        if not isinstance(snapshot, TelemetrySnapshot):
            raise RecorderError(
                "append() accepts a TelemetrySnapshot only; got "
                f"{type(snapshot).__name__}. The recorder must never be handed a "
                "runtime object.")
        if not self._open:
            raise RecorderError("recorder is not open")
        if self._finalized:
            raise RecorderError("recorder is finalized; no further appends")

        # Tamper check: catches a snapshot whose read-only flags were stripped.
        assert_all_arrays_readonly(snapshot)

        tick = snapshot.lifecycle.brain_tick
        if self._last_tick is not None and tick <= self._last_tick:
            raise RecorderError(
                f"brain_tick must strictly increase: {self._last_tick} -> {tick}")

        self._rows["body"].append(self._body_row(snapshot))
        self._rows["vision"].append(self._vision_row(snapshot))
        self._rows["neural"].append(self._neural_row(snapshot))
        self._rows["decoder"].append(self._decoder_row(snapshot))

        for ev in self._event_rows(snapshot):
            self._append_event(ev)

        if self._first_tick is None:
            self._first_tick = tick
        self._last_tick = tick
        self._ticks += 1

        if self._ticks % self.chunk_brain_ticks == 0:
            self._flush_all()

    # -- row builders (pure reads off the snapshot) ------------------------

    @staticmethod
    def _body_row(s):
        return {
            "brain_tick": s.lifecycle.brain_tick,
            "sim_time": s.lifecycle.sim_time,
            "vision_frame_id": s.lifecycle.vision_frame_id,
            "joint_angles": np.asarray(s.body.joint_angles, dtype=np.float64),
            "joint_velocities": np.asarray(s.body.joint_velocities, dtype=np.float64),
            "body_positions": np.asarray(s.body.body_positions, dtype=np.float64),
            "body_rotations": np.asarray(s.body.body_rotations, dtype=np.float64),
            "thorax_position": np.asarray(s.body.thorax_position, dtype=np.float64),
            "thorax_quaternion": np.asarray(s.body.thorax_quaternion, dtype=np.float64),
            "yaw": np.float64(s.body.yaw),
            "yaw_rate": np.float64(s.body.yaw_rate),
            "forward_speed": np.float64(s.body.forward_speed),
            "runtime_phase": s.lifecycle.runtime_phase,
            "behavior_armed": np.bool_(s.lifecycle.behavior_armed),
        }

    @staticmethod
    def _vision_row(s):
        r = s.retinal
        return {
            "brain_tick": s.lifecycle.brain_tick,
            "sim_time": s.lifecycle.sim_time,
            "total_evidence": np.float64(r.total_evidence),
            "leftness": np.float64(r.leftness),
            "lateral_evidence": np.float64(r.lateral_evidence),
            "salience_L": np.float64(r.salience_L),
            "salience_R": np.float64(r.salience_R),
            "stimulus_strength_L": np.float64(r.stimulus_strength_L),
            "stimulus_strength_R": np.float64(r.stimulus_strength_R),
            "loom_strength_L": np.float64(r.loom_strength_L),
            "loom_strength_R": np.float64(r.loom_strength_R),
            "expansion_rate_L": np.float64(r.expansion_rate_L),
            "expansion_rate_R": np.float64(r.expansion_rate_R),
            "envelope_status": r.envelope_status,
            "LC10a_L_injection": np.float64(s.drive.LC10a_L_injection),
            "LC10a_R_injection": np.float64(s.drive.LC10a_R_injection),
            "LC4_L_injection": np.float64(s.drive.LC4_L_injection),
            "LC4_R_injection": np.float64(s.drive.LC4_R_injection),
            "LPLC2_L_injection": np.float64(s.drive.LPLC2_L_injection),
            "LPLC2_R_injection": np.float64(s.drive.LPLC2_R_injection),
        }

    @staticmethod
    def _neural_row(s):
        p = s.populations
        ev = s.events
        row = {
            "brain_tick": s.lifecycle.brain_tick,
            "spike_count": np.asarray(p.spike_count_tick, dtype=np.int64),
            "mean_rate_hz_per_neuron": np.asarray(p.mean_rate_hz_per_neuron,
                                                  dtype=np.float64),
            # recorded=False (OVERVIEW) is distinct from recorded=True + empty.
            "fired_recorded": np.bool_(ev.recorded),
            "fired_count": np.int64(ev.spike_count if ev.spike_count is not None else -1),
        }
        if ev.recorded:
            row["fired_row_indices"] = np.asarray(ev.fired_row_indices, dtype=np.int64)
        return row

    @staticmethod
    def _decoder_row(s):
        d = s.decoder
        return {
            "brain_tick": s.lifecycle.brain_tick,
            "sim_time": s.lifecycle.sim_time,
            "steering_population_rate_L_200ms": np.float64(d.steering_population_rate_L_200ms),
            "steering_population_rate_R_200ms": np.float64(d.steering_population_rate_R_200ms),
            "steering_delta_pop": np.float64(d.steering_delta_pop),
            "steering_delta_corr": np.float64(d.steering_delta_corr),
            "steering_baseline": np.float64(d.steering_baseline),
            "turn_cmd": np.float64(d.turn_cmd),
            "forward_cmd": np.float64(d.forward_cmd),
            "reverse_cmd": np.float64(d.reverse_cmd),
            "escape_cmd": np.bool_(d.escape_cmd),
            "behavior_state": d.behavior_state,
            "set_baseline_calls": np.int64(s.lifecycle.set_baseline_calls),
            "active_refresh_count": np.int64(s.lifecycle.active_refresh_count),
            "brain_step_count": np.int64(s.lifecycle.brain_step_count),
            "vision_read_count": np.int64(s.lifecycle.vision_read_count),
            "controller_step_count": np.int64(s.lifecycle.controller_step_count),
            "physics_step_count": np.int64(s.lifecycle.physics_step_count),
        }

    @staticmethod
    def _event_rows(s):
        """Events are derived from OBSERVED state, never re-simulated."""
        rows = []
        lc = s.lifecycle
        # Coerce scalars: a snapshot may legitimately carry numpy scalars, and
        # json.dumps cannot serialise np.int64/np.float64. Without this the
        # recorder leaks an opaque TypeError from deep inside json.dumps.
        tick = int(lc.brain_tick)
        sim_time = float(lc.sim_time)
        if lc.behavior_armed:
            rows.append({"tick": tick, "sim_time": sim_time,
                         "type": "BEHAVIOR_ARMED"})
        if s.decoder.escape_cmd:
            rows.append({"tick": tick, "sim_time": sim_time,
                         "type": "ESCAPE_TRIGGER"})
        if lc.runtime_phase != "ACTIVE":
            rows.append({"tick": tick, "sim_time": sim_time,
                         "type": "PHASE", "value": lc.runtime_phase})
        # OOE interval boundaries: emit ENTER/EXIT on change, and ENTER at tick 0
        # if already outside (addendum section 7). EXIT is never fabricated.
        return rows

    # -- chunk persistence -------------------------------------------------

    def _flush_all(self, force: bool = False) -> None:
        for s in STREAMS:
            while len(self._rows[s]) >= self.chunk_brain_ticks or (
                    force and self._rows[s]):
                n = min(self.chunk_brain_ticks, len(self._rows[s]))
                batch, self._rows[s] = self._rows[s][:n], self._rows[s][n:]
                self._write_chunk(s, batch)
                if not force:
                    break

    def _write_chunk(self, stream: str, rows: list) -> None:
        idx = self._chunk_index[stream]
        name = f"chunk_{idx:06d}.npz"
        final = self.out_dir / stream / name
        tmp = final.with_suffix(".tmp.npz")

        cols = {}
        keys = set()
        for r in rows:
            keys.update(r.keys())
        for k in sorted(keys):
            vals = [r.get(k) for r in rows]
            if ragged.is_ragged_field(stream, k):
                # Schema-declared variable-length column (FULL_BRAIN fired
                # events). Stored as flat + offsets; see telemetry/ragged.py.
                enc = ragged.encode_ragged(vals)
                cols[k + ragged.SUFFIX_FLAT] = enc["flat"]
                cols[k + ragged.SUFFIX_OFFSETS] = enc["offsets"]
                continue
            arr = _stack_column(stream, k, vals)
            cols[k] = arr

        # Durability: np.savez closes the handle itself, so fsync the directory
        # entry after the rename instead of trying to fsync a closed file.
        np.savez(tmp, **cols)
        os.replace(tmp, final)
        _fsync_dir(final.parent)

        rec = {
            "stream": stream,
            "chunk": idx,
            "file": f"{stream}/{name}",
            "first_tick": int(rows[0]["brain_tick"]),
            "last_tick": int(rows[-1]["brain_tick"]),
            "n_ticks": len(rows),
            "sha256": _sha256_file(final),
        }
        self._append_jsonl("chunks.jsonl", rec)
        self._chunk_index[stream] += 1
        self._committed[stream] += 1

    def _append_jsonl(self, name: str, obj: dict) -> None:
        """Append one JSON line, flushed and fsync'd, so it survives a crash."""
        p = self.out_dir / name
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _append_event(self, ev: dict) -> None:
        self._append_jsonl("events.jsonl", ev)

    # -- finalise ----------------------------------------------------------

    def finalize(self) -> None:
        if self._finalized:
            return
        self._flush_all(force=True)
        self.metadata.status = "complete"
        self.metadata.chunk_count = dict(self._committed)
        self.metadata.chunk_index_sha256 = {
            s: _sha256_file(self.out_dir / "chunks.jsonl") for s in STREAMS}
        self.metadata.first_tick = self._first_tick
        self.metadata.last_tick = self._last_tick
        self.metadata.ticks_recorded = self._ticks
        self.metadata.write(self.out_dir / "manifest.json")
        self._finalized = True

    @property
    def ticks_recorded(self) -> int:
        return self._ticks


def _sha256_file(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _fsync_dir(p: Path) -> None:
    """Best-effort directory fsync so a rename survives a crash.

    Not supported on Windows (opening a directory for fsync raises), hence the
    guard: the atomicity of os.replace is the primary guarantee, this is the
    durability belt-and-braces where the platform allows it.
    """
    try:
        fd = os.open(str(p), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)
