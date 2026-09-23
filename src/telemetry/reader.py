"""RecordedRunReader: reconstruction of a telemetry recording (VIS-0b.2).

The reader is the ONLY input interface for every downstream consumer -- body
viewer, brain dashboard, whole-brain map, synchronised viewer. Nothing else
should parse a chunks directory directly.

Reconstruction semantics:

    RecordedRun.body[tick]
    RecordedRun.vision[tick]
    RecordedRun.neural[tick]
    RecordedRun.decoder[tick]

All streams are joined on ``brain_tick``, the canonical integer index. Chunks are
stitched by concatenating per-stream series in chunk order, then indexed by tick.

Incomplete-run policy: a run whose manifest says ``status != "complete"`` is
REFUSED by default. A crashed run leaves ``status="recording"`` plus a valid
chunks.jsonl naming exactly the chunks that were committed. Reading such a run
requires an explicit ``allow_incomplete=True``, which is a diagnostic path, never
the normal one.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import ragged
from .recorder import STREAMS


class IncompleteRunError(RuntimeError):
    """Raised when reading a run whose manifest is not status=complete."""


class RecordingFormatError(RuntimeError):
    """Raised when a recording is missing, corrupt, or internally inconsistent."""


@dataclass
class RecordedStream:
    """A stitched, tick-indexed view of one stream."""

    name: str
    ticks: np.ndarray                    # int64, ascending, unique
    columns: Dict[str, np.ndarray]

    def __len__(self) -> int:
        return int(self.ticks.size)

    def __getitem__(self, tick: int) -> Dict[str, object]:
        i = self._index(tick)
        return {k: v[i] for k, v in self.columns.items()}

    def _index(self, tick: int) -> int:
        pos = np.searchsorted(self.ticks, tick)
        if pos >= self.ticks.size or self.ticks[pos] != tick:
            raise KeyError(f"tick {tick} not present in stream {self.name!r}")
        return int(pos)

    def column(self, key: str) -> np.ndarray:
        if key not in self.columns:
            raise KeyError(f"stream {self.name!r} has no column {key!r}; "
                           f"available: {sorted(self.columns)}")
        return self.columns[key]


class RecordedRun:
    """A fully loaded recording. Lazy per-stream loading via :meth:`load`."""

    def __init__(self, run_dir: Path, manifest: dict, chunks: List[dict],
                 allow_incomplete: bool = False):
        self.run_dir = Path(run_dir)
        self.manifest = manifest
        self.chunks = chunks
        self.allow_incomplete = allow_incomplete
        self._streams: Dict[str, RecordedStream] = {}

    # -- convenience accessors --------------------------------------------

    @property
    def status(self) -> str:
        return self.manifest.get("status", "unknown")

    @property
    def complete(self) -> bool:
        return self.status == "complete"

    @property
    def ticks_recorded(self) -> int:
        return int(self.manifest.get("ticks_recorded", 0))

    @property
    def seed(self) -> int:
        return int(self.manifest.get("seed", -1))

    def stream(self, name: str) -> RecordedStream:
        if name not in self._streams:
            if name not in STREAMS:
                raise RecordingFormatError(
                    f"unknown stream {name!r}; expected one of {STREAMS}")
            self._streams[name] = self._load_stream(name)
        return self._streams[name]

    def body(self) -> RecordedStream:
        return self.stream("body")

    def vision(self) -> RecordedStream:
        return self.stream("vision")

    def neural(self) -> RecordedStream:
        return self.stream("neural")

    def decoder(self) -> RecordedStream:
        return self.stream("decoder")

    def events(self) -> List[dict]:
        p = self.run_dir / "events.jsonl"
        if not p.is_file():
            return []
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    def population_names(self) -> List[str]:
        from .schema import NEURAL_POPULATION_NAMES
        defs = self.manifest.get("population_definitions", {})
        return [n for n in NEURAL_POPULATION_NAMES if n in defs]

    # -- loading -----------------------------------------------------------

    def _load_stream(self, name: str) -> RecordedStream:
        entries = [c for c in self.chunks if c["stream"] == name]
        if not entries:
            raise RecordingFormatError(f"no chunks recorded for stream {name!r}")
        entries.sort(key=lambda c: c["chunk"])

        per_chunk = []
        for e in entries:
            p = self.run_dir / e["file"]
            if not p.is_file():
                raise RecordingFormatError(
                    f"chunk listed in chunks.jsonl is missing: {e['file']}")
            with np.load(p, allow_pickle=False) as z:
                per_chunk.append({k: z[k] for k in z.files})

        keys = per_chunk[0].keys()
        cols = {}
        # Ragged columns (storage 1.1) are stored as <key>_flat + <key>_offsets
        # per chunk and reassembled into a per-tick object-free representation.
        ragged_bases = sorted({k[: -len(ragged.SUFFIX_FLAT)]
                               for k in keys if k.endswith(ragged.SUFFIX_FLAT)})
        ragged_bases += sorted({k[: -len(ragged.SUFFIX_OFFSETS)]
                                for k in keys
                                if k.endswith(ragged.SUFFIX_OFFSETS)})
        ragged_bases = sorted(set(ragged_bases))
        skip = set()
        for base in ragged_bases:
            fk = base + ragged.SUFFIX_FLAT
            ok = base + ragged.SUFFIX_OFFSETS
            if fk not in keys or ok not in keys:
                raise RecordingFormatError(
                    f"stream {name!r} ragged column {base!r}: missing flat/offsets "
                    f"partner (flat={fk in keys}, offsets={ok in keys})")
            if not ragged.is_ragged_field(name, base):
                raise RecordingFormatError(
                    f"stream {name!r} column {base!r} stored as ragged but is not "
                    f"declared in telemetry.ragged.RAGGED_FIELDS")
            skip.add(fk)
            skip.add(ok)
            # stitch per-chunk flat/offsets, then decode to a list of arrays
            flat = np.concatenate([c[fk] for c in per_chunk]) if per_chunk else \
                np.array([], dtype=np.int64)
            # offsets: concatenate with the previous chunk's last offset re-based
            offs_parts = []
            base_off = 0
            n_per_chunk = []
            for c, e in zip(per_chunk, entries):
                o = np.asarray(c[ok], dtype=np.int64)
                n_per_chunk.append(int(e["n_ticks"]))
                offs_parts.append(o[:-1] + base_off)  # drop the trailing dup;
                base_off += int(o[-1])                # rebase to global flat
            all_off = np.concatenate(offs_parts + [np.array([base_off], dtype=np.int64)])
            n_total = sum(n_per_chunk)
            try:
                cols[base] = ragged.decode_ragged(flat, all_off, n_total)
            except ragged.TelemetrySerializationError as ex:
                raise RecordingFormatError(
                    f"stream {name!r} ragged column {base!r} malformed: {ex}")

        for k in keys:
            if k in skip:
                continue
            try:
                cols[k] = np.concatenate([c[k] for c in per_chunk])
            except ValueError as ex:
                raise RecordingFormatError(
                    f"stream {name!r} column {k!r} cannot be stitched: {ex}")

        ticks = np.asarray(cols["brain_tick"], dtype=np.int64)
        if ticks.size and np.any(np.diff(ticks) <= 0):
            raise RecordingFormatError(
                f"stream {name!r} brain_tick is not strictly increasing")
        return RecordedStream(name=name, ticks=ticks, columns=cols)


def read_run(run_dir: Path, allow_incomplete: bool = False) -> RecordedRun:
    """Open a recording directory.

    By default refuses a run whose manifest status is not "complete".
    """
    run_dir = Path(run_dir)
    mpath = run_dir / "manifest.json"
    cpath = run_dir / "chunks.jsonl"
    if not mpath.is_file():
        raise RecordingFormatError(f"no manifest.json in {run_dir}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))

    status = manifest.get("status", "unknown")
    if status != "complete" and not allow_incomplete:
        raise IncompleteRunError(
            f"{run_dir.name} has status={status!r}; refusing to treat it as a "
            f"complete scientific record. Pass allow_incomplete=True only for "
            f"diagnosis.")

    chunks = []
    if cpath.is_file():
        for line in cpath.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    else:
        raise RecordingFormatError(f"no chunks.jsonl in {run_dir}")

    if status == "complete":
        for s in STREAMS:
            declared = int(manifest.get("chunk_count", {}).get(s, 0))
            present = sum(1 for c in chunks if c["stream"] == s)
            if declared and declared != present:
                raise RecordingFormatError(
                    f"stream {s!r}: manifest declares {declared} chunks but "
                    f"chunks.jsonl lists {present}")

    return RecordedRun(run_dir, manifest, chunks, allow_incomplete=allow_incomplete)
