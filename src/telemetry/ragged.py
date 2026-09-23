"""Ragged-column encoding for telemetry storage (V1.0.1).

Telemetry V1.0's logical schema lets ``NeuralEvents.fired_row_indices`` be a
variable-length int array per tick (FULL_BRAIN mode). The V1.0 physical storage
assumed every stream column is homogeneous and stored it via
``np.array([arr0, arr1, ...])``, which fails on ragged input.

This module is the single source of truth for the fix, shared by the recorder
(write side) and the reader (read side), so the two cannot drift.

Encoding: two homogeneous arrays per ragged column.

    flat    = concatenation of all per-tick arrays, in tick order
    offsets = length n_ticks + 1; offsets[k]:offsets[k+1] is tick k's slice

Invariants:
    offsets[0] == 0
    offsets is non-decreasing
    offsets[-1] == len(flat)
    a zero-spike tick is offsets[k] == offsets[k+1]

No object dtype, no pickle: ``allow_pickle=False`` must keep working.
"""
from __future__ import annotations

from typing import List

import numpy as np

#: The only fields the schema permits to be ragged. A generic "fall back to
#: ragged on failure" is deliberately NOT provided: it would silently accept a
#: genuine future schema error. Anything else that is non-homogeneous raises.
RAGGED_FIELDS = {("neural", "fired_row_indices")}

SUFFIX_FLAT = "_flat"
SUFFIX_OFFSETS = "_offsets"

STORAGE_FORMAT_VERSION = "1.1"


class TelemetrySerializationError(RuntimeError):
    """Raised when a stream column cannot be encoded or decoded faithfully."""


def is_ragged_field(stream: str, key: str) -> bool:
    return (stream, key) in RAGGED_FIELDS


def encode_ragged(values: List[np.ndarray]) -> dict:
    """Encode a list of per-tick 1-D arrays into flat + offsets arrays."""
    flat_parts = []
    offsets = [0]
    total = 0
    for v in values:
        arr = np.asarray([] if v is None else v, dtype=np.int64).ravel()
        if arr.ndim != 1:
            raise TelemetrySerializationError(
                f"ragged field expects 1-D per-tick arrays; got ndim={arr.ndim}")
        total += arr.size
        flat_parts.append(arr)
        offsets.append(total)
    if flat_parts:
        flat = np.concatenate(flat_parts) if total else np.array([], dtype=np.int64)
    else:
        flat = np.array([], dtype=np.int64)
    return {
        "flat": np.asarray(flat, dtype=np.int64),
        "offsets": np.asarray(offsets, dtype=np.int64),
    }


def decode_ragged(flat: np.ndarray, offsets: np.ndarray,
                  n_ticks: int) -> List[np.ndarray]:
    """Decode flat + offsets back into a list of per-tick 1-D arrays.

    Validates every invariant and raises TelemetrySerializationError otherwise.
    """
    flat = np.asarray(flat, dtype=np.int64).ravel()
    offsets = np.asarray(offsets, dtype=np.int64).ravel()

    if offsets.size != n_ticks + 1:
        raise TelemetrySerializationError(
            f"ragged offsets length {offsets.size} != n_ticks+1 ({n_ticks + 1})")
    if offsets.size and int(offsets[0]) != 0:
        raise TelemetrySerializationError(
            f"ragged offsets[0] must be 0; got {int(offsets[0])}")
    if offsets.size and int(offsets[-1]) != int(flat.size):
        raise TelemetrySerializationError(
            f"ragged offsets[-1] ({int(offsets[-1])}) != len(flat) ({flat.size})")
    if offsets.size > 1 and np.any(np.diff(offsets) < 0):
        raise TelemetrySerializationError("ragged offsets not non-decreasing")

    out = []
    for k in range(n_ticks):
        a, b = int(offsets[k]), int(offsets[k + 1])
        out.append(flat[a:b].copy())
    return out
