# Telemetry V1.0.1 — Ragged Fired-Event Storage Fix (prereg)

**Type:** patch-level storage defect fix. **Not** a schema change.

**Tags:**
```
d416abe  -> digitalfly-telemetry-v1.0      (permanent, unchanged)
<fix>    -> digitalfly-telemetry-v1.0.1    (this work)
```

## What was found

The Telemetry V1.0 **logical** schema legitimately supports FULL_BRAIN mode:
`NeuralEvents.fired_row_indices` is a 1-D array of fired row indices for one
tick, and its length is naturally variable:

```
tick 0: []
tick 1: [ ...  6 ... ]
tick 2: [ ... 13 ... ]
tick 3: [ ... 421 ... ]
tick 4: [ ... 6301 ... ]
```

The V1.0 **physical** storage encoding (`TelemetryRecorder._write_chunk`) assumed
every stream column is homogeneous and did `np.array([tick0_array, tick1_array,
...])`. That succeeds only when every per-tick array has the same length. With
ragged firings it raises:

```
ValueError: setting an array element with a sequence. The requested array has
an inhomogeneous shape after 1 dimensions.
```

`RecordedRunReader._load_stream` mirrors the assumption with
`np.concatenate([c[k] for c in per_chunk])` per column.

**Conclusion:** Telemetry V1.0's logical schema supports FULL_BRAIN, but V1.0's
physical storage did not implement that contract. This is a storage
implementation defect, not a schema design failure.
Proven by `tests/vis2a1_production_capture_test.py` (blocked at `recorder.append`).

## What does NOT change

- `TelemetrySnapshot` API — unchanged.
- Neuron ID space (`array_row_index`, 0..166699) — unchanged.
- Population semantics (members, counts, mean rate identity) — unchanged.
- Observer guarantees (snapshot receives values, never queries runtime) — unchanged.
- The VIS-0 verdict and the `digitalfly-telemetry-v1.0` tag — unchanged, not moved.
- OVERVIEW encoding — unchanged (no fired arrays are written at all).
- Homogeneous columns — unchanged.

## What changes

- Physical encoding of an **explicitly declared** ragged field only.
- Reader decoding support for that encoding.
- Manifest gains `storage_format_version` (see below).

## Physical encoding: flat + offsets (no pickle, no object dtype)

For a chunk whose ticks carry ragged arrays:

```
tick 0: [10, 20]
tick 1: []
tick 2: [4, 8, 9]
tick 3: [72]
```

is stored as two homogeneous arrays:

```
fired_row_indices_flat    = [10, 20, 4, 8, 9, 72]
fired_row_indices_offsets = [0, 2, 2, 5, 6]
```

Tick `k` recovers its slice as `flat[offsets[k]:offsets[k+1]]`.

Invariants:
- `len(offsets) == n_ticks + 1`
- `offsets[0] == 0`
- `offsets` monotonically non-decreasing
- `offsets[-1] == len(flat)`
- a zero-spike tick is `offsets[k] == offsets[k+1]`

`np.load(..., allow_pickle=False)` must remain valid. Object dtype / pickle is
forbidden: it would harm portability, safety, and verification.

## Ragged fields are declared, not auto-detected

No generic "try, and fall back to ragged on failure" path. A generic fallback
would silently accept a genuine future schema error. Only fields declared as
schema-permitted variable-length use flat+offsets:

```
RAGGED_FIELDS = {("neural", "fired_row_indices")}
```

Any other field whose per-tick shape is inconsistent raises
`TelemetrySerializationError` (fail loudly).

## Logical schema and storage format are versioned separately

Manifest carries both:

```
telemetry_schema_version = "1.0"     # unchanged: fired_row_indices is an int array per tick
storage_format_version   = "1.1"     # 1.0 = homogeneous NPZ columns (d416abe)
                                     # 1.1 = homogeneous NPZ + explicit ragged flat/offset
```

Reader compatibility rule:
- recording with `storage_format_version` missing or `"1.0"` -> legacy path
- recording with `"1.1"` -> ragged-aware path

Existing V1.0 recordings must remain readable by the 1.0.1 reader.

## Acceptance tests (this patch)

1. Synthetic ragged exact round-trip with lengths `[0, 6, 13, 421, 6301]`.
2. Empty semantics: `recorded=True + []` (true zero-spike tick) still distinct
   from `recorded=False` (NOT_RECORDED).
3. Chunk-boundary: chunk0 last tick = 6301 spikes, chunk1 first tick = 0 spikes;
   reader stitches with no drop/duplicate.
4. Malformed encoding rejection: `offsets[0] != 0`; non-monotonic offsets;
   `offsets[-1] != len(flat)`; wrong offset count; out-of-range row index;
   missing flat/offsets partner.
5. Legacy compatibility: a real V1.0 recording reads identically to the old reader
   on all homogeneous streams.
6. OVERVIEW regression: OVERVIEW writes no fired flat/offset arrays;
   `fired_recorded=False`.
7. Real FULL_BRAIN production run: `read_back_fired[tick] == original_fired[tick]`
   exactly, for all ticks.
8. Population semantic cross-check: for all 12 raw populations and all ticks,
   `stored spike_count_tick == |fired[tick] ∩ members(population)|` exactly.
   Passing this converts VIS-2A to `VIS2A_SUFFICIENT`.

## Order of commits

```
docs: preregister telemetry v1.0.1 ragged storage fix      (this file)
fix:  add ragged fired-event encoding to telemetry storage
test: validate FULL_BRAIN ragged round-trip and neural capture
docs: close telemetry v1.0.1 storage defect
```

Then, only on full PASS:

```
git tag -a digitalfly-telemetry-v1.0.1 -m "DigitalFly Telemetry V1.0.1: FULL_BRAIN ragged event storage"
```

## Scope discipline

After v1.0.1 passes, return immediately to VIS-2 (population dashboard). Do not
expand telemetry scope. FULL_BRAIN's durable value is (a) ground truth for
validating population aggregation and (b) real single-neuron firing events for
VIS-3. Daily VIS-2 recording uses OVERVIEW.
