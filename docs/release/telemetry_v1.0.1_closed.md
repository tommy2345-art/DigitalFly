# Telemetry V1.0.1 — Ragged Fired-Event Storage Fix (closed)

**Status: fixed, validated, released as `digitalfly-telemetry-v1.0.1`.**

Supersedes the prereg `docs/release/telemetry_v1.0.1_ragged_encoding_fix.md`.
`d416abe` / `digitalfly-telemetry-v1.0` is unchanged and not moved.

## Defect (as found)

Telemetry V1.0's logical schema supports FULL_BRAIN: `NeuralEvents.fired_row_indices`
is a variable-length 1-D int array per tick. V1.0's physical storage assumed
homogeneous columns (`np.array([tick0, tick1, ...])`), which fails on ragged
input with `inhomogeneous shape after 1 dimensions`. A storage-implementation
defect, not a schema failure.

## Fix

`src/telemetry/ragged.py` — declared ragged fields are stored as flat + offsets:
```
<key>_flat     concatenation of all per-tick arrays, in tick order
<key>_offsets  length n_ticks+1; tick k = flat[offsets[k]:offsets[k+1]]
```
Invariants enforced on decode: `offsets[0]==0`; non-decreasing;
`offsets[-1]==len(flat)`; wrong offset count rejected. Zero-spike tick is
`offsets[k]==offsets[k+1]`. No object dtype, no pickle.

`RAGGED_FIELDS = {("neural","fired_row_indices")}` is explicit. Any other
non-homogeneous column raises `TelemetrySerializationError` — there is no generic
"fall back to ragged" that could mask a real future schema error.

`storage_format_version="1.1"` added to the manifest, versioned independently of
the logical schema. Reader: missing/"1.0" -> legacy homogeneous path; "1.1" ->
ragged-aware. V1.0 recordings stay readable; OVERVIEW and homogeneous columns
unchanged.

## Validation

- `tests/vis2a1_storage_ragged_test.py` — `VIS2A1_STORAGE_PASS` (15): synthetic
  round-trip `[0,6,13,421,6301]` exact; empty-tick semantics; chunk-boundary
  stitch; 5 malformed rejections; legacy V1.0 read; OVERVIEW regression.
- `tests/vis2a1_production_capture_test.py` — `VIS2A_PRODUCTION_CAPTURE_PASS`
  (6): real FULL_BRAIN run round-trips; `recorded spike_count == |fired[tick] ∩
  members|` for ALL ticks and ALL 12 raw populations; rate identity exact;
  OVERVIEW gives `recorded=False` with real counts.
- `tests/vis2a1_decoder_source_audit.py` — decoder `_200ms` semantics settled.

## Corrective note — the steering `_200ms` scare (retracted, with the original kept)

The VIS-2A audit initially reported the decoder's observed quantum as 8.333
Hz/neuron and flagged a possible mapping defect. That was WRONG. Direct
measurement (`vis2a1_decoder_source_audit.py`): the runtime decoder value equals
the snapshot value exactly (ratio 1.0, max diff 0.0), and the true single-spike
quantum is 0.8333 Hz/neuron = 1/(6*0.2) — the correct 200 ms quantum. The 8.333
was the stream MAXIMUM (10 spikes in a 10-tick window = 10 x 0.8333), misread as
a quantum. No adapter defect; the `_200ms` label is accurate. The VIS-2A audit's
quantum check was corrected to test the series' quanta rather than its max, and
now reads `decoder value range [0.8333, 9.1667] = 1..11 x q200`.

## VIS-2A re-audit

`tests/vis2a_recording_sufficiency_audit.py` against the real FULL_BRAIN capture
recording (`recordings/vis2a1/run_full`):
```
VIS2A_SUFFICIENT   (structural 29/29, semantic 6/6)
raw neural populations with activity: LC10a_L/R, LC4_L/R, LPLC2_L/R,
  DNp01_L/R, MDN_R
fired stream actually stored; decoder real; behavior gated ACTIVE/ESCAPE
```
The original `362b9dc` result
(`VIS2A_STRUCTURALLY_SUFFICIENT_SEMANTICALLY_EMPTY`) is kept as history; this is
a NEW result, not a rewrite of the old one.

## Commits

```
4320374  docs: preregister telemetry v1.0.1 ragged storage fix
8a8b4f9  fix:  add ragged fired-event encoding to telemetry storage
8a76099  test: validate FULL_BRAIN ragged round-trip and neural capture
<this>   docs: close telemetry v1.0.1 storage defect
```

## Version graph

```
d416abe  tag digitalfly-telemetry-v1.0     (permanent: VIS-0 PASS; V1.0 logical
                                            schema supports FULL_BRAIN; V1.0
                                            physical storage did not. Useful
                                            provenance.)
   |
4320374 -> 8a8b4f9 -> 8a76099 -> <this>
   |
   +-> tag digitalfly-telemetry-v1.0.1     (ragged event storage)
```

## What is NOT changed

TelemetrySnapshot API; neuron id space (`array_row_index`); population semantics;
observer guarantees; VIS-0 verdict; `digitalfly-telemetry-v1.0` tag.
