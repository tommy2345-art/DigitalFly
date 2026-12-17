"""VIS-0 provenance probe: neuron ID-space semantics.

READ-ONLY. Does not modify src/, config/, tests/, or runtime behaviour.
Same class as the existing _probe_*/_diag_* evidence-chain scripts.

Answers, empirically:
  1. What is brain.npz["ids"]?           -> MaleCNS neuron identifiers
  2. What space do group_*_L/R use?      -> ? (candidate: array row index)
  3. What space does brain.step() return -> ? (THE open question for VIS-0)
  4. How should a population selector resolve members?
"""
from __future__ import annotations

import sys
import hashlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config  # noqa: E402
from brain import Brain  # noqa: E402


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    print("=" * 78)
    print("PART 1 - brain.npz structural facts")
    print("=" * 78)

    d = np.load(config.FLYBRAIN_DATA / "brain.npz", allow_pickle=True)
    ids = d["ids"]
    N = ids.size
    print(f"array length N            : {N}")
    print(f"ids dtype / shape         : {ids.dtype} / {ids.shape}")
    print(f"ids min / max             : {ids.min()} / {ids.max()}")
    print(f"ids contiguous 0..N-1     : {bool(np.array_equal(ids, np.arange(N)))}")
    print(f"ids sha256(C-contig bytes): {sha256_bytes(np.ascontiguousarray(ids).tobytes())}")

    ct, sd = d["cell_type"], d["side"]
    print(f"side categories           : {sorted(set(sd.tolist()))}")

    print()
    print("group_*_L/R values and their row-index validity:")
    for k in [k for k in d.keys() if k.startswith("group_")]:
        v = np.asarray(d[k])
        ok_row = bool(v.size and v.min() >= 0 and v.max() < N)
        in_ids = bool(np.isin(v, ids).all()) if v.size else False
        print(f"  {k:20s} {str(v):28s} valid_row_index={ok_row} all_in_ids={in_ids}")

    print()
    print("=" * 78)
    print("PART 2 - population selectors (exact cell_type + exact side)")
    print("=" * 78)

    for name in ["LC10a", "LC4", "LPLC2", "DNp01", "DNg100", "MDN", "DNa02"]:
        m = ct == name
        for s in ["L", "R"]:
            sel = m & (sd == s)
            idx = np.flatnonzero(sel)
            h = sha256_bytes(np.ascontiguousarray(idx, dtype=np.int64).tobytes())
            print(f"  {name:8s} side={s}  members={idx.size:5d}  idx_sha256={h[:16]}")
        others = sorted(set(sd[m].tolist()) - {"L", "R"})
        print(f"  {name:8s} other sides present: {others}")

    print()
    print("=" * 78)
    print("PART 3 - THE OPEN QUESTION: what space does brain.step() return?")
    print("=" * 78)

    brain = Brain()
    print(brain.describe())

    fired_total = 0
    seen_min, seen_max = None, None
    all_row_index = True
    all_in_ids = True
    n_steps = 40

    for _ in range(n_steps):
        fired = brain.step()
        f = np.asarray(fired)
        if f.size == 0:
            continue
        fired_total += int(f.size)
        lo, hi = int(f.min()), int(f.max())
        seen_min = lo if seen_min is None else min(seen_min, lo)
        seen_max = hi if seen_max is None else max(seen_max, hi)
        if not (lo >= 0 and hi < N):
            all_row_index = False
        if not bool(np.isin(f, ids).all()):
            all_in_ids = False

    print(f"steps run                 : {n_steps}")
    print(f"total fired events        : {fired_total}")
    print(f"observed fired min / max  : {seen_min} / {seen_max}")
    print()
    print(f"[Q] all fired values in 0..N-1 (array row index)?   {all_row_index}")
    print(f"[Q] all fired values present in brain.npz['ids']?   {all_in_ids}")
    print()

    if all_row_index and not all_in_ids:
        verdict = "array_row_index"
    elif all_in_ids and not all_row_index:
        verdict = "male_cns_id (brain.npz['ids'])"
    elif all_row_index and all_in_ids:
        verdict = "AMBIGUOUS (values fit both spaces) - needs discriminating test"
    else:
        verdict = "NEITHER - unexpected, investigate"
    print(f"VERDICT fired_event_space = {verdict}")
    print()

    print("=" * 78)
    print("PART 4 - expected manifest/schema fields")
    print("=" * 78)
    print("  ids_dtype            = %s" % ids.dtype)
    print("  ids_shape            = %s" % (ids.shape,))
    print("  ids_sha256           = sha256(C-contiguous raw bytes of brain.npz['ids'])")
    print("  fired_event_id_space = %s" % verdict)
    print("  population member space = array_row_index")


if __name__ == "__main__":
    main()
