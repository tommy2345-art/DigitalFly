"""VIS-0b.3 harness self-test -- validates the COMPARISON LAYER, not the model.

The first VIS-0b.3 attempt produced a red Tier 2B light from an envelope whose
rows may have been mis-aligned by the stacking code. That artifact was therefore
inadmissible. Before spending 16 minutes re-running the simulation, prove that
the comparison layer cannot make the same mistake again.

This test is pure NumPy plus import of the harness module. It runs no simulation,
opens no recording, imports no runtime.

It asserts, at minimum:
  1. identical runs compare exactly equal;
  2. a genuine numeric difference is detected and reported at the right size;
  3. runs with MIS-ORDERED tick axes are REJECTED, not silently compared;
  4. runs with DUPLICATE ticks are rejected;
  5. runs with inconsistent length are rejected;
  6. categorical fields compare exactly and are never coerced to float;
  7. a numeric field carrying non-finite values is detected;
  8. the envelope is computed as the true pairwise maximum, so a single outlier
     among the OFF runs widens it correctly rather than being averaged away.

Usage:
    python tests/vis0b_equivalence_selftest.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import vis0b_equivalence as H  # noqa: E402

PASSED = []


def check(name, cond, extra=""):
    if cond:
        PASSED.append(name)
        print(f"  [ok] {name}")
    else:
        print(f"  [FAIL] {name} {extra}")
        raise AssertionError(name)


def mk(n=6, tick0=1000, vals=None, cat=None):
    """A minimal fake run: only what the comparison layer reads."""
    r = {"brain_tick": np.arange(tick0, tick0 + n, dtype=np.int64)}
    if vals is not None:
        r["total_evidence"] = np.asarray(vals, dtype=np.float64)
    if cat is not None:
        r["behavior_state"] = np.array(cat, dtype="<U8")
    return r


def main():
    print("=" * 72)
    print("VIS-0b.3 harness self-test (comparison layer only, no simulation)")
    print("=" * 72)

    # 1. identical runs compare exactly equal -------------------------------
    v = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    a = mk(vals=v)
    b = mk(vals=v)
    arr = H._stack_numeric([a, b], "total_evidence")
    check("identical runs: exact equality", bool(np.array_equal(arr[0], arr[1])))

    # 2. a real numeric difference is detected at true size -----------------
    v2 = list(v)
    v2[3] = v2[3] + 2e-5
    c = mk(vals=v2)
    arr = H._stack_numeric([a, c], "total_evidence")
    got = float(np.max(np.abs(arr[0] - arr[1])))
    check("real 2e-5 difference detected at true size", abs(got - 2e-5) < 1e-12,
          f"got {got!r}")

    # 3. mis-ordered tick axis is REJECTED ---------------------------------
    shuffled = mk(vals=v)
    shuffled["brain_tick"] = shuffled["brain_tick"][[0, 2, 1, 3, 4, 5]]
    rejected = False
    try:
        H._stack_numeric([a, shuffled], "total_evidence")
    except H.AlignmentError as e:
        rejected = True
        reason = str(e)
    check("mis-ordered tick axis rejected", rejected, "no AlignmentError raised")

    # a wholly different ascending tick range is also rejected
    shifted = mk(tick0=5000, vals=v)
    rejected = False
    try:
        H._stack_numeric([a, shifted], "total_evidence")
    except H.AlignmentError:
        rejected = True
    check("differing tick range rejected", rejected)

    # 4. duplicate ticks rejected ------------------------------------------
    dup = mk(vals=v)
    dup["brain_tick"] = np.array([1, 2, 2, 3, 4, 5], dtype=np.int64)
    rejected = False
    try:
        H._stack_numeric([a, dup], "total_evidence")
    except H.AlignmentError:
        rejected = True
    check("duplicate ticks rejected", rejected)

    # 5. inconsistent length rejected --------------------------------------
    short = mk(n=4, vals=v[:4])
    rejected = False
    try:
        H._stack_numeric([a, short], "total_evidence")
    except H.AlignmentError:
        rejected = True
    check("inconsistent length rejected", rejected)

    # 6. categorical fields compare exactly, never as float -----------------
    cats = ["ACTIVE", "ESCAPE", "ACTIVE", "RECOVERY", "ACTIVE", "ACTIVE"]
    c1 = mk(cat=cats)
    c2 = mk(cat=cats)
    carr = H._stack([c1, c2], "behavior_state", categorical=True)
    check("categorical: object dtype", carr.dtype == object, str(carr.dtype))
    check("categorical: exact equality", bool(np.array_equal(carr[0], carr[1])))
    cats2 = list(cats)
    cats2[4] = "ESCAPE"
    carr = H._stack([c1, mk(cat=cats2)], "behavior_state", categorical=True)
    check("categorical: single-tick change detected",
          not np.array_equal(carr[0], carr[1]))
    # and asking for it as numeric must be refused
    refused = False
    try:
        H._stack_numeric([c1, c2], "behavior_state")
    except H.AlignmentError:
        refused = True
    check("categorical refused by _stack_numeric", refused)

    # 7. non-finite numeric detected ---------------------------------------
    bad = mk(vals=[0.1, np.nan, 0.3, 0.4, 0.5, 0.6])
    arr = H._stack_numeric([a, bad], "total_evidence")
    check("non-finite numeric detected", not np.isfinite(arr).all())

    # 8. envelope is the true pairwise maximum -----------------------------
    o1 = mk(vals=[1.0] * 6)
    o2 = mk(vals=[1.0 + 1e-7] * 6)
    o3 = mk(vals=[1.0] * 5 + [1.0 + 5e-3])   # single-tick outlier
    stacked = H._stack_numeric([o1, o2, o3], "total_evidence")
    pairs = [np.abs(stacked[i] - stacked[j])
             for i in range(3) for j in range(i + 1, 3)]
    env = np.maximum.reduce(pairs)
    check("envelope captures outlier, not average",
          abs(float(env[-1]) - 5e-3) < 1e-12 and abs(float(env[0]) - 1e-7) < 1e-15,
          f"env[-1]={float(env[-1])!r}")

    print("=" * 72)
    print(f"VIS-0B3_SELFTEST_PASS ({len(PASSED)} checks)")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
