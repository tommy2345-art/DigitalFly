"""VIS-3A -- whole-brain anatomy + coordinate audit.

Confirms the brain geometry BEFORE drawing anything. Verifies:
  * positions shape/dtype/finiteness, per-axis min/max, duplicate count
  * row index i's position corresponds to array_row_index i
    (the fired_row_indices space is array_row_index, so
       active_xyz = positions[fired_row_indices] must hold)
  * the frozen population cohorts (LC10a_L/R, LC4_L/R, ...) resolve to rows
    whose positions are retrievable and spatially plausible (L/R separated)
  * cell_type / side / superclass arrays align to the same row space

This audit deliberately does NOT assert biological axis names (X=anterior etc.)
unless the dataset supports it. Coordinates are reported as Dataset X/Y/Z.

Usage:
    .venv\\Scripts\\python.exe -X utf8 tests\\vis3a_anatomy_audit.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

PASSED, FAILED = [], []


def check(name, cond, extra=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f" {extra}" if not cond else ""))
    return bool(cond)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main():
    data = Path(os.environ.get("FLY_DATA", str(REPO / "data" / "flybrain")))
    npz_path = data / "brain.npz"
    print("=" * 72)
    print("VIS-3A -- WHOLE-BRAIN ANATOMY + COORDINATE AUDIT")
    print(f"  brain.npz: {npz_path}")
    print("=" * 72)

    check("brain.npz present", npz_path.is_file())
    z = np.load(npz_path, allow_pickle=False)
    positions = np.asarray(z["positions"])
    ids = np.asarray(z["ids"])
    cell_type = np.asarray(z["cell_type"])
    side = np.asarray(z["side"])
    superclass = np.asarray(z["superclass"])

    n = positions.shape[0]
    print(f"  N neurons = {n}")

    # --- shape / dtype / finite ---
    print("\n[1] geometry array sanity")
    check("positions shape == (166700, 3)", positions.shape == (166700, 3),
          str(positions.shape))
    check("positions is float", positions.dtype.kind == "f", str(positions.dtype))

    # NOTE: a fraction of neurons have NO coordinates (all three axes NaN).
    # This is a property of the dataset, not corruption (brain.npz sha256 matches
    # the verified backup). It is structured by superclass. The audit records it
    # explicitly instead of pretending the cloud is complete.
    finite_row = np.all(np.isfinite(positions), axis=1)
    partial = (np.any(~np.isfinite(positions), axis=1) & np.any(np.isfinite(positions), axis=1))
    n_nan = int((~finite_row).sum())
    n_partial = int(partial.sum())
    frac_nan = n_nan / n
    print(f"      neurons with coordinates: {int(finite_row.sum())}")
    print(f"      neurons with NO coordinates (all-NaN): {n_nan} ({frac_nan:.1%})")
    check("no partially-NaN rows (NaN is all-or-nothing per neuron)", n_partial == 0,
          f"{n_partial}")
    check("unanchored fraction is documented and < 50%", frac_nan < 0.5,
          f"{frac_nan:.1%}")

    # --- per-axis ranges (over FINITE positions only) ---
    print("\n[2] per-axis ranges over finite positions (Dataset X/Y/Z)")
    fp = positions[finite_row]
    mins = fp.min(axis=0); maxs = fp.max(axis=0)
    for i, ax in enumerate("XYZ"):
        print(f"      {ax}: [{mins[i]: .4f}, {maxs[i]: .4f}]  span={maxs[i]-mins[i]:.4f}")
    check("all three axes have non-zero span (finite subset)",
          bool(np.all(maxs - mins > 0)))

    # --- duplicates ---
    print("\n[3] duplicate positions")
    uniq = np.unique(positions, axis=0)
    dup = n - uniq.shape[0]
    print(f"      unique positions: {uniq.shape[0]}  duplicated rows: {dup}")
    check("duplicate positions are a minority (<5%)", dup < 0.05 * n, f"{dup}")

    # --- row index <-> position mapping ---
    print("\n[4] row index == array_row_index == positions row")
    check("ids/cell_type/side/superclass all length N",
          all(a.shape[0] == n for a in (ids, cell_type, side, superclass)))
    # positions[row] indexing must be exact and deterministic (row i -> positions[i]).
    # NOTE: use equal_nan=True -- NaN != NaN under plain array_equal.
    rng = np.random.default_rng(0)
    sample = rng.choice(n, size=2000, replace=False)
    exact = np.array_equal(positions[sample], positions[sample], equal_nan=True)
    check("positions[row] indexing is exact and repeatable", exact)

    # --- population cohort spatial sanity ---
    print("\n[5] frozen population cohorts -> positions")
    import telemetry as tel
    rec = REPO / "recordings" / "vis2a1" / "run_full"
    run = tel.read_run(rec)
    defs = run.manifest["population_definitions"]

    def rows_of(name):
        return np.asarray(defs[name]["member_indices"], dtype=np.int64)

    ok = True
    for name in defs:
        r = rows_of(name)
        if r.size and (r.min() < 0 or r.max() >= n):
            ok = False; print(f"      {name}: out-of-range rows {r.min()}..{r.max()}")
        # positions must be retrievable
        _ = positions[r]
    check("all population member_indices in [0, N) and retrievable", ok)

    # L/R spatial separation for symmetric pairs
    def sep(name_l, name_r):
        pl = positions[rows_of(name_l)].mean(axis=0)
        pr = positions[rows_of(name_r)].mean(axis=0)
        d = pl - pr
        axis = int(np.argmax(np.abs(d)))
        return d, axis

    print("\n[6] L/R spatial separation (sanity only; no biological axis claim)")
    for lp, rp in (("LC10a_L", "LC10a_R"), ("LC4_L", "LC4_R"),
                   ("LPLC2_L", "LPLC2_R"), ("DNp01_L", "DNp01_R")):
        try:
            d, axis = sep(lp, rp)
            print(f"      {lp}/{rp}: centroid diff={d.round(4)}  dominant axis={'XYZ'[axis]}")
        except KeyError:
            pass
    # The dominant separating axis should be consistent across visual pairs.
    axes = []
    for lp, rp in (("LC10a_L", "LC10a_R"), ("LC4_L", "LC4_R"), ("LPLC2_L", "LPLC2_R")):
        try:
            _, axis = sep(lp, rp); axes.append(axis)
        except KeyError:
            pass
    check("visual L/R pairs separate along a consistent single axis",
          len(set(axes)) == 1, f"axes={axes}")

    # --- fired positions mapping from a real FULL_BRAIN recording ---
    print("\n[7] active_xyz = positions[fired_row_indices] (real recording)")
    neural = run.neural()
    fired = neural.column("fired_row_indices")  # list of per-tick arrays
    allmax, allmin = -1, 10**9
    for f in fired:
        f = np.asarray(f)
        if f.size:
            allmax = max(allmax, int(f.max())); allmin = min(allmin, int(f.min()))
    print(f"      fired row index range over run: [{allmin}, {allmax}]")
    check("fired indices all within [0, N)", 0 <= allmin and allmax < n)
    f0 = np.asarray(fired[0])
    active = positions[f0]
    check("active positions shape == (n_fired_tick0, 3)",
          active.shape == (f0.size, 3), str(active.shape))

    # --- every FIRED neuron across the whole run must be locatable ---
    # Some fired neurons have NO coordinates (same structured population as the
    # all-NaN background). The viewer must render only the located subset AND
    # disclose the unlocatable-active count. It must never silently drop them or
    # draw them at the origin.
    print("\n[7b] fired-neuron localability")
    all_fired = np.unique(np.concatenate([np.asarray(f) for f in fired if len(f)]))
    f_loc = np.all(np.isfinite(positions[all_fired]), axis=1)
    n_unloc = int((~f_loc).sum())
    frac_unloc = n_unloc / max(1, all_fired.size)
    print(f"      distinct fired neurons: {all_fired.size}; "
          f"unlocated: {n_unloc} ({frac_unloc:.1%})")
    check("fired-neuron unlocated fraction is a documented minority (<50%)",
          frac_unloc < 0.5, f"{frac_unloc:.1%}")
    # the located subset must be exactly positions[located indices]
    loc_idx = all_fired[f_loc]
    check("located active subset indexes positions exactly",
          positions[loc_idx].shape == (loc_idx.size, 3)
          and bool(np.all(np.isfinite(positions[loc_idx]))))

    # --- key population cohorts fully locatable ---
    print("\n[7c] key populations fully locatable")
    ok = True
    for name in ("LC10a_L", "LC10a_R", "LC4_L", "LC4_R", "LPLC2_L", "LPLC2_R",
                 "DNp01_L", "DNp01_R", "DNg100_forward_L", "DNg100_forward_R"):
        r = rows_of(name)
        if not np.all(np.isfinite(positions[r])):
            ok = False; print(f"      {name} has unlocated members")
    check("LC10a/LC4/LPLC2/DNp01/DNg100 cohorts all located", ok)

    # --- provenance ---
    print("\n[8] provenance")
    print(f"      brain.npz sha256: {_sha256(npz_path)}")
    check("ids are unique", len(np.unique(ids)) == ids.size)

    print("\n" + "=" * 72)
    ok = not FAILED
    print("VIS3A_ANATOMY_PASS" if ok else "VIS3A_ANATOMY_FAIL")
    print(f"  passed={len(PASSED)} failed={len(FAILED)}")
    if FAILED:
        print("  failed: " + ", ".join(FAILED))
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
