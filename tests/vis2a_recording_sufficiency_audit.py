"""VIS-2A -- recording sufficiency audit for the population dashboard.

Purpose
-------
Answer, before any UI is written: does a REAL recording actually contain the
quantities the VIS-2 dashboard must display, so the dashboard can be strictly
read-only? Anything absent must render as NOT_RECORDED rather than be recomputed.

This audit separates two things that are easy to fuse:

  STRUCTURAL sufficiency
      the columns, provenance metadata and id-space declarations exist and are
      internally consistent, so the schema *can* carry the data.

  SEMANTIC sufficiency
      the columns actually CARRY real neural activity, i.e. the population
      spike counts are not all zero and the individual firings are not simply
      declared recorded while being empty.

A recording can pass the first and fail the second. That is a real and important
distinction: a dashboard over structurally-complete-but-semantically-empty data
would show flat lines and invite the reader to conclude "the brain is silent",
which is FALSE -- it means "the pipeline did not populate the field".

Required quantities (VIS-2 spec)
--------------------------------
  Visual populations   LC10a L/R, LC4 L/R, LPLC2 L/R
  Descending           DNp01 L/R, MDN L/R, DNg100_forward L/R
  Steering             steering population L/R raw activity
  Decoder              frozen 200 ms rolling L/R rate, delta, turn command
  Behavior             escape command, behavior state
  Index                brain_tick, sim_time

Metadata must exist and be consistent:
  member_count, selection_source, member_indices_sha256, id_space

Usage:
    .venv-vis\\Scripts\\python.exe -X utf8 tests\\vis2a_recording_sufficiency_audit.py [run_dir]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

DEFAULT_RUN = REPO / "recordings" / "vis2b" / "run_pop"

STRUCT = []
SEM = []
FAILED = []


def s_check(name, cond, extra=""):
    (STRUCT if cond else FAILED).append(name) if cond else FAILED.append(name)
    if cond:
        print(f"  [ok] {name}")
    else:
        print(f"  [FAIL] {name} {extra}")
    return bool(cond)


def m_check(name, cond, extra=""):
    """semantic check"""
    if cond:
        SEM.append(name)
        print(f"  [ok] {name}")
    else:
        print(f"  [..] {name} -- {extra}")
    return bool(cond)


def main():
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN
    print("=" * 72)
    print("VIS-2A -- RECORDING SUFFICIENCY AUDIT (population dashboard)")
    print(f"  run_dir = {run_dir}")
    print("=" * 72)

    if not (run_dir / "manifest.json").exists():
        print(f"  no recording at {run_dir}")
        print("  make one: .venv\\Scripts\\python.exe tests\\vis2b_make_recording.py")
        return 1

    import telemetry as tel
    from telemetry.schema import (
        POPULATION_PROVENANCE, POPULATION_NAMES, NEURAL_POPULATION_NAMES,
        FIRED_EVENT_ID_SPACE)

    run = tel.read_run(run_dir)
    s_check("recording is complete", run.complete)
    mode = run.manifest.get("mode")
    print(f"  {run.ticks_recorded} ticks, mode={mode}")

    neural = run.neural()
    dec = run.decoder()
    body = run.body()

    # ---------- STRUCTURAL --------------------------------------------------
    have = set(c["stream"] for c in run.chunks)
    for s in ("body", "vision", "neural", "decoder"):
        s_check(f"stream {s!r} present", s in have, str(sorted(have)))

    for sname, st in (("neural", neural), ("decoder", dec), ("body", body)):
        t = st.ticks
        s_check(f"{sname}: brain_tick strictly increasing",
                bool(t.size) and bool(np.all(np.diff(t) > 0)))
    same = (np.array_equal(neural.ticks, dec.ticks)
            and np.array_equal(neural.ticks, body.ticks))
    s_check("all streams share one brain_tick lattice", same)
    s_check("sim_time present + monotonic in body",
            "sim_time" in body.columns
            and bool(np.all(np.diff(body.column("sim_time")) > 0)))

    # population metadata (manifest)
    defs = run.manifest.get("population_definitions", {})
    needed = list(POPULATION_NAMES)
    s_check("all 14 populations defined in manifest",
            all(n in defs for n in needed),
            str([n for n in needed if n not in defs]))

    meta_ok = True
    for n in needed:
        d = defs.get(n, {})
        for fld in ("member_count", "selection_source",
                    "member_indices_sha256", "member_id_space"):
            if d.get(fld) in (None, ""):
                meta_ok = False
                print(f"      {n}: missing {fld}")
        if d.get("member_id_space") != FIRED_EVENT_ID_SPACE:
            meta_ok = False
            print(f"      {n}: id_space={d.get('member_id_space')!r}")
    s_check("population metadata complete (count/source/sha/id_space)", meta_ok)

    cnt_ok = all(defs.get(n, {}).get("member_count")
                 == POPULATION_PROVENANCE[n].member_count for n in needed)
    s_check("member_count matches frozen expectations", cnt_ok)
    sha_ok = all(defs.get(n, {}).get("member_indices_sha256")
                 == POPULATION_PROVENANCE[n].member_indices_sha256 for n in needed)
    s_check("member_indices_sha256 matches frozen expectations", sha_ok)

    # DNg100 curated selection source
    for side in ("L", "R"):
        n = f"DNg100_forward_{side}"
        src = defs.get(n, {}).get("selection_source", "")
        s_check(f"{n} selection_source is curated group_forward_{side}",
                f"group_forward_{side}" in src, src)

    # per-tick neural columns (real names: spike_count, mean_rate_hz_per_neuron)
    # The NEURAL stream records the 12 NEURAL_POPULATION_NAMES (raw sensory +
    # descending). The 2 steering populations are a decoder readout cohort and
    # live in the decoder stream, NOT as a raw population column.
    s_check("neural column 'spike_count'", "spike_count" in neural.columns)
    s_check("neural column 'mean_rate_hz_per_neuron'",
            "mean_rate_hz_per_neuron" in neural.columns)
    n_neural = len(NEURAL_POPULATION_NAMES)
    s_check("neural spike_count has one column per NEURAL population",
            neural.column("spike_count").shape[1] == n_neural,
            f"{neural.column('spike_count').shape} vs {n_neural} neural populations")

    # decoder columns
    for k in ("steering_population_rate_L_200ms", "steering_population_rate_R_200ms",
              "steering_delta_pop", "steering_delta_corr", "steering_baseline",
              "turn_cmd", "forward_cmd", "reverse_cmd", "escape_cmd",
              "behavior_state"):
        s_check(f"decoder column {k!r}", k in dec.columns)

    print("  " + "-" * 68)
    print("  SEMANTIC sufficiency (does the data actually carry activity?)")
    print("  " + "-" * 68)

    # ---------- SEMANTIC ----------------------------------------------------
    sc = neural.column("spike_count")            # (n_ticks, n_pops)
    mr = neural.column("mean_rate_hz_per_neuron")
    n_ticks = sc.shape[0]
    total_spikes = int(sc.sum())
    m_check("population spike_count is non-zero somewhere",
            total_spikes > 0,
            f"ALL population spike counts are zero over {n_ticks} ticks "
            f"-- the neural activity field is a placeholder, not measurement")

    # which populations ever fired
    neural_names = list(NEURAL_POPULATION_NAMES)
    ever = {neural_names[j]: int(sc[:, j].sum())
            for j in range(sc.shape[1])}
    active = [n for n, v in ever.items() if v > 0]
    print(f"      raw neural populations with any activity: "
          f"{active if active else 'NONE'}")

    # fired events: recorded flag vs actually stored
    if "fired_recorded" in neural.columns:
        fr = neural.column("fired_recorded")
        m_check("fired_recorded is a real bool array", fr.dtype == np.bool_ or
                set(np.unique(fr)).issubset({True, False}))
        declared = bool(fr.all())
        if "fired_count" in neural.columns:
            fc = neural.column("fired_count")
            stored = "fired_row_indices" in neural.columns
            real = int(fc.sum())
            m_check(
                "individual firings actually stored (not just declared recorded)",
                (not declared) or (stored and real > 0),
                f"fired_recorded=True but fired_count total={real} and "
                f"fired_row_indices stored={stored}: firings are DECLARED "
                f"recorded yet EMPTY. A viewer cannot show a raster from this.")

    # decoder rolling rate non-trivial
    rl = dec.column("steering_population_rate_L_200ms")
    rr = dec.column("steering_population_rate_R_200ms")
    m_check("decoder rolling rate is non-zero somewhere",
            float(np.abs(rl).max()) > 0 or float(np.abs(rr).max()) > 0,
            "both decoder rolling rates are identically zero")

    # SEMANTIC SEPARATION: raw 20ms vs 200ms rolling
    # both are 'Hz/neuron' but different observables. Raw for a 6-cell cohort:
    # 1 spike -> 1/(6*0.02)=8.333 ; rolling 1 spike -> 1/(6*0.2)=0.8333.
    print(f"      raw 20ms single-spike scale = 1/(6*0.02) = {1/(6*0.02):.4f} Hz/neuron")
    print(f"      rolling 200ms single-spike scale = 1/(6*0.2) = {1/(6*0.2):.4f} Hz/neuron")
    # The decoder's 200 ms rolling rate must be an integer number of its own
    # single-spike quantum q200 = 1/(n_side * 0.2). Check the QUANTA of the whole
    # series, not the max (the max is just count*q200 for the busiest window).
    if float(np.abs(rl).max()) > 0 or float(np.abs(rr).max()) > 0:
        vals = np.concatenate([rl, rr])
        nz = vals[np.abs(vals) > 1e-12]
        q200 = 1.0 / (6 * 0.200)
        ratios = np.abs(nz) / q200
        near_int = np.allclose(ratios, np.round(ratios), atol=1e-6)
        m_check("decoder rate values are integer multiples of the 200ms quantum",
                near_int,
                f"max deviation from nearest integer multiple: "
                f"{np.max(np.abs(ratios - np.round(ratios))):.3e}")
        print(f"      decoder value range: [{nz.min():.4f}, {nz.max():.4f}] "
              f"Hz/neuron = {int(round(abs(nz.min())/q200))}.."
              f"{int(round(abs(nz.max())/q200))} x q200")

    # behavior columns carry real gated states
    bs = dec.column("behavior_state")
    uniq = sorted(set(str(x) for x in np.unique(bs)))
    m_check("behavior_state carries gated states (not constant placeholder)",
            len(uniq) >= 1 and uniq != ["ACTIVE"],
            f"unique={uniq}")
    print(f"      behavior_state values seen: {uniq}")
    esc = dec.column("escape_cmd")
    print(f"      escape_cmd True count: {int(np.sum(esc.astype(bool)))}")

    print("=" * 72)
    struct_ok = not FAILED
    sem_ok = struct_ok and len(SEM) >= 1
    if struct_ok and total_spikes > 0:
        verdict = "VIS2A_SUFFICIENT"
    elif struct_ok:
        verdict = "VIS2A_STRUCTURALLY_SUFFICIENT_SEMANTICALLY_EMPTY"
    else:
        verdict = "VIS2A_INSUFFICIENT"
    print(verdict)
    print(f"  structural passed: {len(STRUCT)}  failed: {len(FAILED)}")
    print(f"  semantic passed:   {len(SEM)}")
    if FAILED:
        print("  failed: " + ", ".join(FAILED))
    print("=" * 72)
    return 0 if verdict == "VIS2A_SUFFICIENT" else (2 if struct_ok else 1)


if __name__ == "__main__":
    sys.exit(main())
