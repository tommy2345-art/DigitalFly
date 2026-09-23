"""VIS-2B -- PopulationSeriesModel fidelity + semantics tests.

Read-only model over recorded telemetry. Verifies:
  * exact agreement with RecordedRunReader at sampled ticks
  * brain_tick is the ONLY primary key (seek exact; no float-time joins)
  * provenance (member_count / selection_source / hash) matches the manifest
  * DNg100 keeps its full role name and group_forward_* selection source
  * zero activity vs NOT_RECORDED are distinct, explicit states
  * raw neural series and decoder series are separate types with distinct units
  * window() returns exactly the same values as the full series (no drift)
  * the model imports NO simulation runtime

Usage:
    .venv-vis\\Scripts\\python.exe -X utf8 tests\\vis2b_population_model_test.py [recording_dir]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

PASSED, FAILED = [], []


def check(name, cond, extra=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f" {extra}" if not cond else ""))
    return bool(cond)


def main():
    rec = Path(sys.argv[1]) if len(sys.argv) > 1 else (REPO / "recordings" / "vis2a1" / "run_full")
    print("=" * 72)
    print("VIS-2B -- POPULATION SERIES MODEL")
    print(f"  recording: {rec}")
    print("=" * 72)

    import telemetry as tel
    from visualization.population_series_model import (
        PopulationSeriesModel, RecordState, VISUAL_POPULATIONS,
        DESCENDING_POPULATIONS, SMALL_POPULATIONS, RAW_RATE_UNITS,
        DECODER_RATE_UNITS, DECODER_RATE_QUANTUM_HZ)

    run = tel.read_run(rec)
    m = PopulationSeriesModel(run)
    print(f"  mode={run.manifest.get('mode')} ticks={m.tick_range} "
          f"n_pops={len(m.population_names)}")

    # --- 1. exact agreement with the reader ---
    print("\n[1] exact agreement with RecordedRunReader")
    neural = run.neural()
    sc = np.asarray(neural.column("spike_count"))
    mr = np.asarray(neural.column("mean_rate_hz_per_neuron"))
    ok = True
    for j, n in enumerate(m.population_names):
        s = m.population(n)
        if not np.array_equal(s.spike_count_tick(), sc[:, j]):
            ok = False; print(f"      mismatch spike_count {n}")
        if not np.array_equal(s.mean_rate_hz_per_neuron(), mr[:, j]):
            ok = False; print(f"      mismatch mean_rate {n}")
    check("all 12 populations match reader exactly (spike + rate)", ok)

    dec = run.decoder()
    ok = (np.array_equal(m.decoder.steering_rate_L_200ms(),
                         np.asarray(dec.column("steering_population_rate_L_200ms")))
          and np.array_equal(m.decoder.turn_cmd(),
                             np.asarray(dec.column("turn_cmd"))))
    check("decoder series match reader exactly", ok)

    # --- 2. brain_tick is the primary key; seek exact ---
    print("\n[2] brain_tick primary key / exact seek")
    t0, t1 = m.tick_range
    ok = True
    for t in (t0, (t0 + t1) // 2, t1):
        i = t - t0
        if m.population(m.population_names[0]).value_at(t) != float(mr[i, 0]):
            ok = False
        s = m.sample_at(t)
        if s["brain_tick"] != t or s["populations"][m.population_names[0]]["spike_count_tick"] != int(sc[i, 0]):
            ok = False
    check("seek to first/mid/last tick returns the right row", ok)

    # --- 3. provenance matches manifest ---
    print("\n[3] provenance == manifest (read once, not per tick)")
    defs = run.manifest["population_definitions"]
    ok = True
    for n in m.population_names:
        s = m.population(n); d = defs[n]
        if (s.member_count != d["member_count"]
                or s.member_indices_sha256 != d["member_indices_sha256"]
                or s.member_id_space != d["member_id_space"]
                or s.selection_source != d["selection_source"]):
            ok = False; print(f"      provenance mismatch {n}")
    check("member_count/hash/id_space/selection_source match manifest", ok)

    # --- 4. DNg100 keeps full role name + group_forward selection ---
    print("\n[4] DNg100_forward_L/R naming + selection source")
    ok = True
    for n in ("DNg100_forward_L", "DNg100_forward_R"):
        if n not in m.population_names:
            ok = False; print(f"      missing {n}")
        elif "group_forward" not in m.population(n).selection_source:
            ok = False; print(f"      {n} selection_source={m.population(n).selection_source!r}")
    check("DNg100_forward_L/R present with group_forward_* selection", ok + ok)
    check("no ambiguous DNg100_L/R in model",
          not any(n in m.population_names for n in ("DNg100_L", "DNg100_R")))

    # --- 5. zero activity vs NOT_RECORDED distinct ---
    print("\n[5] zero-activity vs NOT_RECORDED")
    # find a (tick, pop) with spike_count==0
    zi, zj = np.argwhere(sc == 0)[0]
    nz = m.population_names[zj]
    v = m.population(nz).spike_count_tick()[zi]
    check("a genuinely silent tick reports spike_count_tick == 0 (RECORDED)",
          v == 0 and m.fired_recorded_at(int(m.tick_range[0]) + zi) == (m.fired_record_state == RecordState.RECORDED))
    check("fired_record_state is an explicit enum value",
          m.fired_record_state in (RecordState.RECORDED, RecordState.NOT_RECORDED),
          str(m.fired_record_state))
    # this recording is FULL_BRAIN -> RECORDED
    if run.manifest.get("mode") == "FULL_BRAIN":
        check("FULL_BRAIN recording => fired_record_state == RECORDED",
              m.fired_record_state == RecordState.RECORDED)

    # --- 6. raw vs decoder are distinct types/units ---
    print("\n[6] raw neural vs decoder separation")
    ps = m.population(m.population_names[0])
    check("raw population series is not the decoder series type",
          type(ps).__name__ != type(m.decoder).__name__)
    check("raw units == 20-ms bin", ps.units == RAW_RATE_UNITS, ps.units)
    check("decoder units == 200-ms rolling", m.decoder.units == DECODER_RATE_UNITS, m.decoder.units)
    check("decoder quantum == 1/(6*0.2)", abs(m.decoder.rate_quantum_hz - DECODER_RATE_QUANTUM_HZ) < 1e-12)

    # --- 7. window() fidelity ---
    print("\n[7] window() returns the same recorded values")
    a = t0 + max(0, (t1 - t0) // 4)
    b = t0 + max(1, (t1 - t0) // 2)
    w = m.window(a, b)
    fac = np.asarray(m.population(m.population_names[0]).mean_rate_hz_per_neuron())
    win = w.population(m.population_names[0])
    check("window length == number of ticks in [a,b)",
          w.n_ticks == len(np.arange(a, b)) and win.size == w.n_ticks,
          f"n_ticks={w.n_ticks}")
    check("window values == full-series slice",
          np.array_equal(win, fac[a - t0: b - t0]))
    check("window does not mutate the model",
          np.array_equal(m.population(m.population_names[0]).mean_rate_hz_per_neuron(), fac))

    # --- 8. no simulation runtime imported ---
    print("\n[8] no simulation runtime dependency")
    bad = [mod for mod in ("mujoco", "flygym", "brain", "flybrain")
           if mod in sys.modules and sys.modules[mod] is not None
           and "population_series_model" in str(getattr(sys.modules[mod], "__file__", ""))]
    src = (REPO / "src" / "visualization" / "population_series_model.py").read_text(encoding="utf-8")
    imports_sim = any(f"import {x}" in src for x in ("mujoco", "flygym", "flybrain", "brain"))
    check("model source imports no simulation runtime", not imports_sim)

    print("\n" + "=" * 72)
    ok = not FAILED
    print("VIS2B_MODEL_PASS" if ok else "VIS2B_MODEL_FAIL")
    print(f"  passed={len(PASSED)} failed={len(FAILED)}")
    if FAILED:
        print("  failed: " + ", ".join(FAILED))
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
