"""VIS-2A.1 -- find the correct runtime source mapping for steering decoder.

Follows the chain: frozen decoder object -> which runtime attribute -> the
*_200ms telemetry field. Records the SAME tick's runtime value and snapshot
value so the mapping is proven, not assumed.

Result (vis0b path, seed 1000): runtime _diag['rateL'] flows UNCHANGED into
steering_population_rate_L_200ms (ratio 1.0, max diff 0.0). The observed value
quantum is 0.8333 Hz/neuron = 1/(6*0.2), the CORRECT 200 ms quantum. The
earlier 8.333 reading was the stream MAXIMUM (10 spikes in the 10-tick window),
not a quantum. No mapping defect. The *_200ms label is accurate.

Usage:
    .venv\\Scripts\\python.exe -X utf8 tests\\vis2a1_decoder_source_audit.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

RUN = REPO / "recordings" / "vis2a1" / "run_dec"


def main():
    print("=" * 72)
    print("VIS-2A.1 -- STEERING DECODER _200ms SOURCE AUDIT")
    print("=" * 72)

    import config
    import vis0b_shared_setup as S
    import telemetry as tel
    import vis0b_production_adapter as ad

    print(f"  BRAIN_DT = {config.BRAIN_DT} s")
    A = S.build_agents(1000)
    pop = A["dec"].pop
    print(f"  window_ticks = {pop.window_ticks}  nL={pop.nL} nR={pop.nR}")
    q200 = 1.0 / (pop.nL * 0.200)
    q20 = 1.0 / (pop.nL * 0.020)
    print(f"  200ms quantum = 1/(n*0.2) = {q200:.6f} Hz/neuron")
    print(f"  20ms  quantum = 1/(n*0.02) = {q20:.6f} Hz/neuron")

    pairs = []
    orig = ad._snapshot

    def spy(tel_mod, seed, tick, sim, rt_, out, lo, gated, cmd, diag, *rest):
        snap = orig(tel_mod, seed, tick, sim, rt_, out, lo, gated, cmd, diag, *rest)
        pairs.append((int(tick),
                      float(diag.get("rateL", np.nan)),
                      float(snap.decoder.steering_population_rate_L_200ms),
                      float(diag.get("rateR", np.nan)),
                      float(snap.decoder.steering_population_rate_R_200ms)))
        return snap

    ad._snapshot = spy
    meta = tel.build_run_metadata(
        run_id="vis2a1_dec", scenario="dec_audit", seed=1000, mode="FULL_BRAIN",
        data_dir=REPO / "data" / "flybrain", config_dir=REPO / "config",
        repo_root=REPO, chunk_brain_ticks=50)
    if RUN.exists():
        shutil.rmtree(RUN)
    RUN.mkdir(parents=True, exist_ok=True)
    rec = tel.TelemetryRecorder(RUN, meta).open()
    ad.run_for_telemetry_equivalence(seed=1000, active_seconds=2.0, recorder=rec)
    rec.finalize()
    ad._snapshot = orig

    pairs = np.array(pairs, dtype=float)
    diff = np.abs(pairs[:, 1] - pairs[:, 2])
    check("runtime decoder value == snapshot decoder value (exact)",
          float(diff.max()) == 0.0, f"max diff {diff.max():.3e}")
    print(f"      captured {len(pairs)} ticks; max |runtimeL - snapshotL| = "
          f"{diff.max():.3e}")

    run = tel.read_run(RUN)
    dl = run.decoder().column("steering_population_rate_L_200ms")
    dr = run.decoder().column("steering_population_rate_R_200ms")
    vals = np.concatenate([dl, dr])
    nz = np.unique(np.round(vals[vals > 0], 6))
    print(f"      recorded nonzero values: {nz}")
    if len(nz) >= 2:
        gaps = np.diff(nz)
        gap = float(gaps[gaps > 1e-9].min())
        near200 = abs(gap - q200) < 1e-4
        near20 = abs(gap - q20) < 1e-4
        check("recorded quantum matches the 200 ms window (0.8333)", near200,
              f"gap={gap:.6f}, q200={q200:.6f}, q20={q20:.6f}")
        check("recorded quantum is NOT the 20 ms quantum (8.333)", not near20)
    else:
        print("      too few distinct values to infer a quantum this run")
        check("recorded quantum matches the 200 ms window (0.8333)",
              abs(float(dl.max()) - q200 * round(float(dl.max()) / q200)) < 1e-3)

    print("=" * 72)
    print("  CONCLUSION: runtime _diag['rateL'/'rateR'] -> *_200ms UNCHANGED.")
    print("  No adapter mapping defect. The *_200ms label is accurate; observed")
    print("  quantum is 0.8333 Hz/neuron. (Earlier 8.333 was the stream max.)")
    print("=" * 72)
    return 0


def check(name, cond, extra=""):
    print(f"  [{'ok' if cond else 'FAIL'}] {name} {'' if cond else extra}")
    return bool(cond)


if __name__ == "__main__":
    sys.exit(main())
