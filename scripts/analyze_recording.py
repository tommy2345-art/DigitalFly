"""Analyze a DigitalFly recording. READ-ONLY.

Prints a numeric summary and (unless --no-plot) saves a PNG figure next to the
recording. Never re-simulates, never writes into the recording.

Usage:
  .venv-vis\\Scripts\\python.exe -X utf8 scripts\\analyze_recording.py <recording_dir> [--no-plot]
  .venv-vis\\Scripts\\python.exe -X utf8 scripts\\analyze_recording.py            # canonical demo
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import telemetry as tel  # noqa: E402

DEFAULT = REPO / "recordings" / "demo" / "v1.1_canonical_full"


def col(stream, *names):
    for n in names:
        try:
            v = stream.column(n)
            return np.asarray(v)
        except Exception:
            continue
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", nargs="?", default=str(DEFAULT))
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    rec = Path(args.recording)
    if not rec.is_absolute():
        # accept both "recordings/foo" and "demo/v1.1_canonical_full"
        cand = REPO / rec
        if cand.exists():
            rec = cand
        else:
            rec = REPO / "recordings" / rec
    if not rec.exists():
        print(f"not found: {rec}")
        return 2

    rr = tel.read_run(rec)
    nt = rr.neural()
    ticks = np.asarray(nt.ticks)
    t0, t1 = int(ticks[0]), int(ticks[-1])

    print("=" * 68)
    print(f"recording      : {rec}")
    print(f"status         : {rr.status}  (complete={rr.complete})")
    print(f"seed           : {rr.seed}")
    print(f"ticks          : {rr.ticks_recorded}   ({t0} .. {t1})")
    print(f"duration       : {rr.ticks_recorded * 0.020:.3f} s")
    print(f"populations    : {rr.population_names()}")
    print("=" * 68)

    fired = col(nt, "fired_count", "fired_total", "n_fired")
    if fired is not None:
        print(f"[whole-brain]")
        print(f"  fired events total : {int(fired.sum()):,}")
        print(f"  max fired / tick   : {int(fired.max()):,}  @ tick {int(ticks[int(fired.argmax())])}")
        print(f"  mean fired / tick  : {fired.mean():,.1f}")

    loc = col(nt, "fired_located", "located_fired", "n_located_fired")
    unloc = col(nt, "fired_unlocated", "unlocated_fired", "n_unlocated_fired")
    if loc is not None and unloc is not None:
        tot = loc + unloc
        frac = unloc.sum() / max(1, tot.sum())
        print(f"  located/rendered   : {int(loc.sum()):,}")
        print(f"  unlocated (count)  : {int(unloc.sum()):,}   ({frac:.3f} of fired)")

    # lateralisation: LC10a_L vs LC10a_R (moving target pathway)
    ll = col(nt, "LC10a_L")
    lr = col(nt, "LC10a_R")
    if ll is not None and lr is not None:
        d = ll - lr
        i = int(np.argmax(np.abs(d)))
        print(f"[LC10a lateralisation]")
        print(f"  max |L-R|          : {int(np.abs(d).max()):,}  @ tick {int(ticks[i])}")

    # events (escape etc.)
    ev = rr.events()
    if ev:
        kinds = {}
        for e in ev:
            k = e.get("kind") or e.get("type") or e.get("event") or "?"
            kinds[k] = kinds.get(k, 0) + 1
        print(f"[events]  {kinds}")

    # ---- plot ----
    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
            if fired is not None:
                ax[0].plot(ticks, fired, lw=0.8)
                ax[0].set_ylabel("whole-brain fired / tick")
            if ll is not None and lr is not None:
                ax[1].plot(ticks, ll, lw=0.8, label="LC10a_L")
                ax[1].plot(ticks, lr, lw=0.8, label="LC10a_R")
                ax[1].set_ylabel("LC10a (target)")
                ax[1].legend(loc="upper right", fontsize=8)
            tau = col(nt, "turn_cmd", "turn")
            if tau is not None:
                ax[2].plot(ticks, tau, lw=0.8, color="tab:red")
                ax[2].set_ylabel("turn command")
            ax[2].set_xlabel("brain_tick")
            fig.suptitle(f"{rec.name}  ({t0}..{t1}, seed {rr.seed})")
            fig.tight_layout()
            out_png = rec / "analysis.png"
            fig.savefig(out_png, dpi=120)
            print(f"[plot] saved -> {out_png}")
        except Exception as e:
            print(f"[plot] skipped ({type(e).__name__}: {e})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
