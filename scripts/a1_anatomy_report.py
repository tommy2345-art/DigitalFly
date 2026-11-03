"""V1.2 A1 -- anatomical analysis report for one recording.

Read-only. Writes ONLY into the output folder (default
``recordings/<recording>/a1_anatomy``); it never touches the recording itself.

Outputs
-------
    A1_anatomy_summary.json   region table + per-tick fractions + peaks
    A1_anatomy_report.png     region sizes and per-region activity over time

Usage
-----
    .venv\\Scripts\\python.exe -X utf8 scripts\\a1_anatomy_report.py
    .venv\\Scripts\\python.exe -X utf8 scripts\\a1_anatomy_report.py ^
        recordings\\demo\\v1.1_canonical_full --level compartment
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", nargs="?",
                    default=str(REPO / "recordings" / "vis2a1" / "run_full"))
    ap.add_argument("--level", default="compartment",
                    choices=["compartment", "superclass"])
    ap.add_argument("--out", default=None,
                    help="output folder (default: <recording>/a1_anatomy)")
    ap.add_argument("--baseline-ticks", type=int, default=50)
    args = ap.parse_args()

    import telemetry as tel
    from visualization.whole_brain_model import WholeBrainActivityModel
    from visualization.anatomy import AnatomyModel

    rec = Path(args.recording).resolve()
    run = tel.read_run(rec)
    model = WholeBrainActivityModel(run)
    ana = AnatomyModel(model, level=args.level)

    if model.fired_record_state.value != "RECORDED":
        print("FULL-BRAIN FIRING NOT RECORDED for this recording -- "
              "anatomical report needs the fired stream.")
        return 2

    out = Path(args.out) if args.out else rec / "a1_anatomy"
    out.mkdir(parents=True, exist_ok=True)

    t0, t1 = model.tick_range
    ticks = list(range(t0, t1 + 1))
    table = ana.region_table()
    keys = [r.key for r in table]

    fractions = {k: [] for k in keys}
    fired = {k: [] for k in keys}
    total_fired = []
    for t in ticks:
        act = ana.region_activity(t)
        total_fired.append(sum(v["fired"] for v in act.values()))
        for k in keys:
            fractions[k].append(act[k]["fraction"])
            fired[k].append(act[k]["fired"])

    base = ana.baseline_fractions(window=args.baseline_ticks)
    peaks = {k: int(ticks[int(np.argmax(fractions[k]))]) for k in keys}
    disclosure = ana.disclosure()
    lc = ana.label_completeness()

    summary = {
        "recording": str(rec),
        "level": args.level,
        "id_space": model.id_space,
        "brain_npz_sha256": model.npz_sha256,
        "disclosure": disclosure,
        "label_completeness": lc,
        "tick_range": [int(t0), int(t1)],
        "n_ticks": len(ticks),
        "n_neurons": model.n_neurons,
        "n_located": model.n_located,
        "n_unlocated": model.n_unlocated,
        "regions": [
            {
                "key": r.key,
                "label": r.label,
                "n_total": r.n_total,
                "n_located": r.n_located,
                "derived": r.derived,
                "baseline_fraction": base.get(r.key, 0.0),
                "peak_fraction": float(np.max(fractions[r.key])) if fractions[r.key] else 0.0,
                "peak_tick": peaks[r.key],
                "mean_fired_per_tick": float(np.mean(fired[r.key])) if fired[r.key] else 0.0,
            }
            for r in table
        ],
        "total_fired_per_tick": {
            "min": int(np.min(total_fired)),
            "max": int(np.max(total_fired)),
            "mean": float(np.mean(total_fired)),
        },
    }
    (out / "A1_anatomy_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    # ---- plot ------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = {r.key: r.color for r in table}
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 2.2]})

    order = sorted(table, key=lambda r: r.n_total)
    ax1.barh([r.label for r in order], [r.n_total for r in order],
             color=[palette[r.key] for r in order])
    ax1.set_xlabel("neurons (dataset)")
    ax1.set_title(f"Region sizes -- {args.level}\n{disclosure}", fontsize=8)
    for i, r in enumerate(order):
        ax1.text(r.n_total, i, f" {r.n_total:,}", va="center", fontsize=8)
    ax1.set_xlim(0, max(r.n_total for r in order) * 1.18)

    for r in table:
        ax2.plot(ticks, fractions[r.key], color=palette[r.key], lw=1.4,
                 label=r.label)
    ax2.set_xlabel("brain_tick")
    ax2.set_ylabel("located fired fraction of the region")
    ax2.set_title("Per-region activity (recorded, not smoothed)", fontsize=9)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(out / "A1_anatomy_report.png", dpi=140)
    plt.close(fig)

    print(f"A1 report written to {out}")
    for r in sorted(summary["regions"], key=lambda x: -x["n_total"]):
        print(f"  {r['label']:<20} n={r['n_total']:>7,}  loc={r['n_located']:>7,}"
              f"  peak={r['peak_fraction']*100:5.2f}%@tick {r['peak_tick']}"
              f"  base={r['baseline_fraction']*100:5.2f}%")
    print(f"  total fired/tick: mean={summary['total_fired_per_tick']['mean']:.0f}"
          f" min={summary['total_fired_per_tick']['min']}"
          f" max={summary['total_fired_per_tick']['max']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
