"""Entry point for the digital fly.

Usage:
    python src/main.py            # run indefinitely (Ctrl-C to stop)
    python src/main.py --ticks 100
    python src/main.py --seconds 60
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# make `src` importable as a flat package
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scheduler import Scheduler


def main():
    ap = argparse.ArgumentParser(description="MaleCNS + NeuroMechFly digital fly")
    ap.add_argument("--ticks", type=int, default=None, help="max brain ticks")
    ap.add_argument("--seconds", type=float, default=None, help="max simulated seconds")
    args = ap.parse_args()

    Scheduler().run(max_ticks=args.ticks, target_sim_seconds=args.seconds)


if __name__ == "__main__":
    main()
