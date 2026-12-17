"""6A3-D1 — no-stimulation escape-baseline diagnostic (minimal, no param change).

Question: the seed-2003 tick-2 escape observed in 6A3 looming trials — is it
  (I)  deterministic STARTUP transient (one escape near t≈0, then silent), or
  (II) PERSISTENT/spontaneous escape (repeats through a long run), or
  (III) a one-shot event with no clear startup-transient character?

Protocol (NO parameter changes, NO vision, NO injection):
  - seeds 2000..2004
  - vision injection = 0, LC4 injection = 0, LPLC2 injection = 0  (brain.step() with no inject)
  - run 30 s (at brain dt) = 1500 brain ticks
  - record: escape trigger events, tick of each, DNp01 ... we log the escape
    decoder inputs (escape_L / escape_R rates via decoder diag), and the full
    MotorDecoder decision each tick.

We mirror the EXACT settle+decode convention used by the 6A3 looming harness:
  0.5 s settle, baseline finalize, then decode each subsequent tick.
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src"))
import config
from brain import Brain
from motor import MotorDecoder

CAL = config.load_motor_calibration()
SEEDS = [2000, 2001, 2002, 2003, 2004]
RUN_S = 30.0
N_TICKS = int(RUN_S / config.BRAIN_DT)          # ~1500
SETTLE_TICKS = int(0.5 / config.BRAIN_DT)        # same as 6A3 looming harness

OUT = ROOT / "logs" / "step6a3" / "step6a3d1_baseline.json"

print("6A3-D1 no-stim escape-baseline diagnostic")
print(f"seeds={SEEDS}  dur={RUN_S}s  ticks={N_TICKS}  settle={SETTLE_TICKS}  injection=NONE")

results = {}
for sd in SEEDS:
    b = Brain(seed=sd)
    m = MotorDecoder(b, calibration=CAL)
    # settle (no injection), exactly as the looming harness does
    for _ in range(SETTLE_TICKS):
        b.step()
    m.window.clear()
    if hasattr(m, "finalize_baseline"):
        try:
            m.finalize_baseline()
        except Exception:
            pass
    events = []
    raw_esc_hist = []
    for t in range(N_TICKS):
        fired = b.step()                       # NO injection
        m.update(fired)
        cmd = m.decode()
        raw = m._rate("escape_L") + m._rate("escape_R")
        raw_esc_hist.append(float(raw))
        if cmd.get("escape"):
            events.append(t)
    results[sd] = {
        "n_ticks": N_TICKS,
        "escape_events": events,
        "n_escape": len(events),
        "first_escape_tick": (events[0] if events else None),
        "escapes_after_tick_5": [e for e in events if e > 5],
        "escape_rate_min": float(np.min(raw_esc_hist)),
        "escape_rate_max": float(np.max(raw_esc_hist)),
        "escape_rate_mean": float(np.mean(raw_esc_hist)),
    }
    print(f"  seed {sd}: n_escape={len(events)} first={events[0] if events else None} "
          f"events={events[:12]}{'...' if len(events) > 12 else ''}")

# classify each seed
print("\n--- classification ---")
verdicts = {}
for sd, r in results.items():
    ev = r["escape_events"]
    if not ev:
        cls = "CLEAN_baseline_quiet"
    elif len(ev) == 1 and ev[0] <= 5:
        cls = "I_startup_transient_single_early"
    elif len(ev) == 1:
        cls = "III_single_event_no_clear_transient"
    else:
        if all(e <= 5 for e in ev):
            cls = "I_startup_transient_cluster_early"
        else:
            cls = "II_persistent_or_recurrent"
    verdicts[sd] = cls
    print(f"  seed {sd}: {cls}")

OVERALL = {sd: verdicts[sd] for sd in SEEDS}
print("\n6A3-D1 summary:")
print(json.dumps({str(k): results[k] for k in SEEDS}, indent=1)[:1200])
OUT.write_text(json.dumps({"seeds": {str(k): v for k, v in results.items()},
                           "verdicts": {str(k): v for k, v in verdicts.items()}},
                          indent=2), encoding="utf-8")
print(f"\nsaved -> {OUT}")
