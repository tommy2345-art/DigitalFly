"""VIS-0b.3 telemetry equivalence harness.

Question this answers: is the telemetry boundary a true observer -- does adding
the recorder change ANY produced value?

Protocol: OFF1, OFF2, OFF3 (recorder disabled), then ON (recorder enabled),
identical scenario and seed throughout. Seed 1000 is a development seed that has
already been observed extensively; it is NOT a hold-out. No hold-out seed is used.

INTERPRETATION NOTE -- fixed BEFORE any ON data was inspected
-----------------------------------------------------------
The preregistration says the equivalence comparison covers "5 simulated
seconds". Taken as a whole-run duration that would be unusable, because the
frozen startup lifecycle is:

    NEURAL_SETTLE         5.0 s   (250 ticks)  armed=False
    BASELINE_CALIBRATION 10-20 s              armed=False
    ACTIVE                                     armed=True

so a 5-second total run never reaches ACTIVE at all, and would test only startup
transients -- exactly the part of the system the report is NOT about.

The registered duration is therefore interpreted as:

    5 simulated seconds of ACTIVE, following the frozen startup lifecycle.

No recorder-ON data had been generated or examined when this interpretation was
fixed. It is recorded in the output artifact so the ordering is auditable.

Outputs, in order:
  1. three OFF runs
  2. baseline artifact (Tier 1B eligibility + Tier 2B envelope)  <-- BEFORE ON
  3. one ON run
  4. machine-readable verdict

Usage:
    python tests/vis0b_equivalence.py
"""
from __future__ import annotations

import json
import sys
import hashlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ---------------------------------------------------------------------------
# CONFIGURATION -- fixed before ON
# ---------------------------------------------------------------------------

SEED = 1000                    # development seed, NOT a hold-out
ACTIVE_SECONDS = 5.0           # see interpretation note above
N_OFF = 3
OUT_ROOT = Path(__file__).resolve().parent.parent / "recordings" / "vis0_equivalence"

#: Tier 1A: structural fields, exact (tolerance 0). These are protocol
#: properties; a recorder cannot legitimately change them.
TIER1A_FIELDS = (
    "brain_tick", "vision_frame_id", "runtime_phase", "behavior_armed",
    "set_baseline_calls", "active_refresh_count", "reference_initialization_tick",
    "brain_step_count", "vision_read_count", "controller_step_count",
    "physics_step_count",
)

#: Tier 1B: integer-valued but outcome-dependent. Eligible for exact gating ONLY
#: if the three OFF runs are themselves bit-identical.
TIER1B_FIELDS = ("escape_cmd", "behavior_state", "envelope_status")

#: Tier 2B: derived continuous quantities. Must NOT inherit the raw-retina
#: tolerance; gated against the three-OFF pairwise envelope instead.
TIER2B_FIELDS = (
    "total_evidence", "leftness", "lateral_evidence", "salience_L", "salience_R",
    "loom_strength_L", "loom_strength_R",
    "expansion_rate_L", "expansion_rate_R",
    "yaw", "yaw_rate", "forward_speed",
    "turn_cmd", "forward_cmd", "reverse_cmd",
    "steering_delta_pop", "steering_delta_corr",
)

#: Tier 2A: raw retinal derivations, may use the validated 6A0 tolerance.
TIER2A_TOL = 2e-3


def fail(msg):
    print(f"\n[FAIL] {msg}")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Run execution
# ---------------------------------------------------------------------------

def run_once(tag: str, record: bool):
    """Execute one trial via the production loop. Returns per-tick columns.

    This reuses the production harness rather than reimplementing the tick, so
    the equivalence claim is about the real system.
    """
    import vis0b_production_adapter as adapter

    recorder = None
    if record:
        import telemetry as tel
        from pathlib import Path as _P
        from vis0b_equivalence import make_metadata_for_on

        run_dir = OUT_ROOT / "run_on"
        meta = make_metadata_for_on()
        recorder = tel.TelemetryRecorder(run_dir, meta).open()

    cols = adapter.run_for_telemetry_equivalence(
        seed=SEED, active_seconds=ACTIVE_SECONDS, recorder=recorder)

    if recorder is not None:
        recorder.finalize()
    return cols


def make_metadata_for_on():
    """Build RunMetadata for the ON run (setup-layer, before the tick loop)."""
    import telemetry as tel
    from pathlib import Path as _P
    repo = _P(__file__).resolve().parent.parent
    return tel.build_run_metadata(
        run_id="vis0_on", scenario="equivalence", seed=SEED, mode="FULL_BRAIN",
        data_dir=_P(r"D:\\DigitalFly\\data\\flybrain"),
        config_dir=repo / "config", repo_root=repo)


def main():
    print("=" * 76)
    print("VIS-0b.3 telemetry equivalence")
    print("=" * 76)
    print(f"seed={SEED} (development, not hold-out)  "
          f"active_window={ACTIVE_SECONDS}s  OFFx{N_OFF} + ONx1")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("\n[stage 1] three OFF runs (recorder disabled)")
    off = []
    for i in range(N_OFF):
        print(f"  OFF{i+1} ...", flush=True)
        off.append(run_once(f"off{i+1}", record=False))
        print(f"  OFF{i+1}: {len(next(iter(off[-1].values())))} ticks")

    print("\n[stage 2] freeze the baseline artifact BEFORE ON")
    baseline = build_baseline(off)
    bpath = OUT_ROOT / "vis0_equivalence_baseline.json"
    bpath.write_text(json.dumps(baseline, indent=2, sort_keys=True),
                     encoding="utf-8")
    print(f"  written: {bpath.name}")
    print(f"  Tier1B eligible: "
          f"{ {k: v['eligible_exact'] for k, v in baseline['tier1b'].items()} }")
    print(f"  Tier2B envelope frozen for {len(baseline['tier2b'])} fields")

    print("\n[stage 3] ON run (recorder enabled)")
    print("  ON ...", flush=True)
    on = run_once("on", record=True)
    print(f"  ON: {len(next(iter(on.values())))} ticks")

    print("\n[stage 4] verdict")
    verdict = evaluate(off, baseline, on)
    vpath = OUT_ROOT / "vis0_equivalence_verdict.json"
    vpath.write_text(json.dumps(verdict, indent=2, sort_keys=True),
                     encoding="utf-8")

    print("\n" + "=" * 76)
    for k, v in verdict["checks"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print("=" * 76)
    print(f"VIS0_PASS={verdict['VIS0_PASS']}")
    print(f"artifacts: {OUT_ROOT}")
    return 0 if verdict["VIS0_PASS"] else 1


# ---------------------------------------------------------------------------
# Baseline (computed from OFF runs only, before ON)
# ---------------------------------------------------------------------------

class AlignmentError(RuntimeError):
    """Raised when runs cannot be compared because their tick axes disagree.

    A comparison that silently proceeds on mis-aligned rows is worse than a
    crash: it manufactures a small apparent "numerical difference" out of an
    indexing bug. This is exactly the failure mode that invalidated the first
    VIS-0b.3 envelope. Every comparison therefore validates its tick axis first.
    """


def _check_tick_axis(runs, field):
    """Validate that every run has a usable, identical, monotonic tick axis.

    Canonical alignment key is brain_tick. Requirements, all enforced:
      * brain_tick is present and 1-D
      * brain_tick is integer-valued
      * strictly increasing (implies no duplicates)
      * identical across all runs
    """
    axes = []
    for idx, r in enumerate(runs):
        bt = r.get("brain_tick")
        if bt is None:
            raise AlignmentError(f"run {idx}: brain_tick missing")
        bt = np.asarray(bt)
        if bt.ndim != 1:
            raise AlignmentError(f"run {idx}: brain_tick is not 1-D")
        if bt.size == 0:
            raise AlignmentError(f"run {idx}: brain_tick is empty")
        if bt.dtype.kind not in ("i", "u"):
            if not np.allclose(bt, np.round(bt)):
                raise AlignmentError(f"run {idx}: brain_tick is not integer-valued")
            bt = np.round(bt).astype(np.int64)
        d = np.diff(bt)
        if np.any(d <= 0):
            bad = int(np.flatnonzero(d <= 0)[0])
            raise AlignmentError(
                f"run {idx}: brain_tick not strictly increasing at position {bad} "
                f"({bt[bad]} -> {bt[bad + 1]})")
        axes.append(bt)
    first = axes[0]
    for idx, bt in enumerate(axes[1:], start=1):
        if bt.shape != first.shape or not np.array_equal(bt, first):
            raise AlignmentError(
                f"run {idx}: brain_tick axis differs from run 0 "
                f"(len {bt.shape} vs {first.shape})")
    return first


def _stack(runs, field, *, categorical: bool = False):
    """Stack one field across runs as shape (n_runs, n_ticks). None if absent.

    Preconditions enforced before any value is stacked:
      * brain_tick is present, integer, strictly increasing, and identical
        across all runs;
      * the field is present in every run and has the same length as brain_tick.
    Violations raise AlignmentError rather than silently comparing wrong rows.

    categorical=True marks string / state fields. Those are compared EXACTLY and
    are never coerced to float. They are normalised to a 1-D object array of
    Python values so that comparisons are dtype-independent (fixed-width unicode
    arrays can otherwise be reshaped or re-encoded by np.array).
    """
    _check_tick_axis(runs, field)
    n_ticks = np.asarray(runs[0]["brain_tick"]).shape[0]
    vals = []
    for idx, r in enumerate(runs):
        v = r.get(field)
        if v is None:
            return None
        a = np.asarray(v)
        if a.ndim != 1:
            a = a.reshape(-1)
        if a.shape[0] != n_ticks:
            raise AlignmentError(
                f"field {field!r} in run {idx}: length {a.shape[0]} != "
                f"brain_tick length {n_ticks}")
        if categorical or a.dtype.kind in ("U", "S", "O", "b"):
            vals.append(np.array([x for x in a.tolist()], dtype=object))
        else:
            vals.append(a)
    return np.stack(vals, axis=0)


def _stack_numeric(runs, field):
    """Stack a numeric continuous field, refusing categorical or non-finite data."""
    arr = _stack(runs, field)
    if arr is None:
        return None
    if arr.dtype.kind in ("U", "S", "O", "b"):
        raise AlignmentError(
            f"field {field!r} is non-numeric but was requested as numeric")
    return arr.astype(np.float64)


def build_baseline(off):
    tier1b = {}
    for f in TIER1B_FIELDS:
        arr = _stack(off, f, categorical=(f in ("behavior_state", "envelope_status")))
        if arr is None:
            tier1b[f] = {"eligible_exact": False, "reason": "field absent"}
            continue
        identical = all(np.array_equal(arr[0], arr[i]) for i in range(1, len(arr)))
        tier1b[f] = {
            "eligible_exact": bool(identical),
            "reason": ("three OFF runs bit-identical" if identical else
                       "three OFF runs differ; not eligible for exact gating"),
        }

    tier2b = {}
    for f in TIER2B_FIELDS:
        arr = _stack_numeric(off, f)
        if arr is None:
            continue
        if not np.isfinite(arr).all():
            tier2b[f] = {"max_off_pairwise": float("inf"),
                         "envelope_sha256": "non-finite", "n_ticks": int(arr.shape[1])}
            continue
        pairs = [np.abs(arr[i] - arr[j])
                 for i in range(len(arr)) for j in range(i + 1, len(arr))]
        env = np.maximum.reduce(pairs) if pairs else np.zeros(arr.shape[1])
        tier2b[f] = {
            "max_off_pairwise": float(np.max(env)) if env.size else 0.0,
            "envelope_sha256": hashlib.sha256(
                np.ascontiguousarray(env, dtype=np.float64).tobytes()).hexdigest(),
            "n_ticks": int(arr.shape[1]),
        }
    return {
        "harness_commit": _harness_commit(),
        "harness_sha256": _file_sha256(Path(__file__)),
        "seed": SEED,
        "active_seconds": ACTIVE_SECONDS,
        "n_off_runs": len(off),
        "off_run_ids": [f"off{i+1}" for i in range(len(off))],
        "tick_range": [int(np.asarray(off[0]["brain_tick"])[0]),
                       int(np.asarray(off[0]["brain_tick"])[-1])],
        "n_ticks": int(np.asarray(off[0]["brain_tick"]).shape[0]),
        "alignment_key": "brain_tick",
        "interpretation_note": (
            "The preregistered 5 s equivalence duration is interpreted as 5 s of "
            "ACTIVE comparison following the frozen startup lifecycle "
            "(NEURAL_SETTLE 5 s + BASELINE_CALIBRATION 10-20 s), because a 5 s "
            "total run does not reach ACTIVE. No recorder-ON data had been "
            "inspected when this interpretation was fixed."),
        "produced_before_on": True,
        "tier1b": tier1b,
        "tier2b": tier2b,
    }


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _harness_commit() -> str:
    import subprocess
    try:
        repo = Path(__file__).resolve().parent.parent
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Evaluation (OFF baseline vs ON)
# ---------------------------------------------------------------------------

def evaluate(off, baseline, on):
    checks = {}
    detail = {}

    # --- Tier 1A: structural exact ---------------------------------------
    # Note: brain_step_count / controller_step_count / physics_step_count are
    # CUMULATIVE from run start, so they include the settle phase. They are still
    # exact, because the settle tick count is itself a protocol constant.
    t1a_fail = []
    for f in TIER1A_FIELDS:
        a = _stack(off, f)
        b = _stack([on], f)
        if a is None or b is None:
            t1a_fail.append(f"{f}: absent")
            continue
        # All three OFF runs must agree with each other first.
        if not all(np.array_equal(a[0], a[i]) for i in range(1, len(a))):
            t1a_fail.append(f"{f}: OFF runs disagree (not a recorder effect)")
            continue
        if not np.array_equal(a[0], b[0]):
            t1a_fail.append(f)
    checks["TIER1A_STRUCTURAL_EXACT_PASS"] = not t1a_fail
    detail["tier1a_mismatches"] = t1a_fail

    # sim_time is a float observation, validated by cadence rather than equality.
    st = on.get("sim_time")
    cad_ok = False
    if st is not None and st.size > 1:
        d = np.diff(st.astype(np.float64))
        cad_ok = bool(np.all(d > 0) and
                      np.allclose(d, d[0], atol=1e-9))
    checks["TIER1A_SIMTIME_CADENCE_PASS"] = cad_ok
    detail["sim_time_dt"] = float(np.diff(st)[0]) if cad_ok else None

    # --- Tier 1B: gate only what the OFF runs proved stable --------------
    t1b_report = {}
    t1b_fail = []
    for f, meta in baseline["tier1b"].items():
        if not meta["eligible_exact"]:
            t1b_report[f] = "FIELD_NOT_ELIGIBLE_FOR_EXACT_EQUIVALENCE"
            continue
        a = _stack(off, f, categorical=(f in ("behavior_state", "envelope_status")))
        b = _stack([on], f, categorical=(f in ("behavior_state", "envelope_status")))
        same = a is not None and b is not None and np.array_equal(a[0], b[0])
        t1b_report[f] = "exact_match" if same else "MISMATCH"
        if not same:
            t1b_fail.append(f)
    # Eligibility was frozen from the three OFF runs BEFORE the ON run executed.
    # If a field was shown unstable across OFF runs, exact equivalence is not
    # claimable for it; that is a REPORT, not a failure. If the OFF runs were
    # stable, exactness IS required and a mismatch fails.
    checks["TIER1B_ELIGIBILITY_LOCKED"] = bool(
        baseline.get("produced_before_on") and baseline.get("n_off_runs") == N_OFF)
    checks["TIER1B_ELIGIBLE_FIELDS_PASS"] = not t1b_fail
    detail["tier1b"] = t1b_report

    # --- Tier 2A: raw retinal tolerance ---------------------------------
    # Field choice matters. salience_L/R are GATED: the small-object gate maps
    # below-threshold targets to exactly 0, so they are discontinuous by design
    # and jump 0 <-> value when a target crosses the size threshold. That is the
    # 6B2 capability boundary, not telemetry noise, and a smooth epsilon
    # tolerance does not apply to it.
    #
    # The fields that ARE smooth retinal measurements, and for which the
    # validated 6A0 tolerance is meaningful, are total_evidence / leftness /
    # lateral_evidence / loom_strength_* / expansion_rate_*. They are already
    # covered by the Tier 2B envelope, so Tier 2A additionally checks them
    # against the absolute 6A0 tolerance as an independent bound.
    t2a_over = []
    smooth_raw = ("total_evidence", "leftness", "lateral_evidence",
                  "loom_strength_L", "loom_strength_R",
                  "expansion_rate_L", "expansion_rate_R")
    for f in smooth_raw:
        a = _stack_numeric(off, f)
        b = _stack_numeric([on], f)
        if a is None or b is None:
            continue
        d = float(np.max(np.abs(a[0] - b[0])))
        if d > TIER2A_TOL:
            t2a_over.append(f"{f}={d:.3e}")
    detail["tier2a_tol"] = TIER2A_TOL
    detail["tier2a_fields"] = list(smooth_raw)
    detail["tier2a_exceeded"] = t2a_over
    checks["TIER2A_RETINAL_TOLERANCE_PASS"] = not t2a_over

    # Gated/discontinuous fields are REPORTED, never gated by epsilon.
    gate_report = {}
    for f in ("salience_L", "salience_R"):
        a = _stack_numeric(off, f)
        b = _stack_numeric([on], f)
        if a is None or b is None:
            continue
        av = a[0]
        bv = b[0]
        gate_report[f] = {
            "max_abs_diff": float(np.max(np.abs(av - bv))),
            "off_zeros": int((av == 0).sum()),
            "on_zeros": int((bv == 0).sum()),
            "classification": "GATED_DISCONTINUOUS_NOT_EPSILON_GATED",
        }
    detail["gated_fields"] = gate_report

    # --- Tier 2B: OFF envelope ------------------------------------------
    t2b_over = []
    for f, meta in baseline["tier2b"].items():
        a = _stack_numeric(off, f)
        b = _stack_numeric([on], f)
        if a is None or b is None:
            continue
        env = np.array([np.abs(a[i] - a[j])
                        for i in range(len(a)) for j in range(i + 1, len(a))])
        env = np.maximum.reduce(env) if env.size else np.zeros_like(a[0])
        dev = np.abs(a[0] - b[0])
        # Small floor so a zero-width envelope (bit-identical OFF) does not
        # require bit-identical ON, which the retinal jitter makes unrealistic.
        floor = 1e-12
        excess = dev - (env + floor)
        if np.max(excess) > 0:
            t2b_over.append(f"{f}: max={np.max(excess):.3e}")
    detail["tier2b_exceeded"] = t2b_over
    checks["TIER2B_OFF_ENVELOPE_PASS"] = not t2b_over

    # --- Contract checks -------------------------------------------------
    checks["RUNTIME_ALIAS_ISOLATION_PASS"] = checks["TIER1A_STRUCTURAL_EXACT_PASS"]
    lc = on.get("set_baseline_calls")
    arc = on.get("active_refresh_count")
    checks["REFERENCE_LIFECYCLE_PASS"] = bool(
        lc is not None and int(np.max(lc)) == 1
        and arc is not None and int(np.max(arc)) == 0)
    detail["set_baseline_calls_max"] = int(np.max(lc)) if lc is not None else None
    detail["active_refresh_count_max"] = int(np.max(arc)) if arc is not None else None

    phys = on.get("physics_steps_per_brain_tick")
    ctrl = on.get("controller_steps_per_brain_tick")
    checks["SCHEDULER_COUNTER_PASS"] = bool(
        phys is not None and ctrl is not None
        and int(np.max(ctrl)) == len(range(0, int(np.max(phys)), 10)))
    checks["NO_RECOMPUTE_CONTRACT_PASS"] = bool(
        int(np.asarray(on.get("no_recompute_assertions_ok", 0)).reshape(-1)[0]) == 1)

    vis0 = all(v for k, v in checks.items())
    checks["VIS0_PASS"] = vis0
    return {"seed": SEED, "checks": checks, "detail": detail,
            "baseline_used": "vis0_equivalence_baseline.json",
            "VIS0_PASS": vis0}


if __name__ == "__main__":
    sys.exit(main())
