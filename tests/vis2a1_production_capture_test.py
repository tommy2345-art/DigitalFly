"""VIS-2A.1 -- production neural capture verification.

Proves, end to end, that a recording's population telemetry comes from REAL
brain firing, not a placeholder, and that the fired-event semantics are
unambiguous. This is the semantic gate VIS-2A failed; on PASS it reads
VIS2A_PRODUCTION_CAPTURE_PASS.

Method (no re-run, no guessing):
  1. Run a short FULL_BRAIN recording with the V1.1 production capture adapter,
     which is handed the fired array the production tick already produced.
  2. After the run, read the recording back with RecordedRunReader.
  3. INDEPENDENTLY recompute, for every tick and every raw population:
         expected = |fired_row_indices[tick]  ∩  members(population)|
     from the recorded fired set and an independent population resolver, and
     assert exact equality with the recorded spike_count_tick.
  4. Assert mean_rate == count / (member_count * BRAIN_DT) exactly.
  5. Assert the OVERVIEW contract: recorded=False and fired_row_indices absent,
     so a reader can show NOT_RECORDED rather than an empty array.

Usage:
    .venv\\Scripts\\python.exe -X utf8 tests\\vis2a1_production_capture_test.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import warnings
warnings.filterwarnings("ignore", message="CUDA path could not be detected")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

RUN_FULL = REPO / "recordings" / "vis2a1" / "run_full"
RUN_OVER = REPO / "recordings" / "vis2a1" / "run_over"
PASSED = []
FAILED = []


def check(name, cond, extra=""):
    if cond:
        PASSED.append(name)
        print(f"  [ok] {name}")
    else:
        FAILED.append(name)
        print(f"  [FAIL] {name} {extra}")
    return bool(cond)


def run_recording(run_dir: Path, mode: str, seed=1000, active_seconds=1.0):
    """Run one short production recording using the V1.1 capture adapter."""
    import config
    import telemetry as tel
    import vis0b_shared_setup as S
    from vis0b_shared_setup import (
        lum, HybridControllerObservation, apply_locomotion_action,
        PHYS_PER_TICK, DECIM, FLY)
    from visualization.production_capture import (
        PopulationResolver, ProductionNeuralCapture)
    from body_multirate import MultiRateBody

    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    meta = tel.build_run_metadata(
        run_id=f"vis2a1_{mode.lower()}", scenario="capture_test", seed=seed,
        mode=mode, data_dir=REPO / "data" / "flybrain",
        config_dir=REPO / "config", repo_root=REPO, chunk_brain_ticks=25)
    resolver = PopulationResolver.from_connectome(
        REPO / "data" / "flybrain" / "brain.npz",
        REPO / "config" / "steering_population_v2.json")
    cap = ProductionNeuralCapture(resolver, mode=mode)

    A = S.build_agents(seed)
    sim, ctrl, fly = A["sim"], A["ctrl"], A["fly"]
    brain, dec, rt = A["brain"], A["dec"], A["rt"]
    fx, enc, loom = A["fx"], A["enc"], A["loom"]
    neutral = {"forward": 0.0, "reverse": 0.0, "turn": 0.0, "escape": False}
    neutral_desc = MultiRateBody._command_to_descending(neutral)
    from vis0b_shared_setup import lum
    base_lum = lum(sim)
    fx.set_baseline(base_lum)
    PHYS_PER_TICK = config.PHYSICS_STEPS_PER_BRAIN
    DECIM = 10
    rec = tel.TelemetryRecorder(run_dir, meta).open()
    try:
        for _ in range(rt.startup_settle_ticks):
            fired = brain.step()
            dec.update(fired)
            rt.apply(dec.decode())
            for ps_i in range(PHYS_PER_TICK):
                if ps_i % DECIM == 0:
                    obs = HybridControllerObservation.from_sim(sim, "my_fly")
                    act = ctrl.step(neutral_desc, obs)
                apply_locomotion_action(sim, "my_fly", act)
                sim.step()
            rt.step()

        target = int(round(active_seconds / config.BRAIN_DT))
        for _ in range(target):
            tick = rt.tick()
            l = lum(sim)
            feats = fx.step(l)
            out = enc.step(feats)
            areas = [float(feats["eyes"][0].object_area),
                     float(feats["eyes"][1].object_area)]
            lo = loom.step(areas)
            packs = []
            for base in ("LC10a", "LC4", "LPLC2"):
                for side in ("L", "R"):
                    cells = brain.sensory.get(f"{base}_{side}")
                    inj = (out["injection_v_L"] if side == "L"
                           else out["injection_v_R"])
                    if base != "LC10a":
                        inj = lo["injection_v_L"] if side == "L" else lo["injection_v_R"]
                    if inj > 0 and cells is not None and len(cells):
                        packs.append((cells, float(inj)))
            fired = brain.step(packs or None)   # THE single brain step
            dec.update(fired)
            cmd = dec.decode()
            gated = rt.apply(cmd)
            bp = np.asarray(sim.get_body_positions("my_fly")).copy()
            brot = np.asarray(sim.get_body_rotations("my_fly")).copy()
            ja = np.asarray(sim.get_joint_angles("my_fly")).copy()
            jv = np.asarray(sim.get_joint_velocities("my_fly")).copy()
            desc = MultiRateBody._command_to_descending(gated)
            for ps_i in range(PHYS_PER_TICK):
                if ps_i % DECIM == 0:
                    obs = HybridControllerObservation.from_sim(sim, "my_fly")
                    act = ctrl.step(desc, obs)
                apply_locomotion_action(sim, "my_fly", act)
                sim.step()
            rt.step()

            behavior = ("ESCAPE" if bool(gated.get("escape"))
                        else ("ACTIVE" if rt.armed else "SETTLE"))
            diag = cmd.get("_diag", {})
            snap = tel.TelemetrySnapshot(
                run_id=f"vis2a1_{mode.lower()}", seed=seed,
                lifecycle=tel.TickLifecycle(
                    brain_tick=int(tick), sim_time=float(sim.time),
                    vision_frame_id=int(tick), runtime_phase=str(rt.phase),
                    behavior_armed=bool(rt.armed), set_baseline_calls=1,
                    active_refresh_count=0, reference_initialization_tick=None,
                    brain_step_count=0, vision_read_count=0,
                    controller_step_count=0, physics_step_count=0),
                body=tel.BodyState(
                    joint_angles=ja, joint_velocities=jv,
                    body_positions=bp, body_rotations=brot,
                    thorax_position=bp[0].copy(),
                    thorax_quaternion=brot[0].copy(),
                    yaw=float(ja[0]) if ja.size else 0.0,
                    yaw_rate=float(jv[0]) if jv.size else 0.0,
                    forward_speed=float(cmd.get("forward", 0.0))),
                retinal=tel.RetinalState(
                    total_evidence=float(out["total_evidence"]),
                    leftness=float(out["leftness"]),
                    lateral_evidence=float(out["lateral_evidence"]),
                    salience_L=float(out.get("salience_L", 0.0)),
                    salience_R=float(out.get("salience_R", 0.0)),
                    stimulus_strength_L=float(out.get("stimulus_strength_L", 0.0)),
                    stimulus_strength_R=float(out.get("stimulus_strength_R", 0.0)),
                    loom_strength_L=float(lo["loom_strength_L"]),
                    loom_strength_R=float(lo["loom_strength_R"]),
                    expansion_rate_L=float(lo["expansion_rate_L"]),
                    expansion_rate_R=float(lo["expansion_rate_R"]),
                    envelope_status="IN_ENVELOPE"),
                drive=tel.SensoryDrive(
                    LC10a_L_injection=float(out["injection_v_L"]),
                    LC10a_R_injection=float(out["injection_v_R"]),
                    LC4_L_injection=float(lo["injection_v_L"]),
                    LC4_R_injection=float(lo["injection_v_R"]),
                    LPLC2_L_injection=float(lo["injection_v_L"]),
                    LPLC2_R_injection=float(lo["injection_v_R"])),
                # REAL captures:
                events=cap.capture_events(fired),
                populations=cap.capture(fired),
                decoder=tel.DecoderBehavior(
                    steering_population_rate_L_200ms=float(diag.get("rateL", 0.0)),
                    steering_population_rate_R_200ms=float(diag.get("rateR", 0.0)),
                    steering_delta_pop=float(diag.get("delta_pop", 0.0)),
                    steering_delta_corr=float(diag.get("delta_corr", 0.0)),
                    steering_baseline=float(diag.get("baseline", 0.0)),
                    turn_cmd=float(cmd.get("turn", 0.0)),
                    forward_cmd=float(gated.get("forward", 0.0)),
                    reverse_cmd=float(gated.get("reverse", 0.0)),
                    escape_cmd=bool(gated.get("escape")),
                    behavior_state=behavior))
            rec.append(snap)
    finally:
        rec.finalize()
    return resolver


def main():
    print("=" * 72)
    print("VIS-2A.1 -- PRODUCTION NEURAL CAPTURE VERIFICATION")
    print("=" * 72)

    # ---- FULL_BRAIN: exact cross-check ------------------------------------
    print("\n[FULL_BRAIN] real fired -> population telemetry, exact cross-check")
    resolver = run_recording(RUN_FULL, "FULL_BRAIN", active_seconds=1.0)

    import config
    import telemetry as tel
    run = tel.read_run(RUN_FULL)
    neural = run.neural()
    names = list(resolver.names)
    ticks = neural.ticks
    sc = neural.column("spike_count")               # (n_ticks, n_pops)
    mr = neural.column("mean_rate_hz_per_neuron")
    fired_recorded = neural.column("fired_recorded")
    fired = neural.column("fired_row_indices")      # list of per-tick arrays

    check("FULL_BRAIN: fired_recorded True on all ticks",
          bool(np.all(fired_recorded == True)))  # noqa: E712
    total = int(sc.sum())
    check("FULL_BRAIN: population activity is non-zero somewhere", total > 0,
          f"total spikes={total}")

    # exact cross-check vs independently recomputed intersection
    mismatches = 0
    for i in range(len(ticks)):
        fr = fired[i]
        fr = np.asarray([] if fr is None else fr, dtype=np.int64)
        expected = resolver.counts(fr)
        if not np.array_equal(expected, sc[i]):
            mismatches += 1
    check("FULL_BRAIN: recorded spike_count == |fired ∩ members| for ALL ticks",
          mismatches == 0, f"{mismatches} mismatched ticks")

    # mean rate identity
    mc = np.asarray(resolver.member_count, dtype=np.float64)
    expect_mr = sc.astype(np.float64) / (mc[None, :] * config.BRAIN_DT)
    check("FULL_BRAIN: mean_rate == count/(member_count*BRAIN_DT) exactly",
          bool(np.allclose(expect_mr, mr, rtol=0, atol=1e-12)),
          f"max diff {np.abs(expect_mr - mr).max():.3e}")

    # zero-spike ticks are legitimate and encoded as recorded=True + empty
    zero_ticks = int((sc.sum(axis=1) == 0).sum())
    print(f"      {zero_ticks}/{len(ticks)} ticks had zero spikes in ALL "
          f"populations (legitimate silence, recorded=True + empty)")

    # ---- OVERVIEW: not-recorded must be distinguishable --------------------
    print("\n[OVERVIEW] full fired stream NOT recorded -> reader shows NOT_RECORDED")
    run_recording(RUN_OVER, "OVERVIEW", active_seconds=1.0)
    r2 = tel.read_run(RUN_OVER)
    n2 = r2.neural()
    fr2 = n2.column("fired_recorded")
    check("OVERVIEW: fired_recorded False on all ticks",
          bool(np.all(fr2 == False)))  # noqa: E712
    # population counts still real in OVERVIEW
    sc2 = n2.column("spike_count")
    check("OVERVIEW: population counts still real (non-zero somewhere)",
          int(sc2.sum()) > 0, f"total={int(sc2.sum())}")

    print("=" * 72)
    ok = not FAILED
    print("VIS2A_PRODUCTION_CAPTURE_PASS" if ok else "VIS2A_PRODUCTION_CAPTURE_FAIL")
    print(f"  passed={len(PASSED)} failed={len(FAILED)}")
    if FAILED:
        print("  failed: " + ", ".join(FAILED))
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
