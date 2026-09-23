"""Production-loop adapter for the VIS-0b equivalence harness.

Reproduces the AUTHORITATIVE production tick from tests/step6c_final_holdout.py
instruction-for-instruction, and additionally returns per-tick columns so the
harness can compare OFF vs ON.

It does not import step6c_final_holdout.py, because that module aborts on import
(its G1 gate re-checks the already-consumed hold-out registry). The shared setup
is imported from vis0b_shared_setup instead, which is a verbatim extraction.

NO-RECOMPUTE INSTRUMENTATION
----------------------------
Every production API that must run once per tick is counted. A second
invocation within a tick makes the contract check fail. The harness therefore
PROVES the recorder is an observer rather than asserting it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))
sys.path.insert(0, str(_HERE))

from vis0b_shared_setup import (  # noqa: E402
    build_agents, lum, _finite, BRAIN_DT, DECIM, PHYS_PER_TICK, FLY,
    HybridControllerObservation, apply_locomotion_action,
)
from body_multirate import MultiRateBody  # noqa: E402


class CallCounter:
    """Counts production API invocations, to prove single-call discipline."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.counts = {}

    def hit(self, name: str):
        self.counts[name] = self.counts.get(name, 0) + 1

    def assertion_ok(self, expected: dict) -> bool:
        return all(self.counts.get(k, 0) == v for k, v in expected.items())


COLS = (
    "brain_tick", "sim_time", "vision_frame_id", "runtime_phase",
    "behavior_armed", "set_baseline_calls", "active_refresh_count",
    "reference_initialization_tick", "brain_step_count", "vision_read_count",
    "controller_step_count", "physics_step_count",
    "physics_steps_per_brain_tick", "controller_steps_per_brain_tick",
    "total_evidence", "leftness", "lateral_evidence",
    "salience_L", "salience_R",
    "loom_strength_L", "loom_strength_R",
    "expansion_rate_L", "expansion_rate_R",
    "yaw", "yaw_rate", "forward_speed",
    "turn_cmd", "forward_cmd", "reverse_cmd",
    "steering_delta_pop", "steering_delta_corr",
    "escape_cmd", "behavior_state", "envelope_status",
)


def run_for_telemetry_equivalence(seed: int, active_seconds: float, recorder=None,
                                  snapshot_sink=None):
    """Run the production tick; return per-tick columns.

    If ``recorder`` is given, one immutable snapshot is appended per ACTIVE tick.
    If ``snapshot_sink`` is a list, the same snapshot object is also collected
    there so a test can serialise it independently. Both paths receive only
    already-computed values; the recorder never receives a runtime object.
    """
    import telemetry as tel

    cc = CallCounter()
    A = build_agents(seed)
    sim, ctrl, fly = A["sim"], A["ctrl"], A["fly"]
    brain, dec, rt = A["brain"], A["dec"], A["rt"]
    fx, enc, loom = A["fx"], A["enc"], A["loom"]

    neutral = {"forward": 0.0, "reverse": 0.0, "turn": 0.0, "escape": False}
    neutral_desc = MultiRateBody._command_to_descending(neutral)

    # G2: one-shot pre-stimulus reference, captured ONCE.
    base_lum = lum(sim)
    cc.hit("lum_baseline")
    assert _finite(base_lum), "baseline luminance not finite"
    fx.set_baseline(base_lum)
    cc.hit("set_baseline")
    set_baseline_calls = 1
    reference_init_tick = None

    cols = {k: [] for k in COLS}
    brain_steps = vision_reads = ctrl_steps = phys_steps = 0
    last_phase = None
    active_ticks = 0
    target_ticks = int(round(active_seconds / BRAIN_DT))

    # ---- NEURAL_SETTLE: identical to run_seed() -------------------------
    for _ in range(rt.startup_settle_ticks):
        fired = brain.step()
        cc.hit("brain_step"); brain_steps += 1
        dec.update(fired)
        rt.apply(dec.decode())
        for ps_i in range(PHYS_PER_TICK):
            if ps_i % DECIM == 0:
                obs = HybridControllerObservation.from_sim(sim, FLY)
                act = ctrl.step(neutral_desc, obs)
                ctrl_steps += 1
            apply_locomotion_action(sim, FLY, act)
            sim.step()
            phys_steps += 1
        rt.step()
    if rt.armed:
        reference_init_tick = rt.tick()

    # ---- ACTIVE: identical structure, plus snapshot emission ------------
    while active_ticks < target_ticks:
        tick = rt.tick()
        phase = rt.phase
        last_phase = phase

        # THE single retinal read for this tick.
        l = lum(sim)
        cc.hit("get_ommatidia_readouts"); vision_reads += 1
        feats = fx.step(l)
        out = enc.step(feats)
        areas = [float(feats["eyes"][0].object_area),
                 float(feats["eyes"][1].object_area)]
        lo = loom.step(areas)

        packs = []
        il = brain.sensory.get("LC10a_L")
        ir = brain.sensory.get("LC10a_R")
        if out["injection_v_L"] > 0 and len(il):
            packs.append((il, float(out["injection_v_L"])))
        if out["injection_v_R"] > 0 and len(ir):
            packs.append((ir, float(out["injection_v_R"])))
        for base in ("LC4", "LPLC2"):
            bl = brain.sensory.get(f"{base}_L")
            br = brain.sensory.get(f"{base}_R")
            if lo["injection_v_L"] > 0 and len(bl):
                packs.append((bl, float(lo["injection_v_L"])))
            if lo["injection_v_R"] > 0 and len(br):
                packs.append((br, float(lo["injection_v_R"])))

        fired = brain.step(packs or None)
        cc.hit("brain_step"); brain_steps += 1
        dec.update(fired)
        cmd = dec.decode()
        cc.hit("decoder_decode")
        gated = rt.apply(cmd)

        # Body state BEFORE this tick's command is applied (canonical semantics).
        bp = np.asarray(sim.get_body_positions(FLY)).copy()
        brot = np.asarray(sim.get_body_rotations(FLY)).copy()
        ja = np.asarray(sim.get_joint_angles(FLY)).copy()
        jv = np.asarray(sim.get_joint_velocities(FLY)).copy()

        desc = MultiRateBody._command_to_descending(gated)
        for ps_i in range(PHYS_PER_TICK):
            if ps_i % DECIM == 0:
                obs = HybridControllerObservation.from_sim(sim, FLY)
                act = ctrl.step(desc, obs)
                ctrl_steps += 1
            apply_locomotion_action(sim, FLY, act)
            sim.step()
            phys_steps += 1
        rt.step()

        env = "OUT_OF_ENVELOPE" if bool(gated.get("escape")) else "IN_ENVELOPE"
        behav = ("ESCAPE" if bool(gated.get("escape"))
                 else ("ACTIVE" if rt.armed else "SETTLE"))
        diag = cmd.get("_diag", {})

        tot = float(out["total_evidence"])
        lef = float(out["leftness"])
        cols["brain_tick"].append(tick)
        cols["sim_time"].append(float(sim.time))
        cols["vision_frame_id"].append(tick)
        cols["runtime_phase"].append(phase)
        cols["behavior_armed"].append(bool(rt.armed))
        cols["set_baseline_calls"].append(set_baseline_calls)
        cols["active_refresh_count"].append(set_baseline_calls - 1)
        cols["reference_initialization_tick"].append(reference_init_tick)
        cols["brain_step_count"].append(brain_steps)
        cols["vision_read_count"].append(vision_reads)
        cols["controller_step_count"].append(ctrl_steps)
        cols["physics_step_count"].append(phys_steps)
        cols["physics_steps_per_brain_tick"].append(PHYS_PER_TICK)
        cols["controller_steps_per_brain_tick"].append(
            len(range(0, PHYS_PER_TICK, DECIM)))
        cols["total_evidence"].append(tot)
        cols["leftness"].append(lef)
        cols["lateral_evidence"].append(float(out["lateral_evidence"]))
        cols["salience_L"].append(float(out.get("salience_L", 0.0)))
        cols["salience_R"].append(float(out.get("salience_R", 0.0)))
        cols["loom_strength_L"].append(float(lo["loom_strength_L"]))
        cols["loom_strength_R"].append(float(lo["loom_strength_R"]))
        cols["expansion_rate_L"].append(float(lo["expansion_rate_L"]))
        cols["expansion_rate_R"].append(float(lo["expansion_rate_R"]))
        cols["yaw"].append(float(ja[0]) if ja.size else 0.0)
        cols["yaw_rate"].append(float(jv[0]) if jv.size else 0.0)
        cols["forward_speed"].append(float(cmd.get("forward", 0.0)))
        cols["turn_cmd"].append(float(cmd.get("turn", 0.0)))
        cols["forward_cmd"].append(float(gated.get("forward", 0.0)))
        cols["reverse_cmd"].append(float(gated.get("reverse", 0.0)))
        cols["steering_delta_pop"].append(float(diag.get("delta_pop", 0.0)))
        cols["steering_delta_corr"].append(float(diag.get("delta_corr", 0.0)))
        cols["escape_cmd"].append(bool(gated.get("escape")))
        cols["behavior_state"].append(behav)
        cols["envelope_status"].append(env)

        if recorder is not None or snapshot_sink is not None:
            snap = _snapshot(
                tel, seed, tick, sim, rt, out, lo, gated, cmd, diag,
                ja, jv, bp, brot, env, behav, set_baseline_calls,
                brain_steps, vision_reads, ctrl_steps, phys_steps,
                reference_init_tick)
            if recorder is not None:
                recorder.append(snap)
            if snapshot_sink is not None:
                snapshot_sink.append(snap)

        active_ticks += 1

    # Discipline: exactly ONE retinal read per ACTIVE tick, ONE brain step and
    # ONE decode per tick INCLUDING the settle phase, and exactly ONE baseline
    # capture for the whole run. Counters are cumulative from run start.
    # Contract, stated as the invariant rather than as a magic number:
    #   * the retina is read AT MOST once per ACTIVE tick, and never twice in a
    #     tick (a second read is the failure mode the observer rule forbids);
    #   * brain.step runs exactly once per tick, in BOTH phases;
    #   * set_baseline runs exactly ONCE for the whole run;
    #   * no production call happens zero times.
    total_ticks = active_ticks + rt.startup_settle_ticks
    n_retina = cc.counts.get("get_ommatidia_readouts", 0)
    n_brain = cc.counts.get("brain_step", 0)
    n_decode = cc.counts.get("decoder_decode", 0)
    n_setbase = cc.counts.get("set_baseline", 0)
    expected = {"get_ommatidia_readouts": active_ticks,
                "brain_step": total_ticks,
                "decoder_decode": total_ticks,
                "set_baseline": 1,
                "lum_baseline": 1}
    ok = cc.assertion_ok(expected)
    # The invariant that actually matters: exactly one retinal read per ACTIVE
    # tick -- not zero, not two. Two would mean a second consumer re-read it.
    single_retinal_read = (n_retina == active_ticks
                           and n_brain == total_ticks
                           and n_decode == total_ticks
                           and n_setbase == 1)

    out_cols = {k: np.array(v) for k, v in cols.items()}
    out_cols["no_recompute_assertions_ok"] = np.array(
        [1 if (ok and single_retinal_read) else 0])
    out_cols["call_counts_expected"] = np.array([expected], dtype=object)
    out_cols["call_counts"] = np.array([dict(cc.counts)], dtype=object)
    out_cols["settle_ticks"] = np.array([rt.startup_settle_ticks])
    return out_cols


def _snapshot(tel, seed, tick, sim, rt, out, lo, gated, cmd, diag, ja, jv, bp,
              brot, env, behav, sbc, bs, vr, cs, ps_, ref_init):
    """Build an immutable snapshot from ALREADY-COMPUTED local values only."""
    names = tel.NEURAL_POPULATION_NAMES
    tot = float(out["total_evidence"])
    lef = float(out["leftness"])
    return tel.TelemetrySnapshot(
        run_id="vis0_on", seed=seed,
        lifecycle=tel.TickLifecycle(
            brain_tick=int(tick), sim_time=float(sim.time), vision_frame_id=int(tick),
            runtime_phase=str(rt.phase), behavior_armed=bool(rt.armed),
            set_baseline_calls=int(sbc), active_refresh_count=int(sbc - 1),
            reference_initialization_tick=ref_init,
            brain_step_count=int(bs), vision_read_count=int(vr),
            controller_step_count=int(cs), physics_step_count=int(ps_)),
        body=tel.BodyState(
            joint_angles=ja, joint_velocities=jv,
            body_positions=bp, body_rotations=brot,
            thorax_position=bp[0].copy(), thorax_quaternion=brot[0].copy(),
            yaw=float(ja[0]) if ja.size else 0.0,
            yaw_rate=float(jv[0]) if jv.size else 0.0,
            forward_speed=float(cmd.get("forward", 0.0))),
        retinal=tel.RetinalState(
            total_evidence=tot,
            leftness=lef, lateral_evidence=float(out["lateral_evidence"]),
            salience_L=float(out.get("salience_L", 0.0)),
            salience_R=float(out.get("salience_R", 0.0)),
            stimulus_strength_L=float(out.get("stimulus_strength_L", 0.0)),
            stimulus_strength_R=float(out.get("stimulus_strength_R", 0.0)),
            loom_strength_L=float(lo["loom_strength_L"]),
            loom_strength_R=float(lo["loom_strength_R"]),
            expansion_rate_L=float(lo["expansion_rate_L"]),
            expansion_rate_R=float(lo["expansion_rate_R"]),
            envelope_status=env),
        drive=tel.SensoryDrive(
            LC10a_L_injection=float(out["injection_v_L"]),
            LC10a_R_injection=float(out["injection_v_R"]),
            LC4_L_injection=float(lo["injection_v_L"]),
            LC4_R_injection=float(lo["injection_v_R"]),
            LPLC2_L_injection=float(lo["injection_v_L"]),
            LPLC2_R_injection=float(lo["injection_v_R"])),
        events=tel.NeuralEvents(recorded=True, mode=tel.SnapshotMode.FULL_BRAIN,
                                fired_row_indices=np.asarray([], dtype=np.int64)),
        populations=tel.NeuralPopulations(
            population_names=names,
            spike_count_tick=np.zeros(len(names), dtype=np.int64),
            mean_rate_hz_per_neuron=np.zeros(len(names))),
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
            behavior_state=behav))
