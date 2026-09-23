"""Closure-4 -- canonical V1.1 demo FULL_BRAIN recording orchestrator.

ROLE: DEMONSTRATION ARTIFACT. NOT A HOLDOUT. NOT EVIDENCE.

This script is an ORCHESTRATOR, not a second simulation pipeline. It calls the
existing frozen production stack (vis0b_shared_setup + the production tick body
from vis0b_production_adapter / step6c) unchanged. It adds exactly four things:

  1. preregistered DEMO_ONLY seed selection (ascending, first qualifying wins);
  2. a deterministic target-sphere trajectory so the demo contains a real looming
     stimulus (needed to make at least one ESCAPE possible -- see
     docs/release/v1.1_demo_design.md Part A.3);
  3. snapshot emission through ProductionNeuralCapture(FULL_BRAIN) +
     TelemetryRecorder;
  4. DEMO_PROVENANCE.json + SHA256SUMS.txt.

It does NOT modify the encoder, decoder, behavior runtime, brain dynamics,
physics, or sensory path, and tunes no parameter for the demo.

Definition of the recording window: 30 s == 1500 ACTIVE brain ticks, counted from
the first tick at which rt.armed is True. Startup is never skipped.

Usage:
  .venv\\Scripts\\python.exe -X utf8 scripts\\run_v11_demo_recording.py
  # optional: --seeds 5000,5001,5002,5003,5004 --fallback 5005,5006,5007,5008,5009
  #           --out recordings/demo/v1.1_canonical_full --ticks 1500
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import warnings
warnings.filterwarnings("ignore", message="CUDA path could not be detected")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

import config  # noqa: E402
import telemetry as tel  # noqa: E402

CANONICAL_SEEDS = [5000, 5001, 5002, 5003, 5004]
FALLBACK_SEEDS = [5005, 5006, 5007, 5008, 5009]
DEFAULT_OUT = REPO / "recordings" / "demo" / "v1.1_canonical_full"
DEFAULT_TICKS = 1500  # 30.000 s at BRAIN_DT

# Stimulus sphere (same pattern as step6b2_looming_escape.py).
OBJ_R = 0.02
TARGET_NAME = "demo_target"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tree_inventory(root: Path) -> dict:
    """Relative-path -> sha256 for every file under root (sorted)."""
    inv = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            inv[str(p.relative_to(root)).replace("\\", "/")] = sha256_file(p)
    return inv


# ---------------------------------------------------------------------------
# world build WITH a controllable stimulus target (mirrors vis0b build_world)
# ---------------------------------------------------------------------------

def build_world_with_target():
    """Build the shared production world, then add the stimulus target geom.

    Mirrors the working pattern from tests/step6b2_looming_escape.py: the geom is
    added to world.mjcf_root.worldbody BEFORE Simulation() compiles it. The only
    difference from vis0b_shared_setup.build_world() is the extra parked sphere.
    """
    import mujoco
    from flygym import Simulation
    from flygym.compose import FlatGroundWorld
    from flygym.anatomy import ContactBodiesPreset
    from flygym.utils.math import Rotation3D
    from flygym_demo.complex_terrain import (
        HybridTurningController, PreprogrammedSteps, make_locomotion_fly)
    import vis0b_shared_setup as S

    fly = make_locomotion_fly(name=S.FLY, add_adhesion=True, colorize=True)
    fly.add_vision()
    world = FlatGroundWorld()
    world.add_fly(fly, [0, 0, 0.8], Rotation3D("quat", [1, 0, 0, 0]),
                  bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
                  add_ground_contact_sensors=False)
    # Stimulus geom: always present, parked at z=-10 when "absent".
    world.mjcf_root.worldbody.add_geom(
        name=TARGET_NAME, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[OBJ_R],
        pos=[0, 0, -10], rgba=[0, 0, 0, 1], group=0, contype=0, conaffinity=0)
    sim = Simulation(world, timestep=config.PHYSICS_DT)
    sim.reset()
    sim.warmup()
    ctrl = HybridTurningController(
        timestep=config.PHYSICS_DT, preprogrammed_steps=PreprogrammedSteps(),
        output_dof_order=fly.get_actuated_jointdofs_order("position"))
    return sim, ctrl, fly


def build_agents_with_target(seed):
    """Full agent stack, identical to vis0b_shared_setup.build_agents, but with a
    stimulus target geom present in the world."""
    import vis0b_shared_setup as S
    from brain import Brain
    from motor import MotorDecoder
    from steering_v2 import V2SteeringDecoder

    sim, ctrl, fly = build_world_with_target()
    brain = Brain(seed=seed)
    motor = MotorDecoder(brain, calibration=S.CAL)
    dec = V2SteeringDecoder(brain, motor, S.POP, S.DEC)
    rt = S.BehaviorRuntime(S.RT_CFG)
    fx, enc = S.make_fx_enc()
    loom = S.make_loom_encoder()
    return dict(sim=sim, ctrl=ctrl, fly=fly, brain=brain, motor=motor,
                dec=dec, rt=rt, fx=fx, enc=enc, loom=loom)


# ---------------------------------------------------------------------------
# one candidate run
# ---------------------------------------------------------------------------

def run_candidate(seed: int, run_dir: Path, active_ticks: int, mode="FULL_BRAIN"):
    """Produce one FULL_BRAIN recording. Returns an acceptance-summary dict."""
    import mujoco
    from vis0b_shared_setup import (
        lum, HybridControllerObservation, apply_locomotion_action,
        PHYS_PER_TICK, DECIM, build_test_metadata)
    from visualization.production_capture import (
        PopulationResolver, ProductionNeuralCapture)
    from body_multirate import MultiRateBody

    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    A = build_agents_with_target(seed)
    sim, ctrl, fly = A["sim"], A["ctrl"], A["fly"]
    brain, dec, rt = A["brain"], A["dec"], A["rt"]
    fx, enc, loom = A["fx"], A["enc"], A["loom"]

    resolver = PopulationResolver.from_connectome(
        REPO / "data" / "flybrain" / "brain.npz",
        REPO / "config" / "steering_population_v2.json")
    cap = ProductionNeuralCapture(resolver, mode=mode)

    meta = tel.build_run_metadata(
        run_id="v1.1_canonical_full", scenario="canonical_demo", seed=seed,
        mode=mode, data_dir=REPO / "data" / "flybrain",
        config_dir=REPO / "config", repo_root=REPO, chunk_brain_ticks=250)

    neutral = {"forward": 0.0, "reverse": 0.0, "turn": 0.0, "escape": False}
    neutral_desc = MultiRateBody._command_to_descending(neutral)

    gid = mujoco.mj_name2id(sim.mj_model, mujoco.mjtObj.mjOBJ_GEOM, TARGET_NAME)

    def set_target(pos):
        p = [0.0, 0.0, -10.0] if pos is None else [float(x) for x in pos]
        sim.mj_model.geom_pos[gid] = p
        sim.mj_data.geom_xpos[gid] = p

    # ---- NEURAL_SETTLE: same suppressed-output startup as production -------
    fx.set_baseline(lum(sim))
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
    if not rt.armed:
        raise RuntimeError("runtime did not arm after startup settle")

    active_first_tick = int(rt.tick())
    rec = tel.TelemetryRecorder(run_dir, meta).open()

    # ---- deterministic stimulus schedule ---------------------------------
    # Natural self-motion from t=0; a looming approach mid-run to elicit ESCAPE.
    # The target is placed ahead of the fly and swept inward; if the fly's
    # absolute heading is used (deterministic from recorded body state) the
    # trajectory is reproducible without touching any frozen component.
    nan_count = 0
    escape_ticks = []
    max_lat = 0.0
    max_fired = 0
    fired_total = 0
    unlocated_total = 0
    located_total = 0
    behavior_states = set()

    try:
        for k in range(active_ticks):
            tick = int(rt.tick())

            # --- stimulus schedule (pure geometry; no frozen-model input) ---
            # Approach the fly over a window to create expansion. The fly spawns
            # near the origin facing +x; we bring the sphere in from front-right
            # then front-left across two sweeps so lateralization is nonzero.
            frac = k / max(1, active_ticks - 1)
            if 0.30 <= frac <= 0.48:
                s = (frac - 0.30) / 0.18
                set_target([1.2 - 0.9 * s, +0.25 * (1 - s), 0.05 + 0.02 * s])
            elif 0.60 <= frac <= 0.78:
                s = (frac - 0.60) / 0.18
                set_target([1.2 - 0.9 * s, -0.25 * (1 - s), 0.05 + 0.02 * s])
            else:
                set_target(None)

            l = lum(sim)
            feats = fx.step(l)
            out = enc.step(feats)
            areas = [float(feats["eyes"][0].object_area),
                     float(feats["eyes"][1].object_area)]
            lo = loom.step(areas)

            packs = []
            il = brain.sensory.get("LC10a_L"); ir = brain.sensory.get("LC10a_R")
            if out["injection_v_L"] > 0 and len(il):
                packs.append((il, float(out["injection_v_L"])))
            if out["injection_v_R"] > 0 and len(ir):
                packs.append((ir, float(out["injection_v_R"])))
            for base in ("LC4", "LPLC2"):
                bl = brain.sensory.get(f"{base}_L"); br = brain.sensory.get(f"{base}_R")
                if lo["injection_v_L"] > 0 and len(bl):
                    packs.append((bl, float(lo["injection_v_L"])))
                if lo["injection_v_R"] > 0 and len(br):
                    packs.append((br, float(lo["injection_v_R"])))

            fired = brain.step(packs or None)   # THE single brain step
            dec.update(fired)
            cmd = dec.decode()
            gated = rt.apply(cmd)

            bp = np.asarray(sim.get_body_positions("my_fly")).copy()
            brot = np.asarray(sim.get_body_rotations("my_fly")).copy()
            ja = np.asarray(sim.get_joint_angles("my_fly")).copy()
            jv = np.asarray(sim.get_joint_velocities("my_fly")).copy()
            if not (np.isfinite(bp).all() and np.isfinite(brot).all()
                    and np.isfinite(ja).all() and np.isfinite(jv).all()):
                nan_count += 1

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
            behavior_states.add(behavior)
            if behavior == "ESCAPE":
                escape_ticks.append(tick)

            diag = cmd.get("_diag", {})
            snap = tel.TelemetrySnapshot(
                run_id="v1.1_canonical_full", seed=seed,
                lifecycle=tel.TickLifecycle(
                    brain_tick=tick, sim_time=float(sim.time),
                    vision_frame_id=tick, runtime_phase=str(rt.phase),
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

            # --- acceptance accumulation (whole-brain + populations) ---
            counts = np.asarray(cap.resolver.counts(fired), dtype=np.int64)
            lc10a_l = int(cap.resolver.names.index("LC10a_L"))
            lc10a_r = int(cap.resolver.names.index("LC10a_R"))
            lat = abs(int(counts[lc10a_l]) - int(counts[lc10a_r]))
            max_lat = max(max_lat, float(lat))
            n_fired = int(np.asarray([] if fired is None else fired).size)
            max_fired = max(max_fired, n_fired)
            fired_total += n_fired
    finally:
        rec.finalize()

    # unlocated accounting: fired row indices not in the located set
    from telemetry import run_metadata as rm
    summary = {
        "escape_present": bool(escape_ticks),
        "escape_ticks": escape_ticks,
        "max_abs_LC10a_lateralization": max_lat,
        "whole_brain_fired_event_total": fired_total,
        "max_fired_count_per_tick": max_fired,
        "active_first_tick": active_first_tick,
        "active_last_tick": int(active_first_tick) + int(rec.ticks_recorded) - 1,
        "active_last_tick_exclusive": int(active_first_tick) + int(rec.ticks_recorded),
        "recorded_tick_count": int(rec.ticks_recorded),
        "nan_count": nan_count,
        "behavior_states": sorted(behavior_states),
    }
    return summary


# ---------------------------------------------------------------------------
# acceptance rule (non-subjective, preregistered)
# ---------------------------------------------------------------------------

def qualifies(s: dict, active_ticks: int) -> bool:
    return (
        int(s["recorded_tick_count"]) == active_ticks
        and int(s["nan_count"]) == 0
        and bool(s["escape_present"])
        and float(s["max_abs_LC10a_lateralization"]) > 0
        and int(s["whole_brain_fired_event_total"]) > 0
        and int(s["active_last_tick"]) > int(s["active_first_tick"])
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(map(str, CANONICAL_SEEDS)))
    ap.add_argument("--fallback", default=",".join(map(str, FALLBACK_SEEDS)))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--ticks", type=int, default=DEFAULT_TICKS)
    args = ap.parse_args()

    import vis0b_shared_setup as S
    S.assert_frozen_assets()
    print("FROZEN_ASSET_INTEGRITY_OK")

    out = Path(args.out).resolve()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    fallback = [int(x) for x in args.fallback.split(",") if x.strip()]

    chosen = None
    chosen_summary = None
    trial_log = []

    tmp_root = out.parent / (out.name + "__trials")
    for group_name, group in (("primary", seeds), ("fallback", fallback)):
        for seed in group:
            print(f"--- trial seed={seed} ({group_name}) ---")
            trial_dir = tmp_root / f"seed_{seed}"
            summ = run_candidate(seed, trial_dir, args.ticks)
            ok = qualifies(summ, args.ticks)
            summ["seed"] = seed
            summ["group"] = group_name
            summ["qualifies"] = bool(ok)
            trial_log.append(summ)
            print(f"    qualifies={ok} escape={summ['escape_present']} "
                  f"lat={summ['max_abs_LC10a_lateralization']} "
                  f"fired_total={summ['whole_brain_fired_event_total']} "
                  f"nan={summ['nan_count']} ticks={summ['recorded_tick_count']}")
            if ok:
                chosen, chosen_summary = seed, summ
                break
        if chosen is not None:
            break

    if chosen is None:
        print("NO_QUALIFYING_SEED — all preregistered seeds failed acceptance.")
        (out.parent / "demo_trials.json").write_text(
            json.dumps(trial_log, indent=2), encoding="utf-8")
        sys.exit(2)

    # promote the chosen trial to the canonical location
    chosen_trial_dir = tmp_root / f"seed_{chosen}"
    if out.exists():
        shutil.rmtree(out)
    shutil.move(str(chosen_trial_dir), str(out))
    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)

    # ---- provenance --------------------------------------------------------
    brain = REPO / "data" / "flybrain" / "brain.npz"
    weights = REPO / "data" / "flybrain" / "weights.npz"
    inv = tree_inventory(out)
    inv_sha = hashlib.sha256(
        json.dumps(inv, sort_keys=True).encode()).hexdigest()

    # located / unlocated accounting from the recording + anatomy model
    from telemetry.reader import read_run
    total_n = 0
    located_n = 0
    unlocated_fired = 0
    fired_total_check = 0
    try:
        rr = read_run(out)
        man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        rng = man.get("array_row_index_range")
        if rng:
            total_n = int(rng[1]) - int(rng[0]) + 1
        try:
            from visualization.whole_brain_model import WholeBrainActivityModel
            wb = WholeBrainActivityModel(rr)
            located_ids = set(int(x) for x in np.nonzero(wb._located)[0])
            located_n = int(wb.n_located)
            total_n = int(wb.n_neurons)
            neural = rr.neural()
            fired_col = neural.column("fired_row_indices")
            for k in range(len(neural)):
                fr = np.asarray(fired_col[k]).ravel()
                fired_total_check += int(fr.size)
                unlocated_fired += int(sum(1 for x in fr
                                           if int(x) not in located_ids))
        except Exception as e:
            print(f"[warn] anatomy-based unlocated accounting skipped: {e}")
    except Exception as e:
        print(f"[warn] provenance reader step skipped: {e}")

    unlocated_fraction = (unlocated_fired / fired_total_check
                          if fired_total_check else None)

    prov = {
        "artifact_role": "demonstration",
        "scientific_holdout": False,
        "label": "DEMONSTRATION ARTIFACT / NOT A HOLDOUT / NOT EVIDENCE",
        "visualization_release_tag": "digitalfly-v1.1.1-visualization",
        "visualization_release_commit": _git_commit(REPO),
        "telemetry_schema_version": getattr(tel, "SCHEMA_VERSION", None),
        "storage_format_version": _manifest_field(out, "storage_format_version"),
        "seed": chosen,
        "candidate_seed_set": seeds,
        "fallback_seed_set": fallback,
        "selection_rule": ("ascending seed order; first seed satisfying: "
                           "recording_complete && FULL_BRAIN && 1500 ACTIVE ticks "
                           "&& nan_count==0 && >=1 ESCAPE && >=1 tick with "
                           "|LC10a_L-LC10a_R|>0 && >=1 tick with fired_count>0"),
        "selected_as_first_qualifying": True,
        "rejected_trials": [t for t in trial_log
                            if t["seed"] != chosen],
        "ACTIVE_first_tick": chosen_summary["active_first_tick"],
        "ACTIVE_last_tick": chosen_summary["active_last_tick"],
        "ACTIVE_last_tick_exclusive": chosen_summary["active_last_tick_exclusive"],
        "recorded_tick_count": chosen_summary["recorded_tick_count"],
        "recorded_sim_duration_s": round(
            chosen_summary["recorded_tick_count"] * config.BRAIN_DT, 6),
        "recording_mode": "FULL_BRAIN",
        "brain_npz": {"path": str(brain), "size": brain.stat().st_size,
                      "sha256": sha256_file(brain)},
        "weights_npz": {"path": str(weights), "size": weights.stat().st_size,
                        "sha256": sha256_file(weights)},
        "acceptance_summary": {
            "escape_present": chosen_summary["escape_present"],
            "escape_ticks": chosen_summary["escape_ticks"],
            "max_abs_LC10a_lateralization":
                chosen_summary["max_abs_LC10a_lateralization"],
            "whole_brain_fired_event_total":
                chosen_summary["whole_brain_fired_event_total"],
            "max_fired_count_per_tick":
                chosen_summary["max_fired_count_per_tick"],
            "unlocated_fired_fraction": unlocated_fraction,
        },
        "located_neuron_count": located_n,
        "total_neuron_count": total_n,
        "recording_tree_inventory_sha256": inv_sha,
        "recording_tree_file_count": len(inv),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "generator_script": "scripts/run_v11_demo_recording.py",
    }
    (out / "DEMO_PROVENANCE.json").write_text(
        json.dumps(prov, indent=2), encoding="utf-8")

    # ---- SHA256SUMS.txt for the whole tree (including provenance) ----------
    inv2 = tree_inventory(out)
    (out / "SHA256SUMS.txt").write_text(
        "".join(f"{h}  {name}\n" for name, h in sorted(inv2.items())),
        encoding="utf-8")

    (out.parent / "demo_trials.json").write_text(
        json.dumps(trial_log, indent=2), encoding="utf-8")

    print(f"SELECTED_SEED={chosen}")
    print(f"CANONICAL_RECORDING={out}")
    print("DEMO_RECORDING_WRITTEN")


def _git_commit(repo: Path) -> str:
    import subprocess
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return "UNKNOWN"


def _manifest_field(run_dir: Path, key: str):
    try:
        m = json.loads((Path(run_dir) / "manifest.json").read_text(encoding="utf-8"))
        return m.get(key)
    except Exception:
        return None


if __name__ == "__main__":
    main()
