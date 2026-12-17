"""VIS-0b.2 metadata smoke: build RunMetadata from the real environment.

This is the only place in VIS-0b.2 that reads brain.npz -- as setup-layer
provenance, never per tick. Verifies the resolution contract: an unresolved or
drifted cohort must fail as TELEMETRY_SETUP_FAIL rather than record.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from telemetry.run_metadata import (  # noqa: E402
    build_run_metadata, resolve_populations_from_connectome, sha256_rows,
    hash_config_dir, SCHEMA_VERSION,
)
from telemetry.schema import POPULATION_PROVENANCE, FIRED_EVENT_ID_SPACE  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def main():
    print("=" * 74)
    print("VIS-0b.2 metadata smoke (reads brain.npz read-only)")
    print("=" * 74)

    repo = Path(__file__).resolve().parents[1]
    data_dir = Path(os.environ.get("FLY_DATA", repo / "data" / "flybrain"))
    config_dir = repo / "config"

    md = build_run_metadata(
        run_id="vis0b2_meta_smoke", scenario="none",
        seed=1000, mode="FULL_BRAIN",
        data_dir=data_dir, config_dir=config_dir, repo_root=repo)

    print("\n[1] unreconstructible data provenance")
    check("brain.npz sha256 present", len(md.brain_npz_sha256) == 64)
    check("weights.npz sha256 present", len(md.weights_npz_sha256) == 64)
    check("brain.npz hash matches known value",
          md.brain_npz_sha256 ==
          "cc9bd1ecd00bd703a6fa648bc6ad145c93c7c1ee53debdcc9ce0d1f4305e6aca",
          md.brain_npz_sha256[:16])
    check("weights.npz hash matches known value",
          md.weights_npz_sha256 ==
          "c29919aa44069a271b1ee978abe05fa9bf6e45e4ba3e436e92b624ef1b5be40c",
          md.weights_npz_sha256[:16])

    print("\n[2] git provenance")
    check("tag object id is a full 40-hex", len(md.runtime_base_tag_object_full or "") == 40,
          md.runtime_base_tag_object_full)
    check("base commit is af42f27 (digitalfly-v1.0)",
          (md.runtime_base_commit_full or "").startswith("af42f27"),
          md.runtime_base_commit_full)
    check("visualization commit recorded",
          len(md.visualization_commit_full or "") == 40)

    print("\n[3] id-space provenance")
    check("fired_event_id_space", md.fired_event_id_space == FIRED_EVENT_ID_SPACE)
    check("array range [0, 166699]", md.array_row_index_range == [0, 166699])
    check("ids_sha256 present", len(md.ids_sha256) == 64)
    check("ids_dtype/shape", md.ids_dtype == "int64" and md.ids_shape == [166700])

    print("\n[4] cadence as a RELATION, not a baked 20")
    check("physics_steps_per_brain_tick == 200",
          md.physics_steps_per_brain_tick == 200, str(md.physics_steps_per_brain_tick))
    check("decimation read from steering_decoder_v2.json",
          md.decimation == 10, str(md.decimation))
    check("controller_steps == len(range(0, phys, decim))",
          md.controller_steps_per_brain_tick == len(range(0, 200, 10)),
          str(md.controller_steps_per_brain_tick))
    check("relation holds",
          md.controller_steps_per_brain_tick
          == len(range(0, md.physics_steps_per_brain_tick, md.decimation)))

    print("\n[5] frozen config hashes")
    expected = {
        "vision_encoder_v1.json": "0826c75e0b5d9f6c",
        "steering_decoder_v2.json": "ccf56fac1798fa8b",
        "behavior_runtime_v1.1.json": "60ebbecfeab23b04",
        "calibration/motor_calibration.json": "87623ce2a7e70132",
    }
    for k, pre in expected.items():
        got = md.config_hashes.get(k, "")
        check(f"{k} hash matches frozen prefix", got.startswith(pre), got[:16])

    print("\n[6] population cohorts resolved and asserted")
    defs = md.population_definitions
    check("all 14 populations resolved", len(defs) == 14, str(len(defs)))
    check("no unresolved placeholder", all(d.member_count > 0 for d in defs.values()))
    check("steering cohort 6/6",
          defs["steering_population_L"].member_count == 6
          and defs["steering_population_R"].member_count == 6)
    check("LC10a L=135 R=140",
          defs["LC10a_L"].member_count == 135
          and defs["LC10a_R"].member_count == 140)
    check("DNg100_forward L/R = 1 each",
          defs["DNg100_forward_L"].member_count == 1
          and defs["DNg100_forward_R"].member_count == 1)
    check("every cohort hash is 64 hex",
          all(len(d.member_indices_sha256) == 64 for d in defs.values()))
    check("member_id_space pinned to array_row_index",
          all(d.member_id_space == FIRED_EVENT_ID_SPACE for d in defs.values()))
    check("DNg100 records excluded_from steering",
          list(defs["DNg100_forward_L"].excluded_from)
          == ["steering_population_L", "steering_population_R"],
          str(defs["DNg100_forward_L"].excluded_from))

    print("\n[7] a drifted cohort fails as TELEMETRY_SETUP_FAIL")
    bad = dict(POPULATION_PROVENANCE)
    spec = POPULATION_PROVENANCE["LC10a_L"]
    bad["LC10a_L"] = type(spec)(**{**spec.__dict__, "member_count": spec.member_count + 1})
    try:
        resolve_populations_from_connectome(
            data_dir / "brain.npz", bad, config_dir / "steering_population_v2.json")
        drift_detected = False
    except ValueError as e:
        drift_detected = "TELEMETRY_SETUP_FAIL" in str(e)
    check("count drift detected", drift_detected)

    print("\n[8] an empty cohort fails loudly")
    bad2 = dict(POPULATION_PROVENANCE)
    spec2 = POPULATION_PROVENANCE["DNp01_L"]
    bad2["DNp01_L"] = type(spec2)(**{**spec2.__dict__, "cell_type": "NO_SUCH_CELL"})
    try:
        resolve_populations_from_connectome(
            data_dir / "brain.npz", bad2, config_dir / "steering_population_v2.json")
        empty_detected = False
    except ValueError as e:
        empty_detected = "TELEMETRY_SETUP_FAIL" in str(e)
    check("zero-member cohort detected", empty_detected)

    print("\n[9] schema/version metadata")
    check("schema version recorded", md.schema_version == SCHEMA_VERSION, md.schema_version)
    check("chunk_brain_ticks recorded", md.chunk_brain_ticks == 1000,
          str(md.chunk_brain_ticks))
    check("state_source_policy recorded", "state/**_forbidden" in md.state_source_policy)
    check("python version recorded", md.python_version.startswith("3.12"))

    print("\n[10] manifest round-trips to JSON")
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "manifest.json"
        md.write(p)
        back = json.loads(p.read_text(encoding="utf-8"))
        check("manifest is valid JSON", isinstance(back, dict))
        check("population_definitions serialised",
              "LC10a_L" in back["population_definitions"])
        check("member_indices serialised as ints",
              all(isinstance(i, int) for i in
                  back["population_definitions"]["LC10a_L"]["member_indices"]))

    print("\n" + "=" * 74)
    if FAILURES:
        print(f"VIS-0B2_METADATA_FAIL ({len(FAILURES)}): {FAILURES}")
        return 1
    print("VIS-0B2_METADATA_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
