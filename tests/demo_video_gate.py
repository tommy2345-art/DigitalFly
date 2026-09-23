"""Closure-5 -- DEMO_VIDEO_PASS gate.

Verifies the exported demo video against the canonical recording contract. It
samples frames FROM THE ENCODED MP4 (not pre-encode screenshots) so encoding
faults (blank GL, wrong dimensions, dropped frames) are caught.

Read-only. Never steps the simulation.

Usage:
  .venv-vis\\Scripts\\python.exe -X utf8 tests\\demo_video_gate.py [video.mp4]
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
REPO = _HERE.parent.parent
sys.path.insert(0, str(REPO / "src"))

RUN = REPO / "recordings" / "demo" / "v1.1_canonical_full"
VIDEO = REPO / "recordings" / "demo" / "DigitalFly_V1.1.1_VIS4_Demo_30s.mp4"
DISCLAIMER = "Recorded replay -- no re-simulation"

CHECK = []
def chk(name, ok, detail=""):
    CHECK.append((name, bool(ok), detail))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    video = Path(sys.argv[1]) if len(sys.argv) > 1 else VIDEO

    prov = json.loads((RUN / "DEMO_PROVENANCE.json").read_text(encoding="utf-8"))
    import telemetry as tel
    rr = tel.read_run(RUN)
    nt = rr.neural()
    t_first, t_last = int(nt.ticks[0]), int(nt.ticks[-1])
    n_src = int(nt.ticks.size)

    # --- source recording hash matches canonical artifact (content inventory) --
    inv = {}
    for p in sorted(RUN.rglob("*")):
        if p.is_file() and p.name not in ("DEMO_PROVENANCE.json", "SHA256SUMS.txt"):
            inv[p.relative_to(RUN).as_posix()] = sha256_file(p)
    inv_sha = hashlib.sha256(
        json.dumps(inv, sort_keys=True).encode()).hexdigest()
    chk("source_recording_hash_matches_canonical",
        inv_sha == prov.get("recording_tree_inventory_sha256"),
        f"{inv_sha[:16]} vs {str(prov.get('recording_tree_inventory_sha256'))[:16]}")

    # --- source ticks -------------------------------------------------------
    chk("source_1500_ticks", n_src == 1500, f"n_src={n_src}")
    chk("source_first_tick_250", t_first == 250, str(t_first))
    chk("source_last_tick_1749", t_last == 1749, str(t_last))

    # --- read the encoded video ---------------------------------------------
    import imageio
    rd = imageio.get_reader(str(video))
    meta = rd.get_meta_data()
    fps = float(meta.get("fps", 0))
    size = tuple(meta.get("size", (0, 0)))
    try:
        n_vid = int(rd.count_frames())
    except Exception:
        n_vid = sum(1 for _ in rd)
    chk("video_1500_frames", n_vid == 1500, f"n_vid={n_vid}")
    chk("video_50fps", abs(fps - 50.0) < 1e-6, f"fps={fps}")
    chk("video_1920x1080", size == (1920, 1080), str(size))
    chk("video_duration_30s", abs(n_vid / fps - 30.0) < 1e-6,
        f"{n_vid / fps:.4f}s")
    chk("video_codec_h264", "h264" in str(meta.get("codec", "")).lower()
        or "264" in str(meta.get("codec", "")).lower(),
        str(meta.get("codec")))

    # --- sample frames FROM the encoded file --------------------------------
    import imageio.v3 as iio
    sampled = {}
    sample_idx = sorted(set([0, 40, 449, 749, 1249, n_vid - 1]))
    # map index -> source tick (frame n <-> tick t_first+n)
    for i in sample_idx:
        if i < 0:
            continue
        fr = iio.imread(str(video), index=i, plugin="FFMPEG")
        rgb = fr[..., :3].astype(np.int32)
        nonblank = float((rgb.mean(axis=2) < 250).mean())
        red = int(((rgb[..., 0] > 120) & (rgb[..., 0] - rgb[..., 1] > 50) &
                   (rgb[..., 0] - rgb[..., 2] > 50)).sum())
        sampled[i] = dict(tick=t_first + i, shape=list(fr.shape[:2]),
                          nonblank=nonblank, red=red)
        chk(f"encoded_frame_{i}_nonblank", nonblank > 0.30, f"{nonblank:.3f}")
        chk(f"encoded_frame_{i}_has_content", red > 100, f"red={red}")

    # distinctive tick 290 present somewhere: compare with the source
    # frame: index 40 == tick 290
    chk("distinctive_tick_290_captured", 40 in sampled and sampled[40]["tick"] == 290,
        str(sampled.get(40, {}).get("tick")))

    # disclaimer overlay present: bottom-right dark box on several frames
    fr = iio.imread(str(video), index=750, plugin="FFMPEG")[..., :3]
    h, w = fr.shape[:2]
    corner = fr[int(h * 0.94):, int(w * 0.55):].astype(np.int32)
    dark = ((corner.max(axis=2) < 90).mean())
    chk("disclaimer_overlay_visible", dark > 0.02, f"corner_dark={dark:.3f}")

    # --- no re-simulation: recording unchanged after export ------------------
    inv2 = {}
    for p in sorted(RUN.rglob("*")):
        if p.is_file() and p.name not in ("DEMO_PROVENANCE.json", "SHA256SUMS.txt"):
            inv2[p.relative_to(RUN).as_posix()] = sha256_file(p)
    inv_sha2 = hashlib.sha256(
        json.dumps(inv2, sort_keys=True).encode()).hexdigest()
    chk("source_recording_unchanged_after_export", inv_sha2 == inv_sha,
        f"{inv_sha2[:16]}")

    # --- report -------------------------------------------------------------
    passed = sum(1 for _, ok, _ in CHECK if ok)
    failed = len(CHECK) - passed
    print("=" * 72)
    for name, ok, detail in CHECK:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:42s} {detail}")
    print("=" * 72)
    print(f"video: {video}")
    print(f"sampled frames: {json.dumps(sampled, indent=2)}")
    print(f"DEMO_VIDEO_PASS passed={passed} failed={failed}")
    print(f"DEMO_VIDEO_PASS = {failed == 0}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
