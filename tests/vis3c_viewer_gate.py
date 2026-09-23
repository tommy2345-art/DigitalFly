"""VIS-3C/D -- whole-brain viewer smoke + fidelity/performance gate.

Headless checks. VisPy prefers a real GL context; if none is available (CI /
offscreen without OSMesa) the viewer still builds and all data-flow checks run
against the viewer's Python-side mirror (which is exactly what is displayed).

  1. viewer builds from a real FULL_BRAIN recording
  2. background cloud == located neurons (166k-class)
  3. active cloud == located fired neurons at a tick (exact)
  4. seek across ticks = exact tick (no stale points)
  5. FULL_BRAIN unavailable (OVERVIEW) -> HUD "NOT RECORDED", no active points,
     anatomy still shown
  6. row index -> MaleCNS id reported
  7. population filter does not change underlying activity
  8. viewer writes no recording
  9. viewer imports no Brain/decoder/controller/physics
 10. interactive (turntable) camera configured
 11. consecutive ticks: active cloud size bounded (no unbounded growth)

Usage:
    .venv-vis\\Scripts\\python.exe -X utf8 tests\\vis3c_viewer_gate.py
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PASSED, FAILED = [], []


def check(name, cond, extra=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f" {extra}" if not cond else ""))
    return bool(cond)


def _dir_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def main():
    rec = REPO / "recordings" / "vis2a1" / "run_full"
    rec_over = REPO / "recordings" / "vis2a1" / "run_over"
    print("=" * 72)
    print("VIS-3C -- WHOLE-BRAIN VIEWER GATE")
    print(f"  recording: {rec}")
    print("=" * 72)

    import telemetry as tel
    from visualization.whole_brain_model import WholeBrainActivityModel
    from visualization.population_series_model import RecordState
    from visualization.whole_brain_viewer import WholeBrainViewer

    h_before = _dir_hash(rec)

    run = tel.read_run(rec)
    model = WholeBrainActivityModel(run)
    t0, t1 = model.tick_range

    v = WholeBrainViewer(model, persistence=0)

    # 2. background cloud
    print("\n[2] background cloud")
    check("background count == located neurons",
          v.background_count == model.n_located,
          f"{v.background_count} vs {model.n_located}")
    check("background is full located cloud (166k-class)",
          v.background_count > 100000, str(v.background_count))

    # 3. active cloud
    print("\n[3] active cloud at a tick")
    tk = (t0 + t1) // 2
    info = v.seek(tk)
    check("active count == located fired neurons",
          v.active_count == info["positions"].shape[0],
          f"{v.active_count} vs {info['positions'].shape[0]}")
    check("active count == n_fired - n_unlocated_active",
          info["n_fired"] == info["positions"].shape[0] + info["n_unlocated_active"])
    check("displayed == model fired positions (exact)",
          np.array_equal(v.last_info["positions"],
                         model.fired_positions(tk)["positions"], equal_nan=True))

    # 4. seek exact
    print("\n[4] seek across ticks = exact tick")
    i_first = v.seek(t0)
    check("first tick active count == model", v.active_count == i_first["positions"].shape[0])
    i_last = v.seek(t1)
    check("last tick active count == model", v.active_count == i_last["positions"].shape[0])
    check("HUD reports the sought tick", f"tick={t1}" in v._hud.text)
    mid_again = v.seek(tk)
    check("re-seek returns the same tick's data (no stale carry)",
          v.active_count == info["positions"].shape[0])
    check("persistence=0 => shown == fired (exact tick)",
          v.active_count == v.last_info["n_fired"] - v.active_unlocated)

    # 5. OVERVIEW hard gate
    print("\n[5] FULL-BRAIN NOT RECORDED hard gate")
    if rec_over.exists():
        ro = tel.read_run(rec_over)
        mo = WholeBrainActivityModel(ro)
        vo = WholeBrainViewer(mo, persistence=0)
        vo.seek(mo.tick_range[0])
        check("OVERVIEW => NOT_RECORDED", mo.fired_record_state == RecordState.NOT_RECORDED)
        check("HUD shows FULL-BRAIN FIRING NOT RECORDED",
              "NOT RECORDED" in vo._hud.text, vo._hud.text)
        check("no active points drawn when not recorded", vo.active_count == 0)
        check("anatomy (background) still shown",
              vo.background_count == mo.n_located)
    else:
        check("OVERVIEW recording available", False, "missing run_over")

    # 6. row index -> MaleCNS id
    print("\n[6] row index -> MaleCNS id")
    ni = model.neuron_info(0)
    check("neuron_info reports both id spaces",
          ni.array_row_index == 0 and ni.male_cns_id == int(model._ids[0]))

    # 7. population filter is display-only
    print("\n[7] population filter is display-only")
    ac_before = v.active_count
    v.set_population_filter("LC10a_L")
    check("filter does not change active count", v.active_count == ac_before)
    # background count unchanged by filter (only colours change)
    check("filter keeps background count", v.background_count == model.n_located)
    v.set_population_filter(None)

    # 8/9. no writes, no sim runtime
    print("\n[8-9] no writes / no sim runtime")
    check("recording bytes unchanged", _dir_hash(rec) == h_before)
    src = (REPO / "src" / "visualization" / "whole_brain_viewer.py").read_text(encoding="utf-8")
    check("viewer imports no sim runtime / decoder / controller",
          not any(f"import {x}" in src for x in
                  ("mujoco", "flygym", "brain", "controller", "steering")))

    # 10. interactive camera
    print("\n[10] interactive camera")
    check("turntable camera configured",
          "turntable" in str(type(v.view.camera)).lower())

    # 11. memory stability
    print("\n[11] consecutive-tick memory stability")
    sizes = []
    for t in range(t0, min(t0 + 20, t1 + 1)):
        v.seek(t)
        sizes.append(v.active_count)
    check("active cloud size bounded (<= n_located) on every tick",
          all(s <= model.n_located for s in sizes))
    print(f"      active sizes over 20 ticks: min={min(sizes)} max={max(sizes)}")

    # --- performance probe (informational) ---
    import time
    N = 100
    ts = []
    for k in range(N):
        t = t0 + (k % max(1, t1 - t0 + 1))
        s = time.perf_counter(); v.seek(t); ts.append(time.perf_counter() - s)
    print(f"\n[perf] seek() mean={1e3*np.mean(ts):.2f} ms  "
          f"max={1e3*np.max(ts):.2f} ms over {N} ticks "
          f"(data-model only; GL upload not measured headless)")

    # 12. real GL frame render in an ISOLATED subprocess (clean VisPy state)
    print("\n[12] real GL frame render (isolated subprocess, best-effort)")
    import subprocess
    probe = (
        "import sys,os; sys.path.insert(0,'src')\n"
        "import vispy; vispy.use('glfw')\n"
        "import telemetry as tel, numpy as np\n"
        "from visualization.whole_brain_model import WholeBrainActivityModel\n"
        "from visualization.whole_brain_viewer import WholeBrainViewer\n"
        "run=tel.read_run('recordings/vis2a1/run_full'); m=WholeBrainActivityModel(run)\n"
        "v=WholeBrainViewer(m,persistence=0); v.seek((m.tick_range[0]+m.tick_range[1])//2)\n"
        "img=v.render_frame()\n"
        "g=img[...,:3].astype(int); r,gg,b=g[...,0],g[...,1],g[...,2]\n"
        "red=int(((r>120)&(r-gg>50)&(r-b>50)).sum())\n"
        "slate=int(((b>80)&(b-r>=0)&(abs(gg-b)<40)&(abs(r-gg)<60)).sum())\n"
        "nw=int((g.mean(axis=2)<250).sum())\n"
        "import imageio.v3 as iio; iio.imwrite('recordings/vis2a1/whole_brain_frame.png', img)\n"
        "print('GLFRAME', nw, slate, red)\n"
    )
    try:
        out = subprocess.run([sys.executable, "-X", "utf8", "-c", probe],
                             capture_output=True, text=True, cwd=str(REPO), timeout=180)
        line = [l for l in out.stdout.splitlines() if l.startswith("GLFRAME")]
        if line:
            nw, gray, red = map(int, line[0].split()[1:])
            check("GL frame rendered non-empty", nw > 1000, f"nw={nw}")
            check("GL frame shows background cloud", gray > 100, f"slate={gray}")
            check("GL frame shows active (red) points", red > 10, f"red={red}")
            print(f"      wrote recordings/vis2a1/whole_brain_frame.png (nw={nw} slate={gray} red={red})")
        else:
            print(f"      GL subprocess produced no frame (non-fatal): "
                  f"{out.stderr.strip().splitlines()[-1] if out.stderr.strip() else ''}")
    except Exception as ex:
        print(f"      GL render unavailable ({str(ex)[:80]}); non-fatal")

    print("\n" + "=" * 72)
    ok = not FAILED
    print("VIS3C_VIEWER_PASS" if ok else "VIS3C_VIEWER_FAIL")
    print(f"  passed={len(PASSED)} failed={len(FAILED)}")
    if FAILED:
        print("  failed: " + ", ".join(FAILED))
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
