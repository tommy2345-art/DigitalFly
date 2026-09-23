"""VIS-4D -- performance probe (records, does not gate).

Measures the unified cockpit's real interaction cost so the release notes can
state honest numbers. This is a PROBE, not a pass/fail gate: there is no
"must hit 50 FPS" requirement. The scientific data cadence stays 50 Hz; the
display frame rate may legitimately be lower.

Records:
  * seek/step tick-update latency (mean, p50, p95, max)  -- the science path
  * end-to-end panel refresh cost at one tick
  * process RAM (RSS)
  * GPU VRAM if nvidia-smi is available (3060 Laptop here)
  * a best-effort interactive FPS estimate

Run:
    QT_QPA_PLATFORM=offscreen
    .venv-vis\\Scripts\\python.exe -X utf8 tests\\vis4d_perf_probe.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

RUN = REPO / "recordings" / "vis2a1" / "run_full"


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        p = PMC(); p.cb = ctypes.sizeof(PMC)
        ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(p), p.cb)
        return p.WorkingSetSize / 1e6
    except Exception:
        return float("nan")


def gpu_used_mb():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=memory.used,memory.total",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5)
        used, total = out.stdout.strip().splitlines()[0].split(",")
        return float(used), float(total)
    except Exception:
        return None


def main():
    import vispy
    vispy.use("pyqt6")
    from PyQt6 import QtWidgets
    import telemetry as tel
    from visualization.cockpit import Cockpit

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    run = tel.read_run(RUN)
    win = Cockpit(run)
    win.show()
    app.processEvents()

    t0, t1 = win.clock.tick_min, win.clock.tick_max
    ticks = list(range(t0, t1 + 1))

    print("=" * 72)
    print("VIS-4D -- COCKPIT PERFORMANCE PROBE (record only)")
    print("=" * 72)
    print(f"recording: {RUN.name}   ticks {t0}..{t1}")

    rss0 = rss_mb()

    # 1. seek/step latency = the science path (exact tick update, all panels)
    lat = []
    for t in ticks:
        a = time.perf_counter()
        win.seek_and_settle(t)
        lat.append((time.perf_counter() - a) * 1000)
    lat = np.asarray(lat)
    print("\n[tick update latency]  (clock.seek -> all 3 panels settled)")
    print(f"  mean {lat.mean():.2f} ms  p50 {np.percentile(lat,50):.2f} ms  "
          f"p95 {np.percentile(lat,95):.2f} ms  max {lat.max():.2f} ms")

    # 2. queue a burst of seeks back-to-back (no event pump) -- raw clock cost
    lat_raw = []
    for t in ticks:
        a = time.perf_counter()
        win.clock.seek(t)
        lat_raw.append((time.perf_counter() - a) * 1000)
    lat_raw = np.asarray(lat_raw)
    print(f"\n[clock-only seek]  mean {lat_raw.mean():.3f} ms  "
          f"p95 {np.percentile(lat_raw,95):.3f} ms")

    # 3. headless "interactive" loop: how many display ticks / second can we
    #    advance with a full panel settle each step (compositing emulated)
    N = 200
    win.seek_and_settle(t0)
    a = time.perf_counter()
    for i in range(N):
        win.seek_and_settle(t0 + (i % (t1 - t0 + 1)))
    dt = time.perf_counter() - a
    print(f"\n[interactive estimate]  {N} full settles in {dt:.3f} s "
          f"=> {N/dt:.1f} display-ticks/s (offscreen; GL compositing excluded)")

    rss1 = rss_mb()
    print(f"\n[process RAM]  start {rss0:.0f} MB  end {rss1:.0f} MB  "
          f"delta {rss1-rss0:+.0f} MB")

    gpu = gpu_used_mb()
    if gpu:
        print(f"[GPU VRAM]  used {gpu[0]:.0f} MB / {gpu[1]:.0f} MB total")
    else:
        print("[GPU VRAM]  nvidia-smi unavailable")

    print("\nNOTE: data cadence is 50 Hz; display rate may be lower. No 50 FPS")
    print("      requirement. Scientific checks rely on seek/step, not playback.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
