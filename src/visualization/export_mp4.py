"""VIS-1D -- MP4 export (1x faithful only).

Renders the recording tick by tick, offline. One brain tick == one video frame
at 50 fps, so N ticks produce an N-frame, N/50-second video. No interpolation,
no resampling, no speed changes: this is the semantically cleanest export.

0.25x / 2x export are deliberately NOT offered here -- they would require either
duplicated or dropped frames, i.e. an interpolation decision. The interactive
player supports those speeds for viewing; the exported artifact stays 1x.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import imageio.v2 as imageio  # noqa: E402


def export_mp4(run, sim, out_path, *, width=960, height=720, fps=50,
               fly_name="my_fly", progress=None) -> int:
    """Export a faithful 1x MP4. Returns the number of frames written.

    `fps` must equal the tick rate (50 for DigitalFly) for a 1:1 mapping. This
    is asserted so a careless caller cannot silently create a time-warped video.
    """
    from visualization.replay_model import ReplayModel
    from visualization.mujoco_replay import make_renderer, make_follow_camera, \
        aim_camera_at_fly
    import mujoco

    rm = ReplayModel(run, sim, fly_name=fly_name)
    if abs(fps - 50.0) > 1e-9:
        raise ValueError(
            f"1x faithful export requires fps=50 (one frame per brain tick); "
            f"got {fps}")

    renderer = make_renderer(sim, width, height)
    camera = make_follow_camera(rm.model)
    thorax_id = None
    for i in range(rm.model.nbody):
        nm = mujoco.mj_id2name(rm.model, mujoco.mjtObj.mjOBJ_BODY, i)
        if nm and nm.endswith("c_thorax"):
            thorax_id = i
            break

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = 0
    writer = imageio.get_writer(str(out_path), fps=fps, macro_block_size=None)
    try:
        for t in rm.ticks:
            rm.pose_at(int(t))
            aim_camera_at_fly(camera, rm.data, thorax_id)
            renderer.update_scene(rm.data, camera=camera)
            frame = renderer.render()
            writer.append_data(frame)
            frames += 1
            if progress and frames % 50 == 0:
                progress(frames, len(rm))
    finally:
        writer.close()
        renderer.close()
    return frames
