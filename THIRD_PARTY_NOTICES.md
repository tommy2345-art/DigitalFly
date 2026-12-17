# Third-party notices and provenance

DigitalFly builds on open research software and data. This file records the
main upstream projects and the way they are used. It is a summary, not legal
advice; consult the upstream projects for the authoritative terms.

## Upstream software

| Component | License | Used for | Link |
|---|---|---|---|
| flybrain 0.1.0 | MIT | MaleCNS spiking network runtime and prebuilt connectome files | <https://github.com/alextitonis/fly.ai> |
| FlyGym 2.1.0 / NeuroMechFly | Apache-2.0 | Fly body, MuJoCo arena, compound-eye observations, locomotion | <https://github.com/NeLy-EPFL/flygym> |
| MuJoCo 3.9.0 | Apache-2.0 | Rigid-body physics | <https://github.com/google-deepmind/mujoco> |
| CuPy | MIT | GPU-accelerated array backend | <https://github.com/cupy/cupy> |
| NumPy / SciPy / Numba | BSD-family | Numerical and JIT support | <https://numpy.org>, <https://scipy.org>, <https://numba.pydata.org> |
| PyQt6 | GPL-3.0-only or commercial | Desktop GUI for the replay cockpit | <https://www.riverbankcomputing.com/software/pyqt/> |
| VisPy | BSD-3-Clause | Whole-brain point-cloud rendering | <https://vispy.org> |
| pyqtgraph | MIT | Population dashboard plots | <https://www.pyqtgraph.org> |
| Matplotlib | PSF-based / BSD-compatible | Analysis figures | <https://matplotlib.org> |
| Pillow / imageio / imageio-ffmpeg | BSD / MIT-family | Image capture and video export | <https://python-pillow.org>, <https://imageio.readthedocs.io> |
| psutil | BSD-3-Clause | Runtime profiling | <https://github.com/giampaolo/psutil> |

### PyQt6 note

PyQt6 is dual-licensed under GPL-3.0-only and a commercial license. DigitalFly
does not redistribute PyQt6; it is a dependency. If you redistribute a bundled
application that includes PyQt6, review the GPL obligations or obtain a
commercial license.

## Connectome data

The MaleCNS v1.0 adult male *Drosophila* connectome is from the FlyWire
consortium / Janelia Research Campus:

- <https://male-cns.janelia.org>

The prebuilt `brain.npz` and `weights.npz` files used by this project are
downloaded by the upstream `flybrain` package from its public release. They are
**not redistributed in this repository**. The files are about 260 MB in total
(53.4 MB + 205.3 MB). Their SHA-256 hashes are checked by `flybrain`:

```text
brain.npz    cc9bd1ecd00bd703a6fa648bc6ad145c93c7c1ee53debdcc9ce0d1f4305e6aca
weights.npz  c29919aa44069a271b1ee978abe05fa9bf6e45e4ba3e436e92b624ef1b5be40c
```

Please follow the terms of the original MaleCNS release and cite the upstream
data paper/resources in academic work.

## Body model

NeuroMechFly is based on an adult female fly micro-CT; the brain is the adult
male MaleCNS connectome. This is a hybrid model, not a perfect twin of one
animal. See `docs/KNOWN_LIMITATIONS.md`.

## Demo media

The canonical demo video and the demo recording are generated outputs of this
project. They are distributed through GitHub Releases rather than the Git
history because they are large binary assets. The recording uses a synthetic
`demo_target` sphere for stimulus orchestration as documented in
`docs/release/v1.1.1_release_closure.md`; it is a demonstration, not a
scientific hold-out.
