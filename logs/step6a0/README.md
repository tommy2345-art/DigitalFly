# Step 6A0 optical layout

`ommatidia_centroids.npy` is a **tracked simulation input**, not a run log. It is the
ommatidia layout used by the retinal feature extractor and is required by the
simulation/closed-loop path (for example `tests/vis0b_shared_setup.py`).

The rest of `logs/` is mostly experiment output. Large `.npy`/`.npz` payloads are
ignored by Git; the small `ommatidia_centroids.npy` file is explicitly unignored in
`.gitignore` and its SHA-256 is checked by `tests/ci_static_checks.py`.

The file is 11,664 bytes and is not a downloaded connectome file. The connectome
files (`brain.npz`, `weights.npz`) are downloaded separately into `data/flybrain`.
