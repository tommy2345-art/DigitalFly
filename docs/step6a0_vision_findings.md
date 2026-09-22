# Step 6A0 — Vision interface findings (FlyGym 2.1.0, CPU MuJoCo path)

Date: 2026-09-22. Frozen-steering boundary is behind us; this is the first step
on the **world → neural input** side.

## What we proved (empirically, not assumed)

1. **Eye cameras exist and read out reliably.**
   `sim.get_ommatidia_readouts(fly)` → `(2, 721, 2)` float32:
   dim0 = [left_eye, right_eye], dim1 = ommatidium id, dim2 = pale/yellow channel.
   `sim.get_raw_vision(fly)` → `(2, 512, 450, 3)` uint8 fisheye-corrected frames.
   Requires `fly.add_vision()` BEFORE composing the world, else no eye cameras.

2. **Eye identity established from KNOWN world positions (no handedness guess).**
   - cam0 = `my_fly/l_eye_cam_camera`, view dir ≈ `(+0.45, +0.89, −0.04)`
     → toward world **+Y = fly LEFT**.
   - cam1 = `my_fly/r_eye_cam_camera`, view dir ≈ `(+0.45, −0.89, −0.04)`
     → toward world **−Y = fly RIGHT**.
   - Target on eye0's axis → eye0 responds strongly, eye1 ≈ 0 (and vice-versa).
   - Target on the body forward axis → **both eyes respond ~equally** (no hard
     centre-switch). This directly supports the smooth L/R blend the encoder needs.
   - **No left/right inversion.** FlyGym's documented `[left, right]` order holds
     and is now independently verified.

3. **Camera views are LATERAL with ~157° FOV.** A target approaching along world
   +x vanishes once it gets close (passes between the lateral cones). **Looming
   must be simulated along an eye's own view axis**; there is no forward "fovea".

## Known numerical facts

- Raw MuJoCo eye frames have ±1 LSB nondeterminism; after ommatidia averaging the
  residual is ≤ ~1e-4 per ommatidium. Determinism is asserted at `atol=2e-3`.
- Baseline (empty scene) per-eye mean luminance ≈ 0.59 (sky+ground), finite, no NaN.
- 721 ommatidia per eye.

## Acceptance

- `step6a0_vision_smoke.py`  → PASS (finite, repeatable, looming monotone)
- `step6a0_positioning.py`   → PASS (L eye sees L target, R eye sees R target,
                                        front target ≈ symmetric, repeatable)

## Interface helpers

- `tests/vision_world.py` — builds a vision-enabled FlatGroundWorld + optional
  dark sphere target; provides `read_ommatidia`, `luminance`, camera geometry.

## Explicitly NOT done here (by design)

- No MaleCNS connection. No decoder. No behavior tuning. No steering changes.
- No multi-rate vision. First version will run vision at the brain rate (50 Hz).
