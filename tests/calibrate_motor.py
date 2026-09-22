"""Step 3B - Motor decoder calibration from measured data.

Derives decoder thresholds/gains from the Step 2.5 baseline and the Step 3A
sensory calibration, instead of guessing them.

Rule (all values are spikes per brain-step, aggregated over the decoder window):

  baseline  : mu_g + k * sigma_g        (k = config.MOTOR_SIGMA, default 6)
  response  : the stim-condition mean for the group that the stimulus targets

  forward  : group silent at baseline, so a small calibrated scale
  turn     : difference of steer_R - steer_L, normalised by the measured
             LC10a steer response magnitude
  escape   : threshold just under the measured escape response, well above
             baseline noise

Output: state/motor_calibration.json (consumed by src/motor.py).

Run:  python tests/calibrate_motor.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config

SIGMA = 6.0          # baseline threshold = mean + SIGMA * std (per brain-step)
WINDOW = config.RATE_WINDOW_STEPS  # decoder averages over this many steps


def load(name):
    p = config.STATE_DIR / name
    if not p.exists():
        raise SystemExit(f"missing {p} - run the prerequisite step first")
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    base = load("baseline.json")
    sens = load("sensory_calibration.json")
    agg = base["aggregate"]

    # per-brain-step baseline mean/std (approx std from aggregate mean_of_means
    # spread across seeds is too coarse; use per-seed p95 as a robust proxy)
    def base_mu_std(group):
        days = [s[group]["mean"] for s in base["per_seed"]]
        mu = float(np.mean(days))
        # robust dispersion: use the p99 across seeds as an upper envelope proxy
        p99 = float(np.max([s[group]["p99"] for s in base["per_seed"]]))
        std = float(np.mean([s[group]["std"] for s in base["per_seed"]]))
        return mu, std, p99

    fwd_mu, fwd_std, fwd_p99 = base_mu_std("forward_L")
    fwdR_mu, fwdR_std, _ = base_mu_std("forward_R")
    bwd_mu, bwd_std, _ = base_mu_std("backward_R")
    escL_mu, escL_std, escL_p99 = base_mu_std("escape_L")
    escR_mu, escR_std, _ = base_mu_std("escape_R")
    stL_mu, stL_std, _ = base_mu_std("steer_L")
    stR_mu, stR_std, _ = base_mu_std("steer_R")

    # measured responses to the relevant stimuli
    def stim(key, group):
        return sens["results"][key][group]["stim_mean"]

    esc_resp = max(stim("LC4_L", "escape_L"), stim("LC4_R", "escape_R"),
                   stim("LPLC2_L", "escape_L"), stim("LPLC2_R", "escape_R"))
    steer_resp = max(stim("LC10a_L", "steer_L"), stim("LC10a_R", "steer_R"))

    # ---- thresholds ----------------------------------------------------
    # window is a mean over WINDOW steps, so the noise floor scales: a group
    # firing at mu/step averages ~mu over the window; its std shrinks by
    # sqrt(WINDOW) if spikes are independent. Use the conservative raw std.
    fwd_base = (fwd_mu + fwdR_mu) / 2 + SIGMA * max(fwd_std, 1e-3)
    bwd_base = bwd_mu + SIGMA * max(bwd_std, 1e-3)
    esc_base = max(escL_mu, escR_mu) + SIGMA * max(escL_std, escR_std, 1e-3)

    # escape threshold: halfway between noise and measured response
    escape_thresh = float(esc_base + 0.3 * (esc_resp - esc_base))

    # forward: no dedicated forward stimulus measured, use baseline + margin.
    # scale so that a sustained ~5 spikes/window above baseline = full speed.
    fwd_scale = float(max(5.0, 2.0 * fwd_base))

    # backward: same idea
    bwd_scale = float(max(5.0, 2.0 * bwd_base))

    # turn: normalise the steer_R-steer_L difference by the measured response
    turn_scale = float(max(1.0, steer_resp))
    turn_gain = 1.0

    cal = {
        "sigma": SIGMA,
        "window_steps": WINDOW,
        "baseline": {
            "forward_L_mu": fwd_mu, "forward_L_std": fwd_std,
            "backward_R_mu": bwd_mu, "backward_R_std": bwd_std,
            "escape_L_mu": escL_mu, "escape_R_mu": escR_mu,
            "steer_L_mu": stL_mu, "steer_R_mu": stR_mu,
        },
        "measured_responses": {"escape": esc_resp, "steer": steer_resp},
        "fwd_base": float(fwd_base), "fwd_scale": fwd_scale,
        "bwd_base": float(bwd_base), "bwd_scale": bwd_scale,
        "turn_scale": turn_scale, "turn_gain": turn_gain,
        "escape_thresh": escape_thresh,
    }

    print("=== motor calibration (per brain-step units) ===")
    print(f"  baseline forward  mu={fwd_mu:.4f}  -> fwd_base={fwd_base:.4f}")
    print(f"  baseline backward mu={bwd_mu:.4f}  -> bwd_base={bwd_base:.4f}")
    print(f"  baseline escape   mu={escL_mu:.4f}/{escR_mu:.4f}")
    print(f"  baseline steer    L={stL_mu:.4f} R={stR_mu:.4f}")
    print(f"  measured escape response  = {esc_resp:.3f}  -> escape_thresh={escape_thresh:.3f}")
    print(f"  measured steer  response  = {steer_resp:.3f}  -> turn_scale={turn_scale:.3f}")
    print(f"  fwd_scale={fwd_scale:.3f}  bwd_scale={bwd_scale:.3f}")

    # sanity: the escape threshold must be well below the measured response
    assert escape_thresh < esc_resp, "escape threshold above measurable response!"
    assert fwd_base < 1.0, "forward baseline implausibly high"

    config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    p = config.MOTOR_CALIBRATION_FILE
    p.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    print(f"\nsaved -> {p}")


if __name__ == "__main__":
    main()
