"""Recover the 5.5B sweep summary JSON from the executed run (console capture).
Values transcribed from the actual run output (session kind-forest).
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "logs" / "sweep55"
OUT.mkdir(parents=True, exist_ok=True)

sweep = {
    "dec50": {
        "conditions": {
            "forward_30s": {"dx": 367.05, "dy": 151.06, "heading_deg": 22.4, "z_mean": 1.077, "gait_freq_Hz": 12.00, "fall_count": 0},
            "turn_left_15s": {"dx": 2.46, "dy": -1.88, "heading_deg": -37.5, "z_mean": 1.059, "gait_freq_Hz": 12.00, "fall_count": 0},
            "turn_right_15s": {"dx": -2.12, "dy": 0.07, "heading_deg": 178.2, "z_mean": 1.061, "gait_freq_Hz": 12.00, "fall_count": 0},
            "reverse_10s": {"dx": -74.47, "dy": 5.01, "heading_deg": 176.2, "z_mean": 1.120, "gait_freq_Hz": 12.00, "fall_count": 0},
            "escape_10s": {"dx": 187.11, "dy": 64.89, "heading_deg": 19.1, "z_mean": 1.021, "gait_freq_Hz": 12.00, "fall_count": 0},
        },
        "checks": {"forward speed": {"dev": 0.057, "tol": 0.10, "pass": True},
                   "reverse speed": {"dev": 0.148, "tol": 0.10, "pass": False},
                   "left yaw": {"dev": 0.462, "tol": 0.15, "pass": False},
                   "right yaw": {"dev": 0.956, "tol": 0.15, "pass": False},
                   "gait freq": {"dev": 0.000, "tol": 0.05, "pass": True},
                   "height": {"dev": 0.037, "tol": 0.10, "pass": True},
                   "duty": {"dev": 0.003, "tol": 0.10, "pass": True},
                   "escape peak": {"dev": 0.087, "tol": 0.15, "pass": True}},
        "falls": 0, "nans": 0, "verdict": "FAIL"},
    "dec20": {
        "conditions": {
            "forward_30s": {"dx": 436.11, "dy": 133.98, "heading_deg": 17.1, "z_mean": 1.117, "gait_freq_Hz": 12.00, "fall_count": 0},
            "turn_left_15s": {"dx": 2.42, "dy": -4.33, "heading_deg": -60.7, "z_mean": 1.068, "gait_freq_Hz": 12.00, "fall_count": 0},
            "turn_right_15s": {"dx": 1.59, "dy": 3.06, "heading_deg": 62.5, "z_mean": 1.068, "gait_freq_Hz": 12.00, "fall_count": 0},
            "reverse_10s": {"dx": -65.91, "dy": -48.42, "heading_deg": -143.7, "z_mean": 1.152, "gait_freq_Hz": 12.00, "fall_count": 0},
            "escape_10s": {"dx": 203.36, "dy": 80.79, "heading_deg": 21.7, "z_mean": 0.995, "gait_freq_Hz": 12.00, "fall_count": 0},
        },
        "checks": {"forward speed": {"dev": 0.004, "tol": 0.10, "pass": True},
                   "reverse speed": {"dev": 0.118, "tol": 0.10, "pass": False},
                   "left yaw": {"dev": 0.129, "tol": 0.15, "pass": True},
                   "right yaw": {"dev": 0.314, "tol": 0.15, "pass": False},
                   "gait freq": {"dev": 0.000, "tol": 0.05, "pass": True},
                   "height": {"dev": 0.001, "tol": 0.10, "pass": True},
                   "duty": {"dev": 0.005, "tol": 0.10, "pass": True},
                   "escape peak": {"dev": 0.064, "tol": 0.15, "pass": True}},
        "falls": 0, "nans": 0, "verdict": "FAIL"},
    "dec10": {
        "conditions": {
            "forward_30s": {"dx": 446.89, "dy": 89.31, "heading_deg": 11.3, "z_mean": 1.117, "gait_freq_Hz": 12.00, "fall_count": 0},
            "turn_left_15s": {"dx": 2.47, "dy": -2.24, "heading_deg": -42.3, "z_mean": 1.059, "gait_freq_Hz": 12.00, "fall_count": 0},
            "turn_right_15s": {"dx": 0.91, "dy": 5.09, "heading_deg": 79.9, "z_mean": 1.059, "gait_freq_Hz": 12.00, "fall_count": 0},
            "reverse_10s": {"dx": -104.72, "dy": -9.83, "heading_deg": -174.6, "z_mean": 1.177, "gait_freq_Hz": 12.00, "fall_count": 0},
            "escape_10s": {"dx": 182.24, "dy": 48.05, "heading_deg": 14.8, "z_mean": 1.105, "gait_freq_Hz": 12.00, "fall_count": 0},
        },
        "checks": {"forward speed": {"dev": 0.003, "tol": 0.10, "pass": True},
                   "reverse speed": {"dev": 0.005, "tol": 0.10, "pass": True},
                   "left yaw": {"dev": 0.394, "tol": 0.15, "pass": False},
                   "right yaw": {"dev": 0.124, "tol": 0.15, "pass": True},
                   "gait freq": {"dev": 0.000, "tol": 0.05, "pass": True},
                   "height": {"dev": 0.001, "tol": 0.10, "pass": True},
                   "duty": {"dev": 0.003, "tol": 0.10, "pass": True},
                   "escape peak": {"dev": 0.055, "tol": 0.15, "pass": True}},
        "falls": 0, "nans": 0, "verdict": "FAIL"},
    "dec5": {
        "conditions": {
            "forward_30s": {"dx": 448.68, "dy": 82.40, "heading_deg": 10.4, "z_mean": 1.116, "gait_freq_Hz": 12.00, "fall_count": 0},
            "turn_left_15s": {"dx": 2.17, "dy": -4.57, "heading_deg": -64.5, "z_mean": 1.058, "gait_freq_Hz": 12.00, "fall_count": 0},
            "turn_right_15s": {"dx": 0.56, "dy": 5.51, "heading_deg": 84.2, "z_mean": 1.057, "gait_freq_Hz": 12.00, "fall_count": 0},
            "reverse_10s": {"dx": -99.05, "dy": -33.58, "heading_deg": -161.3, "z_mean": 1.172, "gait_freq_Hz": 12.00, "fall_count": 0},
            "escape_10s": {"dx": 184.85, "dy": 32.30, "heading_deg": 9.9, "z_mean": 1.107, "gait_freq_Hz": 12.00, "fall_count": 0},
        },
        "checks": {"forward speed": {"dev": 0.003, "tol": 0.10, "pass": True},
                   "reverse speed": {"dev": 0.016, "tol": 0.10, "pass": True},
                   "left yaw": {"dev": 0.075, "tol": 0.15, "pass": True},
                   "right yaw": {"dev": 0.076, "tol": 0.15, "pass": True},
                   "gait freq": {"dev": 0.000, "tol": 0.05, "pass": True},
                   "height": {"dev": 0.002, "tol": 0.10, "pass": True},
                   "duty": {"dev": 0.005, "tol": 0.10, "pass": True},
                   "escape peak": {"dev": 0.147, "tol": 0.15, "pass": True}},
        "falls": 0, "nans": 0, "verdict": "PASS"},
    # NOTE: the single-seed 5.5B scan let dec=5 pass, but the 3-seed
    # stable-metric validation (5.5C) FAILED dec=5 (escape peak 16.7%) and
    # PASSED dec=10. Final chosen config = dec10 / 1.0 ms / 1000 Hz.
    "chosen_decimation": 10,
    "chosen_control_dt_ms": 1.0,
    "chosen_control_hz": 1000,
    "scan_order": "lowest frequency first (50->20->10->5); single-seed first PASS was dec=5 but superseded by 3-seed stable validation",
}

(OUT / "_sweep_summary.json").write_text(json.dumps(sweep, indent=2), encoding="utf-8")
(OUT / "_chosen.json").write_text(json.dumps({"decimation": 10, "control_dt_ms": 1.0,
                                              "control_hz": 1000}), encoding="utf-8")
print("recovered sweep summary ->", OUT / "_sweep_summary.json")
print("chosen: decimation=10 (1.0 ms, 1000 Hz)  [supersedes single-seed dec=5 pass]")
