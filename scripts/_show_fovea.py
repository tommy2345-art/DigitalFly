"""Determine each eye's fovea column (col corresponding to its optical axis).

Method (offline, uses world ground truth ONLY for calibration):
  - For each eye, fit col(azimuth) linearly over that eye's active range.
  - Invert it: col at the azimuth the eye's optical axis points to
    (known from cam view direction, but we only need the SIGN + center;
     the resulting fovea col is a frozen constant used at runtime).
"""
import json
import numpy as np

p = json.load(open(r"D:\DigitalFly\logs\step6a1\step6a1_optical_calibration.json"))
az = np.array([r["azimuth_deg"] for r in p["sweep"]], dtype=float)

for eye_key, cam in (("eye0", 0), ("eye1", 1)):
    cols = np.array([np.nan if r[f"{eye_key}_centroid_col"] is None
                     else r[f"{eye_key}_centroid_col"] for r in p["sweep"]])
    m = ~np.isnan(cols)
    if m.sum() < 3:
        print(eye_key, "insufficient"); continue
    slope, intercept = np.polyfit(az[m], cols[m], 1)
    # eye optical-axis azimuth (from view dir, projected to horizontal plane)
    vd = p["cam_view_dirs"][cam]
    az_axis = np.degrees(np.arctan2(vd[1], vd[0]))
    fovea_col = slope * az_axis + intercept
    print(f"{eye_key}: col(az) = {slope:+.2f}*az + {intercept:.1f}  "
          f"| optical-axis az={az_axis:+.1f}deg -> fovea_col={fovea_col:.1f} "
          f"| active az range [{az[m].min():+.0f},{az[m].max():+.0f}]")
