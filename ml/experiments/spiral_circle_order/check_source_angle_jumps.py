
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "ml" / "kinematics" / "processed_trajectories"

CASES = {
    "010_PD_SPIR_R": 456,
    "017_PD_SPIR_R": 332,
    "018_PD_SPIR_R": 380,
    "048_HC_SPIR_R": 169,
    "052_HC_SPIR_R": 308,
}

for participant, index in CASES.items():
    path = SOURCE / f"{participant}_processed.csv"
    df = pd.read_csv(path)

    x = df["x"].to_numpy(float)
    y = df["y"].to_numpy(float)

    cx, cy = np.median(x), np.median(y)
    radius = np.hypot(x - cx, y - cy)
    raw_angle = np.arctan2(y - cy, x - cx)
    angle = np.unwrap(raw_angle)

    print("\n" + "=" * 65)
    print(participant, "| index:", index)
    print("Index | Radius | Raw angle | Unwrapped angle | Angle change")

    for i in range(max(1, index - 4), min(len(x), index + 5)):
        print(
            f"{i:5d} | {radius[i]:8.3f} | "
            f"{raw_angle[i]:10.4f} | {angle[i]:14.4f} | "
            f"{angle[i] - angle[i-1]:12.4f}"
        )
