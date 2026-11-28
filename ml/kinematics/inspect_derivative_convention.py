
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import linregress

file_path = Path(
    "ml/kinematics/processed_trajectories/"
    "030_HC_SPIR_R_processed.csv"
)

df = pd.read_csv(file_path)

dt = df["timestamp_ms"].diff()

# Compare first derivatives: coordinate change / milliseconds.
# Higher derivatives are compared using differences in the
# recorded derivative columns over milliseconds.

comparisons = [
    ("velocity_x", "x"),
    ("velocity_y", "y"),
    ("acceleration_x", "velocity_x"),
    ("acceleration_y", "velocity_y"),
    ("jerk_x", "acceleration_x"),
    ("jerk_y", "acceleration_y"),
]

for recorded_col, source_col in comparisons:
    calculated = df[source_col].diff() / dt
    recorded = df[recorded_col]

    valid = (
        dt.gt(0)
        & np.isfinite(calculated)
        & np.isfinite(recorded)
    )

    result = linregress(
        calculated[valid],
        recorded[valid]
    )

    print(f"\n{recorded_col}")
    print("Slope:", round(result.slope, 8))
    print("Intercept:", round(result.intercept, 8))
    print("R-squared:", round(result.rvalue ** 2, 8))
