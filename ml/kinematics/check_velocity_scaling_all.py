
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import linregress

root = Path("ml/kinematics/processed_trajectories")
results = []

for path in sorted(root.glob("*_processed.csv")):
    df = pd.read_csv(path)
    dt = df["timestamp_ms"].diff()

    for axis in ["x", "y"]:
        calculated = df[axis].diff() / dt
        recorded = df[f"velocity_{axis}"]

        valid = (
            dt.gt(0)
            & np.isfinite(calculated)
            & np.isfinite(recorded)
        )

        if valid.sum() < 3:
            continue

        result = linregress(
            calculated[valid],
            recorded[valid]
        )

        results.append({
            "participant": path.stem,
            "axis": axis,
            "slope": result.slope,
            "intercept": result.intercept,
            "r_squared": result.rvalue ** 2
        })

report = pd.DataFrame(results)

print("Participants:", report["participant"].nunique())
print("Comparisons:", len(report))

print("\nSlope summary:")
print(report["slope"].describe().round(6))

print("\nR-squared summary:")
print(report["r_squared"].describe().round(6))

print("\nLowest R-squared comparisons:")
print(
    report.nsmallest(10, "r_squared").to_string(index=False)
)

output = Path("ml/kinematics/reports")
output.mkdir(parents=True, exist_ok=True)

report.to_csv(
    output / "velocity_scaling_all_participants.csv",
    index=False
)

print("\nReport saved successfully.")
