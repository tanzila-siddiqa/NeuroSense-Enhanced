
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import linregress

root = Path("ml/kinematics/processed_trajectories")
results = []

comparisons = [
    ("acceleration_x", "velocity_x"),
    ("acceleration_y", "velocity_y"),
    ("jerk_x", "acceleration_x"),
    ("jerk_y", "acceleration_y"),
]

for path in sorted(root.glob("*_processed.csv")):
    df = pd.read_csv(path)
    dt = df["timestamp_ms"].diff()

    for recorded_col, source_col in comparisons:
        calculated = df[source_col].diff() / dt
        recorded = df[recorded_col]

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
            "comparison": f"{recorded_col}_vs_{source_col}",
            "slope": result.slope,
            "intercept": result.intercept,
            "r_squared": result.rvalue ** 2
        })

report = pd.DataFrame(results)

print("Participants:", report["participant"].nunique())
print("Comparisons:", len(report))

for comparison in comparisons:
    name = f"{comparison[0]}_vs_{comparison[1]}"
    subset = report[
        report["comparison"] == name
    ]

    print(f"\n{name}")
    print("Mean slope:", round(subset["slope"].mean(), 6))
    print("Median slope:", round(subset["slope"].median(), 6))
    print("Mean R-squared:", round(subset["r_squared"].mean(), 6))
    print("Minimum R-squared:", round(subset["r_squared"].min(), 6))

print("\nLowest R-squared comparisons:")
print(
    report.nsmallest(10, "r_squared").to_string(index=False)
)

output = Path("ml/kinematics/reports")
output.mkdir(parents=True, exist_ok=True)

report.to_csv(
    output / "higher_derivative_consistency_all.csv",
    index=False
)

print("\nReport saved successfully.")
