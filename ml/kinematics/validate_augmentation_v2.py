
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]

ORIGINAL_DIR = (
    PROJECT_DIR / "ml" / "kinematics"
    / "processed_trajectories"
)

AUGMENTED_DIR = (
    PROJECT_DIR / "ml" / "kinematics"
    / "augmented_spiral_v2"
)

REPORT_DIR = (
    PROJECT_DIR / "ml" / "kinematics" / "reports"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

results = []

for file in sorted(AUGMENTED_DIR.glob("*.csv")):

    df = pd.read_csv(file)

    parent_id = df["augmentation_parent_id"].iloc[0]

    original_file = (
        ORIGINAL_DIR / f"{parent_id}_processed.csv"
    )

    original = pd.read_csv(original_file)

    checks = {}

    # 1. Check row count
    checks["same_row_count"] = (
        len(df) == len(original)
    )

    # 2. Check timestamps
    checks["timestamps_preserved"] = np.allclose(
        df["timestamp_ms"],
        original["timestamp_ms"]
    )

    # 3. Check time intervals
    checks["dt_preserved"] = np.allclose(
        df["dt_ms"].fillna(-999),
        original["dt_ms"].fillna(-999)
    )

    # 4. Check metadata
    checks["label_preserved"] = (
        df["label"].iloc[0] ==
        original["label"].iloc[0]
    )

    checks["participant_preserved"] = (
        parent_id ==
        original["participant_id"].iloc[0]
    )

    # 5. Check derivative magnitudes
    checks["velocity_magnitude_valid"] = np.allclose(
        df["velocity_magnitude"],
        np.hypot(df["velocity_x"], df["velocity_y"])
    )

    checks["acceleration_magnitude_valid"] = np.allclose(
        df["acceleration_magnitude"],
        np.hypot(df["acceleration_x"], df["acceleration_y"])
    )

    checks["jerk_magnitude_valid"] = np.allclose(
        df["jerk_magnitude"],
        np.hypot(df["jerk_x"], df["jerk_y"])
    )

    # 6. Check expected first-row dt_ms NaN
    checks["expected_dt_nan"] = (
        pd.isna(df["dt_ms"].iloc[0])
        and df["dt_ms"].iloc[1:].notna().all()
    )

    # 7. Check other numeric columns
    numeric = df.select_dtypes(include=np.number).drop(
        columns=["dt_ms"],
        errors="ignore"
    )

    checks["finite_values"] = np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all()

    results.append({
        "file": file.name,
        **checks,
        "overall": all(checks.values())
    })

# --------------------------------------------------
# SAVE VALIDATION REPORT
# --------------------------------------------------

report = pd.DataFrame(results)

report_path = (
    REPORT_DIR / "augmentation_v2_validation.csv"
)

report.to_csv(report_path, index=False)

print("=" * 55)
print("NEUROSENSE - AUGMENTATION V2 VALIDATION")
print("=" * 55)

print("\nTotal files:", len(report))
print("Passed:", report["overall"].sum())
print("Failed:", (~report["overall"]).sum())

print("\nIndividual check results:")

for column in report.columns[1:-1]:
    print(
        column,
        ":",
        report[column].sum(),
        "/",
        len(report)
    )

print("\nValidation report:")
print(report_path)

if report["overall"].all():
    print("\nAll validation checks passed.")
else:
    print("\nSome validation checks failed.")
    print(report.loc[~report["overall"]])
