
from pathlib import Path
import numpy as np
import csv

# ============================================================
# NeuroSense - Kinematic Dataset Validation
# Dataset: Spiral drawing only
# Original data is read-only; this script does not modify it.
# ============================================================

DATA_ROOT = (
    Path.home()
    / "Downloads"
    / "NeuroSense_Datasets"
    / "1_Dataset_Kinematic_TS_drawing_pone_0327733_s002"
    / "Dataset"
    / "Spiral"
)

OUTPUT_DIR = Path(__file__).parent / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_COLUMNS = 9

COLUMN_NAMES = [
    "Coordinate_x",
    "Coordinate_y",
    "Timestamp",
    "Velocity_x",
    "Velocity_y",
    "Acceleration_x",
    "Acceleration_y",
    "Jerk_x",
    "Jerk_y",
]


def validate_file(file_path):
    """Read and validate one participant's trajectory file."""

    group = "PD" if "_PD_" in file_path.name else "HC"

    try:
        data = np.loadtxt(file_path, delimiter=",")
        data = np.atleast_2d(data)

        issues = []

        if data.shape[1] != EXPECTED_COLUMNS:
            issues.append(f"Wrong column count: {data.shape[1]}")

        if not np.isfinite(data).all():
            issues.append("Non-finite values found")

        if data.shape[1] >= 3 and len(data) > 1:
            timestamps = data[:, 2]
            intervals = np.diff(timestamps)

            duplicate_count = int(np.sum(intervals == 0))
            backward_count = int(np.sum(intervals < 0))

            if duplicate_count:
                issues.append(f"{duplicate_count} duplicate timestamp(s)")

            if backward_count:
                issues.append(f"{backward_count} backward timestamp(s)")

            duration_ms = float(timestamps[-1] - timestamps[0])
            mean_interval_ms = (
                float(np.mean(intervals)) if len(intervals) else 0.0
            )
        else:
            duplicate_count = 0
            backward_count = 0
            duration_ms = 0.0
            mean_interval_ms = 0.0
            issues.append("Insufficient trajectory rows")

        return {
            "participant": file_path.name[:3],
            "filename": file_path.name,
            "group": group,
            "rows": len(data),
            "columns": data.shape[1],
            "duration_seconds": round(duration_ms / 1000, 4),
            "mean_interval_ms": round(mean_interval_ms, 4),
            "duplicate_timestamps": duplicate_count,
            "backward_timestamps": backward_count,
            "status": "PASS" if not issues else "REVIEW",
            "issues": "; ".join(issues),
        }

    except Exception as error:
        return {
            "participant": file_path.name[:3],
            "filename": file_path.name,
            "group": group,
            "rows": 0,
            "columns": 0,
            "duration_seconds": 0,
            "mean_interval_ms": 0,
            "duplicate_timestamps": 0,
            "backward_timestamps": 0,
            "status": "ERROR",
            "issues": str(error),
        }


def main():
    print("=" * 65)
    print("NEUROSENSE - KINEMATIC DATASET VALIDATION")
    print("=" * 65)

    if not DATA_ROOT.exists():
        print(f"\nDataset folder not found:\n{DATA_ROOT}")
        return

    files = sorted(DATA_ROOT.glob("*/*.txt"))

    results = [validate_file(file_path) for file_path in files]

    pd_results = [r for r in results if r["group"] == "PD"]
    hc_results = [r for r in results if r["group"] == "HC"]

    passed = [r for r in results if r["status"] == "PASS"]
    review = [r for r in results if r["status"] == "REVIEW"]
    errors = [r for r in results if r["status"] == "ERROR"]

    total_points = sum(r["rows"] for r in results)

    print(f"\nDataset location: {DATA_ROOT}")
    print(f"Total files: {len(files)}")
    print(f"Parkinson's participants: {len(pd_results)}")
    print(f"Healthy participants: {len(hc_results)}")
    print(f"Total trajectory points: {total_points}")

    print("\n--- Validation Summary ---")
    print(f"PASS: {len(passed)}")
    print(f"REVIEW: {len(review)}")
    print(f"ERROR: {len(errors)}")

    print("\n--- Files Requiring Review ---")

    for result in review + errors:
        print(
            f"{result['filename']} | "
            f"{result['status']} | "
            f"{result['issues']}"
        )

    report_path = OUTPUT_DIR / "kinematic_validation_report.csv"

    fieldnames = list(results[0].keys()) if results else []

    with open(report_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(results)

    print("\nValidation report saved to:")
    print(report_path)

    print("\nValidation completed.")


if __name__ == "__main__":
    main()
