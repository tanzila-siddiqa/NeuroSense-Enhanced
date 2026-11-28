
from pathlib import Path
import numpy as np
import pandas as pd

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = Path(
    r"C:\Users\Tanzila\Downloads\NeuroSense_Datasets"
    r"\1_Dataset_Kinematic_TS_drawing_pone_0327733_s002"
    r"\Dataset\Spiral"
)

OUTPUT_DIR = PROJECT_DIR / "ml" / "kinematics" / "processed_trajectories"
REPORT_DIR = PROJECT_DIR / "ml" / "kinematics" / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

COLUMNS = [
    "x", "y", "timestamp_ms",
    "velocity_x", "velocity_y",
    "acceleration_x", "acceleration_y",
    "jerk_x", "jerk_y"
]

# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

def process_file(file_path, label):

    df = pd.read_csv(
        file_path,
        header=None,
        names=COLUMNS
    )

    # Convert all columns to numeric
    df = df.apply(pd.to_numeric, errors="coerce")

    # Check invalid values
    if df.isnull().any().any():
        raise ValueError("Missing or non-numeric values found.")

    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Infinite values found.")

    if len(df) < 2:
        raise ValueError("Insufficient trajectory points.")

    # Preserve original row order
    # Never sort or delete observations automatically

    time_diff = df["timestamp_ms"].diff()

    duplicate_intervals = int((time_diff == 0).sum())
    backward_intervals = int((time_diff < 0).sum())

    # Calculate interval validity
    df["dt_ms"] = time_diff

    df["interval_valid"] = (
        df["dt_ms"].notna() & (df["dt_ms"] > 0)
    )

    # Calculate magnitudes from recorded components
    df["velocity_magnitude"] = np.hypot(
        df["velocity_x"], df["velocity_y"]
    )

    df["acceleration_magnitude"] = np.hypot(
        df["acceleration_x"], df["acceleration_y"]
    )

    df["jerk_magnitude"] = np.hypot(
        df["jerk_x"], df["jerk_y"]
    )

    # Participant information
    df["participant_id"] = file_path.stem
    df["label"] = label

    # Save processed trajectory
    output_file = OUTPUT_DIR / (
        file_path.stem + "_processed.csv"
    )

    df.to_csv(output_file, index=False)

    duration_ms = (
        df["timestamp_ms"].iloc[-1]
        - df["timestamp_ms"].iloc[0]
    )

    status = "PASS"

    if duplicate_intervals > 0 or backward_intervals > 0:
        status = "REVIEW"

    return {
        "participant_id": file_path.stem,
        "label": label,
        "trajectory_points": len(df),
        "duration_ms": duration_ms,
        "duplicate_intervals": duplicate_intervals,
        "backward_intervals": backward_intervals,
        "valid_intervals": int(df["interval_valid"].sum()),
        "status": status,
        "output_file": str(output_file)
    }


# --------------------------------------------------
# PROCESS ALL PARTICIPANTS
# --------------------------------------------------

def main():

    print("=" * 60)
    print("NEUROSENSE - KINEMATIC PREPROCESSING")
    print("=" * 60)

    results = []

    for folder, label in [
        ("patient", "PD"),
        ("healthy", "HC")
    ]:

        folder_path = DATASET_DIR / folder

        files = sorted(folder_path.glob("*.txt"))

        for file_path in files:

            try:
                result = process_file(file_path, label)
                results.append(result)

                print(
                    f"{file_path.name}: "
                    f"{result['status']}"
                )

            except Exception as error:

                print(
                    f"ERROR: {file_path.name}: {error}"
                )

                results.append({
                    "participant_id": file_path.stem,
                    "label": label,
                    "status": "ERROR",
                    "error": str(error)
                })

    # Save preprocessing report
    report = pd.DataFrame(results)

    report_path = (
        REPORT_DIR / "preprocessing_summary.csv"
    )

    report.to_csv(report_path, index=False)

    print("\n" + "=" * 60)
    print("PREPROCESSING SUMMARY")
    print("=" * 60)

    print(f"Participants processed: {len(results)}")
    print(f"Successful: {(report['status'] == 'PASS').sum()}")
    print(f"Review required: {(report['status'] == 'REVIEW').sum()}")
    print(f"Errors: {(report['status'] == 'ERROR').sum()}")

    print(f"\nProcessed files: {OUTPUT_DIR}")
    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()
