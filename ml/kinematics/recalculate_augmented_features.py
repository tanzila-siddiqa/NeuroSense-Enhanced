
from pathlib import Path
import numpy as np
import pandas as pd

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_DIR / "ml" / "kinematics"
    / "augmented_spiral"
)

OUTPUT_DIR = (
    PROJECT_DIR / "ml" / "kinematics"
    / "augmented_spiral_features"
)

REPORT_DIR = (
    PROJECT_DIR / "ml" / "kinematics"
    / "reports"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# FEATURE CALCULATION
# --------------------------------------------------

def calculate_kinematic_features(df):

    result = df.copy()

    x = result["x"].to_numpy(dtype=float)
    y = result["y"].to_numpy(dtype=float)
    time_ms = result["timestamp_ms"].to_numpy(dtype=float)

    n = len(result)

    if n < 4:
        raise ValueError(
            "At least 4 trajectory points are required."
        )

    if not np.isfinite(x).all():
        raise ValueError("Invalid X coordinates.")

    if not np.isfinite(y).all():
        raise ValueError("Invalid Y coordinates.")

    if not np.isfinite(time_ms).all():
        raise ValueError("Invalid timestamps.")

    # Convert milliseconds to seconds
    time_s = time_ms / 1000.0

    # Calculate time intervals
    dt = np.diff(time_s)

    # Only positive time intervals are valid
    valid_intervals = dt > 0

    # Initialize derivatives as unavailable
    velocity_x = np.full(n, np.nan)
    velocity_y = np.full(n, np.nan)

    acceleration_x = np.full(n, np.nan)
    acceleration_y = np.full(n, np.nan)

    jerk_x = np.full(n, np.nan)
    jerk_y = np.full(n, np.nan)

    # --------------------------------------------------
    # VELOCITY
    # --------------------------------------------------

    for i in range(1, n):

        if valid_intervals[i - 1]:

            delta_t = dt[i - 1]

            velocity_x[i] = (
                (x[i] - x[i - 1]) / delta_t
            )

            velocity_y[i] = (
                (y[i] - y[i - 1]) / delta_t
            )

    # Velocity values represent interval midpoints
    velocity_time = np.full(n, np.nan)

    velocity_time[1:] = (
        time_s[:-1] + time_s[1:]
    ) / 2.0

    # --------------------------------------------------
    # ACCELERATION
    # --------------------------------------------------

    for i in range(2, n):

        if (
            np.isfinite(velocity_x[i])
            and np.isfinite(velocity_x[i - 1])
            and np.isfinite(velocity_y[i])
            and np.isfinite(velocity_y[i - 1])
        ):

            delta_t = (
                velocity_time[i] - velocity_time[i - 1]
            )

            if delta_t > 0:

                acceleration_x[i] = (
                    (velocity_x[i] - velocity_x[i - 1])
                    / delta_t
                )

                acceleration_y[i] = (
                    (velocity_y[i] - velocity_y[i - 1])
                    / delta_t
                )

    # --------------------------------------------------
    # JERK
    # --------------------------------------------------

    for i in range(3, n):

        if (
            np.isfinite(acceleration_x[i])
            and np.isfinite(acceleration_x[i - 1])
            and np.isfinite(acceleration_y[i])
            and np.isfinite(acceleration_y[i - 1])
        ):

            delta_t = time_s[i] - time_s[i - 1]

            if delta_t > 0:

                jerk_x[i] = (
                    (acceleration_x[i] - acceleration_x[i - 1])
                    / delta_t
                )

                jerk_y[i] = (
                    (acceleration_y[i] - acceleration_y[i - 1])
                    / delta_t
                )

    # --------------------------------------------------
    # SAVE DERIVATIVE COMPONENTS
    # --------------------------------------------------

    result["dt_ms"] = np.concatenate(
        [[np.nan], np.diff(time_ms)]
    )

    result["interval_valid"] = np.concatenate(
        [[False], valid_intervals]
    )

    result["velocity_x"] = velocity_x
    result["velocity_y"] = velocity_y

    result["acceleration_x"] = acceleration_x
    result["acceleration_y"] = acceleration_y

    result["jerk_x"] = jerk_x
    result["jerk_y"] = jerk_y

    # Calculate magnitudes
    result["velocity_magnitude"] = np.hypot(
        velocity_x, velocity_y
    )

    result["acceleration_magnitude"] = np.hypot(
        acceleration_x, acceleration_y
    )

    result["jerk_magnitude"] = np.hypot(
        jerk_x, jerk_y
    )

    return result


# --------------------------------------------------
# PROCESS ALL AUGMENTED TRAJECTORIES
# --------------------------------------------------

def main():

    print("=" * 60)
    print("NEUROSENSE - AUGMENTED KINEMATIC FEATURE CALCULATION")
    print("=" * 60)

    files = sorted(INPUT_DIR.glob("*.csv"))

    if len(files) != 123:
        raise ValueError(
            f"Expected 123 augmented files, found {len(files)}"
        )

    report_records = []

    for file_path in files:

        try:

            df = pd.read_csv(file_path)

            required_columns = [
                "x",
                "y",
                "timestamp_ms",
                "participant_id",
                "label",
                "data_origin",
                "augmentation_parent_id",
                "augmentation_number"
            ]

            missing = [
                col for col in required_columns
                if col not in df.columns
            ]

            if missing:
                raise ValueError(
                    f"Missing columns: {missing}"
                )

            result = calculate_kinematic_features(df)

            output_file = OUTPUT_DIR / file_path.name

            result.to_csv(output_file, index=False)

            report_records.append({
                "file": file_path.name,
                "participant_id": result["participant_id"].iloc[0],
                "label": result["label"].iloc[0],
                "trajectory_points": len(result),
                "valid_intervals": int(
                    result["interval_valid"].sum()
                ),
                "valid_velocity_points": int(
                    result["velocity_x"].notna().sum()
                ),
                "valid_acceleration_points": int(
                    result["acceleration_x"].notna().sum()
                ),
                "valid_jerk_points": int(
                    result["jerk_x"].notna().sum()
                ),
                "status": "PASS"
            })

        except Exception as error:

            report_records.append({
                "file": file_path.name,
                "status": "ERROR",
                "error": str(error)
            })

            print(f"ERROR: {file_path.name}: {error}")

    # --------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------

    report = pd.DataFrame(report_records)

    report_file = (
        REPORT_DIR / "augmented_feature_calculation_report.csv"
    )

    report.to_csv(report_file, index=False)

    successful = (report["status"] == "PASS").sum()
    failed = (report["status"] == "ERROR").sum()

    print("\n" + "=" * 60)
    print("FEATURE CALCULATION SUMMARY")
    print("=" * 60)

    print("Total augmented trajectories:", len(files))
    print("Successful:", successful)
    print("Errors:", failed)

    print("\nOutput folder:")
    print(OUTPUT_DIR)

    print("\nReport saved:")
    print(report_file)

    if failed == 0:
        print("\nAll augmented features calculated successfully.")
    else:
        print("\nSome files require investigation.")


if __name__ == "__main__":
    main()
