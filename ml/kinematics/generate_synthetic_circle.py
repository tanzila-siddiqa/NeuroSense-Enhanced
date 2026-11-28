
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[2]
KIN = BASE / "ml" / "kinematics"

SOURCE_DIR = KIN / "processed_trajectories"
MANIFEST = KIN / "splits" / "participant_split_manifest.csv"

# Keep the two-participant prototype untouched.
OUTPUT_DIR = KIN / "synthetic_circle"
REPORT_DIR = KIN / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_features(df):
    result = df.copy()

    x = result["x"].to_numpy(dtype=float)
    y = result["y"].to_numpy(dtype=float)
    time_ms = result["timestamp_ms"].to_numpy(dtype=float)

    n = len(result)
    if n < 4:
        raise ValueError("At least 4 points are required.")

    time_s = time_ms / 1000.0
    dt = np.diff(time_s)
    valid = dt > 0

    vx = np.full(n, np.nan)
    vy = np.full(n, np.nan)
    ax = np.full(n, np.nan)
    ay = np.full(n, np.nan)
    jx = np.full(n, np.nan)
    jy = np.full(n, np.nan)

    for i in range(1, n):
        if valid[i - 1]:
            vx[i] = (x[i] - x[i - 1]) / dt[i - 1]
            vy[i] = (y[i] - y[i - 1]) / dt[i - 1]

    velocity_time = np.full(n, np.nan)
    velocity_time[1:] = (time_s[:-1] + time_s[1:]) / 2

    for i in range(2, n):
        if np.isfinite([vx[i], vx[i-1], vy[i], vy[i-1]]).all():
            delta_t = velocity_time[i] - velocity_time[i-1]
            if delta_t > 0:
                ax[i] = (vx[i] - vx[i-1]) / delta_t
                ay[i] = (vy[i] - vy[i-1]) / delta_t

    for i in range(3, n):
        if np.isfinite([ax[i], ax[i-1], ay[i], ay[i-1]]).all():
            delta_t = time_s[i] - time_s[i-1]
            if delta_t > 0:
                jx[i] = (ax[i] - ax[i-1]) / delta_t
                jy[i] = (ay[i] - ay[i-1]) / delta_t

    result["dt_ms"] = np.r_[np.nan, np.diff(time_ms)]
    result["interval_valid"] = np.r_[False, valid]

    result["velocity_x"] = vx
    result["velocity_y"] = vy
    result["acceleration_x"] = ax
    result["acceleration_y"] = ay
    result["jerk_x"] = jx
    result["jerk_y"] = jy

    result["velocity_magnitude"] = np.hypot(vx, vy)
    result["acceleration_magnitude"] = np.hypot(ax, ay)
    result["jerk_magnitude"] = np.hypot(jx, jy)

    return result



def spiral_to_circle(df):
    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)

    cx = float(np.median(x))
    cy = float(np.median(y))

    dx = x - cx
    dy = y - cy

    radius = np.hypot(dx, dy)

    # Calculate angles only where the radius is sufficiently large.
    # Near-zero-radius points have unreliable angular information.
    near_center_threshold = max(
       1e-6,
       0.20 * np.max(radius)
    )

    valid = radius > near_center_threshold

    if np.sum(valid) < 3:
        raise ValueError("Insufficient valid points for angle reconstruction.")

    raw_angle = np.arctan2(dy, dx)

    # Unwrap valid angles while preserving their original indices.
    valid_indices = np.flatnonzero(valid)
    valid_angles = np.unwrap(raw_angle[valid])

    # Interpolate angles at near-zero-radius points.
    angle = np.interp(
        np.arange(len(radius)),
        valid_indices,
        valid_angles
    )

    if np.std(angle) < 1e-8:
        raise ValueError("Insufficient angular movement.")

    angle_scaled = (angle - angle.mean()) / (angle.std() + 1e-8)

    trend = np.polyval(
        np.polyfit(angle_scaled, radius, 2),
        angle_scaled
    )

    radial_residual = radius - trend
    circle_radius = np.median(radius) + radial_residual

    if not np.isfinite(circle_radius).all() or np.min(circle_radius) <= 0:
        raise ValueError("Circle reconstruction produced invalid radii.")

    new_df = df.copy()

    new_df["x"] = cx + circle_radius * np.cos(angle)
    new_df["y"] = cy + circle_radius * np.sin(angle)

    synthetic = calculate_features(new_df)

    geometry = {
        "center_x": cx,
        "center_y": cy,
        "median_circle_radius": float(np.median(circle_radius)),
        "radial_residual_std": float(np.std(radial_residual)),
        "angular_progression": float(angle[-1] - angle[0])
    }

    return synthetic, geometry


def main():
    manifest = pd.read_csv(MANIFEST)

    required_columns = {
        "participant_id", "label", "split", "source_file"
    }

    missing = required_columns - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")

    manifest = manifest[
        manifest["label"].isin(["PD", "HC"])
    ].copy()

    if manifest.empty:
        raise ValueError("No PD or HC participants found in manifest.")

    if manifest["participant_id"].duplicated().any():
        duplicates = manifest.loc[
            manifest["participant_id"].duplicated(),
            "participant_id"
        ].tolist()
        raise ValueError(f"Duplicate participant IDs: {duplicates}")

    summaries = []
    preview_samples = {"PD": None, "HC": None}

    print("Starting full synthetic Circle generation...")
    print("Participants in manifest:", len(manifest))

    for index, participant in manifest.iterrows():
        participant_id = str(participant["participant_id"])
        label = str(participant["label"])
        split = str(participant["split"])
        source_file = SOURCE_DIR / str(participant["source_file"])

        try:
            if not source_file.is_file():
                raise FileNotFoundError(f"Source not found: {source_file}")

            original = pd.read_csv(source_file)

            required_data = {"x", "y", "timestamp_ms"}
            if not required_data.issubset(original.columns):
                raise ValueError("Source file lacks required trajectory columns.")

            synthetic, geometry = spiral_to_circle(original)

            synthetic["participant_id"] = participant_id
            synthetic["label"] = label
            synthetic["data_origin"] = "synthetic_circle_from_spiral"
            synthetic["source_participant_id"] = participant_id
            synthetic["source_task"] = "spiral"
            synthetic["target_task"] = "circle"
            synthetic["original_split"] = split

            class_folder = "parkinson" if label == "PD" else "healthy"
            output_folder = OUTPUT_DIR / class_folder
            output_folder.mkdir(parents=True, exist_ok=True)

            output_file = output_folder / (
                participant_id + "_synthetic_circle.csv"
            )

            synthetic.to_csv(output_file, index=False)

            if preview_samples[label] is None:
                preview_samples[label] = (
                    original.copy(),
                    synthetic.copy(),
                    participant_id
                )

            summaries.append({
                "participant_id": participant_id,
                "label": label,
                "split": split,
                "source_file": str(source_file),
                "synthetic_file": str(output_file),
                "points": len(synthetic),
                "valid_intervals": int(
                    synthetic["interval_valid"].sum()
                ),
                "valid_velocity": int(
                    synthetic["velocity_x"].notna().sum()
                ),
                "valid_acceleration": int(
                    synthetic["acceleration_x"].notna().sum()
                ),
                "valid_jerk": int(
                    synthetic["jerk_x"].notna().sum()
                ),
                **geometry,
                "status": "PASS",
                "error": ""
            })

            print(
                f"[{len(summaries)}/{len(manifest)}] "
                f"Created {participant_id} ({label}, {split})"
            )

        except Exception as exc:
            summaries.append({
                "participant_id": participant_id,
                "label": label,
                "split": split,
                "source_file": str(source_file),
                "synthetic_file": "",
                "points": 0,
                "valid_intervals": 0,
                "valid_velocity": 0,
                "valid_acceleration": 0,
                "valid_jerk": 0,
                "center_x": np.nan,
                "center_y": np.nan,
                "median_circle_radius": np.nan,
                "radial_residual_std": np.nan,
                "angular_progression": np.nan,
                "status": "FAILED",
                "error": str(exc)
            })

            print(
                f"[FAILED] {participant_id}: {exc}"
            )

    report = pd.DataFrame(summaries)

    report_file = REPORT_DIR / "synthetic_circle_generation_report.csv"
    report.to_csv(report_file, index=False)

    # Save one representative preview for each class.
    available = [
        label for label in ["PD", "HC"]
        if preview_samples[label] is not None
    ]

    if available:
        fig, axes = plt.subplots(
            len(available), 2,
            figsize=(10, 5 * len(available)),
            squeeze=False
        )

        for row, label in enumerate(available):
            original, synthetic, participant_id = preview_samples[label]

            axes[row, 0].plot(original["x"], original["y"], linewidth=0.8)
            axes[row, 0].set_title(
                f"Original Spiral - {label} ({participant_id})"
            )
            axes[row, 0].set_aspect("equal", adjustable="box")
            axes[row, 0].invert_yaxis()
            axes[row, 0].grid(True)

            axes[row, 1].plot(
                synthetic["x"], synthetic["y"], linewidth=0.8
            )
            axes[row, 1].set_title(
                f"Synthetic Circle - {label} ({participant_id})"
            )
            axes[row, 1].set_aspect("equal", adjustable="box")
            axes[row, 1].invert_yaxis()
            axes[row, 1].grid(True)

        plt.tight_layout()
        preview_file = REPORT_DIR / "synthetic_circle_generation_preview.png"
        plt.savefig(preview_file, dpi=150)
        plt.close()
    else:
        preview_file = None

    passed = int((report["status"] == "PASS").sum())
    failed = int((report["status"] == "FAILED").sum())

    print("\n========== CIRCLE GENERATION SUMMARY ==========")
    print("Manifest participants:", len(manifest))
    print("Successfully generated:", passed)
    print("Failed:", failed)
    print("PD files:", int(
        ((report["label"] == "PD") & (report["status"] == "PASS")).sum()
    ))
    print("Healthy files:", int(
        ((report["label"] == "HC") & (report["status"] == "PASS")).sum()
    ))
    print("Report:", report_file)
    print("Preview:", preview_file)
    print("Output folder:", OUTPUT_DIR)

    if failed:
        print("\nSome participants failed. Check the report before training.")
    else:
        print("\nAll manifest participants generated successfully.")


if __name__ == "__main__":
    main()
