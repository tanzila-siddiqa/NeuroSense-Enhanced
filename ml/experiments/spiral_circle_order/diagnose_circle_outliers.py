
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "ml" / "experiments" / "spiral_circle_order"

METHODS = {
    "Method_A": BASE / "method_A_augment_spiral_then_circle",
    "Method_B": BASE / "method_B_circle_then_augment"
}

PARTICIPANTS = [
    ("018_PD_SPIR_R", "PD"),
    ("052_HC_SPIR_R", "HC"),
    ("048_HC_SPIR_R", "HC")
]


def trajectory_metrics(df):

    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)

    if len(x) == 0 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Empty trajectory or non-finite coordinates.")

    center_x = np.median(x)
    center_y = np.median(y)

    radius = np.hypot(x - center_x, y - center_y)

    path_length = np.sum(
        np.hypot(np.diff(x), np.diff(y))
    )

    return {
        "points": len(x),
        "center_x": center_x,
        "center_y": center_y,
        "median_radius": np.median(radius),
        "radius_std": np.std(radius),
        "radius_min": np.min(radius),
        "radius_max": np.max(radius),
        "width": np.max(x) - np.min(x),
        "height": np.max(y) - np.min(y),
        "path_length": path_length,
        "x_min": np.min(x),
        "x_max": np.max(x),
        "y_min": np.min(y),
        "y_max": np.max(y)
    }


def load_trajectory(method_dir, participant_id, label, augmentation):

    class_folder = "parkinson" if label == "PD" else "healthy"

    if augmentation == 0:
        folder = method_dir / "original_circle" / class_folder
        filename = f"{participant_id}_{label}.csv"
    else:
        folder = method_dir / "augmented_circle" / class_folder
        filename = f"{participant_id}_{label}_aug_{augmentation}.csv"

    path = folder / filename

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(path)


def main():

    rows = []
    comparisons = []

    for participant_id, label in PARTICIPANTS:

        for augmentation in range(4):

            method_data = {}

            for method_name, method_dir in METHODS.items():

                df = load_trajectory(
                    method_dir,
                    participant_id,
                    label,
                    augmentation
                )

                metrics = trajectory_metrics(df)
                method_data[method_name] = df

                rows.append({
                    "participant_id": participant_id,
                    "label": label,
                    "augmentation": augmentation,
                    "method": method_name,
                    **metrics
                })

            a = method_data["Method_A"]
            b = method_data["Method_B"]

            ax = a["x"].to_numpy(dtype=float)
            ay = a["y"].to_numpy(dtype=float)
            bx = b["x"].to_numpy(dtype=float)
            by = b["y"].to_numpy(dtype=float)

            if len(ax) != len(bx):
                raise ValueError(
                    f"Point-count mismatch: {participant_id}, "
                    f"augmentation {augmentation}"
                )

            differences = np.hypot(ax - bx, ay - by)

            comparisons.append({
                "participant_id": participant_id,
                "augmentation": augmentation,
                "coordinate_rmse": np.sqrt(
                    np.mean((ax - bx) ** 2 + (ay - by) ** 2)
                ),
                "mean_point_difference": differences.mean(),
                "maximum_point_difference": differences.max()
            })

    report_dir = BASE / "reports"
    report_dir.mkdir(exist_ok=True)

    metrics_df = pd.DataFrame(rows)
    comparisons_df = pd.DataFrame(comparisons)

    metrics_df.to_csv(
        report_dir / "outlier_trajectory_metrics.csv",
        index=False
    )

    comparisons_df.to_csv(
        report_dir / "outlier_trajectory_comparison.csv",
        index=False
    )

    print("\n========== METHOD A VS METHOD B ==========")
    print(comparisons_df.round(3).to_string(index=False))

    print("\n========== TRAJECTORY GEOMETRY ==========")

    columns = [
        "participant_id", "augmentation", "method",
        "points", "center_x", "center_y",
        "median_radius", "radius_std",
        "width", "height", "path_length"
    ]

    print(metrics_df[columns].round(3).to_string(index=False))

    print("\nReports saved to:", report_dir)


if __name__ == "__main__":
    main()
