
from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# PATHS AND SETTINGS
# =========================================================

ROOT = Path(__file__).resolve().parents[3]

BASE = ROOT / "ml" / "experiments" / "spiral_circle_order"

REPORT_DIR = BASE / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# PARTICIPANTS TO INSPECT
# =========================================================

PARTICIPANTS = [
    ("018_PD_SPIR_R", "PD", 1),
    ("018_PD_SPIR_R", "PD", 2),
    ("018_PD_SPIR_R", "PD", 3),
    ("052_HC_SPIR_R", "HC", 2),
    ("048_HC_SPIR_R", "HC", 1),
    ("048_HC_SPIR_R", "HC", 2),
]


# =========================================================
# EXPERIMENT METHODS
# =========================================================

METHODS = {
    "A": BASE / "method_A_augment_spiral_then_circle",
    "B": BASE / "method_B_circle_then_augment",
}


# =========================================================
# SETTINGS
# =========================================================

FINAL_SECTION_START = 0.85

LOCAL_WINDOW = 5

OUTPUT_FILE = REPORT_DIR / "pointwise_difference_profile.csv"

SUMMARY_FILE = REPORT_DIR / "pointwise_difference_summary.csv"


# =========================================================
# LOAD TRAJECTORY
# =========================================================

def load(method, participant, label, aug):

    folder = (
        METHODS[method]
        / "augmented_circle"
        / ("parkinson" if label == "PD" else "healthy")
    )

    file_path = folder / f"{participant}_{label}_aug_{aug}.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing trajectory file: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = {"x", "y"}

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns {missing} in {file_path}"
        )

    return df


# =========================================================
# CALCULATE POINTWISE DIFFERENCES
# =========================================================

def calculate_differences(a, b):

    if len(a) != len(b):
        raise ValueError(
            f"Point count mismatch: Method A={len(a)}, Method B={len(b)}"
        )

    ax = a["x"].to_numpy(dtype=float)
    ay = a["y"].to_numpy(dtype=float)

    bx = b["x"].to_numpy(dtype=float)
    by = b["y"].to_numpy(dtype=float)

    if not all(
        np.isfinite(values).all()
        for values in [ax, ay, bx, by]
    ):
        raise ValueError("Non-finite coordinates detected.")

    differences = np.hypot(ax - bx, ay - by)

    return differences, ax, ay, bx, by


# =========================================================
# SECTION STATISTICS
# =========================================================

def print_section_statistics(differences):

    n = len(differences)

    sections = {
        "First 50%": differences[:n // 2],

        "Middle 40%": differences[
            n // 2:int(n * 0.9)
        ],

        "Final 10%": differences[
            int(n * 0.9):
        ]
    }

    for name, values in sections.items():

        print(
            f"{name:15s} | "
            f"Mean: {values.mean():10.3f} | "
            f"Maximum: {values.max():10.3f} | "
            f"Minimum: {values.min():10.3f}"
        )


# =========================================================
# IDENTIFY ABRUPT INCREASE
# =========================================================

def inspect_abrupt_increase(
    differences,
    ax,
    ay,
    bx,
    by
):

    if len(differences) < 2:
        return None

    # Difference between consecutive pointwise differences.
    increments = np.diff(differences)

    # Find the largest positive increase.
    jump_position = int(np.argmax(increments))

    jump_index = jump_position + 1

    jump_size = float(increments[jump_position])

    print("\n---------- ABRUPT INCREASE ANALYSIS ----------")

    print("Largest increase occurs at index:", jump_index)

    print(
        "Difference before increase:",
        round(float(differences[jump_index - 1]), 3)
    )

    print(
        "Difference after increase:",
        round(float(differences[jump_index]), 3)
    )

    print(
        "Increase magnitude:",
        round(jump_size, 3)
    )

    # Inspect surrounding points.
    start = max(0, jump_index - LOCAL_WINDOW)

    end = min(
        len(differences),
        jump_index + LOCAL_WINDOW + 1
    )

    print("\nCoordinates around the largest increase:")

    print(
        f"{'Index':>6} | "
        f"{'Difference':>11} | "
        f"{'A_x':>10} | "
        f"{'A_y':>10} | "
        f"{'B_x':>10} | "
        f"{'B_y':>10}"
    )

    print("-" * 85)

    for i in range(start, end):

        marker = " <-- JUMP" if i == jump_index else ""

        print(
            f"{i:6d} | "
            f"{differences[i]:11.3f} | "
            f"{ax[i]:10.2f} | "
            f"{ay[i]:10.2f} | "
            f"{bx[i]:10.2f} | "
            f"{by[i]:10.2f}"
            f"{marker}"
        )

    return {
        "jump_index": jump_index,
        "jump_size": jump_size,
        "difference_before_jump": float(
            differences[jump_index - 1]
        ),
        "difference_after_jump": float(
            differences[jump_index]
        )
    }


# =========================================================
# INSPECT FINAL 15%
# =========================================================

def inspect_final_trajectory(
    differences,
    ax,
    ay,
    bx,
    by
):

    n = len(differences)

    start = int(n * FINAL_SECTION_START)

    print("\n---------- FINAL 15% OF TRAJECTORY ----------")

    print(
        f"{'Index':>6} | "
        f"{'Difference':>11} | "
        f"{'A_x':>10} | "
        f"{'A_y':>10} | "
        f"{'B_x':>10} | "
        f"{'B_y':>10}"
    )

    print("-" * 85)

    for i in range(start, n):

        print(
            f"{i:6d} | "
            f"{differences[i]:11.3f} | "
            f"{ax[i]:10.2f} | "
            f"{ay[i]:10.2f} | "
            f"{bx[i]:10.2f} | "
            f"{by[i]:10.2f}"
        )


# =========================================================
# MAIN DIAGNOSTIC
# =========================================================

def main():

    print("\n")
    print("=" * 75)
    print("METHOD A VS METHOD B: POINTWISE DIFFERENCE INVESTIGATION")
    print("=" * 75)

    all_results = []
    summary_results = []

    for participant, label, aug in PARTICIPANTS:

        print("\n")
        print("=" * 75)

        print(
            f"{participant} | "
            f"Augmentation {aug} | "
            f"Label: {label}"
        )

        print("=" * 75)

        # Load paired trajectories.
        a = load("A", participant, label, aug)

        b = load("B", participant, label, aug)

        # Calculate coordinate differences.
        differences, ax, ay, bx, by = calculate_differences(a, b)

        n = len(differences)

        # -------------------------------------------------
        # OVERALL STATISTICS
        # -------------------------------------------------

        print("\n---------- OVERALL STATISTICS ----------")

        print("Number of points:", n)

        print(
            "Mean difference:",
            round(float(differences.mean()), 3)
        )

        print(
            "Maximum difference:",
            round(float(differences.max()), 3)
        )

        print(
            "Median difference:",
            round(float(np.median(differences)), 3)
        )

        print(
            "95th percentile:",
            round(float(np.percentile(differences, 95)), 3)
        )

        print(
            "99th percentile:",
            round(float(np.percentile(differences, 99)), 3)
        )

        # -------------------------------------------------
        # SECTION-WISE COMPARISON
        # -------------------------------------------------

        print("\n---------- SECTION-WISE COMPARISON ----------")

        print_section_statistics(differences)

        # -------------------------------------------------
        # ABRUPT INCREASE INVESTIGATION
        # -------------------------------------------------

        jump_info = inspect_abrupt_increase(
            differences,
            ax,
            ay,
            bx,
            by
        )

        # -------------------------------------------------
        # FINAL 15% INVESTIGATION
        # -------------------------------------------------

        inspect_final_trajectory(
            differences,
            ax,
            ay,
            bx,
            by
        )

        # -------------------------------------------------
        # SAVE POINTWISE RESULTS
        # -------------------------------------------------

        point_results = pd.DataFrame({

            "participant_id": participant,

            "label": label,

            "augmentation": aug,

            "point_index": np.arange(n),

            "method_A_x": ax,

            "method_A_y": ay,

            "method_B_x": bx,

            "method_B_y": by,

            "difference": differences,

            "difference_change": np.r_[
                np.nan,
                np.diff(differences)
            ]

        })

        all_results.append(point_results)

        # -------------------------------------------------
        # SAVE SUMMARY
        # -------------------------------------------------

        summary = {

            "participant_id": participant,

            "label": label,

            "augmentation": aug,

            "number_of_points": n,

            "mean_difference": float(differences.mean()),

            "median_difference": float(
                np.median(differences)
            ),

            "maximum_difference": float(
                differences.max()
            ),

            "percentile_95": float(
                np.percentile(differences, 95)
            ),

            "percentile_99": float(
                np.percentile(differences, 99)
            ),

            "first_50_mean": float(
                differences[:n // 2].mean()
            ),

            "middle_40_mean": float(
                differences[n // 2:int(n * 0.9)].mean()
            ),

            "final_10_mean": float(
                differences[int(n * 0.9):].mean()
            ),

        }

        if jump_info is not None:
            summary.update(jump_info)

        summary_results.append(summary)

    # =====================================================
    # SAVE ALL REPORTS
    # =====================================================

    if all_results:

        combined_results = pd.concat(
            all_results,
            ignore_index=True
        )

        combined_results.to_csv(
            OUTPUT_FILE,
            index=False
        )

    if summary_results:

        summary_df = pd.DataFrame(summary_results)

        summary_df.to_csv(
            SUMMARY_FILE,
            index=False
        )

    # =====================================================
    # FINAL SUMMARY
    # =====================================================

    print("\n")
    print("=" * 75)
    print("DIAGNOSTIC COMPLETED")
    print("=" * 75)

    print("\nParticipants inspected:", len(PARTICIPANTS))

    print("\nPointwise report saved:")
    print(OUTPUT_FILE)

    print("\nSummary report saved:")
    print(SUMMARY_FILE)

    print("\nNo source trajectories or augmentation settings were modified.")

    print("\nNext step: inspect the abrupt-increase indices and coordinates.")


# =========================================================
# ENTRY POINT
# =====================================================

if __name__ == "__main__":

    main()
