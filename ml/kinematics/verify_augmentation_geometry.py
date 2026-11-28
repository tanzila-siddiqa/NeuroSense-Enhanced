
from pathlib import Path
import sys
import numpy as np
import pandas as pd

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

ORIGINAL_DIR = (
    PROJECT_DIR / "ml" / "kinematics"
    / "processed_trajectories"
)

AUGMENTED_DIR = (
    PROJECT_DIR / "ml" / "kinematics"
    / "augmented_spiral_v2"
)

REPORT_PATH = (
    PROJECT_DIR / "ml" / "kinematics"
    / "reports" / "spiral_augmentation_v2_report.csv"
)

OUTPUT_PATH = (
    PROJECT_DIR / "ml" / "kinematics"
    / "reports" / "augmentation_geometry_verification.csv"
)

# Numerical comparison tolerance
TOLERANCE = 1e-6


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def find_column(df, candidates, description):
    """Find a column using possible column-name alternatives."""

    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise ValueError(
        f"\nCould not identify {description}.\n"
        f"Available columns: {list(df.columns)}\n"
        f"Expected one of: {candidates}"
    )


def close(actual, expected):
    """Compare numerical arrays, allowing matching NaN values."""

    return np.allclose(
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
        rtol=TOLERANCE,
        atol=TOLERANCE,
        equal_nan=True
    )


# --------------------------------------------------
# CHECK INPUT FILES
# --------------------------------------------------

if not REPORT_PATH.exists():
    sys.exit(f"Report not found: {REPORT_PATH}")

if not AUGMENTED_DIR.exists():
    sys.exit(f"Augmented folder not found: {AUGMENTED_DIR}")

if not ORIGINAL_DIR.exists():
    sys.exit(f"Original folder not found: {ORIGINAL_DIR}")


report = pd.read_csv(REPORT_PATH)

print("=" * 60)
print("NEUROSENSE - AUGMENTATION GEOMETRY VERIFICATION")
print("=" * 60)

print("\nReport columns:")
print(list(report.columns))


# --------------------------------------------------
# IDENTIFY REPORT COLUMNS
# --------------------------------------------------

file_col = find_column(
    report,
    ["file", "filename", "augmented_file", "output_file"],
    "augmented filename"
)

rotation_col = find_column(
    report,
    ["rotation_degrees", "rotation_deg", "rotation"],
    "rotation angle"
)

scale_col = find_column(
    report,
    ["scale_factor", "scale"],
    "scale factor"
)

tx_col = find_column(
    report,
    ["translation_x", "translate_x", "tx"],
    "X translation"
)

ty_col = find_column(
    report,
    ["translation_y", "translate_y", "ty"],
    "Y translation"
)


# --------------------------------------------------
# VERIFY EACH AUGMENTED TRAJECTORY
# --------------------------------------------------

results = []

vector_pairs = [
    ("velocity_x", "velocity_y"),
    ("acceleration_x", "acceleration_y"),
    ("jerk_x", "jerk_y")
]

for _, record in report.iterrows():

    filename = str(record[file_col])
    augmented_file = AUGMENTED_DIR / filename

    if not augmented_file.exists():
        results.append({
            "file": filename,
            "overall": False,
            "error": "Augmented file not found"
        })
        continue

    augmented = pd.read_csv(augmented_file)

    parent_id = augmented["augmentation_parent_id"].iloc[0]

    original_file = (
        ORIGINAL_DIR / f"{parent_id}_processed.csv"
    )

    if not original_file.exists():
        results.append({
            "file": filename,
            "overall": False,
            "error": "Original parent file not found"
        })
        continue

    original = pd.read_csv(original_file)

    if len(original) != len(augmented):
        results.append({
            "file": filename,
            "overall": False,
            "error": "Row count mismatch"
        })
        continue

    # Read transformation parameters
    angle = np.deg2rad(float(record[rotation_col]))
    scale = float(record[scale_col])
    tx = float(record[tx_col])
    ty = float(record[ty_col])

    cosine = np.cos(angle)
    sine = np.sin(angle)

    # --------------------------------------------------
    # POSITION TRANSFORMATION
    # --------------------------------------------------

    center_x = original["x"].mean()
    center_y = original["y"].mean()

    dx = original["x"].to_numpy() - center_x
    dy = original["y"].to_numpy() - center_y

    expected_x = (
        scale * (cosine * dx - sine * dy)
        + center_x + tx
    )

    expected_y = (
        scale * (sine * dx + cosine * dy)
        + center_y + ty
    )

    checks = {}

    checks["position_x"] = close(
        augmented["x"], expected_x
    )

    checks["position_y"] = close(
        augmented["y"], expected_y
    )

    # --------------------------------------------------
    # VELOCITY, ACCELERATION AND JERK
    # --------------------------------------------------

    for col_x, col_y in vector_pairs:

        if col_x not in original.columns:
            raise ValueError(f"Missing column: {col_x}")

        if col_y not in original.columns:
            raise ValueError(f"Missing column: {col_y}")

        vx = original[col_x].to_numpy(dtype=float)
        vy = original[col_y].to_numpy(dtype=float)

        expected_vx = scale * (
            cosine * vx - sine * vy
        )

        expected_vy = scale * (
            sine * vx + cosine * vy
        )

        checks[f"{col_x}_transformation"] = close(
            augmented[col_x], expected_vx
        )

        checks[f"{col_y}_transformation"] = close(
            augmented[col_y], expected_vy
        )

    # --------------------------------------------------
    # MAGNITUDE SCALING
    # --------------------------------------------------

    for magnitude in [
        "velocity_magnitude",
        "acceleration_magnitude",
        "jerk_magnitude"
    ]:

        expected_magnitude = (
            original[magnitude].to_numpy() * scale
        )

        checks[f"{magnitude}_scaling"] = close(
            augmented[magnitude],
            expected_magnitude
        )

    results.append({
        "file": filename,
        **checks,
        "overall": all(checks.values())
    })


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

verification = pd.DataFrame(results)

verification.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n" + "=" * 60)
print("VERIFICATION SUMMARY")
print("=" * 60)

print("\nTotal trajectories:", len(verification))
print("Passed:", verification["overall"].sum())
print("Failed:", (~verification["overall"]).sum())

print("\nIndividual check results:")

for column in verification.columns[1:-1]:

    if verification[column].dtype == bool:
        print(
            f"{column}: "
            f"{verification[column].sum()} / "
            f"{len(verification)}"
        )

print("\nReport saved at:")
print(OUTPUT_PATH)

if verification["overall"].all():
    print("\nAll geometry verification checks passed.")
else:
    print("\nSome checks failed.")
    print(
        verification.loc[
            ~verification["overall"]
        ].to_string(index=False)
    )
