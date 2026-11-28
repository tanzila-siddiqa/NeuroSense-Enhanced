from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# PATHS AND SETTINGS
# =========================================================

ROOT = Path(__file__).resolve().parents[3]

SOURCE_DIR = ROOT / "ml" / "kinematics" / "processed_trajectories"
MANIFEST = ROOT / "ml" / "kinematics" / "splits" / "participant_split_manifest.csv"

SEED = 42

ROTATION_RANGE = (-5.0, 5.0)
SCALE_RANGE = (0.95, 1.05)
TRANSLATION_FRACTION = 0.01

rng = np.random.default_rng(SEED)


# =========================================================
# SIX CASES TO INVESTIGATE
# =========================================================

TARGETS = {
    ("018_PD_SPIR_R", 1): 380,
    ("018_PD_SPIR_R", 2): 380,
    ("018_PD_SPIR_R", 3): 379,
    ("052_HC_SPIR_R", 2): 308,
    ("048_HC_SPIR_R", 1): 169,
    ("048_HC_SPIR_R", 2): 169,
}


# =========================================================
# RECREATE ORIGINAL AUGMENTATION PARAMETERS
# =========================================================

def generate_parameters(df):

    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)

    angle_degrees = rng.uniform(*ROTATION_RANGE)
    angle = np.radians(angle_degrees)

    scale = rng.uniform(*SCALE_RANGE)

    shift_x = rng.uniform(
        -TRANSLATION_FRACTION,
        TRANSLATION_FRACTION
    ) * (np.max(x) - np.min(x))

    shift_y = rng.uniform(
        -TRANSLATION_FRACTION,
        TRANSLATION_FRACTION
    ) * (np.max(y) - np.min(y))

    return angle, scale, shift_x, shift_y


def augment_coordinates(df, parameters):

    angle, scale, shift_x, shift_y = parameters

    result = df.copy()

    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)

    center_x = np.mean(x)
    center_y = np.mean(y)

    cosine = np.cos(angle)
    sine = np.sin(angle)

    new_x = scale * (
        (x - center_x) * cosine -
        (y - center_y) * sine
    )

    new_y = scale * (
        (x - center_x) * sine +
        (y - center_y) * cosine
    )

    result["x"] = new_x + center_x + shift_x
    result["y"] = new_y + center_y + shift_y

    return result


# =========================================================
# DIAGNOSE SPIRAL-TO-CIRCLE TRANSFORMATION
# =========================================================

def diagnose(df, participant_id, augmentation_number, jump_index):

    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)

    cx = float(np.median(x))
    cy = float(np.median(y))

    dx = x - cx
    dy = y - cy

    radius = np.hypot(dx, dy)

    angle_raw = np.arctan2(dy, dx)
    angle = np.unwrap(angle_raw)

    angle_scaled = (
        (angle - angle.mean()) /
        (angle.std() + 1e-8)
    )

    coefficients = np.polyfit(angle_scaled, radius, 2)
    trend = np.polyval(coefficients, angle_scaled)

    radial_residual = radius - trend
    circle_radius = np.median(radius) + radial_residual

    reconstructed_x = cx + circle_radius * np.cos(angle)
    reconstructed_y = cy + circle_radius * np.sin(angle)

    original_step = np.hypot(np.diff(x), np.diff(y))

    reconstructed_step = np.hypot(
        np.diff(reconstructed_x),
        np.diff(reconstructed_y)
    )

    print("\n" + "#" * 100)
    print(
        f"PARTICIPANT: {participant_id} | "
        f"AUGMENTATION: {augmentation_number} | "
        f"JUMP INDEX: {jump_index}"
    )
    print("#" * 100)

    print(f"Number of points: {len(df)}")
    print(f"Centre X: {cx:.3f}")
    print(f"Centre Y: {cy:.3f}")

    start = max(1, jump_index - 3)
    end = min(len(x), jump_index + 4)

    for i in range(start, end):

        print(f"\nINDEX: {i}")

        print(
            f"Original coordinates: "
            f"({x[i]:.3f}, {y[i]:.3f})"
        )

        print(
            f"Reconstructed coordinates: "
            f"({reconstructed_x[i]:.3f}, "
            f"{reconstructed_y[i]:.3f})"
        )

        print(f"Original radius: {radius[i]:.3f}")
        print(f"Fitted radius trend: {trend[i]:.3f}")
        print(f"Radial residual: {radial_residual[i]:.3f}")
        print(f"Reconstructed radius: {circle_radius[i]:.3f}")

        print(f"Raw angle: {angle_raw[i]:.5f}")
        print(f"Unwrapped angle: {angle[i]:.5f}")

        print(
            f"Angle change: "
            f"{angle[i] - angle[i-1]:.5f}"
        )

        print(
            f"Original step: "
            f"{original_step[i-1]:.3f}"
        )

        print(
            f"Reconstructed step: "
            f"{reconstructed_step[i-1]:.3f}"
        )


# =========================================================
# MAIN
# =========================================================

def main():

    manifest = pd.read_csv(MANIFEST)

    required = {
        "participant_id",
        "split",
        "source_file"
    }

    missing = required - set(manifest.columns)

    if missing:
        raise ValueError(f"Missing manifest columns: {missing}")

    found = set()

    print("Recreating augmentation sequence...")
    print("Investigating six previously detected cases.")

    for _, participant in manifest.iterrows():

        participant_id = str(participant["participant_id"])

        if participant["split"] != "train":
            continue

        source_path = Path(str(participant["source_file"]))

        if not source_path.is_absolute():
            source_path = SOURCE_DIR / source_path

        spiral = pd.read_csv(source_path)

        for aug_number in range(1, 4):

            parameters = generate_parameters(spiral)

            key = (participant_id, aug_number)

            if key not in TARGETS:
                continue

            augmented_spiral = augment_coordinates(
                spiral,
                parameters
            )

            diagnose(
                augmented_spiral,
                participant_id,
                aug_number,
                TARGETS[key]
            )

            found.add(key)

    missing_cases = set(TARGETS) - found

    if missing_cases:
        print("\nCases not found:", missing_cases)
    else:
        print("\nALL SIX CASES DIAGNOSED.")

    print("\nNo source trajectories or experiment files modified.")


if __name__ == "__main__":
    main()