
from pathlib import Path
import pandas as pd
import numpy as np

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_DIR / "ml" / "kinematics"
    / "processed_trajectories"
)

SPLIT_FILE = (
    PROJECT_DIR / "ml" / "kinematics"
    / "splits" / "participant_split_manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR / "ml" / "kinematics"
    / "augmented_spiral_v2"
)

REPORT_DIR = (
    PROJECT_DIR / "ml" / "kinematics" / "reports"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# AUGMENTATION SETTINGS
# --------------------------------------------------

RANDOM_SEED = 42
AUGMENTATIONS_PER_PARTICIPANT = 3

ROTATION_RANGE = (-5.0, 5.0)
SCALE_RANGE = (0.95, 1.05)
TRANSLATION_FRACTION = 0.01

rng = np.random.default_rng(RANDOM_SEED)

# --------------------------------------------------
# COLUMN DEFINITIONS
# --------------------------------------------------

REQUIRED_COLUMNS = [
    "x", "y", "timestamp_ms",
    "velocity_x", "velocity_y",
    "acceleration_x", "acceleration_y",
    "jerk_x", "jerk_y",
    "velocity_magnitude",
    "acceleration_magnitude",
    "jerk_magnitude",
    "participant_id", "label"
]

VECTOR_PAIRS = [
    ("velocity_x", "velocity_y"),
    ("acceleration_x", "acceleration_y"),
    ("jerk_x", "jerk_y")
]

# --------------------------------------------------
# LOAD TRAINING PARTICIPANTS ONLY
# --------------------------------------------------

split_df = pd.read_csv(SPLIT_FILE)

train_participants = split_df[
    split_df["split"] == "train"
].copy()

if len(train_participants) != 41:
    raise ValueError(
        f"Expected 41 training participants, "
        f"found {len(train_participants)}"
    )

generated_files = []

# --------------------------------------------------
# GEOMETRIC TRANSFORMATION
# --------------------------------------------------

def rotate_and_scale(vx, vy, rotation, scale):

    cosine = np.cos(rotation)
    sine = np.sin(rotation)

    new_vx = scale * (
        vx * cosine - vy * sine
    )

    new_vy = scale * (
        vx * sine + vy * cosine
    )

    return new_vx, new_vy


def augment_trajectory(df):

    result = df.copy()

    # Random transformation parameters
    angle_degrees = rng.uniform(*ROTATION_RANGE)
    angle = np.radians(angle_degrees)

    scale = rng.uniform(*SCALE_RANGE)

    # Original positions
    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)

    if len(x) < 2:
        raise ValueError("Trajectory has fewer than 2 points.")

    # Trajectory centre
    center_x = np.mean(x)
    center_y = np.mean(y)

    # Small translations
    shift_x = rng.uniform(
        -TRANSLATION_FRACTION,
        TRANSLATION_FRACTION
    ) * (np.max(x) - np.min(x))

    shift_y = rng.uniform(
        -TRANSLATION_FRACTION,
        TRANSLATION_FRACTION
    ) * (np.max(y) - np.min(y))

    # Transform positions
    centered_x = x - center_x
    centered_y = y - center_y

    new_x, new_y = rotate_and_scale(
        centered_x,
        centered_y,
        angle,
        scale
    )

    result["x"] = new_x + center_x + shift_x
    result["y"] = new_y + center_y + shift_y

    # Transform velocity, acceleration and jerk
    for col_x, col_y in VECTOR_PAIRS:

        vx = df[col_x].to_numpy(dtype=float)
        vy = df[col_y].to_numpy(dtype=float)

        transformed_x, transformed_y = (
            rotate_and_scale(
                vx,
                vy,
                angle,
                scale
            )
        )

        result[col_x] = transformed_x
        result[col_y] = transformed_y

    # Recalculate derivative magnitudes
    result["velocity_magnitude"] = np.hypot(
        result["velocity_x"],
        result["velocity_y"]
    )

    result["acceleration_magnitude"] = np.hypot(
        result["acceleration_x"],
        result["acceleration_y"]
    )

    result["jerk_magnitude"] = np.hypot(
        result["jerk_x"],
        result["jerk_y"]
    )

    return result, angle_degrees, scale, shift_x, shift_y


# --------------------------------------------------
# GENERATE AUGMENTED TRAJECTORIES
# --------------------------------------------------

for _, participant in train_participants.iterrows():

    participant_id = participant["participant_id"]
    label = participant["label"]

    input_file = (
        INPUT_DIR / f"{participant_id}_processed.csv"
    )

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    original_df = pd.read_csv(input_file)

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in original_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{input_file.name} is missing: {missing_columns}"
        )

    numeric_columns = [
        "x", "y", "timestamp_ms",
        "velocity_x", "velocity_y",
        "acceleration_x", "acceleration_y",
        "jerk_x", "jerk_y"
    ]

    numeric_values = original_df[
        numeric_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            f"Non-finite values found in {input_file.name}"
        )

    for augmentation_number in range(
        1, AUGMENTATIONS_PER_PARTICIPANT + 1
    ):

        augmented_df, angle, scale, sx, sy = (
            augment_trajectory(original_df)
        )

        augmented_df["data_origin"] = "synthetic"
        augmented_df["augmentation_parent_id"] = participant_id
        augmented_df["augmentation_number"] = augmentation_number
        augmented_df["augmentation_split"] = "train"

        output_file = (
            OUTPUT_DIR
            / f"{participant_id}_aug_{augmentation_number}.csv"
        )

        augmented_df.to_csv(
            output_file,
            index=False
        )

        generated_files.append({
            "participant_id": participant_id,
            "label": label,
            "augmentation_number": augmentation_number,
            "rotation_degrees": angle,
            "scale": scale,
            "translation_x": sx,
            "translation_y": sy,
            "output_file": output_file.name
        })


# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

report = pd.DataFrame(generated_files)

report_file = (
    REPORT_DIR / "spiral_augmentation_v2_report.csv"
)

report.to_csv(report_file, index=False)

print("=" * 55)
print("NEUROSENSE - SPIRAL AUGMENTATION V2")
print("=" * 55)

print("\nOriginal training participants:",
      len(train_participants))

print("Augmentations per participant:",
      AUGMENTATIONS_PER_PARTICIPANT)

print("Synthetic trajectories generated:",
      len(report))

print("\nClass distribution:")
print(report["label"].value_counts())

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nReport:")
print(report_file)

print("\nAugmentation completed successfully.")
