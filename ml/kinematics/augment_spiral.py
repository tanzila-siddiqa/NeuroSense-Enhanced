
from pathlib import Path
import pandas as pd
import numpy as np
import random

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
    / "augmented_spiral"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# AUGMENTATION SETTINGS
# --------------------------------------------------

RANDOM_SEED = 42
AUGMENTATIONS_PER_PARTICIPANT = 3

ROTATION_RANGE = (-5.0, 5.0)
SCALE_RANGE = (0.95, 1.05)
TRANSLATION_FRACTION = 0.01

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# --------------------------------------------------
# LOAD TRAINING PARTICIPANTS ONLY
# --------------------------------------------------

split_df = pd.read_csv(SPLIT_FILE)

train_participants = split_df[
    split_df["split"] == "train"
]

if len(train_participants) != 41:
    raise ValueError(
        f"Expected 41 training participants, "
        f"found {len(train_participants)}"
    )

generated_files = []

# --------------------------------------------------
# AUGMENTATION FUNCTION
# --------------------------------------------------

def augment_trajectory(df):

    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)

    if len(x) < 2:
        raise ValueError("Trajectory has fewer than 2 points.")

    # Calculate original trajectory centre
    center_x = np.mean(x)
    center_y = np.mean(y)

    # Random rotation
    angle = np.radians(
        random.uniform(*ROTATION_RANGE)
    )

    # Random scaling
    scale = random.uniform(*SCALE_RANGE)

    # Small translations
    shift_x = random.uniform(
        -TRANSLATION_FRACTION,
        TRANSLATION_FRACTION
    ) * (np.max(x) - np.min(x))

    shift_y = random.uniform(
        -TRANSLATION_FRACTION,
        TRANSLATION_FRACTION
    ) * (np.max(y) - np.min(y))

    # Move coordinates relative to centre
    x_centered = x - center_x
    y_centered = y - center_y

    # Apply rotation and scaling
    new_x = scale * (
        x_centered * np.cos(angle)
        - y_centered * np.sin(angle)
    )

    new_y = scale * (
        x_centered * np.sin(angle)
        + y_centered * np.cos(angle)
    )

    # Restore centre and apply translation
    new_x = new_x + center_x + shift_x
    new_y = new_y + center_y + shift_y

    result = pd.DataFrame({
        "x": new_x,
        "y": new_y,
        "timestamp_ms": df["timestamp_ms"].to_numpy()
    })

    return result, angle, scale, shift_x, shift_y


# --------------------------------------------------
# GENERATE AUGMENTED TRAINING TRAJECTORIES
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

    required_columns = [
        "x", "y", "timestamp_ms"
    ]

    if not all(
        column in original_df.columns
        for column in required_columns
    ):
        raise ValueError(
            f"Missing required columns in {input_file.name}"
        )

    if original_df[required_columns].isnull().any().any():
        raise ValueError(
            f"Missing trajectory values in {input_file.name}"
        )

    for augmentation_number in range(
        1, AUGMENTATIONS_PER_PARTICIPANT + 1
    ):

        augmented_df, angle, scale, sx, sy = (
            augment_trajectory(original_df)
        )

        augmented_df["participant_id"] = participant_id
        augmented_df["label"] = label
        augmented_df["data_origin"] = "synthetic"
        augmented_df["augmentation_parent_id"] = participant_id
        augmented_df["augmentation_number"] = augmentation_number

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
            "rotation_degrees": np.degrees(angle),
            "scale": scale,
            "translation_x": sx,
            "translation_y": sy,
            "output_file": output_file.name
        })


# --------------------------------------------------
# SAVE AUGMENTATION REPORT
# --------------------------------------------------

report = pd.DataFrame(generated_files)

report_file = (
    PROJECT_DIR / "ml" / "kinematics"
    / "reports" / "spiral_augmentation_report.csv"
)

report_file.parent.mkdir(parents=True, exist_ok=True)

report.to_csv(report_file, index=False)

print("=" * 55)
print("NEUROSENSE - SPIRAL DATA AUGMENTATION")
print("=" * 55)

print("\nOriginal training participants:",
      len(train_participants))

print("Augmentations per participant:",
      AUGMENTATIONS_PER_PARTICIPANT)

print("Synthetic trajectories generated:",
      len(report))

print("\nSynthetic class distribution:")
print(report["label"].value_counts())

print("\nAugmented data saved in:")
print(OUTPUT_DIR)

print("\nAugmentation report saved in:")
print(report_file)

print("\nAugmentation completed successfully.")
