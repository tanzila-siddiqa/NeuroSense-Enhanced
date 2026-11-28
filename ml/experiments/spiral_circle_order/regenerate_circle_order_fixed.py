
from pathlib import Path
import sys
import numpy as np
import pandas as pd

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from ml.kinematics.generate_synthetic_circle import spiral_to_circle

SOURCE_DIR = ROOT / "ml" / "kinematics" / "processed_trajectories"
MANIFEST = ROOT / "ml" / "kinematics" / "splits" / "participant_split_manifest.csv"

EXPERIMENT_DIR = ROOT / "ml" / "experiments" / "spiral_circle_order"

OUT_A = EXPERIMENT_DIR / "method_A_fixed_candidate"
OUT_B = EXPERIMENT_DIR / "method_B_fixed_candidate"

for folder in [OUT_A, OUT_B]:
    (folder / "augmented_circle").mkdir(parents=True, exist_ok=True)
    (folder / "original_circle").mkdir(parents=True, exist_ok=True)

# ============================================================
# AUGMENTATION SETTINGS — SAME AS augment_spiral_v2.py
# ============================================================

RANDOM_SEED = 42
AUGMENTATIONS = 3

ROTATION_RANGE = (-5.0, 5.0)
SCALE_RANGE = (0.95, 1.05)
TRANSLATION_FRACTION = 0.01

rng = np.random.default_rng(RANDOM_SEED)

VECTOR_PAIRS = [
    ("velocity_x", "velocity_y"),
    ("acceleration_x", "acceleration_y"),
    ("jerk_x", "jerk_y"),
]


def rotate_and_scale(vx, vy, rotation, scale):
    cosine = np.cos(rotation)
    sine = np.sin(rotation)

    return (
        scale * (vx * cosine - vy * sine),
        scale * (vx * sine + vy * cosine),
    )


def draw_parameters(df):
    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)

    angle_degrees = rng.uniform(*ROTATION_RANGE)
    scale = rng.uniform(*SCALE_RANGE)

    shift_x = rng.uniform(
        -TRANSLATION_FRACTION, TRANSLATION_FRACTION
    ) * (np.max(x) - np.min(x))

    shift_y = rng.uniform(
        -TRANSLATION_FRACTION, TRANSLATION_FRACTION
    ) * (np.max(y) - np.min(y))

    return angle_degrees, scale, shift_x, shift_y


def apply_augmentation(df, params):
    angle_degrees, scale, shift_x, shift_y = params
    angle = np.radians(angle_degrees)

    result = df.copy()

    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)

    cx = np.mean(x)
    cy = np.mean(y)

    new_x, new_y = rotate_and_scale(
        x - cx, y - cy, angle, scale
    )

    result["x"] = new_x + cx + shift_x
    result["y"] = new_y + cy + shift_y

    for col_x, col_y in VECTOR_PAIRS:
        if col_x in df.columns and col_y in df.columns:
            vx, vy = rotate_and_scale(
                df[col_x].to_numpy(dtype=float),
                df[col_y].to_numpy(dtype=float),
                angle,
                scale,
            )
            result[col_x] = vx
            result[col_y] = vy

    magnitude_pairs = [
        ("velocity_x", "velocity_y", "velocity_magnitude"),
        ("acceleration_x", "acceleration_y", "acceleration_magnitude"),
        ("jerk_x", "jerk_y", "jerk_magnitude"),
    ]

    for col_x, col_y, magnitude in magnitude_pairs:
        if col_x in result.columns and col_y in result.columns:
            result[magnitude] = np.hypot(
                result[col_x], result[col_y]
            )

    return result


def save_trajectory(df, folder, participant_id, number=None):
    label = str(df["label"].iloc[0]).lower()

    if label in ("hc", "healthy", "control", "0"):
        group = "healthy"
    else:
        group = "parkinson"

    destination = folder / group
    destination.mkdir(parents=True, exist_ok=True)

    suffix = "" if number is None else f"_aug_{number}"
    filename = f"{participant_id}{suffix}.csv"

    df.to_csv(destination / filename, index=False)


# ============================================================
# LOAD TRAINING PARTICIPANTS
# ============================================================

manifest = pd.read_csv(MANIFEST)
training = manifest[manifest["split"] == "train"].copy()

if len(training) != 41:
    raise ValueError(
        f"Expected 41 training participants, found {len(training)}"
    )

report = []

# ============================================================
# GENERATE BOTH METHODS
# ============================================================

for _, participant in training.iterrows():

    participant_id = participant["participant_id"]

    source_file = SOURCE_DIR / f"{participant_id}_processed.csv"

    if not source_file.exists():
        raise FileNotFoundError(source_file)

    original = pd.read_csv(source_file)

    required = [
        "x", "y", "timestamp_ms",
        "velocity_x", "velocity_y",
        "acceleration_x", "acceleration_y",
        "jerk_x", "jerk_y",
        "velocity_magnitude",
        "acceleration_magnitude",
        "jerk_magnitude",
        "participant_id", "label",
    ]

    missing = [c for c in required if c not in original.columns]
    if missing:
        raise ValueError(f"{source_file.name}: missing {missing}")

    # Original circles for both methods
    original_circle, _ = spiral_to_circle(original)

    save_trajectory(
        original_circle, OUT_A / "original_circle", participant_id
    )
    save_trajectory(
        original_circle, OUT_B / "original_circle", participant_id
    )

    for aug_number in range(1, AUGMENTATIONS + 1):

        # Draw ONE parameter set and use it in both methods.
        params = draw_parameters(original)

        # ---------------- METHOD A ----------------
        # Augment spiral -> convert augmented spiral to circle

        augmented_spiral = apply_augmentation(original, params)
        circle_A, _ = spiral_to_circle(augmented_spiral)

        circle_A["data_origin"] = "synthetic"
        circle_A["augmentation_parent_id"] = participant_id
        circle_A["augmentation_number"] = aug_number
        circle_A["augmentation_split"] = "train"
        circle_A["generation_method"] = "A"

        save_trajectory(
            circle_A, OUT_A / "augmented_circle",
            participant_id, aug_number
        )

        # ---------------- METHOD B ----------------
        # Convert spiral to circle -> augment circle

        circle_B = apply_augmentation(original_circle, params)

        circle_B["data_origin"] = "synthetic"
        circle_B["augmentation_parent_id"] = participant_id
        circle_B["augmentation_number"] = aug_number
        circle_B["augmentation_split"] = "train"
        circle_B["generation_method"] = "B"

        save_trajectory(
            circle_B, OUT_B / "augmented_circle",
            participant_id, aug_number
        )

        report.append({
            "participant_id": participant_id,
            "augmentation_number": aug_number,
            "rotation_degrees": params[0],
            "scale": params[1],
            "translation_x": params[2],
            "translation_y": params[3],
        })

    print(f"Completed: {participant_id}")

# ============================================================
# SAVE REPORT
# ============================================================

pd.DataFrame(report).to_csv(
    EXPERIMENT_DIR / "fixed_candidate_augmentation_report.csv",
    index=False
)

print("\n========================================")
print("FIXED CANDIDATE GENERATION COMPLETED")
print(f"Method A: {OUT_A}")
print(f"Method B: {OUT_B}")
print("========================================")
