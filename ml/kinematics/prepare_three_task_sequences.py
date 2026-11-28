
from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# 1. PATHS AND CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[2]
KINEMATIC_DIR = BASE_DIR / "ml" / "kinematics"

MANIFEST_FILE = (
    KINEMATIC_DIR / "splits"
    / "three_task_dataset_manifest.csv"
)

OUTPUT_DIR = KINEMATIC_DIR / "three_task_sequences"

SEQUENCE_LENGTH = 128

REQUIRED_TASKS = ["spiral", "circle", "meander"]
EXPECTED_PARTICIPANTS = 58

FEATURE_NAMES = [
    "x_norm",
    "y_norm",
    "vx",
    "vy",
    "ax",
    "ay",
    "jx",
    "jy",
    "log_duration",
]


# =========================================================
# 2. SEQUENCE PREPROCESSING
# Must match inference create_sequence().
# =========================================================

def create_sequence(df):

    required = ["x", "y", "timestamp_ms"]

    for column in required:
        if column not in df.columns:
            raise ValueError(
                f"Missing trajectory column: {column}"
            )

    data = df[required].apply(
        pd.to_numeric,
        errors="coerce"
    )

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if len(data) < 3:
        raise ValueError(
            "Not enough valid trajectory points."
        )

    x = data["x"].to_numpy(dtype=np.float64)
    y = data["y"].to_numpy(dtype=np.float64)
    t = data["timestamp_ms"].to_numpy(dtype=np.float64)

    # Keep strictly increasing timestamps.
    keep = []
    previous_time = -np.inf

    for i, timestamp in enumerate(t):
        if timestamp > previous_time:
            keep.append(i)
            previous_time = timestamp

    x = x[keep]
    y = y[keep]
    t = t[keep]

    if len(t) < 3:
        raise ValueError(
            "Fewer than three strictly increasing timestamps."
        )

    # Convert milliseconds to seconds.
    time_seconds = (t - t[0]) / 1000.0
    duration_seconds = float(time_seconds[-1])

    if duration_seconds <= 0:
        raise ValueError("Invalid trajectory duration.")

    # Normalize coordinates.
    center_x = (np.max(x) + np.min(x)) / 2.0
    center_y = (np.max(y) + np.min(y)) / 2.0

    diagonal = np.sqrt(
        (np.max(x) - np.min(x)) ** 2
        + (np.max(y) - np.min(y)) ** 2
    )

    if diagonal <= 1e-8:
        diagonal = 1.0

    x_norm = (x - center_x) / diagonal
    y_norm = (y - center_y) / diagonal

    # Resample normalized coordinates onto a uniform
    # time grid BEFORE calculating derivatives.
    target_time = np.linspace(
        0.0,
        duration_seconds,
        SEQUENCE_LENGTH
    )

    x_uniform = np.interp(
        target_time,
        time_seconds,
        x_norm
    )

    y_uniform = np.interp(
        target_time,
        time_seconds,
        y_norm
    )

    dt = target_time[1] - target_time[0]

    if dt <= 0:
        raise ValueError(
            "Invalid resampled time interval."
        )

    # Calculate derivatives on uniform time grid.
    vx = np.gradient(x_uniform, dt)
    vy = np.gradient(y_uniform, dt)

    ax = np.gradient(vx, dt)
    ay = np.gradient(vy, dt)

    jx = np.gradient(ax, dt)
    jy = np.gradient(ay, dt)

    duration_channel = np.full(
        SEQUENCE_LENGTH,
        np.log1p(duration_seconds),
        dtype=np.float64
    )

    sequence = np.column_stack([
        x_uniform,
        y_uniform,
        vx,
        vy,
        ax,
        ay,
        jx,
        jy,
        duration_channel,
    ])

    sequence = np.nan_to_num(
        sequence,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return sequence.astype(np.float32)


# =========================================================
# 3. LOAD AND VALIDATE MANIFEST
# =========================================================

def main():

    print("Loading three-task manifest...")

    manifest = pd.read_csv(MANIFEST_FILE)

    required_columns = [
        "participant_id",
        "label",
        "split",
        "task",
        "file_path",
        "data_origin",
        "file_exists",
    ]

    for column in required_columns:
        if column not in manifest.columns:
            raise ValueError(
                f"Manifest is missing column: {column}"
            )

    if len(manifest) != 174:
        raise ValueError(
            f"Expected 174 records, found {len(manifest)}"
        )

    if set(manifest["task"].unique()) != set(REQUIRED_TASKS):
        raise ValueError(
            "Unexpected task names in manifest."
        )

    if manifest.duplicated(
        subset=["participant_id", "task"]
    ).any():
        raise ValueError(
            "Duplicate participant-task records found."
        )

    participant_counts = manifest.groupby(
        "participant_id"
    )["task"].nunique()

    if len(participant_counts) != EXPECTED_PARTICIPANTS:
        raise ValueError(
            "Expected exactly 58 unique participants."
        )

    if not (participant_counts == 3).all():
        raise ValueError(
            "Some participants do not have all three tasks."
        )

    split_counts = manifest.groupby(
        "participant_id"
    )["split"].nunique()

    if not (split_counts == 1).all():
        raise ValueError(
            "Participant split leakage detected."
        )

    if not manifest["file_exists"].astype(bool).all():
        raise FileNotFoundError(
            "Manifest contains files marked as missing."
        )

    print("Manifest validation passed.")

    # =====================================================
    # 4. CREATE SEQUENCES
    # =====================================================

    sequences = []
    metadata = []

    print("\nPreparing trajectories...")

    for index, row in manifest.iterrows():

        relative_path = Path(row["file_path"])

        if relative_path.is_absolute():
            file_path = relative_path
        else:
            file_path = BASE_DIR / relative_path

        if not file_path.exists():
            raise FileNotFoundError(
                f"Trajectory file not found: {file_path}"
            )

        df = pd.read_csv(file_path)

        sequence = create_sequence(df)

        if sequence.shape != (
            SEQUENCE_LENGTH,
            len(FEATURE_NAMES)
        ):
            raise ValueError(
                f"Unexpected sequence shape for "
                f"{row['participant_id']} / {row['task']}: "
                f"{sequence.shape}"
            )

        if not np.isfinite(sequence).all():
            raise ValueError(
                f"Non-finite sequence values found for "
                f"{row['participant_id']} / {row['task']}"
            )

        sequences.append(sequence)

        metadata.append({
            "participant_id": row["participant_id"],
            "label": row["label"],
            "split": row["split"],
            "task": row["task"],
            "data_origin": row["data_origin"],
            "source_file": str(relative_path),
        })

        print(
            f"[{index + 1}/174] "
            f"{row['participant_id']} - "
            f"{row['task']} - OK"
        )

    # =====================================================
    # 5. SAVE PREPARED DATASET
    # =====================================================

    X = np.stack(sequences).astype(np.float32)
    metadata_df = pd.DataFrame(metadata)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        OUTPUT_DIR / "three_task_sequences.npy",
        X
    )

    metadata_df.to_csv(
        OUTPUT_DIR / "three_task_metadata.csv",
        index=False
    )

    # Save split-specific arrays and matching metadata.
    for split_name in ["train", "validation", "test"]:

        mask = (
            metadata_df["split"].to_numpy()
            == split_name
        )

        split_X = X[mask]

        split_metadata = metadata_df.loc[
            mask
        ].reset_index(drop=True)

        np.save(
            OUTPUT_DIR / f"X_{split_name}.npy",
            split_X
        )

        split_metadata.to_csv(
            OUTPUT_DIR / f"metadata_{split_name}.csv",
            index=False
        )

    # =====================================================
    # 6. FINAL SUMMARY
    # =====================================================

    print("\n========== PREPARATION SUMMARY ==========")

    print("Total trajectories:", len(X))
    print("Sequence shape:", X.shape)
    print("Sequence length:", SEQUENCE_LENGTH)
    print("Feature names:", FEATURE_NAMES)
    print("Channels:", X.shape[2])

    print("\nTask counts:")
    print(metadata_df["task"].value_counts())

    print("\nSplit counts:")
    print(metadata_df["split"].value_counts())

    print("\nTask and split distribution:")
    print(
        pd.crosstab(
            metadata_df["task"],
            metadata_df["split"]
        )
    )

    print("\nData origin:")
    print(metadata_df["data_origin"].value_counts())

    print(
        "\nAll values finite:",
        np.isfinite(X).all()
    )

    print("\nSaved files in:")
    print(OUTPUT_DIR)

    print("\nThree-task sequence preparation complete.")


if __name__ == "__main__":
    main()
