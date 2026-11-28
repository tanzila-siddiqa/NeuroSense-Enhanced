
from pathlib import Path
import pandas as pd
import random

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_DIR / "ml" / "kinematics"
    / "processed_trajectories"
)

OUTPUT_DIR = (
    PROJECT_DIR / "ml" / "kinematics"
    / "splits"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

# Collect original participants
participants = []

for file_path in sorted(INPUT_DIR.glob("*_processed.csv")):

    df = pd.read_csv(file_path, usecols=["participant_id", "label"])

    participants.append({
        "participant_id": df["participant_id"].iloc[0],
        "label": df["label"].iloc[0],
        "source_file": file_path.name,
        "data_origin": "real"
    })

data = pd.DataFrame(participants)

if len(data) != 58:
    raise ValueError(
        f"Expected 58 participants, found {len(data)}"
    )

if data["participant_id"].duplicated().any():
    raise ValueError("Duplicate participant IDs found.")

if data["label"].value_counts().to_dict() != {"HC": 30, "PD": 28}:
    raise ValueError("Unexpected PD/HC class distribution.")

rng = random.Random(RANDOM_SEED)

split_records = []

# Split each class independently
for label in ["PD", "HC"]:

    group = data[data["label"] == label].to_dict("records")

    rng.shuffle(group)

    train_count = round(0.70 * len(group))

    remaining = group[train_count:]

    validation_count = round(0.50 * len(remaining))

    train = group[:train_count]
    validation = remaining[:validation_count]
    test = remaining[validation_count:]

    for record in train:
        record["split"] = "train"

    for record in validation:
        record["split"] = "validation"

    for record in test:
        record["split"] = "test"

    split_records.extend(train + validation + test)

# Save participant split manifest
split_df = pd.DataFrame(split_records)

split_df = split_df.sort_values(
    ["split", "label", "participant_id"]
)

output_file = OUTPUT_DIR / "participant_split_manifest.csv"

split_df.to_csv(output_file, index=False)

print("=" * 55)
print("NEUROSENSE - PARTICIPANT-LEVEL DATA SPLITTING")
print("=" * 55)

print("\nSplit distribution:")
print(pd.crosstab(split_df["split"], split_df["label"]))

print("\nTotal participants:", len(split_df))
print("Unique participants:", split_df["participant_id"].nunique())

print("\nSplit saved to:")
print(output_file)
