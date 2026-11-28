
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "ml/kinematics/three_task_sequences"

files = {
    "train": DATA_DIR / "metadata_train.csv",
    "validation": DATA_DIR / "metadata_validation.csv",
    "test": DATA_DIR / "metadata_test.csv",
}

metadata = {
    split: pd.read_csv(path)
    for split, path in files.items()
}

participants = {
    split: set(df["participant_id"].astype(str))
    for split, df in metadata.items()
}

print("PARTICIPANT COUNTS")
for split, ids in participants.items():
    print(f"{split}: {len(ids)} unique participants")

print("\nOVERLAP BETWEEN SPLITS")
pairs = [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test"),
]

for first, second in pairs:
    overlap = participants[first] & participants[second]
    print(f"{first} vs {second}: {len(overlap)} overlapping participants")
    if overlap:
        print("Overlapping IDs:", sorted(overlap))

print("\nTASK COUNTS BY SPLIT")
for split, df in metadata.items():
    print(f"\n{split.upper()}")
    print(df["task"].value_counts().to_string())

print("\nRESULT")
if any(
    participants[first] & participants[second]
    for first, second in pairs
):
    print("WARNING: Participant overlap detected.")
else:
    print("PASS: No participant IDs are shared across the three splits.")
