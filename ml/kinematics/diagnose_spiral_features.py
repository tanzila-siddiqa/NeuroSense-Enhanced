
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "ml/kinematics/three_task_sequences"

FEATURE_NAMES = [
    "x_norm", "y_norm", "vx", "vy",
    "ax", "ay", "jx", "jy", "log_duration"
]

X_TRAIN = np.load(DATA_DIR / "X_train.npy")
METADATA = pd.read_csv(DATA_DIR / "metadata_train.csv")

if len(METADATA) != len(X_TRAIN):
    raise ValueError("Metadata and training array rows do not match.")

# Use original Spiral records only, excluding synthetic Circle/Meander data.
mask = (
    METADATA["task"].astype(str).str.lower().eq("spiral")
    & METADATA["data_origin"].astype(str).str.lower().eq("original")
)

spiral_indices = np.flatnonzero(mask.to_numpy())
spiral_metadata = METADATA.iloc[spiral_indices].reset_index(drop=True)
spiral_data = X_TRAIN[spiral_indices]

print("Original Spiral training samples:", len(spiral_indices))
print("\nClass counts:")
print(spiral_metadata["label"].value_counts().to_string())

for label in ["HC", "PD"]:
    class_mask = (
        spiral_metadata["label"].astype(str).str.upper().eq(label).to_numpy()
    )
    samples = spiral_data[class_mask]

    print(f"\n========== {label} SPIRAL ==========")
    print("Samples:", len(samples))

    for i, name in enumerate(FEATURE_NAMES):
        values = samples[:, :, i]

        print(
            f"{name:15s} "
            f"min={values.min():10.4f} "
            f"max={values.max():10.4f} "
            f"mean={values.mean():10.4f} "
            f"std={values.std():10.4f}"
        )
