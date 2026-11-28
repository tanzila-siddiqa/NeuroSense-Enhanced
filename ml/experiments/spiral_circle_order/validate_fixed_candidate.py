
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "ml" / "experiments" / "spiral_circle_order"

A = BASE / "method_A_fixed_candidate" / "augmented_circle"
B = BASE / "method_B_fixed_candidate" / "augmented_circle"

KNOWN_CASES = {
    ("018_PD_SPIR_R", 1), ("018_PD_SPIR_R", 2),
    ("018_PD_SPIR_R", 3), ("052_HC_SPIR_R", 2),
    ("048_HC_SPIR_R", 1), ("048_HC_SPIR_R", 2),
}


def inspect(path):
    df = pd.read_csv(path)
    xy = df[["x", "y"]].to_numpy(dtype=float)

    if len(xy) < 2 or not np.isfinite(xy).all():
        return None

    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    median = float(np.median(steps))

    return {
        "points": len(xy),
        "max_step": float(np.max(steps)),
        "median_step": median,
        "jump_ratio": float(np.max(steps) / max(median, 1e-12)),
        "finite": True,
    }


def collect(folder):
    return {p.name: p for p in folder.rglob("*.csv")}


files_A = collect(A)
files_B = collect(B)

print("Method A files:", len(files_A))
print("Method B files:", len(files_B))

rows = []

for filename in sorted(set(files_A) & set(files_B)):
    a = inspect(files_A[filename])
    b = inspect(files_B[filename])

    if a is None or b is None:
        print("INVALID:", filename)
        continue

    da = pd.read_csv(files_A[filename])[["x", "y"]].to_numpy(float)
    db = pd.read_csv(files_B[filename])[["x", "y"]].to_numpy(float)

    if da.shape != db.shape:
        print("SHAPE MISMATCH:", filename, da.shape, db.shape)
        continue

    rmse = float(np.sqrt(np.mean((da - db) ** 2)))

    participant, aug_text = filename.rsplit("_aug_", 1)
    augmentation = int(aug_text.replace(".csv", ""))

    rows.append({
        "file": filename,
        "participant": participant,
        "augmentation": augmentation,
        "A_max_step": a["max_step"],
        "A_median_step": a["median_step"],
        "A_jump_ratio": a["jump_ratio"],
        "B_max_step": b["max_step"],
        "B_median_step": b["median_step"],
        "B_jump_ratio": b["jump_ratio"],
        "A_B_coordinate_RMSE": rmse,
    })

result = pd.DataFrame(rows)

if result.empty:
    raise RuntimeError("No matching trajectories were validated.")

result.to_csv(BASE / "fixed_candidate_validation.csv", index=False)

print("\nTOTAL MATCHED TRAJECTORIES:", len(result))

print("\nWORST METHOD A JUMP RATIOS")
print(result.nlargest(10, "A_jump_ratio")[
    ["file", "A_max_step", "A_median_step", "A_jump_ratio"]
].to_string(index=False))

print("\nWORST METHOD B JUMP RATIOS")
print(result.nlargest(10, "B_jump_ratio")[
    ["file", "B_max_step", "B_median_step", "B_jump_ratio"]
].to_string(index=False))

print("\nSIX PREVIOUSLY PROBLEMATIC CASES")
for participant, augmentation in sorted(KNOWN_CASES):
    match = result[
        (result["participant"] == participant) &
        (result["augmentation"] == augmentation)
    ]
    if match.empty:
        print("MISSING:", participant, augmentation)
    else:
        print(match.to_string(index=False))

print("\nSUMMARY")
print("Method A median jump ratio:", result["A_jump_ratio"].median())
print("Method B median jump ratio:", result["B_jump_ratio"].median())
print("Method A cases ratio > 5:", (result["A_jump_ratio"] > 5).sum())
print("Method B cases ratio > 5:", (result["B_jump_ratio"] > 5).sum())
print("\nSaved: fixed_candidate_validation.csv")
