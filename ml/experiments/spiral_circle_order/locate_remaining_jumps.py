
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "ml" / "experiments" / "spiral_circle_order"

FOLDERS = {
    "A": BASE / "method_A_fixed_candidate" / "augmented_circle",
    "B": BASE / "method_B_fixed_candidate" / "augmented_circle",
}

rows = []

for method, folder in FOLDERS.items():
    for file in folder.rglob("*.csv"):
        df = pd.read_csv(file)
        xy = df[["x", "y"]].to_numpy(dtype=float)

        if len(xy) < 2 or not np.isfinite(xy).all():
            continue

        steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        median = np.median(steps)
        idx = int(np.argmax(steps))

        rows.append({
            "method": method,
            "file": file.name,
            "jump_index": idx,
            "jump_distance": steps[idx],
            "median_step": median,
            "jump_ratio": steps[idx] / max(median, 1e-12),
            "x_before": xy[idx, 0],
            "y_before": xy[idx, 1],
            "x_after": xy[idx + 1, 0],
            "y_after": xy[idx + 1, 1],
        })

result = pd.DataFrame(rows)
result.to_csv(BASE / "remaining_jump_locations.csv", index=False)

print("\nTOP 15 REMAINING JUMPS")
print(
    result.sort_values("jump_ratio", ascending=False)
    .head(15).to_string(index=False)
)

print("\nSaved: remaining_jump_locations.csv")
