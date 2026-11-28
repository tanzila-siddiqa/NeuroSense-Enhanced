import numpy as np
import pandas as pd
from pathlib import Path

data_path = Path("ml/kinematics/three_task_sequences/three_task_sequences.npy")
metadata_path = Path("ml/kinematics/three_task_sequences/three_task_metadata.csv")

sequences = np.load(data_path)
metadata = pd.read_csv(metadata_path).reset_index(drop=True)

results = []

for i, row in metadata.iterrows():
    if str(row["split"]).lower() != "train":
        continue

    sequence = sequences[i]

    # Extract movement features
    vx = sequence[:, 2]
    vy = sequence[:, 3]
    ax = sequence[:, 4]
    ay = sequence[:, 5]
    jx = sequence[:, 6]
    jy = sequence[:, 7]

    speed = np.sqrt(vx**2 + vy**2)
    acceleration = np.sqrt(ax**2 + ay**2)
    jerk = np.sqrt(jx**2 + jy**2)

    duration = np.exp(sequence[0, 8])

    results.append({
        "task": row["task"],
        "label": row["label"],
        "data_origin": row["data_origin"],
        "average_speed": np.mean(speed),
        "speed_variability": np.std(speed),
        "average_acceleration": np.mean(acceleration),
        "average_jerk": np.mean(jerk),
        "duration_seconds": duration
    })

df = pd.DataFrame(results)

summary = df.groupby(["task", "data_origin"]).agg({
    "average_speed": "mean",
    "speed_variability": "mean",
    "average_acceleration": "mean",
    "average_jerk": "mean",
    "duration_seconds": "mean"
}).round(4)

print("\n===== TRAINING DATA MOVEMENT COMPARISON =====\n")
print(summary.to_string())

output_path = Path("ml/kinematics/task_movement_statistics.csv")
summary.to_csv(output_path)

print(f"\nResults saved to: {output_path}")