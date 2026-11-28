import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

data_path = Path("ml/kinematics/three_task_sequences/three_task_sequences.npy")
metadata_path = Path("ml/kinematics/three_task_sequences/three_task_metadata.csv")

sequences = np.load(data_path)
metadata = pd.read_csv(metadata_path)

tasks = ["spiral", "circle", "meander"]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, task in zip(axes, tasks):
    matches = metadata[
        (metadata["task"].str.lower() == task)
        & (metadata["split"].str.lower() == "train")
    ]

    if matches.empty:
        ax.set_title(f"{task.title()} - No training sample")
        ax.axis("off")
        continue

    index = matches.index[0]
    sequence = sequences[index]

    x = sequence[:, 0]
    y = sequence[:, 1]

    ax.plot(x, y, linewidth=2)
    ax.set_title(f"{task.title()} - Training example")
    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True)

plt.tight_layout()

output_path = Path("ml/kinematics/task_trajectory_comparison.png")
plt.savefig(output_path, dpi=150)
print(f"Saved comparison to: {output_path}")

plt.show()