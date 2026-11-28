
import pandas as pd
import numpy as np
from pathlib import Path

files = [
    Path("ml/kinematics/augmented_spiral_v2/002_PD_SPIR_R_aug_1.csv"),
    Path("ml/kinematics/processed_trajectories/002_PD_SPIR_R_processed.csv")
]

for file in files:

    df = pd.read_csv(file)

    print("\nFILE:", file.name)

    found = False

    for column in df.select_dtypes(include=[np.number]).columns:

        values = df[column].to_numpy(dtype=float)

        nan_count = np.isnan(values).sum()
        inf_count = np.isinf(values).sum()

        if nan_count > 0 or inf_count > 0:

            found = True

            print(
                column,
                "| NaN:", nan_count,
                "| Inf:", inf_count
            )

    if not found:
        print("No non-finite numerical values found.")
