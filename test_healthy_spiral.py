import pandas as pd
import numpy as np

path = "ml/kinematics/processed_trajectories/030_HC_SPIR_R_processed.csv"
df = pd.read_csv(path)

t = df["timestamp_ms"].to_numpy()
x = df["x"].to_numpy()
y = df["y"].to_numpy()

print("\n===== ORIGINAL HEALTHY DRAWING =====")
print("Number of points:", len(df))
print("Duration (seconds):", round((t[-1] - t[0]) / 1000, 3))
print("Median time interval (ms):", round(np.median(np.diff(t)), 2))
print("X range:", round(x.min(), 2), "to", round(x.max(), 2))
print("Y range:", round(y.min(), 2), "to", round(y.max(), 2))
print("====================================")