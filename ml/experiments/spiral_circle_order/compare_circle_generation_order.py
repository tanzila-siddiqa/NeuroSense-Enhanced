
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

SOURCE_DIR = ROOT / "ml" / "kinematics" / "processed_trajectories"
MANIFEST = ROOT / "ml" / "kinematics" / "splits" / "participant_split_manifest.csv"

TARGETS = {
    "048_HC_SPIR_R": 169,
    "052_HC_SPIR_R": 308,
    "018_PD_SPIR_R": 380,
}


def inspect(df, participant_id, target):
    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)

    cx = np.median(x)
    cy = np.median(y)

    dx = x - cx
    dy = y - cy

    radius = np.hypot(dx, dy)
    angle = np.unwrap(np.arctan2(dy, dx))

    valid = radius > 1e-8

    print("\n" + "=" * 85)
    print("PARTICIPANT:", participant_id)
    print("=" * 85)

    print("Total points:", len(df))
    print("Minimum radius:", radius.min())
    print("Points with radius below 2:", np.sum(radius < 2))
    print("Points with radius below 5:", np.sum(radius < 5))

    print("\nAngle statistics:")
    print("Minimum angle:", angle.min())
    print("Maximum angle:", angle.max())
    print("Total angular range:", np.ptp(angle))

    print("\nAngular changes around target:")

    changes = np.diff(angle)

    for i in range(max(0, target - 5), min(len(changes), target + 5)):
        print(
            f"{i} -> {i+1} | "
            f"Radius={radius[i]:.4f} -> {radius[i+1]:.4f} | "
            f"Angle change={changes[i]:.6f}"
        )

    print("\nLargest angular changes in entire trajectory:")

    largest = np.argsort(np.abs(changes))[-5:][::-1]

    for i in largest:
        print(
            f"{i} -> {i+1} | "
            f"Radius={radius[i]:.4f} -> {radius[i+1]:.4f} | "
            f"Angle change={changes[i]:.6f}"
        )


def main():
    manifest = pd.read_csv(MANIFEST)

    for participant_id, target in TARGETS.items():
        row = manifest[
            manifest["participant_id"] == participant_id
        ]

        if row.empty:
            print("Participant not found:", participant_id)
            continue

        source = Path(str(row.iloc[0]["source_file"]))

        if not source.is_absolute():
            source = SOURCE_DIR / source

        df = pd.read_csv(source)

        inspect(df, participant_id, target)


if __name__ == "__main__":
    main()
