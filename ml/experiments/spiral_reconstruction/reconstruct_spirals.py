from pathlib import Path
import math
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATA = BASE.parent.parent / "kinematics" / "processed_trajectories"
PLOTS = BASE / "plots"

for group in ["HC", "PD"]:
    (PLOTS / group).mkdir(parents=True, exist_ok=True)

files = sorted(DATA.glob("*_SPIR_R_processed.csv"))

if not files:
    raise FileNotFoundError(f"No original Spiral CSV files found in: {DATA}")

records = {"HC": [], "PD": []}
summary = []

def draw_spiral(ax, x, y, title=None):
    ax.plot(x, y, linewidth=1.0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.invert_yaxis()
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=8)

for file in files:
    df = pd.read_csv(file)

    required = {"x", "y", "label", "participant_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{file.name} is missing columns: {missing}")

    labels = df["label"].dropna().astype(str).unique()
    if len(labels) != 1 or labels[0] not in records:
        raise ValueError(f"Unexpected label in {file.name}: {labels}")

    label = labels[0]
    x = pd.to_numeric(df["x"], errors="coerce")
    y = pd.to_numeric(df["y"], errors="coerce")
    valid = x.notna() & y.notna()

    x = x[valid].to_numpy()
    y = y[valid].to_numpy()

    if len(x) < 2:
        raise ValueError(f"Not enough valid coordinates in {file.name}")

    participant = str(df["participant_id"].dropna().iloc[0])
    records[label].append((participant, x, y))

    fig, ax = plt.subplots(figsize=(5, 5))
    draw_spiral(ax, x, y, participant)
    fig.tight_layout()
    fig.savefig(PLOTS / label / f"{participant}.png", dpi=200,
                bbox_inches="tight")
    plt.close(fig)

    summary.append({
        "participant_id": participant,
        "label": label,
        "source_file": file.name,
        "coordinate_points": len(x),
        "x_min": x.min(),
        "x_max": x.max(),
        "y_min": y.min(),
        "y_max": y.max()
    })

# Create one overview image for each group.
for label, participants in records.items():
    columns = 4
    rows = math.ceil(len(participants) / columns)

    fig, axes = plt.subplots(
        rows, columns,
        figsize=(16, rows * 3.2),
        squeeze=False
    )

    for ax, (participant, x, y) in zip(axes.flat, participants):
        draw_spiral(ax, x, y, participant)

    for ax in axes.flat[len(participants):]:
        ax.axis("off")

    fig.suptitle(
        f"Original Spiral Trajectories - {label} "
        f"({len(participants)} participants)",
        fontsize=16
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(BASE / f"overview_{label}.png",
                dpi=180, bbox_inches="tight")
    plt.close(fig)

summary_df = pd.DataFrame(summary).sort_values("participant_id")
summary_df.to_csv(BASE / "reconstruction_summary.csv", index=False)

print("\nRECONSTRUCTION COMPLETED")
print("-----------------------")
print(f"Total participants: {len(summary_df)}")
print(f"Healthy controls:   {len(records['HC'])}")
print(f"Parkinson's:        {len(records['PD'])}")
print(f"Total plots:        {len(summary_df)}")
print(f"\nOutput folder: {BASE}")
print("\nGenerated files:")
print("- plots/HC/       Individual healthy drawings")
print("- plots/PD/       Individual Parkinson's drawings")
print("- overview_HC.png")
print("- overview_PD.png")
print("- reconstruction_summary.csv")
