
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

SOURCE_DIR = ROOT / "ml" / "kinematics" / "processed_trajectories"
EXPERIMENT_DIR = ROOT / "ml" / "experiments" / "spiral_circle_order"

METHOD_A_DIR = EXPERIMENT_DIR / "method_A_fixed_candidate"
METHOD_B_DIR = EXPERIMENT_DIR / "method_B_fixed_candidate"

VALIDATION_FILE = EXPERIMENT_DIR / "fixed_candidate_validation.csv"

OUTPUT_DIR = EXPERIMENT_DIR / "diagnostics"
ORIGINAL_PLOTS = OUTPUT_DIR / "original_spiral_traces"
PROBLEM_PLOTS = OUTPUT_DIR / "remaining_jump_comparisons"

for folder in [OUTPUT_DIR, ORIGINAL_PLOTS, PROBLEM_PLOTS]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def read_xy(path):
    df = pd.read_csv(path)

    required = {"x", "y"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"{path.name} is missing x/y columns. "
            f"Available columns: {list(df.columns)}"
        )

    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)
    return df, x[valid], y[valid]


def find_unique_file(folder, filename):
    matches = list(folder.rglob(filename))

    if len(matches) == 0:
        raise FileNotFoundError(
            f"Could not find {filename} inside {folder}"
        )

    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple copies of {filename} found in {folder}:\n"
            + "\n".join(str(p) for p in matches)
        )

    return matches[0]


def get_jump(x, y):
    steps = np.hypot(np.diff(x), np.diff(y))
    index = int(np.argmax(steps))
    median_step = float(np.median(steps))

    ratio = (
        float(steps[index] / median_step)
        if median_step > 0 else float("inf")
    )

    return index, float(steps[index]), median_step, ratio


# ============================================================
# PART 1: TRACE ALL ORIGINAL SPIRALS
# ============================================================

source_files = sorted(SOURCE_DIR.glob("*_processed.csv"))

if not source_files:
    raise FileNotFoundError(f"No processed spiral CSVs found in {SOURCE_DIR}")

print("\n" + "=" * 65)
print("PART 1: ORIGINAL SPIRAL TRACES")
print("=" * 65)

overview_columns = 5
overview_rows = int(np.ceil(len(source_files) / overview_columns))

fig, axes = plt.subplots(
    overview_rows,
    overview_columns,
    figsize=(18, overview_rows * 3.2)
)

axes = np.array(axes).reshape(-1)

trace_summary = []

for i, source_path in enumerate(source_files):
    _, x, y = read_xy(source_path)

    ax = axes[i]
    ax.plot(x, y, linewidth=0.8)
    ax.scatter(x[0], y[0], s=12, marker="o", label="Start")
    ax.scatter(x[-1], y[-1], s=12, marker="x", label="End")
    ax.set_title(source_path.stem.replace("_processed", ""), fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)

    # Save each original spiral separately.
    single_fig, single_ax = plt.subplots(figsize=(5, 5))
    single_ax.plot(x, y, linewidth=1)
    single_ax.scatter(x[0], y[0], s=25, marker="o", label="Start")
    single_ax.scatter(x[-1], y[-1], s=25, marker="x", label="End")
    single_ax.set_title(source_path.stem.replace("_processed", ""))
    single_ax.set_aspect("equal", adjustable="datalim")
    single_ax.grid(alpha=0.3)
    single_ax.legend()
    single_fig.tight_layout()
    single_fig.savefig(
        ORIGINAL_PLOTS / f"{source_path.stem}.png",
        dpi=150
    )
    plt.close(single_fig)

    trace_summary.append({
        "participant": source_path.stem.replace("_processed", ""),
        "points": len(x),
        "x_min": np.min(x),
        "x_max": np.max(x),
        "y_min": np.min(y),
        "y_max": np.max(y),
    })

for ax in axes[len(source_files):]:
    ax.axis("off")

fig.suptitle("Original Spiral Trajectories — All Available Participants")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "all_original_spiral_traces.png", dpi=180)
plt.close(fig)

pd.DataFrame(trace_summary).to_csv(
    OUTPUT_DIR / "original_spiral_trace_summary.csv",
    index=False
)

print(f"Original spiral files traced: {len(source_files)}")
print(f"Individual plots: {ORIGINAL_PLOTS}")
print(f"Combined overview: {OUTPUT_DIR / 'all_original_spiral_traces.png'}")


# ============================================================
# PART 2: FIND REMAINING LARGE JUMPS
# ============================================================

print("\n" + "=" * 65)
print("PART 2: REMAINING CIRCLE JUMPS")
print("=" * 65)

validation = pd.read_csv(VALIDATION_FILE)

required_validation_columns = {
    "file",
    "A_jump_ratio",
    "B_jump_ratio",
}

missing = required_validation_columns - set(validation.columns)

if missing:
    raise ValueError(
        f"Validation file is missing columns: {missing}"
    )

problem_cases = validation[
    (validation["A_jump_ratio"] > 5)
    | (validation["B_jump_ratio"] > 5)
].copy()

print(f"Cases with A or B jump ratio above 5: {len(problem_cases)}")

if problem_cases.empty:
    print("No cases above the threshold of 5.")
else:
    print(
        problem_cases[
            ["file", "A_jump_ratio", "B_jump_ratio"]
        ].to_string(index=False)
    )


# ============================================================
# PART 3: PLOT ORIGINAL SPIRAL, METHOD A AND METHOD B
# ============================================================

print("\n" + "=" * 65)
print("PART 3: VISUAL COMPARISON OF PROBLEM CASES")
print("=" * 65)

jump_details = []

for _, row in problem_cases.iterrows():

    filename = str(row["file"])
    participant = filename.split("_aug_")[0]

    source_path = SOURCE_DIR / f"{participant}_processed.csv"

    if not source_path.exists():
        print(f"Skipping missing source: {source_path}")
        continue

    method_a_path = find_unique_file(METHOD_A_DIR, filename)
    method_b_path = find_unique_file(METHOD_B_DIR, filename)

    _, sx, sy = read_xy(source_path)
    _, ax, ay = read_xy(method_a_path)
    _, bx, by = read_xy(method_b_path)

    a_index, a_max, a_median, a_ratio = get_jump(ax, ay)
    b_index, b_max, b_median, b_ratio = get_jump(bx, by)

    # Inspect the source spiral around the corresponding jump.
    source_index = min(a_index, b_index)
    source_index = min(source_index, len(sx) - 2)

    radius = np.hypot(sx - np.median(sx), sy - np.median(sy))
    angle = np.unwrap(
        np.arctan2(
            sy - np.median(sy),
            sx - np.median(sx)
        )
    )
    angle_change = np.diff(angle)

    start = max(0, source_index - 4)
    end = min(len(angle_change), source_index + 5)

    print(f"\n{filename}")
    print(f"  Method A: index={a_index}, max step={a_max:.3f}, ratio={a_ratio:.3f}")
    print(f"  Method B: index={b_index}, max step={b_max:.3f}, ratio={b_ratio:.3f}")
    print("  Original spiral around corresponding index:")

    for j in range(start, end):
        print(
            f"    Point {j:4d}: "
            f"radius={radius[j]:9.3f}, "
            f"angle_change={angle_change[j]: .4f}"
        )

    jump_details.append({
        "file": filename,
        "participant": participant,
        "A_jump_index": a_index,
        "A_max_step": a_max,
        "A_median_step": a_median,
        "A_jump_ratio": a_ratio,
        "B_jump_index": b_index,
        "B_max_step": b_max,
        "B_median_step": b_median,
        "B_jump_ratio": b_ratio,
    })

    # Three-panel visual comparison.
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    plots = [
        (axes[0], sx, sy, "Original spiral"),
        (axes[1], ax, ay, "Method A: Augment → Circle"),
        (axes[2], bx, by, "Method B: Circle → Augment"),
    ]

    for plot_ax, x, y, title in plots:
        plot_ax.plot(x, y, linewidth=0.9)
        plot_ax.scatter(x[0], y[0], s=18, marker="o", label="Start")
        plot_ax.scatter(x[-1], y[-1], s=18, marker="x", label="End")
        plot_ax.set_title(title)
        plot_ax.set_aspect("equal", adjustable="datalim")
        plot_ax.grid(alpha=0.25)
        plot_ax.legend()

    fig.suptitle(
        f"{participant} — {filename}\n"
        f"A jump ratio={a_ratio:.2f} | B jump ratio={b_ratio:.2f}"
    )
    fig.tight_layout()

    output_name = filename.replace(".csv", ".png")
    fig.savefig(PROBLEM_PLOTS / output_name, dpi=180)
    plt.close(fig)


# ============================================================
# PART 4: SAVE SUMMARY
# ============================================================

jump_report = pd.DataFrame(jump_details)

jump_report.to_csv(
    OUTPUT_DIR / "remaining_jump_detailed_report.csv",
    index=False
)

print("\n" + "=" * 65)
print("TRACE AND INSPECTION COMPLETED")
print("=" * 65)
print(f"Original spiral plots: {ORIGINAL_PLOTS}")
print(f"Problem comparison plots: {PROBLEM_PLOTS}")
print(f"Detailed report: {OUTPUT_DIR / 'remaining_jump_detailed_report.csv'}")
print(f"Original spiral overview: {OUTPUT_DIR / 'all_original_spiral_traces.png'}")
