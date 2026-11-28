
import argparse
import csv
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

EXPERIMENT_DIR = (
    BASE_DIR / "experiments" / "image_model_comparison"
)

WEIGHTS = {
    "f1": 0.30,
    "roc_auc": 0.25,
    "recall": 0.20,
    "precision": 0.15,
    "accuracy": 0.10,
}


def calculate_score(metrics):
    return sum(
        metrics[name] * weight
        for name, weight in WEIGHTS.items()
    )


def main():
    parser = argparse.ArgumentParser(
        description="Automatically rank drawing models."
    )

    parser.add_argument(
        "--task",
        choices=["spiral", "circle", "meander"],
        default="spiral"
    )

    args = parser.parse_args()
    task = args.task

    metric_files = sorted(
        EXPERIMENT_DIR.glob(
            f"drawing_{task}_*_metrics.json"
        )
    )

    if not metric_files:
        raise FileNotFoundError(
            f"No metrics files found for {task}."
        )

    results = []

    for file_path in metric_files:
        with open(file_path, "r", encoding="utf-8") as file:
            metrics = json.load(file)

        required = list(WEIGHTS.keys())

        if not all(key in metrics for key in required):
            print(f"Skipping incomplete file: {file_path.name}")
            continue

        if metrics.get("task") != task:
            print(f"Skipping mismatched task: {file_path.name}")
            continue

        values = {
            key: float(metrics[key])
            for key in required
        }

        if any(
            not 0.0 <= value <= 1.0
            for value in values.values()
        ):
            print(f"Skipping invalid metrics: {file_path.name}")
            continue

        result = {
            "architecture": metrics.get(
                "architecture",
                file_path.stem.replace(
                    f"drawing_{task}_", ""
                ).replace("_metrics", "")
            ),
            "weighted_score": calculate_score(values),
            "accuracy": values["accuracy"],
            "precision": values["precision"],
            "recall": values["recall"],
            "f1": values["f1"],
            "roc_auc": values["roc_auc"],
            "loss": metrics.get("loss"),
            "n_test": metrics.get("n_test"),
            "epochs_completed": metrics.get("epochs_completed"),
            "image_size": metrics.get("image_size"),
            "seed": metrics.get("seed"),
        }

        results.append(result)

    if not results:
        raise ValueError("No valid model results available.")

    results.sort(
        key=lambda item: item["weighted_score"],
        reverse=True
    )

    for rank, result in enumerate(results, start=1):
        result["rank"] = rank

    csv_path = (
        EXPERIMENT_DIR
        / f"drawing_{task}_model_ranking.csv"
    )

    json_path = (
        EXPERIMENT_DIR
        / f"drawing_{task}_model_ranking.json"
    )

    fieldnames = [
        "rank",
        "architecture",
        "weighted_score",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "loss",
        "n_test",
        "epochs_completed",
        "image_size",
        "seed",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(results)

    report = {
        "task": task,
        "weights": WEIGHTS,
        "number_of_models": len(results),
        "selection_metric": "weighted_score",
        "note": (
            "Exploratory ranking based on the saved test metrics. "
            "Use validation-based selection and an untouched test "
            "set for final unbiased evaluation."
        ),
        "ranking": results,
        "best_candidate": results[0]["architecture"],
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print(f" {task.upper()} MODEL RANKING")
    print("=" * 65)

    print(
        f"{'Rank':<7}"
        f"{'Architecture':<27}"
        f"{'Score':>12}"
    )

    print("-" * 65)

    for result in results:
        print(
            f"{result['rank']:<7}"
            f"{result['architecture']:<27}"
            f"{result['weighted_score'] * 100:>10.2f}%"
        )

    print("-" * 65)
    print(
        f"\nBest candidate: {results[0]['architecture']}"
    )

    print(f"\nCSV report: {csv_path}")
    print(f"JSON report: {json_path}")

    print("\nRanking completed successfully.")


if __name__ == "__main__":
    main()
