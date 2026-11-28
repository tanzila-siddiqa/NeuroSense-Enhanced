from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Reuse the exact feature extraction, split loading,
# preprocessing and model configuration from the comparison script.
from compare_spiral_training import (
    ORIGINAL_DIR,
    load_split_manifest,
    load_original_data,
    build_pipeline,
    probability_pd,
    calculate_metrics,
)

ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = ROOT / "ml" / "experiments" / "spiral_original_only_retraining"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("\n========== SPIRAL ORIGINAL-ONLY RETRAINING ==========\n")

    if not ORIGINAL_DIR.exists():
        raise FileNotFoundError(f"Original trajectory folder not found: {ORIGINAL_DIR}")

    # Load the existing participant-level split.
    split_map = load_split_manifest()

    # Load original trajectories only. No augmented directory is accessed.
    original = load_original_data(split_map)

    train = original[original["split"] == "train"].copy()
    validation = original[original["split"] == "validation"].copy()
    test = original[original["split"] == "test"].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError("Train, validation or test split is empty.")

    excluded = {
        "participant_key",
        "participant_id",
        "label",
        "split",
        "source_file",
    }

    feature_columns = [
        column for column in original.columns
        if column not in excluded
    ]

    X_train = train[feature_columns]
    y_train = train["label"].to_numpy()

    X_validation = validation[feature_columns]
    y_validation = validation["label"].to_numpy()

    X_test = test[feature_columns]
    y_test = test["label"].to_numpy()

    print("Dataset information:")
    print(f"Original training participants: {len(train)}")
    print(f"Validation participants: {len(validation)}")
    print(f"Test participants: {len(test)}")
    print(f"Number of features: {len(feature_columns)}")
    print(f"Training labels: {pd.Series(y_train).value_counts().to_dict()}")

    # Train using original training participants only.
    print("\nTraining original-only Spiral kinematic model...")

    model = build_pipeline()
    model.fit(X_train, y_train)

    # Save the trained model separately.
    model_path = OUTPUT_DIR / "spiral_kinematic_original_only.joblib"
    joblib.dump(model, model_path)

    # Save feature names for future inference consistency.
    with open(OUTPUT_DIR / "feature_columns.json", "w", encoding="utf-8") as f:
        json.dump(feature_columns, f, indent=4)

    results = {}
    prediction_tables = []

    for split_name, X, y, split_data in [
        ("validation", X_validation, y_validation, validation),
        ("test", X_test, y_test, test),
    ]:
        probabilities = probability_pd(model, X)
        metrics = calculate_metrics(y, probabilities)

        results[split_name] = metrics

        predictions = pd.DataFrame({
            "participant_key": split_data["participant_key"].to_numpy(),
            "participant_id": split_data["participant_id"].to_numpy(),
            "split": split_name,
            "actual_label": y,
            "probability_PD": probabilities,
            "predicted_label": (probabilities >= 0.5).astype(int),
        })

        prediction_tables.append(predictions)

    # Save participant-level predictions.
    all_predictions = pd.concat(prediction_tables, ignore_index=True)
    all_predictions.to_csv(
        OUTPUT_DIR / "participant_predictions.csv",
        index=False,
    )

    # Save evaluation metrics.
    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    # Save readable classification reports.
    report = []

    for split_name, X, y in [
        ("VALIDATION", X_validation, y_validation),
        ("TEST", X_test, y_test),
    ]:
        probabilities = probability_pd(model, X)
        binary_predictions = (probabilities >= 0.5).astype(int)

        from sklearn.metrics import classification_report, confusion_matrix

        report.append(f"\n========== {split_name} ==========\n")
        report.append(
            classification_report(
                y,
                binary_predictions,
                labels=[0, 1],
                target_names=["HC", "PD"],
                zero_division=0,
            )
        )
        report.append(
            f"\nConfusion matrix:\n"
            f"{confusion_matrix(y, binary_predictions, labels=[0, 1])}\n"
        )

    (OUTPUT_DIR / "classification_report.txt").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n========== VALIDATION RESULTS ==========")
    for metric, value in results["validation"].items():
        print(f"{metric}: {value}")

    print("\n========== TEST RESULTS ==========")
    for metric, value in results["test"].items():
        print(f"{metric}: {value}")

    print("\nRetraining completed successfully.")
    print(f"Model saved at: {model_path}")
    print(f"All results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
