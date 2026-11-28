
from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]

ORIGINAL_DIR = ROOT / "ml" / "kinematics" / "processed_trajectories"
AUGMENTED_DIR = ROOT / "ml" / "kinematics" / "augmented_spiral_v2"
SPLIT_FILE = ROOT / "ml" / "kinematics" / "splits" / "participant_split_manifest.csv"

OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# ---------------------------------------------------------
# EXACT FEATURE EXTRACTION FROM train_kinematic.py
# ---------------------------------------------------------

def extract_features(df: pd.DataFrame) -> dict:
    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    t = df["timestamp_ms"].to_numpy(dtype=float)

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(t)

    x = x[valid]
    y = y[valid]
    t = t[valid]

    if len(x) < 3:
        raise ValueError("Trajectory has too few valid points.")

    dt_all = np.diff(t) / 1000.0
    dx_all = np.diff(x)
    dy_all = np.diff(y)

    valid_intervals = np.isfinite(dt_all) & (dt_all > 0)

    dt = dt_all[valid_intervals]
    dx = dx_all[valid_intervals]
    dy = dy_all[valid_intervals]

    if len(dt) < 2:
        raise ValueError("Not enough valid time intervals.")

    vx = dx / dt
    vy = dy / dt
    speed = np.hypot(vx, vy)

    acceleration_dt = (dt[:-1] + dt[1:]) / 2.0
    ax = np.diff(vx) / acceleration_dt
    ay = np.diff(vy) / acceleration_dt
    acceleration = np.hypot(ax, ay)

    if len(ax) >= 2:
        jerk_dt = (acceleration_dt[:-1] + acceleration_dt[1:]) / 2.0
        jx = np.diff(ax) / jerk_dt
        jy = np.diff(ay) / jerk_dt
        jerk = np.hypot(jx, jy)
    else:
        jerk = np.array([], dtype=float)

    path_length = float(np.sum(np.hypot(dx, dy)))
    duration = float((t[-1] - t[0]) / 1000.0)
    direct_distance = float(np.hypot(x[-1] - x[0], y[-1] - y[0]))

    def mean(values):
        return float(np.mean(values)) if len(values) else 0.0

    def std(values):
        return float(np.std(values)) if len(values) else 0.0

    def median(values):
        return float(np.median(values)) if len(values) else 0.0

    def percentile(values, q):
        return float(np.percentile(values, q)) if len(values) else 0.0

    mean_speed = mean(speed)
    mean_acceleration = mean(acceleration)
    mean_jerk = mean(jerk)

    return {
        "duration_s": duration,
        "point_count": len(x),
        "valid_interval_count": len(dt),
        "path_length": path_length,
        "direct_distance": direct_distance,
        "straightness": direct_distance / path_length if path_length > 0 else 0.0,
        "mean_speed": mean_speed,
        "std_speed": std(speed),
        "median_speed": median(speed),
        "p90_speed": percentile(speed, 90),
        "mean_acceleration": mean_acceleration,
        "std_acceleration": std(acceleration),
        "median_acceleration": median(acceleration),
        "p90_acceleration": percentile(acceleration, 90),
        "mean_jerk": mean_jerk,
        "std_jerk": std(jerk),
        "median_jerk": median(jerk),
        "p90_jerk": percentile(jerk, 90),
        "speed_cv": std(speed) / mean_speed if mean_speed > 0 else 0.0,
        "acceleration_cv": (
            std(acceleration) / mean_acceleration
            if mean_acceleration > 0 else 0.0
        ),
        "jerk_cv": std(jerk) / mean_jerk if mean_jerk > 0 else 0.0,
        "pause_fraction": float(np.mean(speed < 5)) if len(speed) else 0.0,
        "duplicate_timestamp_count": int(np.sum(np.diff(t) == 0)),
    }


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def participant_key(value) -> str:
    """Extract the three-digit participant number."""
    match = re.search(r"(\d{3})", str(value))
    if not match:
        raise ValueError(f"Cannot identify participant number from: {value}")
    return match.group(1)


def label_to_number(value) -> int:
    value = str(value).strip().upper()

    if value in {"PD", "1", "1.0", "PARKINSON", "PARKINSONS"}:
        return 1
    if value in {"HC", "0", "0.0", "HEALTHY", "CONTROL"}:
        return 0

    raise ValueError(f"Unknown label: {value}")


def get_label(df: pd.DataFrame, filename: str) -> int:
    if "label" in df.columns:
        return label_to_number(df["label"].iloc[0])

    name = filename.upper()
    if "_PD_" in name or name.startswith("PD"):
        return 1
    if "_HC_" in name or name.startswith("HC"):
        return 0

    raise ValueError(f"Cannot determine label for {filename}")


def build_pipeline() -> Pipeline:
    # Same preprocessing and Random Forest settings as the existing
    # train_kinematic.py pipeline.
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=400,
            max_depth=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ])


def probability_pd(model, features: pd.DataFrame) -> np.ndarray:
    classes = list(model.named_steps["classifier"].classes_)
    pd_column = classes.index(1)
    return model.predict_proba(features)[:, pd_column]


def calculate_metrics(y_true, probabilities) -> dict:
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "participant_count": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "sensitivity": float(recall_score(y_true, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": (
            float(roc_auc_score(y_true, probabilities))
            if len(np.unique(y_true)) == 2 else None
        ),
        "average_precision": (
            float(average_precision_score(y_true, probabilities))
            if len(np.unique(y_true)) == 2 else None
        ),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


# ---------------------------------------------------------
# LOAD PARTICIPANT SPLIT
# ---------------------------------------------------------

def load_split_manifest() -> dict:
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(f"Missing split manifest: {SPLIT_FILE}")

    manifest = pd.read_csv(SPLIT_FILE, dtype=str)

    participant_col = next(
        (c for c in manifest.columns if "participant" in c.lower()),
        None,
    )
    split_col = next(
        (c for c in manifest.columns if c.lower() == "split"),
        None,
    )

    if participant_col is None or split_col is None:
        raise ValueError(
            "Could not identify participant and split columns in manifest. "
            f"Found columns: {list(manifest.columns)}"
        )

    manifest["participant_key"] = manifest[participant_col].apply(participant_key)
    manifest["split"] = manifest[split_col].str.strip().str.lower()

    if manifest["participant_key"].duplicated().any():
        duplicates = manifest.loc[
            manifest["participant_key"].duplicated(keep=False),
            "participant_key"
        ].tolist()
        raise ValueError(f"Duplicate participants in split manifest: {duplicates}")

    split_map = dict(zip(manifest["participant_key"], manifest["split"]))

    expected = {"train", "validation", "test"}
    if not set(split_map.values()).issubset(expected):
        raise ValueError(f"Unexpected split names: {set(split_map.values())}")

    counts = pd.Series(list(split_map.values())).value_counts().to_dict()
    print("Participant split counts:", counts)

    return split_map


# ---------------------------------------------------------
# LOAD ORIGINAL PARTICIPANTS
# ---------------------------------------------------------

def load_original_data(split_map: dict):
    records = []

    files = sorted(ORIGINAL_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No original CSV files found in {ORIGINAL_DIR}")

    for path in files:
        df = pd.read_csv(path)

        if not {"x", "y", "timestamp_ms"}.issubset(df.columns):
            raise ValueError(f"Required trajectory columns missing in {path.name}")

        if "participant_id" in df.columns:
            participant_value = df["participant_id"].iloc[0]
        else:
            participant_value = path.stem

        key = participant_key(participant_value)

        if key not in split_map:
            raise ValueError(f"Participant {key} is missing from split manifest.")

        label = get_label(df, path.name)
        features = extract_features(df)

        records.append({
            "participant_key": key,
            "participant_id": str(participant_value),
            "label": label,
            "split": split_map[key],
            "source_file": path.name,
            **features,
        })

    data = pd.DataFrame(records)

    if data["participant_key"].duplicated().any():
        duplicates = data.loc[
            data["participant_key"].duplicated(keep=False),
            "participant_key"
        ].tolist()
        raise ValueError(
            "More than one original CSV was found for a participant: "
            f"{duplicates}"
        )

    if set(data["participant_key"]) != set(split_map):
        missing = set(split_map) - set(data["participant_key"])
        extra = set(data["participant_key"]) - set(split_map)
        raise ValueError(f"Original/split mismatch. Missing={missing}, extra={extra}")

    return data


# ---------------------------------------------------------
# LOAD TRAINING AUGMENTATIONS
# ---------------------------------------------------------

def load_augmentation_data(train_participants, original_labels):
    records = []
    files = sorted(AUGMENTED_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError(f"No augmented CSV files found in {AUGMENTED_DIR}")

    for path in files:
        df = pd.read_csv(path)

        required_metadata = {"augmentation_split", "augmentation_parent_id"}
        if not required_metadata.issubset(df.columns):
            raise ValueError(
                f"{path.name} is missing augmentation metadata columns: "
                f"{required_metadata - set(df.columns)}"
            )

        if str(df["augmentation_split"].iloc[0]).strip().lower() != "train":
            continue

        parent = participant_key(df["augmentation_parent_id"].iloc[0])

        if parent not in train_participants:
            raise ValueError(
                f"Data leakage risk: {path.name} belongs to non-training "
                f"participant {parent}"
            )

        label = get_label(df, path.name)

        if label != original_labels[parent]:
            raise ValueError(
                f"Label mismatch in {path.name}: augmentation={label}, "
                f"original={original_labels[parent]}"
            )

        features = extract_features(df)

        records.append({
            "participant_key": parent,
            "label": label,
            "source_file": path.name,
            **features,
        })

    augmented = pd.DataFrame(records)

    if augmented.empty:
        raise ValueError("No valid training augmentations were loaded.")

    counts = augmented["participant_key"].value_counts()

    if set(counts.index) != set(train_participants):
        missing = set(train_participants) - set(counts.index)
        raise ValueError(f"Training participants without augmentations: {missing}")

    if not (counts == 3).all():
        raise ValueError(
            "Expected exactly 3 augmentations per training participant. "
            f"Found counts: {counts.to_dict()}"
        )

    return augmented


# ---------------------------------------------------------
# MAIN EXPERIMENT
# ---------------------------------------------------------

def main():
    print("\n========== SPIRAL ORIGINAL VS AUGMENTED EXPERIMENT ==========\n")

    for folder in [ORIGINAL_DIR, AUGMENTED_DIR]:
        if not folder.exists():
            raise FileNotFoundError(f"Required folder does not exist: {folder}")

    split_map = load_split_manifest()
    original = load_original_data(split_map)

    train = original[original["split"] == "train"].copy()
    validation = original[original["split"] == "validation"].copy()
    test = original[original["split"] == "test"].copy()

    train_participants = set(train["participant_key"])
    original_labels = dict(zip(original["participant_key"], original["label"]))

    augmented = load_augmentation_data(train_participants, original_labels)

    excluded = {"participant_key", "participant_id", "label", "split", "source_file"}
    feature_columns = [c for c in original.columns if c not in excluded]

    if set(feature_columns) != set(augmented.columns) - {
        "participant_key", "label", "source_file"
    }:
        raise ValueError("Original and augmented feature columns do not match.")

    X_train_original = train[feature_columns]
    X_train_augmented = pd.concat(
        [train[feature_columns], augmented[feature_columns]],
        ignore_index=True,
    )

    X_validation = validation[feature_columns]
    y_validation = validation["label"].to_numpy()

    X_test = test[feature_columns]
    y_test = test["label"].to_numpy()

    print("\nDataset sizes:")
    print(f"Original training participants: {len(train)}")
    print(f"Augmented training rows: {len(augmented)}")
    print(f"Validation participants: {len(validation)}")
    print(f"Untouched test participants: {len(test)}")
    print(f"Number of features: {len(feature_columns)}")

    # Condition A: original training data only.
    print("\nTraining Condition A: Original only...")
    model_original = build_pipeline()
    model_original.fit(X_train_original, train["label"])

    # Condition B: original training data + augmentations.
    print("Training Condition B: Original + augmented...")
    model_augmented = build_pipeline()
    model_augmented.fit(
        X_train_augmented,
        np.concatenate([
            train["label"].to_numpy(),
            augmented["label"].to_numpy(),
        ]),
    )

    # Save both models inside this experiment folder only.
    joblib.dump(
        model_original,
        OUTPUT_DIR / "model_original_only.joblib"
    )
    joblib.dump(
        model_augmented,
        OUTPUT_DIR / "model_original_plus_augmented.joblib"
    )

    # Evaluate validation and test sets.
    results = {}
    prediction_tables = []

    for split_name, X, y, split_data in [
        ("validation", X_validation, y_validation, validation),
        ("test", X_test, y_test, test),
    ]:
        for condition, model in [
            ("original_only", model_original),
            ("original_plus_augmented", model_augmented),
        ]:
            probabilities = probability_pd(model, X)
            metrics = calculate_metrics(y, probabilities)

            results[f"{split_name}_{condition}"] = metrics

            table = pd.DataFrame({
                "participant_key": split_data["participant_key"].to_numpy(),
                "participant_id": split_data["participant_id"].to_numpy(),
                "split": split_name,
                "condition": condition,
                "actual_label": y,
                "probability_PD": probabilities,
                "predicted_label": (probabilities >= 0.5).astype(int),
            })

            prediction_tables.append(table)

    predictions = pd.concat(prediction_tables, ignore_index=True)
    predictions.to_csv(OUTPUT_DIR / "participant_predictions.csv", index=False)

    # Matched participant-level probability changes on the test set.
    test_predictions = predictions[predictions["split"] == "test"]

    paired = test_predictions.pivot(
        index=["participant_key", "participant_id", "actual_label"],
        columns="condition",
        values="probability_PD",
    ).reset_index()

    paired["probability_change"] = (
        paired["original_plus_augmented"] - paired["original_only"]
    )

    paired.to_csv(
        OUTPUT_DIR / "paired_test_probability_changes.csv",
        index=False,
    )

    delta = paired["probability_change"]

    results["paired_test_probability_change"] = {
        "participant_count": int(len(paired)),
        "mean_change": float(delta.mean()),
        "median_change": float(delta.median()),
        "mean_absolute_change": float(delta.abs().mean()),
        "minimum_change": float(delta.min()),
        "maximum_change": float(delta.max()),
        "interpretation": (
            "Positive values mean the augmented model assigned a higher "
            "PD probability to that participant. These are probability "
            "changes, not proof of improved or worsened performance."
        ),
    }

    with open(OUTPUT_DIR / "experiment_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    # Human-readable classification reports.
    report_lines = []

    for split_name, X, y in [
        ("VALIDATION", X_validation, y_validation),
        ("TEST", X_test, y_test),
    ]:
        report_lines.append(f"\n========== {split_name} ==========\n")

        for condition, model in [
            ("ORIGINAL ONLY", model_original),
            ("ORIGINAL + AUGMENTED", model_augmented),
        ]:
            probabilities = probability_pd(model, X)
            predictions_binary = (probabilities >= 0.5).astype(int)

            report_lines.append(f"\n--- {condition} ---\n")
            report_lines.append(
                classification_report(
                    y,
                    predictions_binary,
                    labels=[0, 1],
                    target_names=["HC", "PD"],
                    zero_division=0,
                )
            )

            report_lines.append(
                f"Confusion matrix:\n"
                f"{confusion_matrix(y, predictions_binary, labels=[0, 1])}\n"
            )

    (OUTPUT_DIR / "classification_reports.txt").write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("\n========== TEST RESULTS ==========")

    for condition in ["original_only", "original_plus_augmented"]:
        metrics = results[f"test_{condition}"]
        print(f"\n{condition}:")
        for metric in [
            "accuracy",
            "balanced_accuracy",
            "sensitivity",
            "specificity",
            "roc_auc",
            "average_precision",
            "brier_score",
        ]:
            print(f"  {metric}: {metrics[metric]}")

    print("\nPaired test probability changes:")
    print(results["paired_test_probability_change"])

    print("\nExperiment completed.")
    print(f"All outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
