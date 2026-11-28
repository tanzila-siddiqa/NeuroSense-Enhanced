
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed_trajectories"
AUGMENTED_DIR = BASE_DIR / "augmented_spiral_v2"
SPLIT_FILE = BASE_DIR / "splits" / "participant_split_manifest.csv"

MODEL_DIR = BASE_DIR.parent / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_PATH = MODEL_DIR / "spiral_kinematic_model.joblib"
REPORT_PATH = REPORT_DIR / "kinematic_training_metrics.json"

RANDOM_STATE = 42


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(df: pd.DataFrame) -> dict:
    """
    Extract movement features using x, y and timestamp_ms.

    Derivatives are calculated from positions and timestamps
    so that the same feature extraction can be used for
    training and later live predictions.
    """

    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    t = df["timestamp_ms"].to_numpy(dtype=float)

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(t)
    )

    x = x[valid]
    y = y[valid]
    t = t[valid]

    if len(x) < 3:
        raise ValueError("Trajectory has too few valid points.")

    # Calculate time differences in seconds.
    dt_all = np.diff(t) / 1000.0

    dx_all = np.diff(x)
    dy_all = np.diff(y)

    # Ignore invalid time intervals without deleting source rows.
    valid_intervals = (
        np.isfinite(dt_all)
        & (dt_all > 0)
    )

    dt = dt_all[valid_intervals]
    dx = dx_all[valid_intervals]
    dy = dy_all[valid_intervals]

    if len(dt) < 2:
        raise ValueError("Not enough valid time intervals.")

    # Velocity.
    vx = dx / dt
    vy = dy / dt

    speed = np.hypot(vx, vy)

    # Acceleration using interval midpoint timing.
    acceleration_dt = (dt[:-1] + dt[1:]) / 2.0

    ax = np.diff(vx) / acceleration_dt
    ay = np.diff(vy) / acceleration_dt

    acceleration = np.hypot(ax, ay)

    # Jerk.
    if len(ax) >= 2:
        jerk_dt = (
            acceleration_dt[:-1] + acceleration_dt[1:]
        ) / 2.0

        jx = np.diff(ax) / jerk_dt
        jy = np.diff(ay) / jerk_dt

        jerk = np.hypot(jx, jy)
    else:
        jerk = np.array([], dtype=float)

    # Geometric measurements.
    path_length = float(np.sum(np.hypot(dx, dy)))

    duration = float((t[-1] - t[0]) / 1000.0)

    direct_distance = float(
        np.hypot(x[-1] - x[0], y[-1] - y[0])
    )

    # Statistical helpers.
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
        "straightness": (
            direct_distance / path_length
            if path_length > 0 else 0.0
        ),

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

        "speed_cv": (
            std(speed) / mean_speed
            if mean_speed > 0 else 0.0
        ),

        "acceleration_cv": (
            std(acceleration) / mean_acceleration
            if mean_acceleration > 0 else 0.0
        ),

        "jerk_cv": (
            std(jerk) / mean_jerk
            if mean_jerk > 0 else 0.0
        ),

        "pause_fraction": (
            float(np.mean(speed < 5))
            if len(speed) else 0.0
        ),

        "duplicate_timestamp_count": int(
            np.sum(np.diff(t) == 0)
        ),
    }


# --------------------------------------------------
# LOAD REAL PARTICIPANTS
# --------------------------------------------------

def participant_features(path: Path):
    df = pd.read_csv(path)

    features = extract_features(df)

    participant_id = str(df["participant_id"].iloc[0])
    label = str(df["label"].iloc[0]).strip().upper()

    return participant_id, label, features


def load_real_participants():

    rows = []

    for path in sorted(PROCESSED_DIR.glob("*.csv")):

        participant_id, label, features = participant_features(path)

        rows.append({
            "participant_id": participant_id,
            "label": label,
            **features,
        })

    if not rows:
        raise ValueError("No real participant CSV files found.")

    return pd.DataFrame(rows)


# --------------------------------------------------
# LOAD TRAINING AUGMENTATIONS ONLY
# --------------------------------------------------

def load_training_augmentations():

    rows = []

    for path in sorted(AUGMENTED_DIR.glob("*.csv")):

        df = pd.read_csv(path)

        # Identify the original participant.
        participant_id = str(
            df["augmentation_parent_id"].iloc[0]
        )

        label = str(
            df["label"].iloc[0]
        ).strip().upper()

        augmentation_split = str(
            df["augmentation_split"].iloc[0]
        ).strip().lower()

        # Only training augmentations are permitted.
        if augmentation_split != "train":
            continue

        features = extract_features(df)

        rows.append({
            "participant_id": participant_id,
            "label": label,
            **features,
        })

    if not rows:
        raise ValueError("No training augmentations were found.")

    return pd.DataFrame(rows)


# --------------------------------------------------
# TRAINING AND EVALUATION
# --------------------------------------------------

def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("[KINEMATIC] Loading participant split...")

    split = pd.read_csv(SPLIT_FILE)

    split.columns = [
        column.strip().lower()
        for column in split.columns
    ]

    required_columns = {
        "participant_id",
        "label",
        "split",
    }

    if not required_columns.issubset(split.columns):
        raise ValueError(
            f"Split manifest must contain {required_columns}"
        )

    print("[KINEMATIC] Loading real trajectories...")

    real = load_real_participants()

    # Match real participant records with the split manifest.
    real = real.merge(
        split[["participant_id", "split"]],
        on="participant_id",
        how="left",
        validate="one_to_one",
    )

    if real["split"].isna().any():
        raise ValueError(
            "Some real participants have no split assignment."
        )

    # Separate the original participants.
    train_real = real[
        real["split"].str.lower() == "train"
    ].copy()

    validation = real[
        real["split"].str.lower().isin(["validation", "val"])
    ].copy()

    test = real[
        real["split"].str.lower() == "test"
    ].copy()

    if train_real.empty or validation.empty or test.empty:
        raise ValueError(
            "Training, validation or test participant group is empty."
        )

    print("[KINEMATIC] Loading training augmentations...")

    augmented = load_training_augmentations()

    # Keep only augmentations whose parent is in training.
    train_ids = set(train_real["participant_id"])

    augmented = augmented[
        augmented["participant_id"].isin(train_ids)
    ].copy()

    # Check that synthetic labels match their original participants.
    parent_labels = train_real.set_index(
        "participant_id"
    )["label"].to_dict()

    for _, row in augmented.iterrows():

        expected_label = parent_labels[row["participant_id"]]

        if row["label"] != expected_label:
            raise ValueError(
                f"Label mismatch for augmentation of "
                f"{row['participant_id']}"
            )

    if augmented.empty:
        raise ValueError(
            "No training augmentations match training participants."
        )

    # Feature columns only.
    feature_columns = [
        column for column in real.columns
        if column not in {
            "participant_id",
            "label",
            "split",
        }
    ]

    # Training data: original training participants + their augmentations.
    X_train = pd.concat(
        [
            train_real[feature_columns],
            augmented[feature_columns],
        ],
        ignore_index=True,
    )

    y_train = pd.concat(
        [
            train_real["label"],
            augmented["label"],
        ],
        ignore_index=True,
    )

    # Validation and test contain real participants only.
    X_val = validation[feature_columns]
    y_val = validation["label"]

    X_test = test[feature_columns]
    y_test = test["label"]

    print("\n========== DATA SUMMARY ==========")

    print("Real training participants:", len(train_real))
    print("Training augmentations:", len(augmented))
    print("Validation participants:", len(validation))
    print("Test participants:", len(test))

    print("\nTraining class counts:")
    print(y_train.value_counts())

    # --------------------------------------------------
    # CLASSIFIER
    # --------------------------------------------------

    pipeline = Pipeline([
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

    print("\n[KINEMATIC] Training model...")

    pipeline.fit(X_train, y_train)

    # --------------------------------------------------
    # VALIDATION EVALUATION
    # --------------------------------------------------

    val_predictions = pipeline.predict(X_val)

    print("\n========== VALIDATION RESULTS ==========")

    print(
        "Accuracy:",
        accuracy_score(y_val, val_predictions)
    )

    print(
        classification_report(
            y_val,
            val_predictions,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_val, val_predictions))

    # --------------------------------------------------
    # FINAL TEST EVALUATION
    # --------------------------------------------------

    test_predictions = pipeline.predict(X_test)

    print("\n========== TEST RESULTS ==========")

    print(
        "Accuracy:",
        accuracy_score(y_test, test_predictions)
    )

    print(
        classification_report(
            y_test,
            test_predictions,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_test, test_predictions))

    classes = list(pipeline.classes_)

    if "PD" not in classes:
        raise ValueError("PD class is missing from model classes.")

    pd_index = classes.index("PD")

    test_probabilities = pipeline.predict_proba(X_test)[:, pd_index]

    test_binary = (
        y_test.to_numpy() == "PD"
    ).astype(int)

    try:
        test_auc = float(
            roc_auc_score(test_binary, test_probabilities)
        )
    except ValueError:
        test_auc = None

    # --------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------

    model_bundle = {
        "pipeline": pipeline,
        "feature_columns": feature_columns,
        "classes": classes,
        "positive_class": "PD",
        "task": "spiral",
        "version": "1.0",
        "input_features": [
            "x",
            "y",
            "timestamp_ms",
        ],
    }

    joblib.dump(model_bundle, MODEL_PATH)

    # --------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------

    metrics = {
        "train_real_participants": len(train_real),
        "train_augmentations": len(augmented),
        "validation_participants": len(validation),
        "test_participants": len(test),

        "validation_accuracy": float(
            accuracy_score(y_val, val_predictions)
        ),

        "test_accuracy": float(
            accuracy_score(y_test, test_predictions)
        ),

        "test_roc_auc": test_auc,

        "test_confusion_matrix": confusion_matrix(
            y_test,
            test_predictions,
        ).tolist(),

        "feature_columns": feature_columns,
        "classes": classes,

        "note": (
            "Exploratory research model based on a small participant "
            "dataset. Not clinically validated and not intended for "
            "medical diagnosis."
        ),
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("\n========== SAVED FILES ==========")

    print("Model:", MODEL_PATH)
    print("Metrics:", REPORT_PATH)

    print("\n[KINEMATIC] Training complete.")


if __name__ == "__main__":
    main()
