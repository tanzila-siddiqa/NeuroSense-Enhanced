
from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.stats import beta

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
)

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


# =========================================================
# 1. PATHS AND CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[2]

KINEMATIC_DIR = BASE_DIR / "ml" / "kinematics"
PROCESSED_DIR = KINEMATIC_DIR / "processed_trajectories"
AUGMENTED_DIR = KINEMATIC_DIR / "augmented_spiral_v2"
SPLIT_FILE = (
    KINEMATIC_DIR / "splits" / "participant_split_manifest.csv"
)

REPORT_DIR = (
    KINEMATIC_DIR / "reports" / "classical_comparison"
)

MODEL_DIR = (
    BASE_DIR / "ml" / "models" / "classical_comparison"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# =========================================================
# 2. WEIGHTED MODEL SELECTION PARAMETERS
# =========================================================

WEIGHTS = {
    "sensitivity": 0.20,
    "specificity": 0.20,
    "balanced_accuracy": 0.15,
    "roc_auc": 0.15,
    "f1": 0.10,
    "brier_score": 0.10,
    "accuracy": 0.05,
    "precision": 0.05,
}

assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9


# =========================================================
# 3. FEATURE EXTRACTION
# =========================================================

def safe_stat(values, function, default=0.0):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return default

    return float(function(values))


def extract_features(df):
    """
    Extract statistical trajectory features from
    X, Y and timestamp.

    The same feature extraction is used for real
    and augmented trajectories.
    """

    required = ["x", "y", "timestamp_ms"]

    for column in required:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    data = df[required].apply(
        pd.to_numeric,
        errors="coerce"
    )

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if len(data) < 3:
        raise ValueError(
            "Trajectory has fewer than 3 valid points."
        )

    x = data["x"].to_numpy(dtype=float)
    y = data["y"].to_numpy(dtype=float)
    t = data["timestamp_ms"].to_numpy(dtype=float)

    # Preserve original trajectory order.
    dt_ms = np.diff(t)
    dx = np.diff(x)
    dy = np.diff(y)

    # Ignore intervals with zero or negative time difference
    # when calculating derivatives.
    valid = dt_ms > 0

    valid_dt = dt_ms[valid] / 1000.0
    valid_dx = dx[valid]
    valid_dy = dy[valid]

    distance = np.sqrt(
        valid_dx ** 2 + valid_dy ** 2
    )

    speed = np.divide(
        distance,
        valid_dt,
        out=np.zeros_like(distance),
        where=valid_dt > 0
    )

    # Calculate acceleration.
    acceleration = np.array([])
    midpoint_time = np.array([])

    if len(speed) >= 2:

        midpoint_time = (
            (t[:-1][valid] + t[1:][valid]) / 2.0
        ) / 1000.0

        midpoint_dt = np.diff(midpoint_time)
        valid_midpoint = midpoint_dt > 0

        acceleration = (
            np.diff(speed)[valid_midpoint]
            / midpoint_dt[valid_midpoint]
        )

    # Calculate jerk.
    jerk = np.array([])

    if len(acceleration) >= 2:

        acceleration_time = (
            midpoint_time[1:][valid_midpoint]
        )

        jerk_dt = np.diff(acceleration_time)
        valid_jerk = jerk_dt > 0

        jerk = (
            np.diff(acceleration)[valid_jerk]
            / jerk_dt[valid_jerk]
        )

    total_duration = max(
        float(np.max(t) - np.min(t)),
        0.0
    )

    path_length = float(np.sum(distance))

    direct_distance = float(
        np.sqrt(
            (x[-1] - x[0]) ** 2
            + (y[-1] - y[0]) ** 2
        )
    )

    straightness = (
        direct_distance / path_length
        if path_length > 0
        else 0.0
    )

    duplicate_count = int(
        np.sum(dt_ms == 0)
    )

    invalid_interval_count = int(
        np.sum(dt_ms <= 0)
    )

    mean_speed = safe_stat(speed, np.mean)
    std_speed = safe_stat(speed, np.std)

    pause_fraction = (
        float(np.mean(speed <= 1e-6))
        if len(speed)
        else 0.0
    )

    features = {

        "duration_ms": total_duration,

        "point_count": len(x),

        "path_length": path_length,

        "direct_distance": direct_distance,

        "straightness": straightness,

        "mean_speed": mean_speed,

        "std_speed": std_speed,

        "median_speed": safe_stat(
            speed,
            np.median
        ),

        "p90_speed": safe_stat(
            speed,
            lambda a: np.percentile(a, 90)
        ),

        "speed_cv": (
            std_speed / mean_speed
            if mean_speed > 0
            else 0.0
        ),

        "mean_acceleration": safe_stat(
            acceleration,
            np.mean
        ),

        "std_acceleration": safe_stat(
            acceleration,
            np.std
        ),

        "mean_abs_acceleration": safe_stat(
            np.abs(acceleration),
            np.mean
        ),

        "mean_jerk": safe_stat(
            jerk,
            np.mean
        ),

        "std_jerk": safe_stat(
            jerk,
            np.std
        ),

        "mean_abs_jerk": safe_stat(
            np.abs(jerk),
            np.mean
        ),

        "max_abs_jerk": safe_stat(
            np.abs(jerk),
            np.max
        ),

        "pause_fraction": pause_fraction,

        "duplicate_timestamp_count": duplicate_count,

        "invalid_interval_count": invalid_interval_count,
    }

    return features


# =========================================================
# 4. LOAD REAL PARTICIPANTS
# =========================================================

def load_real_data(manifest):

    records = []

    files = sorted(
        PROCESSED_DIR.glob("*.csv")
    )

    if not files:
        raise FileNotFoundError(
            f"No processed CSV files found in {PROCESSED_DIR}"
        )

    for file in files:

        df = pd.read_csv(file)

        if "participant_id" not in df.columns:
            raise ValueError(
                f"participant_id missing in {file.name}"
            )

        participant_id = str(
            df["participant_id"].iloc[0]
        )

        matching = manifest[
            manifest["participant_id"].astype(str)
            == participant_id
        ]

        if matching.empty:
            print(
                f"[SKIP] Participant not in manifest: {participant_id}"
            )
            continue

        label = str(
            matching["label"].iloc[0]
        )

        split = str(
            matching["split"].iloc[0]
        ).lower()

        features = extract_features(df)

        features["participant_id"] = participant_id
        features["label"] = label
        features["split"] = split
        features["data_origin"] = "real"

        records.append(features)

    return pd.DataFrame(records)


# =========================================================
# 5. LOAD TRAINING AUGMENTATIONS
# =========================================================

def load_training_augmentations(manifest):

    records = []

    files = sorted(
        AUGMENTED_DIR.glob("*.csv")
    )

    if not files:
        print(
            "[WARNING] No augmentation CSV files found."
        )
        return pd.DataFrame()

    train_ids = set(
        manifest.loc[
            manifest["split"].astype(str).str.lower()
            == "train",
            "participant_id"
        ].astype(str)
    )

    for file in files:

        df = pd.read_csv(file)

        required = [
            "augmentation_parent_id",
            "augmentation_split",
            "label",
        ]

        if not all(
            column in df.columns
            for column in required
        ):
            print(
                f"[SKIP] Missing augmentation metadata: {file.name}"
            )
            continue

        parent_id = str(
            df["augmentation_parent_id"].iloc[0]
        )

        augmentation_split = str(
            df["augmentation_split"].iloc[0]
        ).lower()

        # Only training-parent augmentations are allowed.
        if (
            parent_id not in train_ids
            or augmentation_split != "train"
        ):
            continue

        label = str(
            df["label"].iloc[0]
        )

        parent_row = manifest[
            manifest["participant_id"].astype(str)
            == parent_id
        ]

        if parent_row.empty:
            continue

        expected_label = str(
            parent_row["label"].iloc[0]
        )

        if label != expected_label:
            raise ValueError(
                f"Label mismatch in {file.name}"
            )

        features = extract_features(df)

        features["participant_id"] = parent_id
        features["label"] = label
        features["split"] = "train"
        features["data_origin"] = "synthetic"

        records.append(features)

    return pd.DataFrame(records)


# =========================================================
# 6. DEFINE CLASSICAL MODELS
# =========================================================

def build_models():

    return {

        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),

        "SVM": SVC(
            C=1.0,
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            n_jobs=1,
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=4,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "Naive Bayes": GaussianNB(),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=2,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    }


def make_pipeline(model):

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "classifier",
            model
        ),
    ])


# =========================================================
# 7. 95% CONFIDENCE INTERVAL
# =========================================================

def binomial_ci(
    successes,
    total,
    confidence=0.95
):

    if total == 0:
        return [None, None]

    alpha = 1.0 - confidence

    lower = (
        0.0
        if successes == 0
        else beta.ppf(
            alpha / 2,
            successes,
            total - successes + 1
        )
    )

    upper = (
        1.0
        if successes == total
        else beta.ppf(
            1 - alpha / 2,
            successes + 1,
            total - successes
        )
    )

    return [
        float(lower),
        float(upper)
    ]


# =========================================================
# 8. EVALUATE MODEL
# =========================================================

def evaluate_model(
    model,
    X,
    y,
    split_name,
    model_name
):

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(
        y,
        predictions
    )

    sensitivity = recall_score(
        y,
        predictions,
        zero_division=0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp)
        else 0.0
    )

    precision = precision_score(
        y,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y,
        predictions,
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y,
        predictions
    )

    auc = (
        roc_auc_score(y, probabilities)
        if len(np.unique(y)) == 2
        else np.nan
    )

    brier = brier_score_loss(
        y,
        probabilities
    )

    accuracy_ci = binomial_ci(
        tp + tn,
        len(y)
    )

    sensitivity_ci = binomial_ci(
        tp,
        tp + fn
    )

    specificity_ci = binomial_ci(
        tn,
        tn + fp
    )

    result = {

        "model": model_name,

        "split": split_name,

        "accuracy": float(accuracy),

        "sensitivity": float(sensitivity),

        "specificity": float(specificity),

        "precision": float(precision),

        "f1": float(f1),

        "balanced_accuracy": float(balanced_acc),

        "roc_auc": (
            float(auc)
            if np.isfinite(auc)
            else None
        ),

        "brier_score": float(brier),

        "tn": int(tn),

        "fp": int(fp),

        "fn": int(fn),

        "tp": int(tp),

        "accuracy_ci_lower": accuracy_ci[0],

        "accuracy_ci_upper": accuracy_ci[1],

        "sensitivity_ci_lower": sensitivity_ci[0],

        "sensitivity_ci_upper": sensitivity_ci[1],

        "specificity_ci_lower": specificity_ci[0],

        "specificity_ci_upper": specificity_ci[1],
    }

    # -----------------------------------------------------
    # CONFUSION MATRIX
    # -----------------------------------------------------

    matrix = pd.DataFrame(
        [
            [tn, fp],
            [fn, tp]
        ],
        index=[
            "Actual HC",
            "Actual PD"
        ],
        columns=[
            "Predicted HC",
            "Predicted PD"
        ]
    )

    matrix.to_csv(
        REPORT_DIR
        / f"{model_name.replace(' ', '_')}_{split_name}_confusion_matrix.csv"
    )

    # -----------------------------------------------------
    # CALIBRATION CURVE
    # -----------------------------------------------------

    from sklearn.calibration import calibration_curve

    n_bins = min(
        3,
        max(2, len(y) // 3)
    )

    fraction_positive, mean_predicted = calibration_curve(
        y,
        probabilities,
        n_bins=n_bins,
        strategy="uniform"
    )

    plt.figure(figsize=(6, 5))

    plt.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        label=model_name
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    plt.xlabel(
        "Mean predicted probability"
    )

    plt.ylabel(
        "Observed fraction of PD participants"
    )

    plt.title(
        f"{model_name} - {split_name} calibration"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR
        / f"{model_name.replace(' ', '_')}_{split_name}_calibration.png",
        dpi=150
    )

    plt.close()

    return result


# =========================================================
# 9. CALCULATE WEIGHTED SCORE
# =========================================================

def calculate_weighted_score(results_df):

    # Lower Brier score is better.
    # Convert it into a higher-is-better score.

    results_df["brier_score_score"] = (
        1.0 - results_df["brier_score"]
    )

    results_df["weighted_score"] = (

        results_df["sensitivity"]
        * WEIGHTS["sensitivity"]

        + results_df["specificity"]
        * WEIGHTS["specificity"]

        + results_df["balanced_accuracy"]
        * WEIGHTS["balanced_accuracy"]

        + results_df["roc_auc"].fillna(0)
        * WEIGHTS["roc_auc"]

        + results_df["f1"]
        * WEIGHTS["f1"]

        + results_df["brier_score_score"]
        * WEIGHTS["brier_score"]

        + results_df["accuracy"]
        * WEIGHTS["accuracy"]

        + results_df["precision"]
        * WEIGHTS["precision"]
    )

    # Convert score to percentage.
    results_df["weighted_score_percentage"] = (
        results_df["weighted_score"] * 100
    )

    return results_df


# =========================================================
# 10. MAIN
# =========================================================

def main():

    print(
        "\n[KINEMATIC] Loading participant split..."
    )

    manifest = pd.read_csv(SPLIT_FILE)

    manifest["participant_id"] = (
        manifest["participant_id"].astype(str)
    )

    required_columns = {
        "participant_id",
        "label",
        "split"
    }

    if not required_columns.issubset(
        manifest.columns
    ):
        raise ValueError(
            "Split manifest must contain "
            "participant_id, label and split."
        )

    print(
        "[KINEMATIC] Loading real trajectories..."
    )

    real_data = load_real_data(manifest)

    print(
        "[KINEMATIC] Loading training augmentations..."
    )

    augmented_data = load_training_augmentations(
        manifest
    )

    # -----------------------------------------------------
    # SPLIT DATA
    # -----------------------------------------------------

    train_real = real_data[
        real_data["split"].str.lower() == "train"
    ]

    validation = real_data[
        real_data["split"].str.lower().isin(
            ["validation", "val"]
        )
    ]

    test = real_data[
        real_data["split"].str.lower() == "test"
    ]

    if (
        train_real.empty
        or validation.empty
        or test.empty
    ):
        raise ValueError(
            "Training, validation or test data is empty. "
            "Check the participant split manifest."
        )

    # Augmentations are added only to training.
    train_data = pd.concat(
        [
            train_real,
            augmented_data
        ],
        ignore_index=True
    )

    excluded_columns = [
        "participant_id",
        "label",
        "split",
        "data_origin"
    ]

    feature_columns = [
        column
        for column in train_data.columns
        if column not in excluded_columns
    ]

    X_train = train_data[feature_columns]

    y_train = (
        train_data["label"] == "PD"
    ).astype(int)

    X_val = validation[feature_columns]

    y_val = (
        validation["label"] == "PD"
    ).astype(int)

    X_test = test[feature_columns]

    y_test = (
        test["label"] == "PD"
    ).astype(int)

    # -----------------------------------------------------
    # DATA SUMMARY
    # -----------------------------------------------------

    print(
        "\n========== DATA SUMMARY =========="
    )

    print(
        f"Real training participants: {len(train_real)}"
    )

    print(
        f"Training augmentations: {len(augmented_data)}"
    )

    print(
        f"Total training samples: {len(train_data)}"
    )

    print(
        f"Validation participants: {len(validation)}"
    )

    print(
        f"Test participants: {len(test)}"
    )

    print(
        "\nTraining labels:"
    )

    print(
        y_train.value_counts().rename(
            index={
                0: "HC",
                1: "PD"
            }
        )
    )

    # -----------------------------------------------------
    # TRAIN AND COMPARE MODELS
    # -----------------------------------------------------

    print(
        "\n[KINEMATIC] Comparing classical models..."
    )

    results = []
    trained_models = {}

    for model_name, classifier in build_models().items():

        print(
            f"\nTraining: {model_name}"
        )

        try:

            pipeline = make_pipeline(
                classifier
            )

            pipeline.fit(
                X_train,
                y_train
            )

            trained_models[model_name] = pipeline

            # Validation is used for model selection.
            val_result = evaluate_model(
                pipeline,
                X_val,
                y_val,
                "validation",
                model_name
            )

            results.append(
                val_result
            )

            print(
                f"Validation accuracy: "
                f"{val_result['accuracy']:.3f} | "
                f"Balanced accuracy: "
                f"{val_result['balanced_accuracy']:.3f} | "
                f"Sensitivity: "
                f"{val_result['sensitivity']:.3f} | "
                f"Specificity: "
                f"{val_result['specificity']:.3f} | "
                f"ROC-AUC: "
                f"{val_result['roc_auc']:.3f} | "
                f"Brier: "
                f"{val_result['brier_score']:.3f}"
            )

            joblib.dump(
                pipeline,
                MODEL_DIR
                / f"{model_name.replace(' ', '_')}.joblib"
            )

        except Exception as error:

            print(
                f"[ERROR] {model_name}: {error}"
            )

    if not results:

        raise RuntimeError(
            "All classical models failed."
        )

    # -----------------------------------------------------
    # WEIGHTED AUTOMATIC SELECTION
    # -----------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = calculate_weighted_score(
        results_df
    )

    results_df = results_df.sort_values(
        by=[
            "weighted_score",
            "balanced_accuracy",
            "brier_score"
        ],
        ascending=[
            False,
            False,
            True
        ]
    ).reset_index(drop=True)

    results_df.insert(
        0,
        "validation_rank",
        range(1, len(results_df) + 1)
    )

    # Save full comparison results.
    results_df.to_csv(
        REPORT_DIR
        / "classical_model_comparison_results.csv",
        index=False
    )

    # Select highest weighted validation score.
    best_name = str(
        results_df.iloc[0]["model"]
    )

    best_model = trained_models[best_name]

    best_model_path = (
        MODEL_DIR
        / "best_classical_kinematic_model.joblib"
    )

    joblib.dump(
        best_model,
        best_model_path
    )

    best_score = float(
        results_df.iloc[0]["weighted_score"]
    )

    # -----------------------------------------------------
    # SAVE SELECTION SUMMARY
    # -----------------------------------------------------

    selection_info = {

        "selected_model": best_name,

        "weighted_score": best_score,

        "weighted_score_percentage": (
            best_score * 100
        ),

        "selection_rule": (
            "Highest weighted validation score. "
            "Tie-breakers: higher balanced accuracy, "
            "then lower Brier score."
        ),

        "weights": WEIGHTS,

        "feature_columns": feature_columns,

        "positive_class": "PD",

        "negative_class": "HC",

        "training_participants": len(train_real),

        "training_augmentations": len(augmented_data),

        "validation_participants": len(validation),

        "test_participants": len(test),

        "clinical_validity_established": False,

        "joint_predictive_validity_established": False,
    }

    with open(
        REPORT_DIR
        / "classical_selection_summary.json",
        "w"
    ) as file:

        json.dump(
            selection_info,
            file,
            indent=4
        )

    # -----------------------------------------------------
    # DISPLAY MODEL RANKING
    # -----------------------------------------------------

    print(
        "\n========== WEIGHTED CLASSICAL MODEL RANKING =========="
    )

    print(
        results_df[
            [
                "validation_rank",
                "model",
                "sensitivity",
                "specificity",
                "balanced_accuracy",
                "roc_auc",
                "f1",
                "brier_score",
                "accuracy",
                "precision",
                "weighted_score_percentage"
            ]
        ].to_string(index=False)
    )

    print(
        "\n=========================================="
    )

    print(
        f"SELECTED MODEL: {best_name}"
    )

    print(
        f"WEIGHTED SCORE: {best_score * 100:.2f}/100"
    )

    print(
        "=========================================="
    )

    # -----------------------------------------------------
    # FINAL TEST EVALUATION
    # -----------------------------------------------------

    # Test set is not used for model selection.
    print(
        "\n[KINEMATIC] Evaluating selected model "
        "on untouched test set..."
    )

    test_result = evaluate_model(
        best_model,
        X_test,
        y_test,
        "test",
        best_name
    )

    test_result["selected_model"] = best_name

    with open(
        REPORT_DIR
        / "selected_model_test_metrics.json",
        "w"
    ) as file:

        json.dump(
            test_result,
            file,
            indent=4
        )

    # -----------------------------------------------------
    # DISPLAY TEST RESULTS
    # -----------------------------------------------------

    print(
        "\n========== FINAL TEST RESULTS =========="
    )

    for metric in [
        "accuracy",
        "sensitivity",
        "specificity",
        "precision",
        "f1",
        "balanced_accuracy",
        "roc_auc",
        "brier_score"
    ]:

        print(
            f"{metric}: {test_result[metric]}"
        )

    print(
        "\nTest confusion matrix:"
    )

    print(
        f"TN: {test_result['tn']} | "
        f"FP: {test_result['fp']}"
    )

    print(
        f"FN: {test_result['fn']} | "
        f"TP: {test_result['tp']}"
    )

    print(
        "\n95% confidence intervals:"
    )

    print(
        "Accuracy:",
        test_result["accuracy_ci_lower"],
        "to",
        test_result["accuracy_ci_upper"]
    )

    print(
        "Sensitivity:",
        test_result["sensitivity_ci_lower"],
        "to",
        test_result["sensitivity_ci_upper"]
    )

    print(
        "Specificity:",
        test_result["specificity_ci_lower"],
        "to",
        test_result["specificity_ci_upper"]
    )

    # -----------------------------------------------------
    # COMPLETION
    # -----------------------------------------------------

    print(
        "\n[KINEMATIC] Classical comparison completed."
    )

    print(
        f"Reports: {REPORT_DIR}"
    )

    print(
        f"Models: {MODEL_DIR}"
    )

    print(
        f"Selected model: {best_model_path}"
    )


if __name__ == "__main__":
    main()
