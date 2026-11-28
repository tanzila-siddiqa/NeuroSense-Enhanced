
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

from sklearn.calibration import calibration_curve

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[2]

KINEMATIC_DIR = BASE_DIR / "ml" / "kinematics"

MANIFEST_FILE = (
    KINEMATIC_DIR / "splits"
    / "three_task_dataset_manifest.csv"
)

AUGMENTED_DIR = (
    KINEMATIC_DIR / "augmented_spiral_v2"
)

REPORT_ROOT = (
    KINEMATIC_DIR / "reports"
    / "three_task_classical_comparison"
)

MODEL_ROOT = (
    BASE_DIR / "ml" / "models"
    / "three_task_classical_comparison"
)

TASKS = ["spiral", "circle", "meander"]

RANDOM_STATE = 42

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
# 2. OUTPUT DIRECTORIES
# =========================================================

def create_task_directories(task):

    report_dir = REPORT_ROOT / task
    model_dir = MODEL_ROOT / task

    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    return report_dir, model_dir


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
    Extract the same 21 statistical trajectory features
    used in the original Spiral classical comparison.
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

    # Ignore intervals with zero or negative time difference.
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
            speed, np.median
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
            acceleration, np.mean
        ),

        "std_acceleration": safe_stat(
            acceleration, np.std
        ),

        "mean_abs_acceleration": safe_stat(
            np.abs(acceleration), np.mean
        ),

        "mean_jerk": safe_stat(
            jerk, np.mean
        ),

        "std_jerk": safe_stat(
            jerk, np.std
        ),

        "mean_abs_jerk": safe_stat(
            np.abs(jerk), np.mean
        ),

        "max_abs_jerk": safe_stat(
            np.abs(jerk), np.max
        ),

        "pause_fraction": pause_fraction,

        "duplicate_timestamp_count": duplicate_count,

        "invalid_interval_count": invalid_interval_count,
    }

    return features



# =========================================================
# 4. LOAD TASK DATA
# =========================================================

def resolve_file_path(file_path):

    path = Path(str(file_path))

    if not path.is_absolute():
        path = BASE_DIR / path

    if not path.exists():
        raise FileNotFoundError(
            f"Trajectory file not found: {path}"
        )

    return path


def load_task_records(task_manifest):

    records = []

    for _, row in task_manifest.iterrows():

        file_path = resolve_file_path(
            row["file_path"]
        )

        df = pd.read_csv(file_path)

        features = extract_features(df)

        records.append({

            "participant_id": str(row["participant_id"]),

            "label": str(row["label"]).upper(),

            "split": str(row["split"]).lower(),

            "features": features,

            "file_path": str(file_path),

            "data_origin": str(row["data_origin"]),
        })

    return records


# =========================================================
# 5. LOAD SPIRAL TRAINING AUGMENTATIONS
# =========================================================

def load_spiral_augmentations(task_manifest):

    records = []

    if not AUGMENTED_DIR.exists():
        print("[WARNING] Spiral augmentation directory missing.")
        return records

    train_ids = set(
        task_manifest.loc[
            task_manifest["split"].astype(str).str.lower()
            == "train",
            "participant_id"
        ].astype(str)
    )

    for file in sorted(AUGMENTED_DIR.glob("*.csv")):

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

        if (
            parent_id not in train_ids
            or augmentation_split != "train"
        ):
            continue

        label = str(
            df["label"].iloc[0]
        ).upper()

        parent_rows = task_manifest[
            task_manifest["participant_id"].astype(str)
            == parent_id
        ]

        if parent_rows.empty:
            continue

        expected_label = str(
            parent_rows["label"].iloc[0]
        ).upper()

        if label != expected_label:
            raise ValueError(
                f"Augmentation label mismatch: {file.name}"
            )

        features = extract_features(df)

        records.append({

            "participant_id": parent_id,

            "label": label,

            "split": "train",

            "features": features,

            "file_path": str(file),

            "data_origin": "spiral_training_augmentation",
        })

    return records


# =========================================================
# 6. PREPARE FEATURE ARRAYS
# =========================================================

def prepare_arrays(records, feature_columns):

    X = pd.DataFrame(
        [
            record["features"]
            for record in records
        ],
        columns=feature_columns
    )

    labels = [
        record["label"]
        for record in records
    ]

    unexpected = set(labels) - {"HC", "PD"}

    if unexpected:
        raise ValueError(
            f"Unexpected labels: {unexpected}"
        )

    y = np.array(
        [1 if label == "PD" else 0 for label in labels],
        dtype=int
    )

    return X, y


# =========================================================
# 7. BUILD SIX CLASSICAL MODELS
# =========================================================

def build_classical_models():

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
            kernel="rbf",
            C=1,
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
            reg_lambda=2,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    }


# =========================================================
# 8. CONFIDENCE INTERVALS
# =========================================================

def binomial_ci(successes, total, confidence=0.95):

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

    return [float(lower), float(upper)]


# =========================================================
# 9. MODEL EVALUATION
# =========================================================

def evaluate_model(
    model,
    X,
    y,
    split_name,
    model_name,
    report_dir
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

    accuracy = accuracy_score(y, predictions)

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

    # Confusion matrix
    matrix = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual HC", "Actual PD"],
        columns=["Predicted HC", "Predicted PD"]
    )

    safe_name = model_name.replace(" ", "_")

    matrix.to_csv(
        report_dir
        / f"{safe_name}_{split_name}_confusion_matrix.csv"
    )

    # Calibration curve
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

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed fraction of PD participants")
    plt.title(
        f"{model_name} - {split_name} calibration"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        report_dir
        / f"{safe_name}_{split_name}_calibration.png",
        dpi=150
    )

    plt.close()

    return result


# =========================================================
# 10. WEIGHTED VALIDATION SCORING
# =========================================================

def calculate_weighted_score(results_df):

    results_df = results_df.copy()

    results_df["roc_auc"] = pd.to_numeric(
        results_df["roc_auc"],
        errors="coerce"
    ).fillna(0)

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

        + results_df["roc_auc"]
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

    results_df["weighted_score_percentage"] = (
        results_df["weighted_score"] * 100
    )

    return results_df


# =========================================================
# 11. RUN COMPARISON FOR ONE TASK
# =========================================================

def run_task_comparison(task, full_manifest):

    print("\n" + "=" * 65)
    print(f"STARTING {task.upper()} CLASSICAL COMPARISON")
    print("=" * 65)

    report_dir, model_dir = create_task_directories(task)

    task_manifest = full_manifest[
        full_manifest["task"].astype(str).str.lower()
        == task
    ].copy()

    if len(task_manifest) != 58:
        raise ValueError(
            f"{task}: Expected 58 trajectories, "
            f"found {len(task_manifest)}"
        )

    if task_manifest["participant_id"].nunique() != 58:
        raise ValueError(
            f"{task}: Expected 58 unique participants."
        )

    records = load_task_records(task_manifest)

    train_real = [
        r for r in records
        if r["split"] == "train"
    ]

    validation_records = [
        r for r in records
        if r["split"] in ["validation", "val"]
    ]

    test_records = [
        r for r in records
        if r["split"] == "test"
    ]

    if (
        len(train_real) != 41
        or len(validation_records) != 8
        or len(test_records) != 9
    ):
        raise ValueError(
            f"{task}: Unexpected split counts. "
            f"Train={len(train_real)}, "
            f"Validation={len(validation_records)}, "
            f"Test={len(test_records)}"
        )

    # Augmentations are used only for Spiral.
    augmented_records = []

    if task == "spiral":

        augmented_records = load_spiral_augmentations(
            task_manifest
        )

    train_records = train_real + augmented_records

    feature_columns = list(
        train_real[0]["features"].keys()
    )

    X_train, y_train = prepare_arrays(
        train_records,
        feature_columns
    )

    X_val, y_val = prepare_arrays(
        validation_records,
        feature_columns
    )

    X_test, y_test = prepare_arrays(
        test_records,
        feature_columns
    )

    print("\nDATA SUMMARY")

    print(f"Task: {task}")

    print(f"Real training participants: {len(train_real)}")

    print(f"Training augmentations: {len(augmented_records)}")

    print(f"Total training samples: {len(train_records)}")

    print(f"Validation participants: {len(validation_records)}")

    print(f"Test participants: {len(test_records)}")

    print(f"Number of features: {len(feature_columns)}")

    print("\nTraining labels:")
    print(pd.Series(y_train).value_counts().to_dict())

    print("\nValidation labels:")
    print(pd.Series(y_val).value_counts().to_dict())

    print("\nTest labels:")
    print(pd.Series(y_test).value_counts().to_dict())

    # -----------------------------------------------------
    # TRAIN AND VALIDATE SIX MODELS
    # -----------------------------------------------------

    models = build_classical_models()

    validation_results = []
    trained_models = {}

    for model_name, classifier in models.items():

        print("\n" + "-" * 55)
        print(f"TRAINING: {task.upper()} - {model_name}")
        print("-" * 55)

        pipeline = Pipeline([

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
                classifier
            ),
        ])

        pipeline.fit(X_train, y_train)

        trained_models[model_name] = pipeline

        validation_result = evaluate_model(
            pipeline,
            X_val,
            y_val,
            "validation",
            model_name,
            report_dir
        )

        validation_results.append(validation_result)

        print(
            f"Validation accuracy: "
            f"{validation_result['accuracy']:.3f}"
        )

        print(
            f"Balanced accuracy: "
            f"{validation_result['balanced_accuracy']:.3f}"
        )

        print(
            f"Sensitivity: "
            f"{validation_result['sensitivity']:.3f}"
        )

        print(
            f"Specificity: "
            f"{validation_result['specificity']:.3f}"
        )

        print(
            f"ROC-AUC: "
            f"{validation_result['roc_auc']}"
        )

        print(
            f"Brier score: "
            f"{validation_result['brier_score']:.3f}"
        )

    # -----------------------------------------------------
    # RANK MODELS USING VALIDATION ONLY
    # -----------------------------------------------------

    results_df = pd.DataFrame(validation_results)

    results_df = calculate_weighted_score(
        results_df
    )

    results_df = results_df.sort_values(
        by=[
            "weighted_score",
            "balanced_accuracy",
            "brier_score"
        ],
        ascending=[False, False, True]
    ).reset_index(drop=True)

    results_df.insert(
        0,
        "validation_rank",
        range(1, len(results_df) + 1)
    )

    results_df.to_csv(
        report_dir
        / "classical_model_comparison_results.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print(f"{task.upper()} VALIDATION MODEL RANKING")
    print("=" * 65)

    print(
        results_df[
            [
                "validation_rank",
                "model",
                "accuracy",
                "sensitivity",
                "specificity",
                "balanced_accuracy",
                "roc_auc",
                "brier_score",
                "weighted_score_percentage",
            ]
        ].to_string(index=False)
    )

    # -----------------------------------------------------
    # SELECT VALIDATION WINNER
    # -----------------------------------------------------

    winner = results_df.iloc[0]

    best_name = str(winner["model"])

    best_score = float(winner["weighted_score"])

    best_model = trained_models[best_name]

    print("\n" + "=" * 65)
    print(f"{task.upper()} SELECTED MODEL: {best_name}")
    print(f"WEIGHTED VALIDATION SCORE: {best_score * 100:.2f}/100")
    print("=" * 65)

    # Save winner.
    joblib.dump(
        best_model,
        model_dir / "selected_model.joblib"
    )

    # Save feature names.
    with open(
        model_dir / "feature_columns.json",
        "w"
    ) as file:

        json.dump(
            feature_columns,
            file,
            indent=4
        )

    selection = {

        "task": task,

        "selected_model": best_name,

        "model_type": "Classical ML",

        "weighted_score": best_score,

        "weighted_score_percentage": best_score * 100,

        "selection_rule": (
            "Highest weighted validation score across six "
            "classical models. Tie-breakers: higher balanced "
            "accuracy, then lower Brier score."
        ),

        "weights": WEIGHTS,

        "feature_columns": feature_columns,

        "training_participants": len(train_real),

        "training_augmentations": len(augmented_records),

        "validation_participants": len(validation_records),

        "test_participants": len(test_records),

        "circle_and_meander_are_synthetic": (
            task in ["circle", "meander"]
        ),

        "clinical_validity_established": False,
    }

    with open(
        report_dir / "selected_model.json",
        "w"
    ) as file:

        json.dump(
            selection,
            file,
            indent=4
        )

    # -----------------------------------------------------
    # FINAL TEST EVALUATION OF SELECTED MODEL ONLY
    # -----------------------------------------------------

    print(
        f"\n[{task.upper()}] Evaluating selected model on test data..."
    )

    test_result = evaluate_model(
        best_model,
        X_test,
        y_test,
        "test",
        best_name,
        report_dir
    )

    test_result["selected_model"] = best_name

    with open(
        report_dir / "selected_model_test_metrics.json",
        "w"
    ) as file:

        json.dump(
            test_result,
            file,
            indent=4
        )

    print("\nSELECTED MODEL TEST RESULTS")

    for metric in [
        "accuracy",
        "sensitivity",
        "specificity",
        "precision",
        "f1",
        "balanced_accuracy",
        "roc_auc",
        "brier_score",
    ]:

        print(
            f"{metric}: {test_result.get(metric)}"
        )

    print("\nTest confusion matrix:")

    print(
        f"TN: {test_result['tn']} | "
        f"FP: {test_result['fp']}"
    )

    print(
        f"FN: {test_result['fn']} | "
        f"TP: {test_result['tp']}"
    )

    print(f"\nReports saved: {report_dir}")
    print(f"Model saved: {model_dir}")

    return {

        "task": task,

        "selected_model": best_name,

        "weighted_validation_score": best_score,

        "test_accuracy": test_result["accuracy"],

        "test_sensitivity": test_result["sensitivity"],

        "test_specificity": test_result["specificity"],

        "test_balanced_accuracy": (
            test_result["balanced_accuracy"]
        ),

        "test_roc_auc": test_result["roc_auc"],

        "test_brier_score": test_result["brier_score"],
    }


# =========================================================
# 12. MAIN
# =========================================================

def main():

    print("\nTHREE-TASK CLASSICAL MODEL COMPARISON")

    print("Tasks: Spiral, Circle and Meander")

    print("Models: Random Forest, SVM, KNN, Decision Tree,")
    print("        Naive Bayes and XGBoost")

    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(
            f"Three-task manifest not found: {MANIFEST_FILE}"
        )

    manifest = pd.read_csv(MANIFEST_FILE)

    required_columns = {
        "participant_id",
        "label",
        "split",
        "task",
        "file_path",
        "data_origin",
        "file_exists",
    }

    missing = required_columns - set(manifest.columns)

    if missing:
        raise ValueError(
            f"Manifest missing columns: {sorted(missing)}"
        )

    manifest["participant_id"] = (
        manifest["participant_id"].astype(str)
    )

    manifest["task"] = (
        manifest["task"].astype(str).str.lower()
    )

    manifest["split"] = (
        manifest["split"].astype(str).str.lower()
    )

    if not manifest["file_exists"].astype(bool).all():
        raise ValueError(
            "Some files are marked as missing in the manifest."
        )

    summaries = []

    for task in TASKS:

        summary = run_task_comparison(
            task,
            manifest
        )

        summaries.append(summary)

    # Save overall summary.
    summary_df = pd.DataFrame(summaries)

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_df.to_csv(
        REPORT_ROOT / "three_task_classical_summary.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("THREE-TASK CLASSICAL COMPARISON COMPLETED")
    print("=" * 65)

    print(summary_df.to_string(index=False))

    print(f"\nAll reports: {REPORT_ROOT}")
    print(f"All models: {MODEL_ROOT}")


if __name__ == "__main__":
    main()
