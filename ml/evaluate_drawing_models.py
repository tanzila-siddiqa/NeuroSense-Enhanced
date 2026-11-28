
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    balanced_accuracy_score,
    brier_score_loss,
)

from sklearn.calibration import calibration_curve

from ml import train_drawing_experiment as trainer


# ============================================================
# PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

EXPERIMENT_DIR = (
    BASE_DIR / "experiments" / "image_model_comparison"
)

REPORT_DIR = (
    BASE_DIR / "reports" / "image_model_evaluation"
)

MODELS = [
    "resnet18",
    "vgg16",
    "vgg19",
    "resnet50",
    "mobilenet_v2",
    "inception_resnet_v2",
    "efficientnet_v2_s",
    "convnext_tiny",
]

BATCH_SIZE = 16
BOOTSTRAP_ITERATIONS = 2000
SEED = 42

# Comprehensive scoring weights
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


# ============================================================
# CREATE MODEL ARCHITECTURES
# ============================================================

def create_model(model_name):

    from torchvision import models

    if model_name == "resnet18":

        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)

    elif model_name == "resnet50":

        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)

    elif model_name == "vgg16":

        model = models.vgg16(weights=None)
        model.classifier[6] = nn.Linear(
            model.classifier[6].in_features, 2
        )

    elif model_name == "vgg19":

        model = models.vgg19(weights=None)
        model.classifier[6] = nn.Linear(
            model.classifier[6].in_features, 2
        )

    elif model_name == "mobilenet_v2":

        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, 2
        )

    elif model_name == "efficientnet_v2_s":

        model = models.efficientnet_v2_s(weights=None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, 2
        )

    elif model_name == "convnext_tiny":

        model = models.convnext_tiny(weights=None)
        model.classifier[2] = nn.Linear(
            model.classifier[2].in_features, 2
        )

    elif model_name == "inception_resnet_v2":

        import timm

        model = timm.create_model(
            "inception_resnet_v2",
            pretrained=False,
            num_classes=2,
        )

    else:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    return model


# ============================================================
# LOAD EXISTING TRAINED CHECKPOINT
# ============================================================

def load_model(task, model_name, device):

    model_path = (
        EXPERIMENT_DIR
        / f"drawing_{task}_{model_name}.pt"
    )

    if not model_path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {model_path}"
        )

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )

    model = create_model(model_name)

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    model = model.to(device)
    model.eval()

    return model, checkpoint


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

def get_predictions(model, loader, device):

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs, dim=1
            )[:, 1]

            predictions = torch.argmax(
                outputs, dim=1
            )

            y_true.extend(
                labels.cpu().numpy().tolist()
            )

            y_pred.extend(
                predictions.cpu().numpy().tolist()
            )

            y_prob.extend(
                probabilities.cpu().numpy().tolist()
            )

    return (
        np.asarray(y_true, dtype=int),
        np.asarray(y_pred, dtype=int),
        np.asarray(y_prob, dtype=float),
    )


# ============================================================
# PARTICIPANT-LEVEL BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

def participant_bootstrap_ci(
    y_true,
    y_pred,
    records,
    iterations=BOOTSTRAP_ITERATIONS,
):

    groups = {}

    for index, record in enumerate(records):

        key = (
            record["label"],
            record["participant"],
        )

        groups.setdefault(key, []).append(index)

    healthy_participants = [
        indices
        for (label, participant), indices in groups.items()
        if label == 0
    ]

    pd_participants = [
        indices
        for (label, participant), indices in groups.items()
        if label == 1
    ]

    if not healthy_participants or not pd_participants:
        return {}

    rng = np.random.default_rng(SEED)

    results = {
        "accuracy": [],
        "sensitivity": [],
        "specificity": [],
    }

    for _ in range(iterations):

        sampled_healthy = rng.integers(
            0,
            len(healthy_participants),
            size=len(healthy_participants),
        )

        sampled_pd = rng.integers(
            0,
            len(pd_participants),
            size=len(pd_participants),
        )

        sampled_indices = []

        for index in sampled_healthy:

            sampled_indices.extend(
                healthy_participants[index]
            )

        for index in sampled_pd:

            sampled_indices.extend(
                pd_participants[index]
            )

        true_sample = y_true[sampled_indices]
        pred_sample = y_pred[sampled_indices]

        cm = confusion_matrix(
            true_sample,
            pred_sample,
            labels=[0, 1],
        )

        tn, fp, fn, tp = cm.ravel()

        results["accuracy"].append(
            accuracy_score(
                true_sample,
                pred_sample,
            )
        )

        results["sensitivity"].append(
            tp / (tp + fn)
            if (tp + fn)
            else np.nan
        )

        results["specificity"].append(
            tn / (tn + fp)
            if (tn + fp)
            else np.nan
        )

    intervals = {}

    for name, values in results.items():

        values = np.asarray(
            values,
            dtype=float,
        )

        values = values[
            np.isfinite(values)
        ]

        if len(values):

            intervals[name] = {
                "lower_95": float(
                    np.percentile(values, 2.5)
                ),

                "upper_95": float(
                    np.percentile(values, 97.5)
                ),
            }

    return intervals


# ============================================================
# CALCULATE EVALUATION METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_prob,
    records,
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn)
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp)
        else 0.0
    )

    try:

        roc_auc = roc_auc_score(
            y_true,
            y_prob,
        )

    except ValueError:

        roc_auc = None

    metrics = {

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "sensitivity": float(sensitivity),

        "recall": float(sensitivity),

        "specificity": float(specificity),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "roc_auc": (
            float(roc_auc)
            if roc_auc is not None
            else None
        ),

        "brier_score": float(
            brier_score_loss(
                y_true,
                y_prob,
            )
        ),

        "confusion_matrix": cm.tolist(),

        "n_images": int(len(y_true)),

        "n_participants": int(
            len({
                (
                    record["label"],
                    record["participant"],
                )
                for record in records
            })
        ),
    }

    metrics["confidence_intervals_95"] = (
        participant_bootstrap_ci(
            y_true,
            y_pred,
            records,
        )
    )

    return metrics


# ============================================================
# SAVE INDIVIDUAL PREDICTIONS
# ============================================================

def save_predictions(
    task,
    model_name,
    split_name,
    records,
    y_true,
    y_pred,
    y_prob,
    output_dir,
):

    path = (
        output_dir
        / f"{task}_{model_name}_{split_name}_predictions.csv"
    )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "participant",
            "actual_label",
            "predicted_label",
            "pd_probability",
        ])

        for record, actual, predicted, probability in zip(
            records,
            y_true,
            y_pred,
            y_prob,
        ):

            writer.writerow([
                record["participant"],

                "PD" if actual == 1 else "HC",

                "PD" if predicted == 1 else "HC",

                float(probability),
            ])

    return path


# ============================================================
# SAVE CALIBRATION CURVE
# ============================================================

def save_calibration_plot(
    task,
    model_name,
    validation_data,
    test_data,
    output_dir,
):

    plt.figure(figsize=(7, 6))

    for split_name, y_true, y_prob in [

        (
            "Validation",
            validation_data[0],
            validation_data[1],
        ),

        (
            "Test",
            test_data[0],
            test_data[1],
        ),

    ]:

        fraction_positive, mean_probability = (
            calibration_curve(
                y_true,
                y_prob,
                n_bins=10,
                strategy="uniform",
            )
        )

        plt.plot(
            mean_probability,
            fraction_positive,
            marker="o",
            label=split_name,
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed positive fraction")

    plt.title(
        f"{task.title()} - {model_name} Calibration"
    )

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    path = (
        output_dir
        / f"{task}_{model_name}_calibration.png"
    )

    plt.savefig(
        path,
        dpi=200,
    )

    plt.close()

    return path


# ============================================================
# COMPREHENSIVE WEIGHTED SCORE
# ============================================================

def calculate_weighted_score(metrics):

    return (

        0.20 * metrics["sensitivity"]

        + 0.20 * metrics["specificity"]

        + 0.15 * metrics["balanced_accuracy"]

        + 0.15 * metrics["roc_auc"]

        + 0.10 * metrics["f1"]

        + 0.10 * (1 - metrics["brier_score"])

        + 0.05 * metrics["accuracy"]

        + 0.05 * metrics["precision"]

    )


# ============================================================
# EVALUATE ONE DRAWING TASK
# ============================================================

def evaluate_task(task):

    output_dir = REPORT_DIR / task

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("\n" + "=" * 65)

    print(
        f"{task.upper()} COMPLETE MODEL EVALUATION"
    )

    print("=" * 65)

    print(f"Device: {device}")

    (
        train_records,
        val_records,
        test_records,
        train_participants,
        val_participants,
        test_participants,
    ) = trainer.build_datasets(task)

    print("\nParticipant split reproduced:")

    print(
        f"Train: {len(train_participants)}"
    )

    print(
        f"Validation: {len(val_participants)}"
    )

    print(
        f"Test: {len(test_participants)}"
    )

    ranking = []

    # Evaluate all eight saved architectures
    for model_name in MODELS:

        print("\n" + "-" * 65)

        print(f"Evaluating {model_name}")

        print("-" * 65)

        model, checkpoint = load_model(
            task,
            model_name,
            device,
        )

        image_size = checkpoint["image_size"]

        _, eval_transform = (
            trainer.create_transforms(
                image_size
            )
        )

        val_dataset = trainer.DrawingDataset(
            val_records,
            eval_transform,
        )

        test_dataset = trainer.DrawingDataset(
            test_records,
            eval_transform,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )

        # ----------------------------------------
        # VALIDATION EVALUATION
        # ----------------------------------------

        val_true, val_pred, val_prob = (
            get_predictions(
                model,
                val_loader,
                device,
            )
        )

        val_metrics = calculate_metrics(
            val_true,
            val_pred,
            val_prob,
            val_records,
        )

        # ----------------------------------------
        # TEST EVALUATION
        # ----------------------------------------

        test_true, test_pred, test_prob = (
            get_predictions(
                model,
                test_loader,
                device,
            )
        )

        test_metrics = calculate_metrics(
            test_true,
            test_pred,
            test_prob,
            test_records,
        )

        # ----------------------------------------
        # SAVE PREDICTIONS
        # ----------------------------------------

        save_predictions(
            task,
            model_name,
            "validation",
            val_records,
            val_true,
            val_pred,
            val_prob,
            output_dir,
        )

        save_predictions(
            task,
            model_name,
            "test",
            test_records,
            test_true,
            test_pred,
            test_prob,
            output_dir,
        )

        # ----------------------------------------
        # SAVE CALIBRATION CURVE
        # ----------------------------------------

        save_calibration_plot(
            task,
            model_name,
            (val_true, val_prob),
            (test_true, test_prob),
            output_dir,
        )

        # ----------------------------------------
        # SAVE COMPLETE METRICS
        # ----------------------------------------

        result = {

            "task": task,

            "architecture": model_name,

            "validation": val_metrics,

            "test": test_metrics,

        }

        metrics_path = (
            output_dir
            / f"{task}_{model_name}_complete_metrics.json"
        )

        with open(
            metrics_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                result,
                file,
                indent=4,
            )

        # ----------------------------------------
        # VALIDATION-BASED MODEL SCORE
        # ----------------------------------------

        if val_metrics["roc_auc"] is None:

            raise ValueError(
                f"Validation ROC-AUC unavailable "
                f"for {model_name}."
            )

        score = calculate_weighted_score(
            val_metrics
        )

        ranking.append({

            "architecture": model_name,

            "weighted_validation_score": score,

            **{
                f"validation_{key}": value

                for key, value in val_metrics.items()

                if isinstance(value, (int, float))
            },

        })

        # ----------------------------------------
        # DISPLAY METRICS
        # ----------------------------------------

        print(
            f"Validation accuracy: "
            f"{val_metrics['accuracy']:.4f}"
        )

        print(
            f"Validation sensitivity: "
            f"{val_metrics['sensitivity']:.4f}"
        )

        print(
            f"Validation specificity: "
            f"{val_metrics['specificity']:.4f}"
        )

        print(
            f"Validation balanced accuracy: "
            f"{val_metrics['balanced_accuracy']:.4f}"
        )

        print(
            f"Validation ROC-AUC: "
            f"{val_metrics['roc_auc']:.4f}"
        )

        print(
            f"Validation F1: "
            f"{val_metrics['f1']:.4f}"
        )

        print(
            f"Validation Brier score: "
            f"{val_metrics['brier_score']:.4f}"
        )

        print(
            f"Weighted validation score: "
            f"{score * 100:.2f}%"
        )

        print(
            f"Test accuracy: "
            f"{test_metrics['accuracy']:.4f}"
        )

        print(
            f"Test sensitivity: "
            f"{test_metrics['sensitivity']:.4f}"
        )

        print(
            f"Test specificity: "
            f"{test_metrics['specificity']:.4f}"
        )

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ========================================================
    # RANK MODELS USING VALIDATION SCORES ONLY
    # ========================================================

    ranking.sort(
        key=lambda item: (
            item["weighted_validation_score"],
            item["validation_balanced_accuracy"],
            -item["validation_brier_score"],
        ),
        reverse=True,
    )

    for rank, item in enumerate(
        ranking,
        start=1,
    ):

        item["rank"] = rank

    # ========================================================
    # SAVE CSV RANKING
    # ========================================================

    ranking_path = (
        output_dir
        / f"{task}_validation_model_ranking.csv"
    )

    fieldnames = [

        "rank",

        "architecture",

        "weighted_validation_score",

        "validation_accuracy",

        "validation_sensitivity",

        "validation_specificity",

        "validation_balanced_accuracy",

        "validation_roc_auc",

        "validation_f1",

        "validation_brier_score",

        "validation_precision",

        "validation_n_images",

        "validation_n_participants",

    ]

    with open(
        ranking_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()

        writer.writerows(ranking)

    # ========================================================
    # SAVE JSON RANKING
    # ========================================================

    report = {

        "task": task,

        "selection_basis": (
            "Validation metrics only"
        ),

        "weights": WEIGHTS,

        "number_of_models": len(ranking),

        "ranking": ranking,

        "best_candidate": (
            ranking[0]["architecture"]
        ),

        "important_note": (
            "Models are ranked using validation metrics only. "
            "Test metrics are reported separately. "
            "Participant-level bootstrap confidence intervals "
            "are used to account for participant grouping. "
            "Test results have been inspected during this "
            "experiment and should not be described as an "
            "untouched final evaluation."
        ),

    }

    json_path = (
        output_dir
        / f"{task}_validation_model_ranking.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    # ========================================================
    # DISPLAY FINAL RANKING
    # ========================================================

    print("\n" + "=" * 65)

    print(
        f"{task.upper()} VALIDATION RANKING"
    )

    print("=" * 65)

    for item in ranking:

        print(

            f"{item['rank']}. "

            f"{item['architecture']}: "

            f"{item['weighted_validation_score'] * 100:.2f}%"

        )

    print("\nBest validation candidate:")

    print(
        ranking[0]["architecture"]
    )

    print("\nRanking report:")

    print(ranking_path)

    print("\nJSON report:")

    print(json_path)

    print("\nEvaluation completed successfully.")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "NeuroSense drawing model evaluation"
        )
    )

    parser.add_argument(
        "--task",
        choices=[
            "spiral",
            "circle",
            "meander",
        ],
        required=True,
    )

    args = parser.parse_args()

    evaluate_task(args.task)
