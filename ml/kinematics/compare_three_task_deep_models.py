
"""
NeuroSense: Three-Task Kinematic Deep Learning Comparison

Tasks:
    1. Spiral
    2. Circle
    3. Meander

Architectures:
    1. LSTM
    2. BiLSTM
    3. GRU
    4. 1D-CNN
    5. CNN-LSTM
    6. CNN-BiGRU

Total: 18 independent experiments.

Protocol:
    - Participant-level split verification
    - Training-only StandardScaler fitting
    - AdamW optimizer
    - BCEWithLogitsLoss
    - Early stopping using validation loss
    - Model selection using weighted validation score
    - Test evaluation only for the selected model per task

IMPORTANT:
    This is an exploratory research experiment.
    Circle and meander synthetic provenance is preserved.
"""

import os
import sys
import json
import random
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    balanced_accuracy_score,
    roc_auc_score,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve

import joblib


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "three_task_sequences"

ARRAY_PATH = DATA_DIR / "three_task_sequences.npy"
METADATA_PATH = DATA_DIR / "three_task_metadata.csv"

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "three_task_deep_comparison"
)

MODEL_DIR = (
    PROJECT_ROOT.parent
    / "models"
    / "three_task_deep_comparison"
)

TASKS = ["spiral", "circle", "meander"]

ARCHITECTURES = [
    "LSTM",
    "BiLSTM",
    "GRU",
    "1D-CNN",
    "CNN-LSTM",
    "CNN-BiGRU",
]

SEED = 42

SEQUENCE_LENGTH = 128
INPUT_CHANNELS = 9

BATCH_SIZE = 16
MAX_EPOCHS = 80
PATIENCE = 12

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01

CLASSIFICATION_THRESHOLD = 0.5

HIDDEN_SIZE = 32
DROPOUT = 0.30

DEVICE = torch.device("cpu")

EXPECTED_TASK_COUNTS = {
    "spiral": 58,
    "circle": 58,
    "meander": 58,
}

EXPECTED_SPLIT_COUNTS = {
    "train": 41,
    "validation": 8,
    "test": 9,
}

SCORE_WEIGHTS = {
    "sensitivity": 0.20,
    "specificity": 0.20,
    "balanced_accuracy": 0.15,
    "roc_auc": 0.15,
    "f1_score": 0.10,
    "brier_skill": 0.10,
    "accuracy": 0.05,
    "precision": 0.05,
}

REQUIRED_METADATA_COLUMNS = [
    "participant_id",
    "label",
    "split",
    "task",
    "data_origin",
    "source_file",
]

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.use_deterministic_algorithms(True)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed()

torch.set_num_threads(
    min(4, os.cpu_count() or 1)
)

print("\n" + "=" * 70)
print("NEUROSENSE KINEMATIC DEEP LEARNING COMPARISON")
print("=" * 70)

print("Project directory:", PROJECT_ROOT)
print("Dataset directory:", DATA_DIR)
print("Device:", DEVICE)
print("Python version:", sys.version.split()[0])
print("PyTorch version:", torch.__version__)
print("Random seed:", SEED)

print("\nPlanned experiments:", len(TASKS) * len(ARCHITECTURES))
print("Tasks:", TASKS)
print("Architectures:", ARCHITECTURES)

print("\n[STATUS] Training script execution started.")


# ============================================================
# 3. DATASET VALIDATION
# ============================================================

def validate_dataset():

    print("\n" + "=" * 70)
    print("STEP 1: DATASET VALIDATION")
    print("=" * 70)

    if not ARRAY_PATH.exists():
        raise FileNotFoundError(
            f"Dataset array not found: {ARRAY_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    X = np.load(
        ARRAY_PATH,
        allow_pickle=False
    )

    metadata = pd.read_csv(METADATA_PATH)

    print("Array shape:", X.shape)
    print("Array dtype:", X.dtype)
    print("Metadata shape:", metadata.shape)

    if X.ndim != 3:
        raise ValueError(
            "Expected a 3-dimensional sequence array."
        )

    if X.shape[1] != SEQUENCE_LENGTH:
        raise ValueError(
            f"Expected sequence length {SEQUENCE_LENGTH}, "
            f"received {X.shape[1]}."
        )

    if X.shape[2] != INPUT_CHANNELS:
        raise ValueError(
            f"Expected {INPUT_CHANNELS} channels, "
            f"received {X.shape[2]}."
        )

    if X.shape[0] != len(metadata):
        raise ValueError(
            "Number of sequences does not match "
            "number of metadata records."
        )

    missing_columns = [
        col for col in REQUIRED_METADATA_COLUMNS
        if col not in metadata.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing metadata columns: {missing_columns}"
        )

    if not np.issubdtype(X.dtype, np.number):
        raise TypeError(
            "Sequence array must contain numerical values."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Dataset contains NaN or infinite values."
        )

    if metadata[REQUIRED_METADATA_COLUMNS].isnull().any().any():
        raise ValueError(
            "Required metadata columns contain missing values."
        )

    # Normalize metadata strings.

    metadata = metadata.copy()

    metadata["participant_id"] = (
        metadata["participant_id"].astype(str).str.strip()
    )

    metadata["task"] = (
        metadata["task"].astype(str).str.strip().str.lower()
    )

    metadata["split"] = (
        metadata["split"].astype(str).str.strip().str.lower()
    )

    metadata["data_origin"] = (
        metadata["data_origin"].astype(str).str.strip()
    )

    metadata["source_file"] = (
        metadata["source_file"].astype(str).str.strip()
    )

    # Standardize split names.

    split_mapping = {
        "train": "train",
        "training": "train",
        "val": "validation",
        "valid": "validation",
        "validation": "validation",
        "test": "test",
    }

    metadata["split"] = metadata["split"].map(
        split_mapping
    )

    if metadata["split"].isnull().any():
        raise ValueError(
            "Unknown split values found in metadata."
        )

    # Standardize labels.

    label_mapping = {
        "HC": 0,
        "CONTROL": 0,
        "HEALTHY": 0,
        "PD": 1,
        "PARKINSON": 1,
        "PARKINSON'S": 1,
        "PARKINSONS": 1,
        "PATIENT": 1,
    }

    raw_labels = (
        metadata["label"].astype(str).str.strip().str.upper()
    )

    unknown_labels = set(raw_labels.unique()) - set(
        label_mapping.keys()
    )

    if unknown_labels:
        raise ValueError(
            f"Unknown class labels: {unknown_labels}. "
            "Update label_mapping only after verifying "
            "their meaning."
        )

    metadata["label_binary"] = raw_labels.map(
        label_mapping
    ).astype(int)

    # Verify tasks.

    unknown_tasks = set(metadata["task"].unique()) - set(TASKS)

    if unknown_tasks:
        raise ValueError(
            f"Unexpected drawing tasks: {unknown_tasks}"
        )

    for task in TASKS:

        task_data = metadata[
            metadata["task"] == task
        ]

        if len(task_data) != EXPECTED_TASK_COUNTS[task]:
            raise ValueError(
                f"{task}: expected "
                f"{EXPECTED_TASK_COUNTS[task]} samples, "
                f"found {len(task_data)}."
            )

        split_counts = task_data["split"].value_counts()

        for split, expected_count in EXPECTED_SPLIT_COUNTS.items():

            actual_count = int(
                split_counts.get(split, 0)
            )

            if actual_count != expected_count:
                raise ValueError(
                    f"{task}: expected {expected_count} "
                    f"{split} samples, found {actual_count}."
                )

    if metadata["participant_id"].nunique() != 58:
        raise ValueError(
            "Expected 58 unique participants. "
            "Please inspect participant_id metadata."
        )

    print("\nDataset distribution:")

    print(
        metadata.groupby(
            ["task", "split"]
        ).size().unstack(fill_value=0)
    )

    print(
        "\nUnique participants:",
        metadata["participant_id"].nunique()
    )

    print("\nClass distribution:")

    print(
        metadata.groupby(
            ["task", "split", "label_binary"]
        ).size()
    )

    print("\nData origin distribution:")

    print(
        metadata.groupby(
            ["task", "data_origin"]
        ).size()
    )

    # Save provenance report.

    provenance = (
        metadata.groupby(
            ["task", "data_origin"]
        )
        .size()
        .reset_index(name="sample_count")
    )

    provenance.to_csv(
        REPORT_DIR / "data_provenance_summary.csv",
        index=False
    )

    print("\n[PASS] Dataset structure validated.")

    return X.astype(np.float32), metadata


# ============================================================
# 4. PARTICIPANT-LEVEL LEAKAGE CHECK
# ============================================================

def check_participant_leakage(metadata):

    print("\n" + "=" * 70)
    print("STEP 2: PARTICIPANT-LEVEL LEAKAGE CHECK")
    print("=" * 70)

    participant_splits = (
        metadata.groupby("participant_id")["split"]
        .nunique()
    )

    leaked_participants = participant_splits[
        participant_splits > 1
    ]

    if len(leaked_participants) > 0:

        raise ValueError(
            "PARTICIPANT LEAKAGE DETECTED.\n"
            f"Participants appearing in multiple splits: "
            f"{leaked_participants.index.tolist()}"
        )

    print(
        "[PASS] No participant occurs in multiple splits."
    )

    print(
        "[INFO] Participants may occur across different "
        "drawing tasks, but retain the same assigned split."
    )


# ============================================================
# 5. DEEP LEARNING ARCHITECTURES
# ============================================================

class KinematicClassifier(nn.Module):

    def __init__(
        self,
        architecture,
        input_channels=INPUT_CHANNELS,
        hidden_size=HIDDEN_SIZE,
        dropout=DROPOUT
    ):

        super().__init__()

        self.architecture = architecture

        if architecture == "LSTM":

            self.encoder = nn.LSTM(
                input_size=input_channels,
                hidden_size=hidden_size,
                batch_first=True
            )

            output_size = hidden_size

        elif architecture == "BiLSTM":

            self.encoder = nn.LSTM(
                input_size=input_channels,
                hidden_size=hidden_size,
                batch_first=True,
                bidirectional=True
            )

            output_size = hidden_size * 2

        elif architecture == "GRU":

            self.encoder = nn.GRU(
                input_size=input_channels,
                hidden_size=hidden_size,
                batch_first=True
            )

            output_size = hidden_size

        elif architecture == "1D-CNN":

            self.encoder = nn.Sequential(

                nn.Conv1d(
                    input_channels,
                    32,
                    kernel_size=5,
                    padding=2
                ),

                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.MaxPool1d(2),

                nn.Conv1d(
                    32,
                    64,
                    kernel_size=3,
                    padding=1
                ),

                nn.BatchNorm1d(64),
                nn.ReLU(),

                nn.AdaptiveAvgPool1d(1),
                nn.Flatten()
            )

            output_size = 64

        elif architecture in ["CNN-LSTM", "CNN-BiGRU"]:

            self.cnn = nn.Sequential(

                nn.Conv1d(
                    input_channels,
                    32,
                    kernel_size=5,
                    padding=2
                ),

                nn.ReLU(),
                nn.MaxPool1d(2),

                nn.Conv1d(
                    32,
                    64,
                    kernel_size=3,
                    padding=1
                ),

                nn.ReLU()
            )

            if architecture == "CNN-LSTM":

                self.rnn = nn.LSTM(
                    input_size=64,
                    hidden_size=hidden_size,
                    batch_first=True
                )

                output_size = hidden_size

            else:

                self.rnn = nn.GRU(
                    input_size=64,
                    hidden_size=hidden_size,
                    batch_first=True,
                    bidirectional=True
                )

                output_size = hidden_size * 2

        else:

            raise ValueError(
                f"Unknown architecture: {architecture}"
            )

        self.classifier = nn.Sequential(

            nn.Dropout(dropout),

            nn.Linear(
                output_size,
                16
            ),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(16, 1)
        )

    
    def forward(self, x):

        # Input shape: [batch, sequence_length, channels]

        if self.architecture in [
            "LSTM",
            "BiLSTM",
            "GRU"
        ]:

            # Get the encoder output and hidden state.
            _, state = self.encoder(x)

            # LSTM returns (hidden_state, cell_state).
            # GRU returns only hidden_state.
            hidden = (
                state[0]
                if isinstance(state, tuple)
                else state
            )

            if self.architecture == "BiLSTM":

                # Combine forward and backward hidden states.
                features = torch.cat(
                    [hidden[-2], hidden[-1]],
                    dim=1
                )

            else:

                features = hidden[-1]

        elif self.architecture == "1D-CNN":

            features = self.encoder(
                x.transpose(1, 2)
            )

        else:

            # CNN feature extraction.
            features = self.cnn(
                x.transpose(1, 2)
            )

            features = features.transpose(1, 2)

            # Recurrent feature extraction.
            _, state = self.rnn(features)

            hidden = (
                state[0]
                if isinstance(state, tuple)
                else state
            )

            if self.architecture == "CNN-BiGRU":

                features = torch.cat(
                    [hidden[-2], hidden[-1]],
                    dim=1
                )

            else:

                features = hidden[-1]

        # Binary classification.
        logits = self.classifier(features)

        return logits.squeeze(-1)

# ============================================================
# 6. METRICS
# ============================================================

def calculate_metrics(y_true, probabilities):

    y_true = np.asarray(y_true).astype(int)

    probabilities = np.asarray(
        probabilities
    ).astype(float)

    predictions = (
        probabilities >= CLASSIFICATION_THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0 else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0.0
    )

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_true,
        predictions
    )

    if len(np.unique(y_true)) == 2:

        auc = roc_auc_score(
            y_true,
            probabilities
        )

    else:

        auc = float("nan")

    brier = brier_score_loss(
        y_true,
        probabilities
    )

    brier_skill = 1.0 - brier

    metrics = {

        "accuracy": float(accuracy),

        "precision": float(precision),

        "sensitivity": float(sensitivity),

        "specificity": float(specificity),

        "balanced_accuracy": float(balanced_acc),

        "roc_auc": float(auc),

        "f1_score": float(f1),

        "brier_score": float(brier),

        "brier_skill": float(brier_skill),

        "true_negative": int(tn),

        "false_positive": int(fp),

        "false_negative": int(fn),

        "true_positive": int(tp),
    }

    if np.isfinite(auc):

        weighted_score = sum(
            SCORE_WEIGHTS[key] * metrics[key]
            for key in SCORE_WEIGHTS
        )

    else:

        weighted_score = float("nan")

    metrics["weighted_validation_score"] = float(
        weighted_score
    )

    return metrics, predictions


# ============================================================
# 7. DATA PREPARATION
# ============================================================

def prepare_task_data(X, metadata, task):

    print("\nPreparing task:", task.upper())

    task_indices = metadata.index[
        metadata["task"] == task
    ].to_numpy()

    task_metadata = metadata.loc[
        task_indices
    ].reset_index(drop=True)

    task_X = X[task_indices]

    task_y = task_metadata[
        "label_binary"
    ].to_numpy(dtype=np.float32)

    split_indices = {}

    for split in [
        "train",
        "validation",
        "test"
    ]:

        split_indices[split] = np.where(
            task_metadata["split"].to_numpy() == split
        )[0]

        if len(split_indices[split]) == 0:

            raise ValueError(
                f"{task}: empty {split} split."
            )

        split_labels = task_y[
            split_indices[split]
        ]

        if len(np.unique(split_labels)) != 2:

            raise ValueError(
                f"{task}: {split} split must contain "
                "both HC and PD classes."
            )

    train_idx = split_indices["train"]
    val_idx = split_indices["validation"]
    test_idx = split_indices["test"]

    # Fit scaler exclusively on training data.

    scaler = StandardScaler()

    train_flat = task_X[
        train_idx
    ].reshape(-1, INPUT_CHANNELS)

    scaler.fit(train_flat)

    def transform_sequences(indices):

        raw = task_X[indices]

        n, seq_len, channels = raw.shape

        transformed = scaler.transform(
            raw.reshape(-1, channels)
        )

        return transformed.reshape(
            n,
            seq_len,
            channels
        ).astype(np.float32)

    X_train = transform_sequences(train_idx)
    X_val = transform_sequences(val_idx)
    X_test = transform_sequences(test_idx)

    y_train = task_y[train_idx]
    y_val = task_y[val_idx]
    y_test = task_y[test_idx]

    # Save task scaler.

    task_model_dir = MODEL_DIR / task

    task_model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        scaler,
        task_model_dir / "sequence_scaler.joblib"
    )

    print("Training samples:", len(y_train))
    print("Validation samples:", len(y_val))
    print("Test samples:", len(y_test))

    print(
        "Training class counts:",
        np.bincount(y_train.astype(int)).tolist()
    )

    print(
        "Validation class counts:",
        np.bincount(y_val.astype(int)).tolist()
    )

    print(
        "Test class counts:",
        np.bincount(y_test.astype(int)).tolist()
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "task_metadata": task_metadata,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "scaler": scaler,
        "task_model_dir": task_model_dir,
    }


# ============================================================
# 8. TENSOR AND DATA LOADER UTILITIES
# ============================================================

def make_loader(X, y, shuffle=False):

    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32)
    )

    generator = torch.Generator()

    generator.manual_seed(SEED)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator,
        num_workers=0
    )


def evaluate_loss(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_probabilities = []
    all_labels = []

    with torch.no_grad():

        for batch_X, batch_y in loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            logits = model(batch_X)

            loss = criterion(
                logits,
                batch_y
            )

            probabilities = torch.sigmoid(
                logits
            )

            total_loss += (
                loss.item() * len(batch_y)
            )

            total_samples += len(batch_y)

            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

            all_labels.extend(
                batch_y.cpu().numpy().tolist()
            )

    average_loss = (
        total_loss / total_samples
    )

    return (
        average_loss,
        np.asarray(all_labels),
        np.asarray(all_probabilities)
    )


# ============================================================
# 9. TRAIN ONE MODEL
# ============================================================

def train_one_model(
    task,
    architecture,
    data
):

    set_seed(SEED)

    print("\n" + "-" * 70)

    print(
        f"TRAINING: {task.upper()} | {architecture}"
    )

    print("-" * 70)

    X_train = data["X_train"]
    X_val = data["X_val"]

    y_train = data["y_train"]
    y_val = data["y_val"]

    train_loader = make_loader(
        X_train,
        y_train,
        shuffle=True
    )

    val_loader = make_loader(
        X_val,
        y_val,
        shuffle=False
    )

    # Class imbalance handling.

    negative_count = int(
        np.sum(y_train == 0)
    )

    positive_count = int(
        np.sum(y_train == 1)
    )

    if positive_count == 0:
        raise ValueError("Training set has no positive samples.")

    pos_weight = torch.tensor(
        [negative_count / positive_count],
        dtype=torch.float32,
        device=DEVICE
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    model = KinematicClassifier(
        architecture=architecture
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    checkpoint_path = (
        data["task_model_dir"]
        / f"{architecture.replace('-', '_')}_best.pt"
    )

    history = []

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        running_loss = 0.0
        sample_count = 0

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            logits = model(batch_X)

            loss = criterion(
                logits,
                batch_y
            )

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item() * len(batch_y)
            )

            sample_count += len(batch_y)

        train_loss = (
            running_loss / sample_count
        )

        val_loss, val_labels, val_probs = evaluate_loss(
            model,
            val_loader,
            criterion
        )

        history.append({

            "task": task,

            "architecture": architecture,

            "epoch": epoch,

            "train_loss": train_loss,

            "validation_loss": val_loss
        })

        print(
            f"[{task.upper()} | {architecture}] "
            f"Epoch {epoch:02d}/{MAX_EPOCHS} "
            f"| Train Loss: {train_loss:.5f} "
            f"| Val Loss: {val_loss:.5f}"
        )

        # Save checkpoint with lowest validation loss.

        if val_loss < best_val_loss - 1e-5:

            best_val_loss = val_loss
            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:

            print(
                f"[EARLY STOPPING] {architecture} "
                f"stopped at epoch {epoch}."
            )

            break

    if best_epoch == 0:
        raise RuntimeError(
            f"No valid checkpoint generated for "
            f"{task} / {architecture}."
        )

    # Reload the best validation-loss checkpoint.

    try:

        state_dict = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True
        )

    except TypeError:

        state_dict = torch.load(
            checkpoint_path,
            map_location=DEVICE
        )

    model.load_state_dict(state_dict)

    best_val_loss, val_labels, val_probs = evaluate_loss(
        model,
        val_loader,
        criterion
    )

    validation_metrics, _ = calculate_metrics(
        val_labels,
        val_probs
    )

    validation_metrics.update({

        "task": task,

        "architecture": architecture,

        "best_epoch": best_epoch,

        "best_validation_loss": best_val_loss,

        "checkpoint": str(checkpoint_path)
    })

    # Save training history.

    history_df = pd.DataFrame(history)

    history_path = (
        REPORT_DIR
        / f"{task}_{architecture.replace('-', '_')}_history.csv"
    )

    history_df.to_csv(
        history_path,
        index=False
    )

    # Save architecture configuration.

    config = {

        "task": task,

        "architecture": architecture,

        "sequence_length": SEQUENCE_LENGTH,

        "input_channels": INPUT_CHANNELS,

        "hidden_size": HIDDEN_SIZE,

        "dropout": DROPOUT,

        "seed": SEED,

        "best_epoch": best_epoch,

        "best_validation_loss": best_val_loss,

        "checkpoint": str(checkpoint_path)
    }

    with open(
        data["task_model_dir"]
        / f"{architecture.replace('-', '_')}_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            config,
            file,
            indent=4
        )

    print(
        f"[COMPLETED] {task.upper()} | {architecture} "
        f"| Best epoch: {best_epoch} "
        f"| Validation score: "
        f"{validation_metrics['weighted_validation_score']:.4f}"
    )

    return validation_metrics


# ============================================================
# 10. TRAIN ALL SIX ARCHITECTURES FOR ONE TASK
# ============================================================

def run_task_experiments(task, X, metadata):

    print("\n\n" + "=" * 70)

    print(
        f"STARTING TASK: {task.upper()}"
    )

    print("=" * 70)

    data = prepare_task_data(
        X,
        metadata,
        task
    )

    results = []

    for architecture in ARCHITECTURES:

        result = train_one_model(
            task,
            architecture,
            data
        )

        results.append(result)

    ranking = pd.DataFrame(results)

    ranking = ranking.sort_values(
        by=[
            "weighted_validation_score",
            "best_validation_loss"
        ],
        ascending=[
            False,
            True
        ]
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "validation_rank",
        np.arange(1, len(ranking) + 1)
    )

    ranking_path = (
        REPORT_DIR
        / f"{task}_validation_ranking.csv"
    )

    ranking.to_csv(
        ranking_path,
        index=False
    )

    print("\nVALIDATION RANKING:", task.upper())

    print(
        ranking[
            [
                "validation_rank",
                "architecture",
                "accuracy",
                "sensitivity",
                "specificity",
                "roc_auc",
                "f1_score",
                "weighted_validation_score"
            ]
        ].to_string(index=False)
    )

    selected_row = ranking.iloc[0]

    selected_architecture = (
        selected_row["architecture"]
    )

    print(
        f"\n[SELECTED] {task.upper()}: "
        f"{selected_architecture}"
    )

    # Save selected model information.

    selected_info = {

        "task": task,

        "selected_architecture": selected_architecture,

        "selection_method": "Highest weighted validation score",

        "weighted_validation_score": float(
            selected_row["weighted_validation_score"]
        ),

        "validation_loss": float(
            selected_row["best_validation_loss"]
        ),

        "best_epoch": int(
            selected_row["best_epoch"]
        ),

        "selection_threshold": CLASSIFICATION_THRESHOLD,

        "seed": SEED,

        "test_evaluated": False
    }

    with open(
        data["task_model_dir"] / "selected_model.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            selected_info,
            file,
            indent=4
        )

    return ranking, selected_architecture, data


# ============================================================
# 11. FINAL TEST EVALUATION
# ============================================================

def evaluate_selected_model(
    task,
    architecture,
    data
):

    print("\n" + "=" * 70)

    print(
        f"FINAL TEST EVALUATION: {task.upper()} | {architecture}"
    )

    print("=" * 70)

    model = KinematicClassifier(
        architecture=architecture
    ).to(DEVICE)

    checkpoint_path = (
        data["task_model_dir"]
        / f"{architecture.replace('-', '_')}_best.pt"
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Selected checkpoint missing: {checkpoint_path}"
        )

    try:

        state_dict = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True
        )

    except TypeError:

        state_dict = torch.load(
            checkpoint_path,
            map_location=DEVICE
        )

    model.load_state_dict(state_dict)

    test_loader = make_loader(
        data["X_test"],
        data["y_test"],
        shuffle=False
    )

    negative_count = int(
        np.sum(data["y_train"] == 0)
    )

    positive_count = int(
        np.sum(data["y_train"] == 1)
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [negative_count / positive_count],
            dtype=torch.float32
        )
    )

    test_loss, y_true, probabilities = evaluate_loss(
        model,
        test_loader,
        criterion
    )

    metrics, predictions = calculate_metrics(
        y_true,
        probabilities
    )

    metrics.update({

        "task": task,

        "selected_architecture": architecture,

        "test_loss": float(test_loss),

        "test_sample_count": len(y_true),

        "evaluation_split": "test"
    })

    print("\nFINAL TEST RESULTS")

    for key, value in metrics.items():

        print(f"{key}: {value}")

    # Save test metrics.

    test_results_path = (
        REPORT_DIR
        / f"{task}_selected_model_test_metrics.csv"
    )

    pd.DataFrame([metrics]).to_csv(
        test_results_path,
        index=False
    )

    # Save test predictions.

    prediction_df = pd.DataFrame({

        "true_label": y_true.astype(int),

        "predicted_label": predictions.astype(int),

        "predicted_probability": probabilities,

        "threshold": CLASSIFICATION_THRESHOLD
    })

    prediction_df.to_csv(
        REPORT_DIR
        / f"{task}_selected_model_test_predictions.csv",
        index=False
    )

    # Confusion matrix.

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual_HC", "Actual_PD"],
        columns=["Predicted_HC", "Predicted_PD"]
    )

    cm_df.to_csv(
        REPORT_DIR
        / f"{task}_test_confusion_matrix.csv"
    )

    plt.figure(figsize=(6, 5))

    plt.imshow(cm, interpolation="nearest")

    plt.title(
        f"{task.title()} - Selected Model Confusion Matrix"
    )

    plt.colorbar()

    plt.xticks(
        [0, 1],
        ["HC", "PD"]
    )

    plt.yticks(
        [0, 1],
        ["HC", "PD"]
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    for i in range(2):

        for j in range(2):

            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="black"
            )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR
        / f"{task}_test_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # Calibration plot.

    fraction_positive, mean_probability = calibration_curve(
        y_true,
        probabilities,
        n_bins=min(5, len(y_true)),
        strategy="quantile"
    )

    plt.figure(figsize=(6, 5))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    plt.plot(
        mean_probability,
        fraction_positive,
        marker="o",
        label="Selected model"
    )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Positive Fraction")

    plt.title(
        f"{task.title()} - Test Calibration Plot"
    )

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR
        / f"{task}_test_calibration.png",
        dpi=300
    )

    plt.close()

    # Update selected model JSON.

    selected_json_path = (
        data["task_model_dir"] / "selected_model.json"
    )

    with open(
        selected_json_path,
        "r",
        encoding="utf-8"
    ) as file:

        selected_info = json.load(file)

    selected_info["test_evaluated"] = True

    selected_info["test_metrics"] = metrics

    with open(
        selected_json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            selected_info,
            file,
            indent=4
        )

    print(
        f"\n[COMPLETED] Final test evaluation: {task.upper()}"
    )

    return metrics


# ============================================================
# 12. MAIN EXPERIMENT
# ============================================================

def main():

    experiment_start = datetime.now()

    # Load and validate.

    X, metadata = validate_dataset()

    # Leakage check before training.

    check_participant_leakage(metadata)

    all_validation_rankings = []
    selected_models = {}
    selected_test_results = []

    completed_experiments = 0

    # Train independently for each drawing task.

    for task in TASKS:

        ranking, selected_architecture, data = (
            run_task_experiments(
                task,
                X,
                metadata
            )
        )

        all_validation_rankings.append(ranking)

        selected_models[task] = selected_architecture

        completed_experiments += len(ARCHITECTURES)

        print(
            f"\n[PROGRESS] "
            f"{completed_experiments}/18 training experiments completed."
        )

        # Test only the selected model.

        test_metrics = evaluate_selected_model(
            task,
            selected_architecture,
            data
        )

        selected_test_results.append(test_metrics)

    # ========================================================
    # 13. COMBINED VALIDATION RESULTS
    # ========================================================

    combined_ranking = pd.concat(
        all_validation_rankings,
        ignore_index=True
    )

    combined_ranking.to_csv(
        REPORT_DIR
        / "combined_three_task_validation_ranking.csv",
        index=False
    )

    # ========================================================
    # 14. FINAL SELECTED MODEL SUMMARY
    # ========================================================

    summary_rows = []

    for task, architecture in selected_models.items():

        task_ranking = combined_ranking[
            combined_ranking["task"] == task
        ]

        selected_row = task_ranking[
            task_ranking["architecture"] == architecture
        ].iloc[0]

        summary_rows.append({

            "task": task,

            "selected_architecture": architecture,

            "validation_weighted_score": (
                selected_row["weighted_validation_score"]
            ),

            "validation_accuracy": (
                selected_row["accuracy"]
            ),

            "validation_sensitivity": (
                selected_row["sensitivity"]
            ),

            "validation_specificity": (
                selected_row["specificity"]
            ),

            "validation_auc": (
                selected_row["roc_auc"]
            ),

            "validation_f1": (
                selected_row["f1_score"]
            ),

            "best_epoch": (
                selected_row["best_epoch"]
            )
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(
        REPORT_DIR
        / "final_selected_model_summary.csv",
        index=False
    )

    # ========================================================
    # 15. FINAL TEST SUMMARY
    # ========================================================

    test_summary = pd.DataFrame(
        selected_test_results
    )

    test_summary.to_csv(
        REPORT_DIR
        / "three_task_selected_models_test_summary.csv",
        index=False
    )

    # ========================================================
    # 16. EXPERIMENT CONFIGURATION
    # ========================================================

    experiment_config = {

        "experiment_name": (
            "NeuroSense Three-Task Deep Learning Comparison"
        ),

        "experiment_date": experiment_start.isoformat(),

        "random_seed": SEED,

        "device": str(DEVICE),

        "tasks": TASKS,

        "architectures": ARCHITECTURES,

        "total_training_runs": 18,

        "sequence_length": SEQUENCE_LENGTH,

        "input_channels": INPUT_CHANNELS,

        "batch_size": BATCH_SIZE,

        "maximum_epochs": MAX_EPOCHS,

        "early_stopping_patience": PATIENCE,

        "learning_rate": LEARNING_RATE,

        "weight_decay": WEIGHT_DECAY,

        "optimizer": "AdamW",

        "loss": "BCEWithLogitsLoss",

        "threshold": CLASSIFICATION_THRESHOLD,

        "score_weights": SCORE_WEIGHTS,

        "standardization": (
            "StandardScaler fitted exclusively "
            "on training sequences per task"
        ),

        "selection": (
            "Highest weighted validation score "
            "among best-validation-loss checkpoints"
        ),

        "synthetic_data_note": (
            "Circle and meander synthetic provenance "
            "is preserved and reported."
        ),

        "clinical_note": (
            "Exploratory research only. "
            "Not a clinically validated diagnostic system."
        ),

        "selected_models": selected_models
    }

    with open(
        REPORT_DIR / "experiment_configuration.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            experiment_config,
            file,
            indent=4
        )

    # ========================================================
    # 17. FINISH
    # ========================================================

    elapsed = (
        datetime.now() - experiment_start
    ).total_seconds()

    print("\n\n" + "=" * 70)

    print("ALL THREE TASK EXPERIMENTS COMPLETED")

    print("=" * 70)

    print("\nTraining experiments completed:", completed_experiments)

    print("\nSelected models:")

    for task, architecture in selected_models.items():

        print(
            f"{task.upper()}: {architecture}"
        )

    print("\nFinal test results:")

    print(
        test_summary[
            [
                "task",
                "selected_architecture",
                "accuracy",
                "sensitivity",
                "specificity",
                "roc_auc",
                "f1_score"
            ]
        ].to_string(index=False)
    )

    print(
        f"\nTotal elapsed time: {elapsed / 60:.2f} minutes"
    )

    print("\nReports saved to:")
    print(REPORT_DIR)

    print("\nModels saved to:")
    print(MODEL_DIR)

    print("\n[STATUS] EXPERIMENT FINISHED SUCCESSFULLY.")


# ============================================================
# 18. SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\n" + "!" * 70)

        print("[EXPERIMENT FAILED]")

        print("Error:", repr(error))

        print(
            "\nTraining has stopped. "
            "No failed experiment will be silently skipped."
        )

        print("!" * 70)

        raise
