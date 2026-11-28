
from pathlib import Path
import copy
import json
import random
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import beta

from sklearn.preprocessing import StandardScaler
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

warnings.filterwarnings("ignore")


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[2]

KINEMATIC_DIR = BASE_DIR / "ml" / "kinematics"

PROCESSED_DIR = KINEMATIC_DIR / "processed_trajectories"
AUGMENTED_DIR = KINEMATIC_DIR / "augmented_spiral_v2"

SPLIT_FILE = (
    KINEMATIC_DIR / "splits"
    / "participant_split_manifest.csv"
)

CLASSICAL_REPORT_DIR = (
    KINEMATIC_DIR / "reports"
    / "classical_comparison"
)

CLASSICAL_MODEL_DIR = (
    BASE_DIR / "ml" / "models"
    / "classical_comparison"
)

REPORT_DIR = (
    KINEMATIC_DIR / "reports"
    / "deep_comparison"
)

MODEL_DIR = (
    BASE_DIR / "ml" / "models"
    / "deep_comparison"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SEQUENCE_LENGTH = 128

BATCH_SIZE = 16
MAX_EPOCHS = 80
PATIENCE = 12

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01

DEVICE = torch.device("cpu")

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
# 2. REPRODUCIBILITY
# =========================================================

def set_seed(seed=RANDOM_STATE):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================================================
# 3. TRAJECTORY PREPROCESSING
# =========================================================

def create_sequence(df):
    """
    Convert a trajectory into a fixed-length sequence.

    Nine channels:
    1. Normalized X
    2. Normalized Y
    3. Velocity X
    4. Velocity Y
    5. Acceleration X
    6. Acceleration Y
    7. Jerk X
    8. Jerk Y
    9. Log duration

    Invalid and non-increasing timestamps are excluded
    from the model representation. Source files are
    never modified.
    """

    required = ["x", "y", "timestamp_ms"]

    for column in required:
        if column not in df.columns:
            raise ValueError(
                f"Missing trajectory column: {column}"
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
        raise ValueError("Not enough valid trajectory points.")

    x = data["x"].to_numpy(dtype=float)
    y = data["y"].to_numpy(dtype=float)
    t = data["timestamp_ms"].to_numpy(dtype=float)

    # Keep the original time order.
    # Exclude duplicate or backward timestamps for derivatives.
    keep = []
    previous_time = -np.inf

    for i, timestamp in enumerate(t):
        if timestamp > previous_time:
            keep.append(i)
            previous_time = timestamp

    x = x[keep]
    y = y[keep]
    t = t[keep]

    if len(t) < 3:
        raise ValueError(
            "Fewer than three strictly increasing timestamps."
        )

    time_seconds = (t - t[0]) / 1000.0
    duration_seconds = float(time_seconds[-1])

    if duration_seconds <= 0:
        raise ValueError("Invalid trajectory duration.")

    # Normalize position around the trajectory centre.
    center_x = (np.max(x) + np.min(x)) / 2.0
    center_y = (np.max(y) + np.min(y)) / 2.0

    diagonal = np.sqrt(
        (np.max(x) - np.min(x)) ** 2
        + (np.max(y) - np.min(y)) ** 2
    )

    if diagonal <= 1e-8:
        diagonal = 1.0

    x_norm = (x - center_x) / diagonal
    y_norm = (y - center_y) / diagonal

    # Derivatives are calculated from normalized positions
    # and timestamps in seconds.
    vx = np.gradient(x_norm, time_seconds)
    vy = np.gradient(y_norm, time_seconds)

    ax = np.gradient(vx, time_seconds)
    ay = np.gradient(vy, time_seconds)

    jx = np.gradient(ax, time_seconds)
    jy = np.gradient(ay, time_seconds)

    duration_channel = np.full(
        len(t),
        np.log1p(duration_seconds),
        dtype=float
    )

    sequence = np.column_stack([
        x_norm,
        y_norm,
        vx,
        vy,
        ax,
        ay,
        jx,
        jy,
        duration_channel,
    ])

    sequence = np.nan_to_num(
        sequence,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    # Resample to 128 time steps.
    normalized_time = time_seconds / duration_seconds

    target_time = np.linspace(
        0.0,
        1.0,
        SEQUENCE_LENGTH
    )

    resampled = np.zeros(
        (SEQUENCE_LENGTH, sequence.shape[1]),
        dtype=np.float32
    )

    for channel in range(sequence.shape[1]):
        resampled[:, channel] = np.interp(
            target_time,
            normalized_time,
            sequence[:, channel]
        )

    return resampled


# =========================================================
# 4. LOAD REAL PARTICIPANTS
# =========================================================

def load_real_sequences(manifest):

    records = []

    files = sorted(PROCESSED_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {PROCESSED_DIR}"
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
            continue

        label = str(matching["label"].iloc[0])

        split = str(
            matching["split"].iloc[0]
        ).lower()

        records.append({
            "participant_id": participant_id,
            "label": label,
            "split": split,
            "sequence": create_sequence(df),
        })

    return records


# =========================================================
# 5. LOAD TRAINING AUGMENTATIONS
# =========================================================

def load_training_augmentations(manifest):

    records = []

    files = sorted(AUGMENTED_DIR.glob("*.csv"))

    if not files:
        print("[WARNING] No augmentation files found.")
        return records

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

        if not all(column in df.columns for column in required):
            print(f"[SKIP] Missing metadata: {file.name}")
            continue

        parent_id = str(
            df["augmentation_parent_id"].iloc[0]
        )

        augmentation_split = str(
            df["augmentation_split"].iloc[0]
        ).lower()

        # Only use augmentations belonging to training parents.
        if (
            parent_id not in train_ids
            or augmentation_split != "train"
        ):
            continue

        label = str(df["label"].iloc[0])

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
                f"Augmentation label mismatch: {file.name}"
            )

        records.append({
            "participant_id": parent_id,
            "label": label,
            "split": "train",
            "sequence": create_sequence(df),
        })

    return records


# =========================================================
# 6. PREPARE ARRAYS
# =========================================================

def prepare_arrays(records):

    X = np.stack([
        record["sequence"]
        for record in records
    ])

    y = np.array([
        1 if record["label"] == "PD" else 0
        for record in records
    ], dtype=np.float32)

    return X, y


# =========================================================
# 7. STANDARDIZE SEQUENCES
# =========================================================

def standardize_sequences(
    X_train,
    X_validation,
    X_test
):
    """
    Fit the scaler on training data only.
    Validation and test data are transformed using
    the training scaler.
    """

    channels = X_train.shape[-1]

    scaler = StandardScaler()

    scaler.fit(
        X_train.reshape(-1, channels)
    )

    def transform(X):

        transformed = scaler.transform(
            X.reshape(-1, channels)
        )

        return transformed.reshape(
            X.shape
        ).astype(np.float32)

    return (
        transform(X_train),
        transform(X_validation),
        transform(X_test),
        scaler,
    )


# =========================================================
# 8. RECURRENT MODELS: LSTM, BiLSTM, GRU
# =========================================================

class RecurrentClassifier(nn.Module):

    def __init__(
        self,
        input_channels,
        recurrent_type="LSTM",
        bidirectional=False
    ):

        super().__init__()

        self.recurrent_type = recurrent_type
        self.bidirectional = bidirectional

        if recurrent_type == "LSTM":

            self.rnn = nn.LSTM(
                input_size=input_channels,
                hidden_size=32,
                num_layers=1,
                batch_first=True,
                bidirectional=bidirectional,
            )

        elif recurrent_type == "GRU":

            self.rnn = nn.GRU(
                input_size=input_channels,
                hidden_size=32,
                num_layers=1,
                batch_first=True,
                bidirectional=bidirectional,
            )

        else:
            raise ValueError("Unsupported recurrent type.")

        output_size = 64 if bidirectional else 32

        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(output_size, 1),
        )

    def forward(self, x):

        # Correct input shape:
        # batch, time steps, features = batch, 128, 9
        _, hidden = self.rnn(x)

        if self.recurrent_type == "LSTM":
            hidden = hidden[0]

        if self.bidirectional:

            representation = torch.cat(
                [hidden[-2], hidden[-1]],
                dim=1
            )

        else:
            representation = hidden[-1]

        return self.classifier(
            representation
        ).squeeze(1)


# =========================================================
# 9. 1D-CNN
# =========================================================

class CNN1DClassifier(nn.Module):

    def __init__(self, input_channels):

        super().__init__()

        self.features = nn.Sequential(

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
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(64, 1),
        )

    def forward(self, x):

        # Convert batch, time, features
        # into batch, features, time.
        x = x.transpose(1, 2)

        features = self.features(x)
        features = features.squeeze(-1)

        return self.classifier(
            features
        ).squeeze(1)


# =========================================================
# 10. CNN-LSTM AND CNN-BiGRU
# =========================================================

class CNNRecurrentClassifier(nn.Module):

    def __init__(
        self,
        input_channels,
        recurrent_type="LSTM",
        bidirectional=False
    ):

        super().__init__()

        self.recurrent_type = recurrent_type
        self.bidirectional = bidirectional

        self.cnn = nn.Sequential(

            nn.Conv1d(
                input_channels,
                32,
                kernel_size=5,
                padding=2
            ),

            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

        if recurrent_type == "LSTM":

            self.rnn = nn.LSTM(
                input_size=32,
                hidden_size=32,
                batch_first=True,
                bidirectional=bidirectional,
            )

        else:

            self.rnn = nn.GRU(
                input_size=32,
                hidden_size=32,
                batch_first=True,
                bidirectional=bidirectional,
            )

        output_size = 64 if bidirectional else 32

        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(output_size, 1),
        )

    def forward(self, x):

        # CNN requires batch, channels, time.
        x = x.transpose(1, 2)

        x = self.cnn(x)

        # Recurrent layer requires batch, time, channels.
        x = x.transpose(1, 2)

        _, hidden = self.rnn(x)

        if self.recurrent_type == "LSTM":
            hidden = hidden[0]

        if self.bidirectional:

            representation = torch.cat(
                [hidden[-2], hidden[-1]],
                dim=1
            )

        else:
            representation = hidden[-1]

        return self.classifier(
            representation
        ).squeeze(1)


# =========================================================
# 11. BUILD SIX DEEP MODELS
# =========================================================

def build_deep_models(input_channels):

    return {

        "LSTM": lambda: RecurrentClassifier(
            input_channels,
            recurrent_type="LSTM",
            bidirectional=False
        ),

        "BiLSTM": lambda: RecurrentClassifier(
            input_channels,
            recurrent_type="LSTM",
            bidirectional=True
        ),

        "GRU": lambda: RecurrentClassifier(
            input_channels,
            recurrent_type="GRU",
            bidirectional=False
        ),

        "1D-CNN": lambda: CNN1DClassifier(
            input_channels
        ),

        "CNN-LSTM": lambda: CNNRecurrentClassifier(
            input_channels,
            recurrent_type="LSTM",
            bidirectional=False
        ),

        "CNN-BiGRU": lambda: CNNRecurrentClassifier(
            input_channels,
            recurrent_type="GRU",
            bidirectional=True
        ),
    }


# =========================================================
# 12. TRAIN ONE MODEL
# =========================================================

def train_model(
    model,
    X_train,
    y_train,
    X_validation,
    y_validation,
    model_name
):

    model = model.to(DEVICE)

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    X_val_tensor = torch.tensor(
        X_validation,
        dtype=torch.float32
    ).to(DEVICE)

    y_val_tensor = torch.tensor(
        y_validation,
        dtype=torch.float32
    ).to(DEVICE)

    positive_count = max(
        int(np.sum(y_train == 1)),
        1
    )

    negative_count = max(
        int(np.sum(y_train == 0)),
        1
    )

    pos_weight = torch.tensor(
        [negative_count / positive_count],
        dtype=torch.float32
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    print(f"[TRAIN] Starting {model_name}")

    for epoch in range(MAX_EPOCHS):

        model.train()
        training_loss = 0.0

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

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            training_loss += loss.item()

        model.eval()

        with torch.no_grad():

            validation_logits = model(
                X_val_tensor
            )

            validation_loss = criterion(
                validation_logits,
                y_val_tensor
            ).item()

        average_training_loss = (
            training_loss / max(len(train_loader), 1)
        )

        if validation_loss < best_loss:

            best_loss = validation_loss

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = epoch + 1
            patience_counter = 0

        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch {epoch + 1}/{MAX_EPOCHS} | "
                f"Train loss: {average_training_loss:.4f} | "
                f"Validation loss: {validation_loss:.4f}"
            )

        if patience_counter >= PATIENCE:

            print(
                f"[EARLY STOPPING] {model_name} "
                f"at epoch {epoch + 1}"
            )

            break

    if best_state is None:
        raise RuntimeError(
            f"No valid checkpoint for {model_name}"
        )

    model.load_state_dict(best_state)

    print(
        f"[TRAIN] {model_name} completed. "
        f"Best epoch: {best_epoch}"
    )

    return model, best_epoch, best_loss


# =========================================================
# 13. PREDICT PROBABILITIES
# =========================================================

def predict_probabilities(model, X):

    model.eval()

    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    probabilities = []

    with torch.no_grad():

        for (batch_X,) in loader:

            batch_X = batch_X.to(DEVICE)

            logits = model(batch_X)

            probs = torch.sigmoid(logits)

            probabilities.extend(
                probs.cpu().numpy().tolist()
            )

    return np.asarray(probabilities, dtype=float)


# =========================================================
# 14. CONFIDENCE INTERVALS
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
# 15. MODEL EVALUATION
# =========================================================

def evaluate_model(
    model,
    X,
    y,
    split_name,
    model_name
):

    probabilities = predict_probabilities(model, X)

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
        REPORT_DIR
        / f"{safe_name}_{split_name}_confusion_matrix.csv"
    )

    # Calibration curve
    n_bins = min(3, max(2, len(y) // 3))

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
    plt.title(f"{model_name} - {split_name} calibration")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR
        / f"{safe_name}_{split_name}_calibration.png",
        dpi=150
    )

    plt.close()

    return result


# =========================================================
# 16. WEIGHTED SCORING
# =========================================================

def calculate_weighted_score(results_df):

    results_df = results_df.copy()

    results_df["roc_auc"] = pd.to_numeric(
        results_df["roc_auc"],
        errors="coerce"
    )

    results_df["roc_auc"] = (
        results_df["roc_auc"].fillna(0)
    )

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
# 17. MAIN
# =========================================================

def main():

    set_seed()

    print("\n[KINEMATIC] Loading participant split...")

    manifest = pd.read_csv(SPLIT_FILE)

    manifest["participant_id"] = (
        manifest["participant_id"].astype(str)
    )

    required_columns = {
        "participant_id",
        "label",
        "split"
    }

    if not required_columns.issubset(manifest.columns):
        raise ValueError(
            "Split manifest must contain participant_id, label and split."
        )

    # Load real trajectories.
    print("[KINEMATIC] Loading real trajectories...")

    real_records = load_real_sequences(manifest)

    # Load training augmentations.
    print("[KINEMATIC] Loading training augmentations...")

    augmented_records = load_training_augmentations(manifest)

    train_real = [
        r for r in real_records
        if r["split"] == "train"
    ]

    validation_records = [
        r for r in real_records
        if r["split"] in ["validation", "val"]
    ]

    test_records = [
        r for r in real_records
        if r["split"] == "test"
    ]

    if not train_real or not validation_records or not test_records:
        raise ValueError(
            "Training, validation or test records are missing."
        )

    # Synthetic trajectories are training-only.
    train_records = train_real + augmented_records

    X_train, y_train = prepare_arrays(train_records)
    X_val, y_val = prepare_arrays(validation_records)
    X_test, y_test = prepare_arrays(test_records)

    # Standardize using training data only.
    X_train, X_val, X_test, scaler = standardize_sequences(
        X_train,
        X_val,
        X_test
    )

    joblib.dump(
        scaler,
        MODEL_DIR / "sequence_scaler.joblib"
    )

    print("\n========== DATA SUMMARY ==========")

    print(f"Real training participants: {len(train_real)}")
    print(f"Training augmentations: {len(augmented_records)}")
    print(f"Total training samples: {len(train_records)}")
    print(f"Validation participants: {len(validation_records)}")
    print(f"Test participants: {len(test_records)}")
    print(f"Sequence shape: {X_train.shape}")

    print("\nTraining class counts:")
    print(pd.Series(y_train).value_counts())

    # Train six models.
    input_channels = X_train.shape[-1]

    model_factories = build_deep_models(input_channels)

    results = []
    trained_models = {}

    print("\n========== DEEP MODEL TRAINING ==========")

    for model_index, (
        model_name,
        model_factory
    ) in enumerate(model_factories.items()):

        print(f"\n========== {model_name} ==========")

        try:

            set_seed(RANDOM_STATE + model_index)

            model = model_factory()

            model, best_epoch, best_loss = train_model(
                model,
                X_train,
                y_train,
                X_val,
                y_val,
                model_name
            )

            trained_models[model_name] = model

            safe_name = model_name.replace(" ", "_")

            torch.save(
                model.state_dict(),
                MODEL_DIR / f"{safe_name}.pt"
            )

            # Evaluate on validation only.
            val_result = evaluate_model(
                model,
                X_val,
                y_val,
                "validation",
                model_name
            )

            val_result["best_epoch"] = best_epoch
            val_result["best_validation_loss"] = best_loss

            results.append(val_result)

            print(
                f"Validation accuracy: "
                f"{val_result['accuracy']:.3f}"
            )

            print(
                f"Balanced accuracy: "
                f"{val_result['balanced_accuracy']:.3f}"
            )

            print(
                f"Sensitivity: "
                f"{val_result['sensitivity']:.3f}"
            )

            print(
                f"Specificity: "
                f"{val_result['specificity']:.3f}"
            )

            print(
                f"ROC-AUC: {val_result['roc_auc']}"
            )

            print(
                f"Brier score: "
                f"{val_result['brier_score']:.3f}"
            )

        except Exception as error:

            print(f"[ERROR] {model_name}: {error}")

    if not results:
        raise RuntimeError(
            "All deep-learning models failed."
        )

    # Rank deep models.
    deep_results_df = pd.DataFrame(results)

    deep_results_df = calculate_weighted_score(
        deep_results_df
    )

    deep_results_df = deep_results_df.sort_values(
        by=[
            "weighted_score",
            "balanced_accuracy",
            "brier_score"
        ],
        ascending=[False, False, True]
    ).reset_index(drop=True)

    deep_results_df.insert(
        0,
        "validation_rank",
        range(1, len(deep_results_df) + 1)
    )

    deep_results_df.to_csv(
        REPORT_DIR / "deep_model_comparison_results.csv",
        index=False
    )

    # -----------------------------------------------------
    # LOAD CLASSICAL VALIDATION RESULTS
    # -----------------------------------------------------

    classical_results_path = (
        CLASSICAL_REPORT_DIR
        / "classical_model_comparison_results.csv"
    )

    if not classical_results_path.exists():
        raise FileNotFoundError(
            "Classical comparison results not found. "
            "Run compare_classical_models.py first."
        )

    classical_df = pd.read_csv(classical_results_path)

    if "weighted_score" not in classical_df.columns:
        raise ValueError(
            "Classical results do not contain weighted_score. "
            "Run the updated classical comparison script first."
        )

    # Keep only the six classical models.
    required_metrics = [
        "model",
        "accuracy",
        "sensitivity",
        "specificity",
        "precision",
        "f1",
        "balanced_accuracy",
        "roc_auc",
        "brier_score",
        "weighted_score",
    ]

    missing = [
        column for column in required_metrics
        if column not in classical_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing classical result columns: {missing}"
        )

    classical_combined = classical_df[
        required_metrics
    ].copy()

    classical_combined["model_type"] = "Classical ML"

    deep_combined = deep_results_df[
        required_metrics
    ].copy()

    deep_combined["model_type"] = "Deep Learning"

    all_models = pd.concat(
        [
            classical_combined,
            deep_combined
        ],
        ignore_index=True
    )

    all_models["weighted_score_percentage"] = (
        all_models["weighted_score"] * 100
    )

    all_models = all_models.sort_values(
        by=[
            "weighted_score",
            "balanced_accuracy",
            "brier_score"
        ],
        ascending=[False, False, True]
    ).reset_index(drop=True)

    all_models.insert(
        0,
        "overall_rank",
        range(1, len(all_models) + 1)
    )

    all_models.to_csv(
        REPORT_DIR / "all_12_model_comparison_results.csv",
        index=False
    )

    # -----------------------------------------------------
    # SELECT OVERALL WINNER USING VALIDATION ONLY
    # -----------------------------------------------------

    winner = all_models.iloc[0]

    best_name = str(winner["model"])
    best_type = str(winner["model_type"])
    best_score = float(winner["weighted_score"])

    print("\n========== OVERALL 12-MODEL RANKING ==========")

    print(
        all_models[
            [
                "overall_rank",
                "model",
                "model_type",
                "accuracy",
                "sensitivity",
                "specificity",
                "balanced_accuracy",
                "roc_auc",
                "brier_score",
                "weighted_score_percentage"
            ]
        ].to_string(index=False)
    )

    print("\n==========================================")
    print(f"OVERALL WINNER: {best_name}")
    print(f"MODEL TYPE: {best_type}")
    print(f"WEIGHTED SCORE: {best_score * 100:.2f}/100")
    print("==========================================")

    if best_type == "Deep Learning":

        safe_name = best_name.replace(" ", "_")

        best_model_path = (
            MODEL_DIR / f"{safe_name}.pt"
        )

        scaler_path = (
            MODEL_DIR / "sequence_scaler.joblib"
        )

    else:

        best_model_path = None
        scaler_path = None

    overall_selection = {

        "selected_model": best_name,
        "model_type": best_type,

        "weighted_score": best_score,

        "weighted_score_percentage": (
            best_score * 100
        ),

        "selection_rule": (
            "Highest weighted validation score across "
            "all 12 models. Tie-breakers: higher balanced "
            "accuracy, then lower Brier score."
        ),

        "weights": WEIGHTS,

        "sequence_length": SEQUENCE_LENGTH,

        "sequence_channels": [
            "normalized_x",
            "normalized_y",
            "velocity_x",
            "velocity_y",
            "acceleration_x",
            "acceleration_y",
            "jerk_x",
            "jerk_y",
            "log_duration"
        ],

        "clinical_validity_established": False,
        "joint_predictive_validity_established": False,

        "model_path": (
            str(best_model_path)
            if best_model_path
            else "See classical comparison model directory."
        ),

        "scaler_path": (
            str(scaler_path)
            if scaler_path
            else None
        )
    }

    with open(
        REPORT_DIR / "overall_best_model.json",
        "w"
    ) as file:

        json.dump(
            overall_selection,
            file,
            indent=4
        )

    # -----------------------------------------------------
    # FINAL TEST EVALUATION
    # -----------------------------------------------------

    print(
        "\n[KINEMATIC] Final test evaluation..."
    )

    if best_type == "Deep Learning":

        # Only the overall validation winner is evaluated
        # on the test set here.
        best_model = trained_models[best_name]

        test_result = evaluate_model(
            best_model,
            X_test,
            y_test,
            "test",
            best_name
        )

        test_result["selected_model"] = best_name

        with open(
            REPORT_DIR / "overall_best_model_test_metrics.json",
            "w"
        ) as file:

            json.dump(
                test_result,
                file,
                indent=4
            )

    else:

        # Classical test metrics were already produced
        # by the classical comparison script.
        classical_test_path = (
            CLASSICAL_REPORT_DIR
            / "selected_model_test_metrics.json"
        )

        if classical_test_path.exists():

            with open(
                classical_test_path,
                "r"
            ) as file:

                test_result = json.load(file)

            if test_result.get("selected_model") == best_name:

                with open(
                    REPORT_DIR
                    / "overall_best_model_test_metrics.json",
                    "w"
                ) as file:

                    json.dump(
                        test_result,
                        file,
                        indent=4
                    )

            else:

                print(
                    "[NOTE] Existing classical test result "
                    "does not match the overall winner."
                )

                test_result = None

        else:

            print(
                "[NOTE] Existing classical test metrics "
                "were not found. No additional test "
                "evaluation was performed."
            )

            test_result = None

    # -----------------------------------------------------
    # DISPLAY TEST RESULTS WHEN AVAILABLE
    # -----------------------------------------------------

    if test_result is not None:

        print(
            "\n========== OVERALL WINNER TEST RESULTS =========="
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
                f"{metric}: {test_result.get(metric)}"
            )

        if "tn" in test_result:

            print("\nTest confusion matrix:")

            print(
                f"TN: {test_result['tn']} | "
                f"FP: {test_result['fp']}"
            )

            print(
                f"FN: {test_result['fn']} | "
                f"TP: {test_result['tp']}"
            )

    print("\n[KINEMATIC] Deep comparison completed.")

    print(f"Reports: {REPORT_DIR}")
    print(f"Deep models: {MODEL_DIR}")
    print(f"Overall winner: {best_name}")


if __name__ == "__main__":
    main()
