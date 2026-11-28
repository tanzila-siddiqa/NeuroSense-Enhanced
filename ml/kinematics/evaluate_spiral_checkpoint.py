
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "ml/kinematics/three_task_sequences"
MODEL_DIR = ROOT / "ml/models/three_task_deep_comparison/spiral"

ARRAY_PATH = DATA_DIR / "three_task_sequences.npy"
METADATA_PATH = DATA_DIR / "three_task_metadata.csv"

CHECKPOINT_PATH = MODEL_DIR / "1D_CNN_best.pt"
SCALER_PATH = MODEL_DIR / "sequence_scaler.joblib"

DEVICE = torch.device("cpu")
THRESHOLD = 0.5


class KinematicCNN(nn.Module):
    def __init__(self, input_channels=9):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        features = self.encoder(x.transpose(1, 2))
        return self.classifier(features).squeeze(-1)


def main():
    print("\n========== SPIRAL CHECKPOINT EVALUATION ==========")

    for path in [
        ARRAY_PATH,
        METADATA_PATH,
        CHECKPOINT_PATH,
        SCALER_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    # Load original prepared sequences and metadata.
    X = np.load(ARRAY_PATH, allow_pickle=False)
    metadata = pd.read_csv(METADATA_PATH)

    if X.ndim != 3 or X.shape[1:] != (128, 9):
        raise ValueError(f"Unexpected sequence shape: {X.shape}")

    if len(X) != len(metadata):
        raise ValueError("Array and metadata row counts differ.")

    metadata["task"] = metadata["task"].astype(str).str.strip().str.lower()
    metadata["split"] = metadata["split"].astype(str).str.strip().str.lower()

    metadata["split"] = metadata["split"].replace({
        "val": "validation",
        "valid": "validation",
        "training": "train",
    })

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

    labels = (
        metadata["label"]
        .astype(str)
        .str.strip()
        .str.upper()
        .map(label_mapping)
    )

    if labels.isnull().any():
        raise ValueError("Unknown labels found in metadata.")

    metadata["label_binary"] = labels.astype(int)

    # Select only Spiral samples.
    spiral_mask = metadata["task"] == "spiral"

    X_spiral = X[spiral_mask.to_numpy()]
    spiral_metadata = metadata.loc[spiral_mask].reset_index(drop=True)

    y = spiral_metadata["label_binary"].to_numpy()

    print("Spiral samples:", len(X_spiral))
    print("Sequence shape:", X_spiral.shape)

    # Load the exact scaler and saved model used by inference.
    scaler = joblib.load(SCALER_PATH)

    model = KinematicCNN(input_channels=9)

    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    # Apply the saved training scaler.
    n, seq_len, channels = X_spiral.shape

    X_scaled = scaler.transform(
        X_spiral.reshape(-1, channels)
    ).reshape(n, seq_len, channels)

    X_tensor = torch.tensor(
        X_scaled,
        dtype=torch.float32,
        device=DEVICE,
    )

    # Generate predictions without retraining.
    with torch.inference_mode():
        logits = model(X_tensor)
        probabilities = torch.sigmoid(logits).cpu().numpy()

    results = spiral_metadata[
        ["participant_id", "label", "label_binary", "split"]
    ].copy()

    results["logit"] = logits.cpu().numpy()
    results["probability"] = probabilities
    results["predicted_label"] = (
        probabilities >= THRESHOLD
    ).astype(int)

    output_dir = ROOT / "ml/kinematics/reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output_dir / "spiral_checkpoint_predictions.csv",
        index=False,
    )

    # Evaluate each original split independently.
    for split in ["train", "validation", "test"]:
        subset = results[results["split"] == split]

        if subset.empty:
            continue

        actual = subset["label_binary"].to_numpy()
        predicted = subset["predicted_label"].to_numpy()
        probs = subset["probability"].to_numpy()

        print(f"\n========== {split.upper()} ==========")

        print("Samples:", len(subset))
        print("Actual healthy:", int((actual == 0).sum()))
        print("Actual Parkinson's:", int((actual == 1).sum()))

        print("Predicted healthy:", int((predicted == 0).sum()))
        print("Predicted Parkinson's:", int((predicted == 1).sum()))

        print("Mean probability:", round(float(probs.mean()), 6))
        print("Minimum probability:", round(float(probs.min()), 6))
        print("Maximum probability:", round(float(probs.max()), 6))

        print("Mean probability for healthy samples:",
              round(float(probs[actual == 0].mean()), 6))

        print("Mean probability for Parkinson's samples:",
              round(float(probs[actual == 1].mean()), 6))

        print("Accuracy:", round(float(accuracy_score(actual, predicted)), 4))

        print("Confusion matrix:")
        print(confusion_matrix(actual, predicted, labels=[0, 1]))

        print("Classification report:")
        print(classification_report(
            actual,
            predicted,
            labels=[0, 1],
            target_names=["Healthy", "Parkinson's"],
            zero_division=0,
        ))

        if len(np.unique(actual)) == 2:
            print("ROC-AUC:", round(float(roc_auc_score(actual, probs)), 4))

    print("\nPredictions saved to:")
    print(output_dir / "spiral_checkpoint_predictions.csv")

    print("\n========== EVALUATION COMPLETE ==========")


if __name__ == "__main__":
    main()
