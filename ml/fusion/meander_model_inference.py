
from pathlib import Path
import json

import joblib
import numpy as np
import torch
import torch.nn as nn

from .spiral_model_inference import create_sequence
from .drawing_task_fusion import select_dynamic_weights
from .weight_comparison import compare_task_weights


ROOT = Path(__file__).resolve().parents[2]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_DIR = ROOT / "ml/models/three_task_deep_comparison/meander"

SCALER_PATH = MODEL_DIR / "sequence_scaler.joblib"
SELECTED_MODEL_PATH = MODEL_DIR / "selected_model.json"

FEATURE_NAMES = [
    "x_norm", "y_norm", "vx", "vy", "ax",
    "ay", "jx", "jy", "log_duration"
]

SEQUENCE_LENGTH = 128
INPUT_CHANNELS = 9
HIDDEN_SIZE = 32
DROPOUT = 0.30

SUPPORTED_ARCHITECTURES = [
    "LSTM", "BiLSTM", "GRU", "1D-CNN", "CNN-LSTM", "CNN-BiGRU"
]


class MeanderKinematicModel(nn.Module):

    def __init__(
        self,
        architecture,
        input_channels=INPUT_CHANNELS,
        hidden_size=HIDDEN_SIZE,
        dropout=DROPOUT,
    ):
        super().__init__()
        self.architecture = architecture

        if architecture == "LSTM":
            self.encoder = nn.LSTM(
                input_size=input_channels,
                hidden_size=hidden_size,
                batch_first=True,
            )
            output_size = hidden_size

        elif architecture == "BiLSTM":
            self.encoder = nn.LSTM(
                input_size=input_channels,
                hidden_size=hidden_size,
                batch_first=True,
                bidirectional=True,
            )
            output_size = hidden_size * 2

        elif architecture == "GRU":
            self.encoder = nn.GRU(
                input_size=input_channels,
                hidden_size=hidden_size,
                batch_first=True,
            )
            output_size = hidden_size

        elif architecture == "1D-CNN":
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
            output_size = 64

        elif architecture in ["CNN-LSTM", "CNN-BiGRU"]:
            self.cnn = nn.Sequential(
                nn.Conv1d(input_channels, 32, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(),
            )

            if architecture == "CNN-LSTM":
                self.rnn = nn.LSTM(
                    input_size=64,
                    hidden_size=hidden_size,
                    batch_first=True,
                )
                output_size = hidden_size
            else:
                self.rnn = nn.GRU(
                    input_size=64,
                    hidden_size=hidden_size,
                    batch_first=True,
                    bidirectional=True,
                )
                output_size = hidden_size * 2

        else:
            raise ValueError(f"Unsupported Meander architecture: {architecture}")

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(output_size, 16),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1),
        )

    def forward(self, x):

        if self.architecture in ["LSTM", "BiLSTM", "GRU"]:
            _, state = self.encoder(x)
            hidden = state[0] if isinstance(state, tuple) else state

            if self.architecture == "BiLSTM":
                features = torch.cat([hidden[-2], hidden[-1]], dim=1)
            else:
                features = hidden[-1]

        elif self.architecture == "1D-CNN":
            features = self.encoder(x.transpose(1, 2))

        else:
            features = self.cnn(x.transpose(1, 2))
            features = features.transpose(1, 2)

            _, state = self.rnn(features)
            hidden = state[0] if isinstance(state, tuple) else state

            if self.architecture == "CNN-BiGRU":
                features = torch.cat([hidden[-2], hidden[-1]], dim=1)
            else:
                features = hidden[-1]

        return self.classifier(features).squeeze(-1)


def load_meander_models():

    for path in (SELECTED_MODEL_PATH, SCALER_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required Meander file not found: {path}")

    with open(SELECTED_MODEL_PATH, "r", encoding="utf-8") as file:
        selected_info = json.load(file)

    architecture = selected_info.get("selected_architecture")

    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"Invalid selected Meander architecture: {architecture}")

    checkpoint_name = f"{architecture.replace('-', '_')}_best.pt"
    config_name = f"{architecture.replace('-', '_')}_config.json"

    checkpoint_path = MODEL_DIR / checkpoint_name
    config_path = MODEL_DIR / config_name

    for path in (checkpoint_path, config_path):
        if not path.exists():
            raise FileNotFoundError(f"Selected Meander model file not found: {path}")

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    if config.get("task") != "meander":
        raise ValueError("The selected model configuration is not for Meander.")

    if config.get("architecture") != architecture:
        raise ValueError("Selected architecture does not match model configuration.")

    if (
        config.get("input_channels") != INPUT_CHANNELS
        or config.get("sequence_length") != SEQUENCE_LENGTH
    ):
        raise ValueError("Unexpected Meander sequence configuration.")

    model = MeanderKinematicModel(
        architecture=architecture,
        input_channels=config["input_channels"],
        hidden_size=config["hidden_size"],
        dropout=config["dropout"],
    )

    try:
        state_dict = torch.load(
            checkpoint_path, map_location=DEVICE, weights_only=True
        )
    except TypeError:
        state_dict = torch.load(checkpoint_path, map_location=DEVICE)

    model.load_state_dict(state_dict)
    model.to(DEVICE).eval()

    scaler = joblib.load(SCALER_PATH)

    print("\n[MEANDER FUSION] Kinematic model loaded.", flush=True)
    print("Selected architecture:", architecture, flush=True)
    print("Checkpoint:", checkpoint_path.name, flush=True)
    print("Scaler:", SCALER_PATH.name, flush=True)

    return model, scaler


def _print_feature_diagnostics(sequence, title):

    print(f"\n========== {title} ==========", flush=True)
    print("Sequence shape:", sequence.shape, flush=True)
    print("Overall min:", float(np.min(sequence)), flush=True)
    print("Overall max:", float(np.max(sequence)), flush=True)
    print("Overall mean:", float(np.mean(sequence)), flush=True)
    print("Overall std:", float(np.std(sequence)), flush=True)

    for i, name in enumerate(FEATURE_NAMES):
        feature = sequence[:, i]
        print(
            f"{name}: min={np.min(feature):.3f}, "
            f"max={np.max(feature):.3f}, "
            f"mean={np.mean(feature):.3f}, "
            f"std={np.std(feature):.3f}",
            flush=True,
        )

    print("=" * 55, flush=True)


def predict_meander(image, strokes, p_static, loaded_models):

    model, scaler = loaded_models

    sequence = np.asarray(create_sequence(strokes), dtype=np.float32)

    if sequence.shape != (SEQUENCE_LENGTH, INPUT_CHANNELS):
        raise ValueError(
            f"Unexpected Meander sequence shape: {sequence.shape}; expected (128, 9)."
        )

    if not np.all(np.isfinite(sequence)):
        raise ValueError("Meander sequence contains NaN or infinite values.")

    _print_feature_diagnostics(sequence, "MEANDER RAW KINEMATIC DIAGNOSTIC")

    scaled_sequence = np.asarray(
        scaler.transform(sequence), dtype=np.float32
    )

    if not np.all(np.isfinite(scaled_sequence)):
        raise ValueError(
            "Scaled Meander sequence contains NaN or infinite values."
        )

    _print_feature_diagnostics(
        scaled_sequence, "MEANDER SCALED KINEMATIC DIAGNOSTIC"
    )

    tensor = torch.tensor(
        scaled_sequence, dtype=torch.float32
    ).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        logits = model(tensor)
        logit_value = float(logits.item())
        p_kinematic = float(torch.sigmoid(logits).item())

    print("\n========== MEANDER PREDICTION ==========", flush=True)
    print("Raw kinematic logit:", logit_value, flush=True)
    print("Kinematic probability:", p_kinematic, flush=True)
    print("=" * 45, flush=True)

    fusion = select_dynamic_weights(p_kinematic, float(p_static))

    probability = fusion["fused_probability"]
    inconclusive = fusion["inconclusive"]

    prediction = (
        "inconclusive"
        if inconclusive
        else ("parkinson" if probability >= 0.5 else "healthy")
    )

    print("\n========== MEANDER FUSION RESULT ==========", flush=True)
    print(
        {
            "static_probability": float(p_static),
            "kinematic_probability": p_kinematic,
            "fused_probability": probability,
            "prediction": prediction,
            "model_disagreement": fusion["model_disagreement"],
            "inconclusive": inconclusive,
            "status": fusion["status"],
            "kinematic_weight": fusion["kinematic_weight"],
            "static_weight": fusion["static_weight"],
        },
        flush=True,
    )
    print("=" * 48, flush=True)

    return {
        "p_static": float(p_static),
        "p_kinematic": p_kinematic,
        "probability": probability,
        "prediction": prediction,
        "confidence": max(probability, 1.0 - probability),
        "weight_comparison": compare_task_weights(
            p_kinematic, float(p_static)
        ),
        "selected_kinematic_weight": fusion["kinematic_weight"],
        "selected_static_weight": fusion["static_weight"],
        "kinematic_confidence": fusion["kinematic_confidence"],
        "static_confidence": fusion["static_confidence"],
        "fusion_method": fusion["weight_selection_method"],
        "status": fusion["status"],
        "model_disagreement": fusion["model_disagreement"],
        "inconclusive": inconclusive,
    }
