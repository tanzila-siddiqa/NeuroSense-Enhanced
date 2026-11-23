
from pathlib import Path
import json

import joblib
import numpy as np
import torch
import torch.nn as nn

from PIL import Image
from torchvision import models, transforms

from ml.fusion.weight_comparison import compare_task_weights
from ml.fusion.drawing_task_fusion import select_dynamic_weights


ROOT = Path(__file__).resolve().parents[2]

IMAGE_CHECKPOINT = (
    ROOT / "ml/experiments/image_model_comparison/drawing_spiral_convnext_tiny.pt"
)

MODEL_DIR = ROOT / "ml/models/three_task_deep_comparison/spiral"

SCALER_PATH = MODEL_DIR / "sequence_scaler.joblib"
SELECTED_MODEL_PATH = MODEL_DIR / "selected_model.json"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEQUENCE_LENGTH = 128
INPUT_CHANNELS = 9
HIDDEN_SIZE = 32
DROPOUT = 0.30

SUPPORTED_ARCHITECTURES = [
    "LSTM",
    "BiLSTM",
    "GRU",
    "1D-CNN",
    "CNN-LSTM",
    "CNN-BiGRU",
]

FEATURE_NAMES = [
    "x_norm",
    "y_norm",
    "vx",
    "vy",
    "ax",
    "ay",
    "jx",
    "jy",
    "log_duration",
]


# ============================================================
# KINEMATIC MODEL
# ============================================================

class KinematicModel(nn.Module):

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
                nn.Conv1d(
                    input_channels,
                    32,
                    kernel_size=5,
                    padding=2,
                ),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(
                    32,
                    64,
                    kernel_size=3,
                    padding=1,
                ),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
            )

            output_size = 64

        elif architecture in ["CNN-LSTM", "CNN-BiGRU"]:

            self.cnn = nn.Sequential(
                nn.Conv1d(
                    input_channels,
                    32,
                    kernel_size=5,
                    padding=2,
                ),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(
                    32,
                    64,
                    kernel_size=3,
                    padding=1,
                ),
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

            raise ValueError(
                f"Unsupported architecture: {architecture}"
            )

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

            hidden = (
                state[0]
                if isinstance(state, tuple)
                else state
            )

            if self.architecture == "BiLSTM":

                features = torch.cat(
                    [hidden[-2], hidden[-1]],
                    dim=1,
                )

            else:

                features = hidden[-1]

        elif self.architecture == "1D-CNN":

            features = self.encoder(
                x.transpose(1, 2)
            )

        else:

            features = self.cnn(
                x.transpose(1, 2)
            )

            features = features.transpose(1, 2)

            _, state = self.rnn(features)

            hidden = (
                state[0]
                if isinstance(state, tuple)
                else state
            )

            if self.architecture == "CNN-BiGRU":

                features = torch.cat(
                    [hidden[-2], hidden[-1]],
                    dim=1,
                )

            else:

                features = hidden[-1]

        return self.classifier(features).squeeze(-1)


# ============================================================
# SEQUENCE CREATION
# ============================================================

def create_sequence(strokes):
    """Convert frontend strokes into a 128 x 9 trajectory sequence."""

    points = []

    for stroke in strokes:

        if not isinstance(stroke, list):
            continue

        for point in stroke:

            if not isinstance(point, dict):
                continue

            try:

                points.append((
                    float(point["x"]),
                    float(point["y"]),
                    float(point["t"]),
                ))

            except (KeyError, TypeError, ValueError):

                continue

    arr = np.asarray(
        points,
        dtype=np.float64,
    )

    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(
            "Invalid drawing trajectory."
        )

    arr = arr[
        np.isfinite(arr).all(axis=1)
    ]

    if len(arr) < 3:
        raise ValueError(
            "At least three valid drawing points are required."
        )

    keep = []
    previous_time = -np.inf

    for i, timestamp in enumerate(arr[:, 2]):

        if timestamp > previous_time:

            keep.append(i)
            previous_time = timestamp

    arr = arr[keep]

    if len(arr) < 3:
        raise ValueError(
            "Fewer than three strictly increasing timestamps."
        )

    x, y, t = arr[:, 0], arr[:, 1], arr[:, 2]

    time_seconds = (
        t - t[0]
    ) / 1000.0

    duration_seconds = float(
        time_seconds[-1]
    )

    if duration_seconds <= 0:
        raise ValueError(
            "Drawing duration must be positive."
        )

    center_x = (
        x.max() + x.min()
    ) / 2.0

    center_y = (
        y.max() + y.min()
    ) / 2.0

    diagonal = np.sqrt(
        (x.max() - x.min()) ** 2
        + (y.max() - y.min()) ** 2
    )

    if diagonal <= 1e-8:
        diagonal = 1.0

    x_norm = (
        x - center_x
    ) / diagonal

    y_norm = (
        y - center_y
    ) / diagonal

    target_time = np.linspace(
        0.0,
        duration_seconds,
        SEQUENCE_LENGTH,
    )

    x_uniform = np.interp(
        target_time,
        time_seconds,
        x_norm,
    )

    y_uniform = np.interp(
        target_time,
        time_seconds,
        y_norm,
    )

    dt = target_time[1] - target_time[0]

    if dt <= 0:
        raise ValueError(
            "Invalid resampled time interval."
        )

    vx = np.gradient(
        x_uniform,
        dt,
    )

    vy = np.gradient(
        y_uniform,
        dt,
    )

    ax = np.gradient(
        vx,
        dt,
    )

    ay = np.gradient(
        vy,
        dt,
    )

    jx = np.gradient(
        ax,
        dt,
    )

    jy = np.gradient(
        ay,
        dt,
    )

    duration_channel = np.full(
        SEQUENCE_LENGTH,
        np.log1p(duration_seconds),
        dtype=np.float64,
    )

    sequence = np.column_stack([
        x_uniform,
        y_uniform,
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
        neginf=0.0,
    )

    return sequence.astype(
        np.float32
    )


# ============================================================
# MODEL LOADING
# ============================================================

def load_spiral_models():

    for path in (
        IMAGE_CHECKPOINT,
        SCALER_PATH,
        SELECTED_MODEL_PATH,
    ):

        if not path.exists():

            raise FileNotFoundError(
                f"Required Spiral model file not found: {path}"
            )

    image_checkpoint = torch.load(
        IMAGE_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    image_model = models.convnext_tiny(
        weights=None
    )

    image_model.classifier[2] = nn.Linear(
        image_model.classifier[2].in_features,
        2,
    )

    image_model.load_state_dict(
        image_checkpoint["state_dict"]
    )

    image_model.to(DEVICE).eval()

    with open(
        SELECTED_MODEL_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        selected_info = json.load(file)

    architecture = selected_info.get(
        "selected_architecture"
    )

    if architecture not in SUPPORTED_ARCHITECTURES:

        raise ValueError(
            f"Invalid selected Spiral architecture: {architecture}"
        )

    checkpoint_name = (
        f"{architecture.replace('-', '_')}_best.pt"
    )

    config_name = (
        f"{architecture.replace('-', '_')}_config.json"
    )

    checkpoint_path = MODEL_DIR / checkpoint_name
    config_path = MODEL_DIR / config_name

    for path in (
        checkpoint_path,
        config_path,
    ):

        if not path.exists():

            raise FileNotFoundError(
                f"Selected Spiral model file not found: {path}"
            )

    with open(
        config_path,
        "r",
        encoding="utf-8",
    ) as file:

        config = json.load(file)

    if config.get("task") != "spiral":

        raise ValueError(
            "Selected model configuration is not for Spiral."
        )

    if config.get("architecture") != architecture:

        raise ValueError(
            "Selected architecture does not match model configuration."
        )

    if (
        config.get("input_channels") != INPUT_CHANNELS
        or config.get("sequence_length") != SEQUENCE_LENGTH
    ):

        raise ValueError(
            "Unexpected Spiral sequence configuration."
        )

    kinematic_model = KinematicModel(
        architecture=architecture,
        input_channels=config["input_channels"],
        hidden_size=config["hidden_size"],
        dropout=config["dropout"],
    )

    try:

        kinematic_state = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True,
        )

    except TypeError:

        kinematic_state = torch.load(
            checkpoint_path,
            map_location=DEVICE,
        )

    kinematic_model.load_state_dict(
        kinematic_state
    )

    kinematic_model.to(DEVICE).eval()

    scaler = joblib.load(
        SCALER_PATH
    )

    print(
        "\n[SPIRAL] Models loaded successfully.",
        flush=True,
    )

    print(
        "Selected kinematic architecture:",
        architecture,
        flush=True,
    )

    print(
        "Kinematic checkpoint:",
        checkpoint_path.name,
        flush=True,
    )

    return {
        "image_model": image_model,
        "kinematic_model": kinematic_model,
        "scaler": scaler,
        "selected_architecture": architecture,
        "device": DEVICE,
    }


# ============================================================
# STATIC IMAGE PREDICTION
# ============================================================

def predict_static(image_model, image, device):
    """Return Parkinson's probability from the static image model."""

    if isinstance(image, (str, Path)):
        image = Image.open(image).convert("RGB")

    elif not isinstance(image, Image.Image):
        raise TypeError(
            "Spiral image must be a PIL Image or image path."
        )

    else:
        image = image.convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    image_tensor = transform(
        image
    ).unsqueeze(0).to(device)

    with torch.inference_mode():

        logits = image_model(
            image_tensor
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

    # Existing class order: healthy, parkinson
    return float(
        probabilities[0, 1].item()
    )


# ============================================================
# KINEMATIC PREDICTION
# ============================================================

def predict_kinematic(
    kinematic_model,
    sequence,
    scaler,
    device,
):
    """Return Parkinson's probability from the trajectory model."""

    sequence = np.asarray(
        sequence,
        dtype=np.float32,
    )

    if sequence.shape != (
        SEQUENCE_LENGTH,
        INPUT_CHANNELS,
    ):

        raise ValueError(
            f"Expected sequence shape "
            f"({SEQUENCE_LENGTH}, {INPUT_CHANNELS}), "
            f"received {sequence.shape}"
        )

    scaled_sequence = scaler.transform(
        sequence
    )

    sequence_tensor = torch.as_tensor(
        scaled_sequence,
        dtype=torch.float32,
    ).unsqueeze(0).to(device)

    with torch.inference_mode():

        logits = kinematic_model(
            sequence_tensor
        )

        probability = torch.sigmoid(
            logits
        )[0].item()

    return float(probability)


# ============================================================
# SPIRAL FUSION PREDICTION
# ============================================================

def predict_spiral(
    image,
    strokes,
    loaded_models,
):
    """
    Predict Spiral screening estimate using cached models.

    Preserves the three-argument interface used by ml/app.py.
    """

    image_model = loaded_models["image_model"]
    kinematic_model = loaded_models["kinematic_model"]
    scaler = loaded_models["scaler"]

    device = loaded_models.get(
        "device",
        DEVICE,
    )

    # Create trajectory sequence
    sequence = create_sequence(
        strokes
    )

    # Static image prediction
    p_static = predict_static(
        image_model,
        image,
        device,
    )

    # Kinematic prediction
    p_kinematic = predict_kinematic(
        kinematic_model,
        sequence,
        scaler,
        device,
    )

    # Compare model predictions
    weight_results = compare_task_weights(
        p_kinematic,
        p_static,
    )

    # Dynamic fusion
    dynamic_result = select_dynamic_weights(
        p_kinematic,
        p_static,
    )

    fused_probability = float(
        dynamic_result["fused_probability"]
    )

    model_disagreement = float(
        dynamic_result["model_disagreement"]
    )

    high_disagreement = bool(
        dynamic_result["high_disagreement"]
    )

    # Preserve the existing binary classification threshold
    prediction = (
        "parkinson"
        if fused_probability >= 0.5
        else "healthy"
    )

    confidence = max(
        fused_probability,
        1.0 - fused_probability,
    )

    # Return fields expected by ml/app.py
    return {
        "prediction": prediction,
        "probability": fused_probability,
        "confidence": confidence,

        "p_static": p_static,
        "p_kinematic": p_kinematic,

        "static_confidence": max(
            p_static,
            1.0 - p_static,
        ),

        "kinematic_confidence": max(
            p_kinematic,
            1.0 - p_kinematic,
        ),

        "weight_comparison": weight_results,

        "selected_kinematic_weight": float(dynamic_result["kinematic_weight"]),
        "selected_static_weight": float(dynamic_result["static_weight"]),
        "fusion_method": dynamic_result["weight_selection_method"],

        "model_disagreement": model_disagreement,
        "high_disagreement": high_disagreement,

        # Binary result is returned; disagreement remains a warning.
        "inconclusive": False,
        "status": "available",
    }
